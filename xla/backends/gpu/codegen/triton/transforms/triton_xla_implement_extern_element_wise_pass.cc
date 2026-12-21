// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Modified by Hygon Information Technology Co., Ltd., 2026.

/* Copyright 2026 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

// GPU-specific implementation of extern_elementwise atomic functions.
// This pass runs in the Triton GPU pipeline and inlines the implementations
// of custom atomic functions by replacing llvm.call operations with LLVM
// intrinsics. Supports both CUDA and ROCM backends.

#include <cstdint>
#include <cstdlib>
#include <optional>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "llvm/ADT/STLExtras.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "xla/backends/gpu/codegen/triton/extern_function_helper.h"
#include "xla/backends/gpu/codegen/triton/transforms/passes.h"

namespace mlir::triton::xla {

#define GEN_PASS_DEF_TRITONXLAIMPLEMENTEXTERNELEMENTWISEPASS
#include "xla/backends/gpu/codegen/triton/transforms/passes.h.inc"

namespace {

// Pattern to rewrite llvm.call operations to XLA extern functions
class RewriteExternCallPattern : public OpRewritePattern<LLVM::CallOp> {
 public:
  explicit RewriteExternCallPattern(MLIRContext* context, TargetBackend target)
      : OpRewritePattern<LLVM::CallOp>(context), target_(target) {}

  LogicalResult matchAndRewrite(LLVM::CallOp call_op,
                                PatternRewriter& rewriter) const override {
    // Check if this is a call to one of our extern functions
    std::optional<llvm::StringRef> callee = call_op.getCallee();
    if (!callee) {
      return failure();
    }

    llvm::StringRef callee_name = *callee;

    // Parse the function name to get the instruction
    absl::StatusOr<ExternFunctionInstruction> parsed =
        ParseExternFunctionName(callee_name);
    if (!parsed.ok()) {
      return rewriter.notifyMatchFailure(
          call_op,
          absl::StrFormat("Failed to parse extern function name: %s - %s",
                          callee_name, parsed.status().ToString()));
    }

    absl::Status validation = ValidateMemorySemantic(*parsed);
    if (!validation.ok()) {
      return rewriter.notifyMatchFailure(
          call_op,
          absl::StrFormat("Invalid memory semantic for function: %s - %s",
                          callee_name, validation.ToString()));
    }

    LLVMOpCreationParams params{/*.builder=*/rewriter,
                                /*.loc=*/call_op.getLoc(),
                                /*.target=*/target_,
                                /*.operands=*/call_op.getOperands()};

    mlir::Value result = CreateLLVMOpsForInstruction(*parsed, params);

    // Find the function definition.
    LLVM::LLVMFuncOp func_op =
        call_op->getParentOfType<ModuleOp>().lookupSymbol<LLVM::LLVMFuncOp>(
            callee_name);
    rewriter.replaceOp(call_op, result);
    // If the function is now unused, erase it.
    if (func_op && func_op.isExternal() && func_op.use_empty()) {
      rewriter.eraseOp(func_op);
    }
    return success();
  }

 private:
  TargetBackend target_;
};

class ExpandRowExpLookup : public OpRewritePattern<LLVM::CallOp> {
 public:
  using OpRewritePattern<LLVM::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(LLVM::CallOp call,
                                PatternRewriter& rewriter) const override {
    auto callee = call.getCallee();
    if (!callee || *callee != "__xla_hcu_bf16_row_exp") return failure();
    if (call.getNumOperands() != 1 ||
        !call.getOperand(0).getType().isInteger(32))
      return failure();
    // Subtraction by the row maximum makes the exponent non-positive.
    // The tails round to one and zero. Keep only the transition interval.
    constexpr int kBf16TableStart = 0xbb00;
    constexpr int kBf16TableSize = 2048;
    auto i16 = rewriter.getIntegerType(16);
    auto i32 = rewriter.getI32Type();
    auto loc = call.getLoc();
    auto module = call->getParentOfType<ModuleOp>();
    auto f32 = rewriter.getF32Type();
    auto table_type = LLVM::LLVMArrayType::get(i16, kBf16TableSize);
    auto exp_fn = module.lookupSymbol<LLVM::LLVMFuncOp>("__ocml_exp_f32");
    if (!exp_fn) {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(module.getBody());
      exp_fn = LLVM::LLVMFuncOp::create(
          rewriter, loc, "__ocml_exp_f32",
          LLVM::LLVMFunctionType::get(f32, {f32}, false));
    }
    auto integer = [&](int64_t v) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, i32,
                                      rewriter.getI32IntegerAttr(v));
    };
    auto code = call.getOperand(0);
    Value index =
        LLVM::SubOp::create(rewriter, loc, code, integer(kBf16TableStart));

    Value lo = LLVM::CallIntrinsicOp::create(
                   rewriter, loc, i32, rewriter.getStringAttr("llvm.smax.i32"),
                   ValueRange{index, integer(0)})
                   ->getResult(0);
    Value safe =
        LLVM::CallIntrinsicOp::create(
            rewriter, loc, i32, rewriter.getStringAttr("llvm.smin.i32"),
            ValueRange{lo, integer(kBf16TableSize - 1)})
            ->getResult(0);
    LLVM::GlobalOp selected_table;
    {
      // The pass assigns four wave64s per BF16 row.
      constexpr int kWorkgroupSize = 4 * 64;
      auto shared =
          module.lookupSymbol<LLVM::GlobalOp>("__xla_bf16_shared_row_exp");
      if (!shared) {
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPointToStart(module.getBody());
        shared = LLVM::GlobalOp::create(
            rewriter, loc, table_type, false, LLVM::Linkage::Internal,
            "__xla_bf16_shared_row_exp", Attribute(),
            /*alignment=*/64, /*addrSpace=*/3);
        Block& initializer = shared.getInitializerRegion().emplaceBlock();
        rewriter.setInsertionPointToStart(&initializer);
        auto undef = LLVM::UndefOp::create(rewriter, loc, table_type);
        LLVM::ReturnOp::create(rewriter, loc, ValueRange{undef});
      }

      auto func = call->getParentOfType<LLVM::LLVMFuncOp>();
      constexpr StringLiteral kInitialized =
          "xla_gpu.bf16_row_exp_lds_initialized";
      if (!func->hasAttr(kInitialized)) {
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPointToStart(&func.getBody().front());
        Value lane = LLVM::CallIntrinsicOp::create(
                         rewriter, loc, i32,
                         rewriter.getStringAttr("llvm.amdgcn.workitem.id.x"),
                         ValueRange{})
                         ->getResult(0);
        Value shared_address = LLVM::AddressOfOp::create(rewriter, loc, shared);
        constexpr int length = kBf16TableSize;
        // Generate the table once per workgroup using the target's own
        // exponential implementation and BF16 conversion. Each lane writes
        // eight entries before any lane starts looking up shifted values.
        for (int offset = 0; offset < length; offset += kWorkgroupSize) {
          Value index = offset == 0 ? lane
                                    : LLVM::AddOp::create(rewriter, loc, lane,
                                                          integer(offset))
                                          .getResult();
          SmallVector<LLVM::GEPArg> coordinates{0, index};
          auto target = LLVM::GEPOp::create(
              rewriter, loc, shared_address.getType(), shared.getGlobalType(),
              shared_address, coordinates, LLVM::GEPNoWrapFlags::inbounds);
          Value code = LLVM::AddOp::create(rewriter, loc, index,
                                           integer(kBf16TableStart));
          Value bits = LLVM::MulOp::create(rewriter, loc, code, integer(65536));
          Value x = LLVM::BitcastOp::create(rewriter, loc, f32, bits);
          Value result =
              LLVM::CallOp::create(rewriter, loc, exp_fn, ValueRange{x})
                  ->getResult(0);
          Value y = LLVM::FPTruncOp::create(rewriter, loc,
                                            rewriter.getBF16Type(), result);
          Value value = LLVM::BitcastOp::create(rewriter, loc, i16, y);
          LLVM::StoreOp::create(rewriter, loc, value, target, 2);
        }
        LLVM::CallIntrinsicOp::create(
            rewriter, loc, rewriter.getStringAttr("llvm.amdgcn.s.barrier"),
            ValueRange{});
        rewriter.modifyOpInPlace(
            func, [&] { func->setAttr(kInitialized, rewriter.getUnitAttr()); });
      }
      selected_table = shared;
    }
    auto pointer = LLVM::AddressOfOp::create(rewriter, loc, selected_table);
    SmallVector<LLVM::GEPArg> coords = {0, safe};
    auto entry = LLVM::GEPOp::create(rewriter, loc, pointer.getType(),
                                     selected_table.getGlobalType(), pointer,
                                     coords, LLVM::GEPNoWrapFlags::inbounds);
    auto stored = LLVM::LoadOp::create(rewriter, loc, i16, entry, 2);
    Value exp = LLVM::ZExtOp::create(rewriter, loc, i32, stored);
    rewriter.replaceOp(call, exp);
    return success();
  }
};

// Match the rounded reciprocal in a logistic activation. The exponential
// is nonnegative (or NaN), so the denominator is at least one unless NaN.
static bool IsLogisticReciprocal(LLVM::FDivOp div) {
  auto numerator = div.getLhs().getDefiningOp<LLVM::ConstantOp>();
  auto sum = div.getRhs().getDefiningOp<LLVM::FAddOp>();
  if (!numerator || !sum || sum.getRhs() != div.getLhs()) return false;
  auto value = dyn_cast<FloatAttr>(numerator.getValue());
  auto exp = sum.getLhs().getDefiningOp<LLVM::CallOp>();
  return value && value.getValue().isExactlyValue(1.0) && exp &&
         exp.getCallee() == "__ocml_exp_f32";
}

// Look for contiguous logistic gates followed by pointwise products and
// normalization. Adjacent quotients must share a denominator so that the
// reciprocal refinement can be reused. All operands of either group are
// defined outside that group: the producers are constants, adds or multiplies.
static bool MatchGatedNormalization(ArrayRef<LLVM::FDivOp> divisions,
                                    SmallVectorImpl<LLVM::FDivOp>& gates) {
  if (divisions.size() % 2 != 0) return false;
  for (auto div : divisions) {
    auto mul = div.getLhs().getDefiningOp<LLVM::FMulOp>();
    if (!mul || !div.getRhs().getDefiningOp<LLVM::FAddOp>()) return false;
    auto gate = mul.getRhs().getDefiningOp<LLVM::FDivOp>();
    if (!gate || gate->getBlock() != div->getBlock() || !gate->hasOneUse() ||
        gate.getFastmathFlags() != LLVM::FastmathFlags::none ||
        !IsLogisticReciprocal(gate))
      return false;
    if (!gates.empty() && gates.back()->getNextNode() != gate.getOperation())
      return false;
    if (gates.size() % 2 == 1 &&
        divisions[gates.size() - 1]->getOperand(1) != div.getRhs())
      return false;
    gates.push_back(gate);
  }
  return true;
}

// In the normal range AMDGPU lowers strict f32 division to a refined
// reciprocal and two quotient corrections. Preserve the exact sequence of
// rounded FMAs. A multiply by a rounded reciprocal alone is not equivalent.
static Value NormalQuotient(OpBuilder& b, LLVM::FDivOp div, Value one) {
  auto loc = div.getLoc();
  Value x = div.getLhs(), y = div.getRhs();
  Value neg_y = LLVM::FNegOp::create(b, loc, y);
  auto fma = [&](Value a, Value b_val, Value c) {
    return LLVM::CallIntrinsicOp::create(b, loc, one.getType(),
                                         b.getStringAttr("llvm.fma.f32"),
                                         ValueRange{a, b_val, c})
        ->getResult(0);
  };
  Value r = LLVM::CallIntrinsicOp::create(
                b, loc, one.getType(), b.getStringAttr("llvm.amdgcn.rcp.f32"),
                ValueRange{y})
                ->getResult(0);
  r = fma(fma(neg_y, r, one), r, r);
  Value q = LLVM::FMulOp::create(b, loc, x, r);
  q = fma(fma(neg_y, q, x), r, q);
  return fma(fma(neg_y, q, x), r, q);
}

// The denominator of a matched logistic reciprocal is at least one.
// Its unsigned FP32 encoding preserves positive order. Both signs of
// NaN and positive infinity sort above any finite positive threshold.
// A maximum tree therefore needs just one comparison for the group.
static Value CheckGateBounds(OpBuilder& b, ArrayRef<LLVM::FDivOp> group,
                             Value hi) {
  auto loc = group.front()->getLoc();
  auto bits = [&](Value value) -> Value {
    return LLVM::BitcastOp::create(b, loc, b.getI32Type(), value);
  };
  SmallVector<Value> values;
  for (auto div : group) values.push_back(bits(div.getRhs()));
  while (values.size() > 1) {
    SmallVector<Value> next;
    for (size_t i = 0; i < values.size(); i += 2) {
      if (i + 1 == values.size()) {
        next.push_back(values[i]);
        continue;
      }
      next.push_back(LLVM::CallIntrinsicOp::create(
                         b, loc, b.getI32Type(),
                         b.getStringAttr("llvm.umax.i32"),
                         ValueRange{values[i], values[i + 1]})
                         ->getResult(0));
    }
    values = std::move(next);
  }
  return LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::ule, values.front(),
                              bits(hi));
}

static void GuardDivisionGroup(ArrayRef<LLVM::FDivOp> group, bool logistic) {
  auto first = group.front();
  auto loc = first.getLoc();
  OpBuilder b(first);
  auto f32 = b.getF32Type();
  auto constant = [&](float v) -> Value {
    return LLVM::ConstantOp::create(b, loc, f32, b.getF32FloatAttr(v));
  };
  // Keep both the quotient and the intermediate residuals away from
  // underflow and overflow. Ordered comparisons also reject NaN and infinity.
  Value lo = constant(0x1p-32f), hi = constant(0x1p32f), one = constant(1);
  Value guard;
  auto check = [&](Value v) {
    Value mag =
        LLVM::CallIntrinsicOp::create(
            b, loc, f32, b.getStringAttr("llvm.fabs.f32"), ValueRange{v})
            ->getResult(0);
    Value ok = LLVM::FCmpOp::create(b, loc, LLVM::FCmpPredicate::ole, mag, hi);
    if (!logistic) {
      Value lower =
          LLVM::FCmpOp::create(b, loc, LLVM::FCmpPredicate::oge, mag, lo);
      ok = LLVM::AndOp::create(b, loc, ok, lower);
    }
    if (guard) ok = LLVM::AndOp::create(b, loc, guard, ok);
    guard = ok;
  };
  if (logistic && group.size() > 16) {
    guard = CheckGateBounds(b, group, hi);
  } else {
    for (auto div : group) {
      if (!logistic) check(div.getLhs());
      check(div.getRhs());
    }
  }

  // Branch once for the entire vector. The original fdiv instructions
  // handle all exceptional, very small and very large values unchanged.
  Block* head = first->getBlock();
  Block* fallback = head->splitBlock(first->getIterator());
  Block* join =
      fallback->splitBlock(group.back()->getNextNode()->getIterator());
  Block* normal = b.createBlock(fallback);
  b.setInsertionPointToEnd(head);
  LLVM::CondBrOp::create(b, loc, guard, normal, fallback);
  b.setInsertionPointToEnd(normal);
  SmallVector<Value> fast_results, original_results;
  for (auto div : group) {
    fast_results.push_back(NormalQuotient(b, div, one));
    original_results.push_back(div.getResult());
    div.getResult().replaceAllUsesWith(join->addArgument(f32, loc));
  }
  LLVM::BrOp::create(b, loc, fast_results, join);
  b.setInsertionPointToEnd(fallback);
  LLVM::BrOp::create(b, loc, original_results, join);
}

// BF16 software conversion rounds the original FP32 bit pattern and
// selects the target NaN payload before extracting its high half. When a
// vector is assembled entirely from such halves, pack pairs directly.
// Leave rounding, NaN handling and the order of elements untouched.
static void PackBF16HighHalves(ModuleOp module) {
  auto is_constant = [](Value value, int64_t expected) {
    auto c = value.getDefiningOp<LLVM::ConstantOp>();
    if (!c) return false;
    auto attr = dyn_cast<IntegerAttr>(c.getValue());
    return attr && attr.getInt() == expected;
  };
  module.walk([&](LLVM::InsertElementOp tail) {
    auto type = dyn_cast<VectorType>(tail.getType());
    if (!type || type.getRank() != 1 || type.isScalable() ||
        !type.getElementType().isBF16())
      return;
    int64_t size = type.getNumElements();
    if (size < 2 || size > 8 || size % 2) return;
    SmallVector<Value> words(size);
    Value vector = tail.getResult();
    for (int64_t i = size - 1; i >= 0; --i) {
      auto insert = vector.getDefiningOp<LLVM::InsertElementOp>();
      if (!insert || !is_constant(insert->getOperand(2), i)) return;
      auto as_bf16 = insert->getOperand(1).getDefiningOp<LLVM::BitcastOp>();
      if (!as_bf16) return;
      auto trunc = as_bf16->getOperand(0).getDefiningOp<LLVM::TruncOp>();
      if (!trunc) return;
      auto shift = trunc->getOperand(0).getDefiningOp<LLVM::LShrOp>();
      if (!shift || !shift.getType().isInteger(32) ||
          !is_constant(shift->getOperand(1), 16))
        return;
      words[i] = shift->getOperand(0);
      vector = insert->getOperand(0);
    }

    OpBuilder b(tail);
    auto loc = tail.getLoc();
    auto i32 = b.getI32Type();
    auto constant = [&](int32_t value) -> Value {
      return LLVM::ConstantOp::create(b, loc, i32, b.getI32IntegerAttr(value));
    };
    auto pairs = VectorType::get({size / 2}, i32);
    Value packed = LLVM::UndefOp::create(b, loc, pairs);
    // perm numbers bytes 0..3 from its second operand and 4..7 from
    // its first operand. Pick bytes 2 and 3 from each word.
    Value mask = constant(0x07060302);
    for (int64_t i = 0; i < size; i += 2) {
      Value pair = LLVM::CallIntrinsicOp::create(
                       b, loc, i32, b.getStringAttr("llvm.amdgcn.perm"),
                       ValueRange{words[i + 1], words[i], mask})
                       ->getResult(0);
      packed = LLVM::InsertElementOp::create(b, loc, pairs, packed, pair,
                                             constant(i / 2));
    }
    auto result = LLVM::BitcastOp::create(b, loc, type, packed);
    tail.getResult().replaceAllUsesWith(result.getResult());
  });
}

static void RewriteActivationDivisions(ModuleOp module) {
  const char* flag = std::getenv("XLA_HCU_ENABLE_GATED_DOT_FUSION");
  bool gated_dot = flag && StringRef(flag) == "1";
  if (gated_dot) PackBF16HighHalves(module);
  SmallVector<SmallVector<LLVM::FDivOp>> groups;
  module.walk([&](LLVM::FDivOp op) {
    if (!op.getType().isF32() ||
        op.getFastmathFlags() != LLVM::FastmathFlags::none)
      return;
    if (groups.empty() ||
        groups.back().back()->getNextNode() != op.getOperation())
      groups.emplace_back();
    groups.back().push_back(op);
  });
  // Large tiles can expose twice as many consecutive gate reciprocals.
  // Keep the numerator checks and quotient corrections for normalization
  // bounded to avoid extending the live ranges of an entire wide row.
  for (auto& group : llvm::reverse(groups)) {
    if (group.size() < 4 || group.size() > (gated_dot ? 32 : 16)) continue;
    SmallVector<LLVM::FDivOp> gates;
    if (!MatchGatedNormalization(group, gates)) continue;
    if (group.size() <= 16)
      GuardDivisionGroup(group, /*logistic=*/false);
    GuardDivisionGroup(gates, /*logistic=*/true);
  }
}

// MLIR pass that inlines extern function calls with LLVM intrinsics
class TritonXLAImplementExternElementWisePass
    : public impl::TritonXLAImplementExternElementWisePassBase<
          TritonXLAImplementExternElementWisePass> {
 public:
  using impl::TritonXLAImplementExternElementWisePassBase<
      TritonXLAImplementExternElementWisePass>::
      TritonXLAImplementExternElementWisePassBase;

 private:
  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    mlir::MLIRContext* context = &getContext();

    if (target_ == TargetBackend::ROCM) RewriteActivationDivisions(module);

    RewritePatternSet patterns(context);
    patterns.add<RewriteExternCallPattern>(context, target_);
    if (target_ == TargetBackend::ROCM)
      patterns.add<ExpandRowExpLookup>(context);

    if (failed(applyPatternsGreedily(module, std::move(patterns)))) {
      return signalPassFailure();
    }
  }
};

}  // namespace

}  // namespace mlir::triton::xla

