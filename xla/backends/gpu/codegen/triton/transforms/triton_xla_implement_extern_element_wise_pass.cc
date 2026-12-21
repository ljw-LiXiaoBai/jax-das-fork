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
#include <optional>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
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

    // Apply rewrite patterns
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

