// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Modified by Hygon Information Technology Co., Ltd., 2026.

/* Copyright 2025 The OpenXLA Authors.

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
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

#include "llvm/ADT/DenseSet.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Rewrite/FrozenRewritePatternSet.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/WalkResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "xla/backends/gpu/codegen/triton/transforms/passes.h"

namespace mlir::triton::xla {

#define GEN_PASS_DEF_TRITONXLAUNSWITCHLOOPSPASS
#include "xla/backends/gpu/codegen/triton/transforms/passes.h.inc"

namespace {

LogicalResult UnswitchLoop(mlir::scf::ForOp for_op,
                           mlir::PatternRewriter& rewriter) {
  // Walk the body of the loop, including nested blocks, and count all scf::IfOp
  // instances.
  scf::IfOp if_op;
  int if_count = 0;
  int max_if_count = 2;
  for_op->walk([&](scf::IfOp op) -> WalkResult {
    if (matchPattern(op.getCondition(), m_Constant())) {
      // Do not match if with constant conditions - they are left from
      // our previous transformations and will be optimized away later.
      return WalkResult::advance();
    }
    if (!for_op.isDefinedOutsideOfLoop(op.getCondition())) {
      // Condition is not loop invariant.
      // We rely on loop-invariant-code-motion pass to run before and
      // hoist the condition out of the loop.
      return WalkResult::advance();
    }
    if_op = op;
    ++if_count;
    return failure(if_count > max_if_count);
  });
  if (if_count > max_if_count) {
    // We don't want to explode the code size too much by unswitching
    // multiple times. 2 is the current need for cases we have seen
    // for two concats used in dot. You might want to increase this
    // number. In this case it might make sense to make it a parameter
    // of the pass.
    return rewriter.notifyMatchFailure(
        for_op, "more than 2 ifs are found inside the loop");
  }
  if (!if_op) {
    return rewriter.notifyMatchFailure(for_op, "no if found inside the loop");
  }

  scf::IfOp new_if = scf::IfOp::create(
      rewriter, for_op.getLoc(), for_op.getResultTypes(), if_op.getCondition(),
      /*addThenBlock=*/true, /*addElseBlock=*/true);
  for (int body_index : {0, 1}) {
    auto builder = OpBuilder::atBlockEnd(new_if.getBody(body_index),
                                         rewriter.getListener());
    arith::ConstantOp condition = arith::ConstantOp::create(
        builder, for_op.getLoc(),
        rewriter.getIntegerAttr(rewriter.getI1Type(), body_index == 0));
    IRMapping mapping;
    mapping.map(if_op.getCondition(), condition);
    Operation* new_for = builder.clone(*for_op, mapping);
    scf::YieldOp::create(builder, for_op.getLoc(), new_for->getResults());
  }
  rewriter.replaceOp(for_op, new_if);
  return success();
}

// Match the first-stage reduction order used by the existing row emitter.
// Only fuse the maximum and partial sums. The original outer sum is retained
// so its floating-point reduction order and epilogue remain available.
class ReplayRowReduction : public OpRewritePattern<::mlir::triton::ReduceOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(::mlir::triton::ReduceOp reduce,
                                PatternRewriter& rewriter) const override {
    auto module = reduce->getParentOfType<ModuleOp>();
    auto metadata =
        module->getAttrOfType<StringAttr>("xla_gpu.row_norm_partial_tree");
    if (!metadata) return failure();
    int width, tile;

    if (std::sscanf(metadata.getValue().str().c_str(), "%d,%d", &width,
                    &tile) != 2 ||
        width <= 32768 || width > 65536 || tile <= 256 || tile > 512)
      return failure();
    auto next_power_of_two = [](int n) {
      int p = 1;
      while (p < n) p *= 2;
      return p;
    };
    const int groups = (width + tile - 1) / tile;
    const int padded_groups = next_power_of_two(groups);
    if (padded_groups != 256) return failure();

    constexpr int kWave = 64;
    auto combine = reduce.getSingleCombiner();
    if (!combine || !isa<arith::AddFOp>(combine) ||
        reduce.getSrcs().size() != 1 || reduce.getNumResults() != 1) {
      return failure();
    }
    Value source = reduce.getSrcs().front();
    while (auto choose = source.getDefiningOp<arith::SelectOp>()) {
      source = choose.getTrueValue();
    }
    auto source_type = dyn_cast<RankedTensorType>(source.getType());
    if (!source_type || !source_type.getElementType().isF32() ||
        source_type.getNumElements() != next_power_of_two(width) ||
        reduce.getAxis() != source_type.getRank() - 1 ||
        source_type.getDimSize(reduce.getAxis()) !=
            source_type.getNumElements()) {
      return failure();
    }
    auto parent = reduce->getParentOfType<::mlir::triton::FuncOp>();
    if (!parent) return failure();
    ::mlir::triton::StoreOp partial_store;
    parent.walk([&](::mlir::triton::StoreOp op) {
      auto type = dyn_cast<RankedTensorType>(op.getValue().getType());
      if (type && type.getNumElements() == padded_groups &&
          type.getElementType().isF32()) {
        partial_store = op;
      }
    });
    if (!partial_store) return failure();
    auto is_full_row = [&](Value value) {
      auto type = dyn_cast<RankedTensorType>(value.getType());
      return type && type.getNumElements() == source_type.getNumElements() &&
             type.getRank() > 0 &&
             type.getShape().back() == type.getNumElements();
    };
    llvm::SmallDenseSet<Value> visited;
    bool has_range = false, has_load = false;
    std::function<bool(Value)> check = [&](Value value) {
      if (!is_full_row(value) || !visited.insert(value).second) return true;
      Operation* op = value.getDefiningOp();
      if (!op || op->getNumResults() != 1 || op->getNumRegions()) return false;
      if (auto range = dyn_cast<::mlir::triton::MakeRangeOp>(op)) {
        if (range.getStart() != 0) return false;
        has_range = true;
        return true;
      }
      if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
        auto dense = dyn_cast<DenseElementsAttr>(constant.getValue());
        return dense && dense.isSplat();
      }
      has_load |= isa<::mlir::triton::LoadOp>(op);
      return llvm::all_of(op->getOperands(), check);
    };
    if (!check(source) || !has_range || !has_load) {
      return failure();
    }
    ::mlir::triton::ReduceOp original_max;
    for (auto* op = reduce->getPrevNode(); op; op = op->getPrevNode()) {
      auto candidate = dyn_cast<::mlir::triton::ReduceOp>(op);
      if (!candidate || candidate.getSrcs().size() != 1 ||
          candidate->getNumResults() != 1 ||
          !is_full_row(candidate.getSrcs()[0]) ||
          !isa_and_nonnull<arith::MaximumFOp, arith::MaxNumFOp>(
              candidate.getSingleCombiner()))
        continue;
      original_max = candidate;
      break;
    }
    if (!original_max || !check(original_max.getSrcs().front())) {
      return failure();
    }
    constexpr int kSlots = 8;
    constexpr int kHead = 2 * kWave;
    if (groups <= kHead || groups >= kHead + kWave ||
        tile <= (kSlots / 2) * kWave || tile > kSlots * kWave)
      return failure();
    const int tail = next_power_of_two(groups - kHead);
    const bool bf16 = module->hasAttr("xla_gpu.bf16_row_exp_lut");
    const bool fp16 =
        cast<RankedTensorType>(original_max.getSrcs().front().getType())
            .getElementType()
            .isF16();
    const int tile_groups = fp16 ? std::max(16, tail) : kHead;
    Location loc = reduce.getLoc();
    auto range = [&](int n) -> Value {
      auto i32s = RankedTensorType::get({n}, rewriter.getI32Type());
      return ::mlir::triton::MakeRangeOp::create(rewriter, loc, i32s, 0, n);
    };
    auto int_mask = [&](int v, int size) -> Value {
      auto ty = RankedTensorType::get({size}, rewriter.getI32Type());
      return arith::ConstantOp::create(
          rewriter, loc, ty,
          DenseElementsAttr::get(ty, rewriter.getI32IntegerAttr(v)));
    };
    auto fill = [&](RankedTensorType type, double number) -> Value {
      return arith::ConstantOp::create(
          rewriter, loc, type,
          DenseElementsAttr::get(
              type, rewriter.getFloatAttr(type.getElementType(), number)));
    };
    auto reshape = [&](Value value, ArrayRef<int64_t> shape) -> Value {
      return ::mlir::triton::ReshapeOp::create(rewriter, loc, shape, value);
    };
    auto transpose = [&](Value value, ArrayRef<int32_t> order) -> Value {
      return ::mlir::triton::TransOp::create(rewriter, loc, value, order);
    };
    auto split = [&](Value value) -> std::pair<Value, Value> {
      auto ty = cast<RankedTensorType>(value.getType());
      auto half =
          RankedTensorType::get(ty.getShape().drop_back(), ty.getElementType());
      OperationState state(loc, ::mlir::triton::SplitOp::getOperationName());
      state.addTypes({half, half});
      state.addOperands(value);
      auto* operation = rewriter.create(state);
      return {operation->getResult(0), operation->getResult(1)};
    };
    auto add = [&](Value a, Value b) -> Value {
      return arith::AddFOp::create(rewriter, loc, a, b);
    };
    auto reduce_like = [&](::mlir::triton::ReduceOp original,
                           Value data) -> Value {
      Type et = cast<RankedTensorType>(data.getType()).getElementType();
      auto tree = ::mlir::triton::ReduceOp::create(rewriter, loc, TypeRange{et},
                                                   ValueRange{data}, 0);
      IRMapping map;
      original.getCombineOp().cloneInto(&tree.getCombineOp(), map);
      return tree->getResult(0);
    };
    struct Stripe {
      explicit Stripe(int count) : count(count) {}
      int count;
      Value indices;
      bool in_bounds = false;
      Value valid;
      IRMapping map;
    };
    struct Group {
      explicit Group(int count) : count(count) {}
      int count;
      std::vector<Stripe> stripes;
    };
    std::vector<Group> head;
    head.reserve(kHead / tile_groups);
    for (int i = 0; i < kHead; i += tile_groups) head.emplace_back(tile_groups);
    Group end(tail);
    auto remap = [&](Stripe& g, Value value) -> Value {
      std::function<Value(Value)> clone = [&](Value old) -> Value {
        if (auto current = g.map.lookupOrNull(old)) return current;
        if (!is_full_row(old)) return old;
        auto old_type = cast<RankedTensorType>(old.getType());
        SmallVector<int64_t> sizes(old_type.getShape().begin(),
                                   old_type.getShape().end());
        sizes.back() = g.count * kWave;
        const auto new_type =
            RankedTensorType::get(sizes, old_type.getElementType());
        auto* op = old.getDefiningOp();
        Value replacement;
        if (isa<::mlir::triton::MakeRangeOp>(op)) {
          replacement = g.indices;
        } else if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
          auto dense = cast<DenseElementsAttr>(constant.getValue());
          replacement = arith::ConstantOp::create(
              rewriter, loc, new_type,
              DenseElementsAttr::get(new_type,
                                     dense.getSplatValue<Attribute>()));
        } else {
          SmallVector<Value> new_operands;
          for (Value operand : op->getOperands())
            new_operands.push_back(clone(operand));
          OperationState state(op->getLoc(), op->getName());
          state.addTypes(new_type);
          state.addOperands(new_operands);
          state.addAttributes(op->getAttrs());
          auto* created = rewriter.create(state);
          // All lanes address the current row for an interior stripe.
          if (((fp16 || bf16) && !g.valid) || g.in_bounds) {
            if (auto load = dyn_cast<::mlir::triton::LoadOp>(created)) {
              load.getMaskMutable().clear();
              load.getOtherMutable().clear();
            }
          }
          replacement = created->getResult(0);
        }
        g.map.map(old, replacement);
        return replacement;
      };
      return clone(value);
    };
    Value virtual_max, row_max;
    {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(original_max);
      auto merge_max = [&](Value a, Value b) {
        OperationState state(loc, original_max.getSingleCombiner()->getName());
        state.addTypes(a.getType());
        state.addOperands({a, b});
        state.addAttributes(original_max.getSingleCombiner()->getAttrs());
        return rewriter.create(state)->getResult(0);
      };
      auto group_max = [&](Group& group, int offset) -> Value {
        const int size = group.count * kWave;
        Value i = range(size);
        Value part =
            arith::DivUIOp::create(rewriter, loc, i, int_mask(kWave, size));
        part =
            arith::AddIOp::create(rewriter, loc, part, int_mask(offset, size));
        Value lane =
            arith::RemUIOp::create(rewriter, loc, i, int_mask(kWave, size));
        Value start =
            arith::MulIOp::create(rewriter, loc, part, int_mask(tile, size));
        Value largest, has_nan, pending;
        group.stripes.reserve((tile + kWave - 1) / kWave);
        for (int round = 0; round < tile; round += kWave) {
          auto& stripe = group.stripes.emplace_back(group.count);
          Value col =
              arith::AddIOp::create(rewriter, loc, lane, int_mask(round, size));
          Value cols = arith::AddIOp::create(rewriter, loc, start, col);
          if (round + kWave <= tile && (offset + group.count) * tile <= width) {
            stripe.indices = cols;
          } else {
            Value a =
                arith::CmpIOp::create(rewriter, loc, arith::CmpIPredicate::ult,
                                      col, int_mask(tile, size));
            Value b =
                arith::CmpIOp::create(rewriter, loc, arith::CmpIPredicate::ult,
                                      cols, int_mask(width, size));
            stripe.valid = arith::AndIOp::create(rewriter, loc, a, b);
            stripe.indices = arith::SelectOp::create(
                rewriter, loc, stripe.valid, cols, int_mask(0, size));
          }
          // The last lane of a full group can read into the next group.
          // Repeated values do not change a maximum. Mask the sum separately.
          stripe.in_bounds =
              fp16 &&
              (offset + group.count - 1) * tile + round + kWave <= width;
          if (stripe.in_bounds) stripe.indices = cols;
          Value data =
              reshape(remap(stripe, original_max.getSrcs().front()), {size});
          auto type = cast<RankedTensorType>(data.getType());
          Value masked =
              (fp16 || !stripe.valid)
                  ? data
                  : arith::SelectOp::create(
                        rewriter, loc, stripe.valid, data,
                        fill(type, -std::numeric_limits<double>::infinity()));
          if (!fp16 && !bf16) {
            largest = largest ? merge_max(largest, masked) : masked;
            continue;
          }
          if (largest) {
            largest = arith::MaxNumFOp::create(rewriter, loc, largest, masked);
          } else {
            largest = masked;
          }
          // Track NaNs independently of maxnum to avoid repeated quieting
          // on the critical path. A sum of squares can overflow to infinity
          // but cannot produce a NaN from non-NaN values.
          if (fp16) {
            Value magnitude =
                arith::MulFOp::create(rewriter, loc, masked, masked);
            has_nan = has_nan ? add(has_nan, magnitude) : magnitude;
          } else if (!pending) {
            pending = masked;
          } else {
            Value bad = arith::CmpFOp::create(
                rewriter, loc, arith::CmpFPredicate::UNO, pending, masked);
            has_nan = has_nan
                          ? arith::OrIOp::create(rewriter, loc, has_nan, bad)
                                .getResult()
                          : bad;
            pending = Value();
          }
        }
        if (pending) {
          Value bad = arith::CmpFOp::create(
              rewriter, loc, arith::CmpFPredicate::UNO, pending, pending);
          has_nan = arith::OrIOp::create(rewriter, loc, has_nan, bad);
        }
        // Fold stripes locally before exchanging the maximum across waves.
        if (group.count > tail) {
          for (int n = size; n > tail * kWave; n /= 2) {
            auto halves = transpose(reshape(largest, {2, n / 2}), {1, 0});
            auto [lo, hi] = split(halves);
            if (!fp16 && !bf16) {
              largest = merge_max(lo, hi);
              continue;
            }
            largest = arith::MaxNumFOp::create(rewriter, loc, lo, hi);
            auto [a, b] =
                split(transpose(reshape(has_nan, {2, n / 2}), {1, 0}));
            if (fp16)
              has_nan = add(a, b);
            else
              has_nan = arith::OrIOp::create(rewriter, loc, a, b);
          }
        }
        if (!fp16 && !bf16) return largest;
        Value bad = has_nan;
        if (fp16)
          bad = arith::CmpFOp::create(rewriter, loc, arith::CmpFPredicate::UNO,
                                      has_nan, has_nan);
        auto nan = fill(cast<RankedTensorType>(largest.getType()),
                        std::numeric_limits<double>::quiet_NaN());
        return arith::SelectOp::create(rewriter, loc, bad, nan, largest);
      };
      virtual_max = group_max(head.front(), 0);
      for (int i = 1; i < head.size(); ++i) {
        virtual_max =
            merge_max(virtual_max, group_max(head[i], i * tile_groups));
      }
      virtual_max = merge_max(virtual_max, group_max(end, kHead));
      virtual_max = reduce_like(original_max, virtual_max);
      row_max = virtual_max;
      if (auto t = dyn_cast<RankedTensorType>(
              original_max->getResult(0).getType())) {
        virtual_max =
            ::mlir::triton::SplatOp::create(rewriter, loc, t, virtual_max);
      }
    }
    auto map_max = [&](Group& group) {
      for (auto& stripe : group.stripes)
        stripe.map.map(original_max->getResult(0), virtual_max);
    };
    for (auto& group : head) map_max(group);
    map_max(end);
    auto explicit_shuffle = [&](Value val, int n, int count) -> Value {
      auto packed = transpose(reshape(val, {n, 2, count / 2}), {0, 2, 1});
      auto [lower, upper] = split(packed);
      auto half = add(lower, upper);
      auto result_type = RankedTensorType::get({n}, rewriter.getF32Type());
      auto reduced = ::mlir::triton::ReduceOp::create(
          rewriter, loc, TypeRange{result_type}, ValueRange{half}, 1);
      IRMapping map;
      reduce.getCombineOp().cloneInto(&reduced.getCombineOp(), map);
      return reduced->getResult(0);
    };
    auto group_sum = [&](Group& g) -> Value {
      Value sum;
      for (Stripe& stripe : g.stripes) {
        auto term = reshape(remap(stripe, source), {g.count * kWave});
        Value val = !stripe.valid
                        ? term
                        : arith::SelectOp::create(
                              rewriter, loc, stripe.valid, term,
                              fill(cast<RankedTensorType>(term.getType()), 0));
        sum = sum ? add(sum, val) : val;
      }
      return explicit_shuffle(sum, g.count, kWave);
    };
    std::vector<Value> partials;
    for (auto& group : head) partials.push_back(group_sum(group));
    for (int width = tile_groups; partials.size() > 1; width *= 2) {
      std::vector<Value> groups;
      for (int i = 0; i < partials.size(); i += 2) {
        Value joined = ::mlir::triton::JoinOp::create(
            rewriter, loc, partials[i], partials[i + 1]);
        groups.push_back(reshape(transpose(joined, {1, 0}), {2 * width}));
      }
      partials = std::move(groups);
    }
    Value remainder = group_sum(end);
    auto concat = [&](Value first, Value second, int count) {
      return reshape(transpose(::mlir::triton::JoinOp::create(rewriter, loc,
                                                              first, second),
                               {1, 0}),
                     {count * 2});
    };
    for (int remaining = tail; remaining < kHead; remaining *= 2) {
      auto zeros = fill(cast<RankedTensorType>(remainder.getType()), 0);
      remainder = concat(remainder, zeros, remaining);
    }
    Value outputs = concat(partials.front(), remainder, kHead);
    // A non-finite maximum implies an invalid shifted term. Reproduce the
    // device library NaN sign for positive infinity before the outer sum.
    if (bf16) {
      auto bound = [&](double x) -> Value {
        return arith::ConstantOp::create(rewriter, loc,
                                         rewriter.getF32FloatAttr(x));
      };
      const double inf = std::numeric_limits<double>::infinity();
      auto lt = arith::CmpFOp::create(rewriter, loc, arith::CmpFPredicate::OLT,
                                      row_max, bound(inf));
      auto gt = arith::CmpFOp::create(rewriter, loc, arith::CmpFPredicate::OGT,
                                      row_max, bound(-inf));
      Value finite = arith::AndIOp::create(rewriter, loc, lt, gt);
      auto tensor = cast<RankedTensorType>(outputs.getType());
      auto nan = fill(tensor, std::numeric_limits<double>::quiet_NaN());
      auto pos_inf = arith::CmpFOp::create(
          rewriter, loc, arith::CmpFPredicate::OEQ, row_max, bound(inf));
      auto invalid = fill(tensor, -std::numeric_limits<double>::quiet_NaN());
      auto exceptional =
          arith::SelectOp::create(rewriter, loc, pos_inf, invalid, nan);
      outputs =
          arith::SelectOp::create(rewriter, loc, finite, outputs, exceptional);
    }
    auto ty = cast<RankedTensorType>(partial_store.getValue().getType());
    outputs = reshape(outputs, ty.getShape());
    rewriter.modifyOpInPlace(partial_store, [&] {
      partial_store.getValueMutable().assign(outputs);
    });
    auto i32_one = RankedTensorType::get({1}, rewriter.getI32Type());
    auto zero = arith::ConstantOp::create(
        rewriter, loc, i32_one,
        DenseElementsAttr::get(i32_one, rewriter.getI32IntegerAttr(0)));
    OperationState gather(loc, ::mlir::triton::GatherOp::getOperationName());
    gather.addOperands({partials.front(), zero});
    gather.addTypes(RankedTensorType::get({1}, rewriter.getF32Type()));
    gather.addAttribute("axis", rewriter.getI32IntegerAttr(0));
    auto first = rewriter.create(gather)->getResult(0);
    Value substitute = reduce_like(reduce, first);
    if (auto ty = dyn_cast<RankedTensorType>(reduce->getResult(0).getType())) {
      substitute =
          ::mlir::triton::SplatOp::create(rewriter, loc, ty, substitute);
    }
    module->removeAttr("xla_gpu.row_norm_partial_tree");
    rewriter.replaceOp(reduce, substitute);
    rewriter.replaceOp(original_max, virtual_max);
    return success();
  }
};

// Split a large RHS into contiguous K slices after normalizing the whole
// row. Carry the first dot's FP32 accumulator into the second dot so there
// is no parallel partial-sum reduction or intermediate rounding.
static void SliceGatedContraction(::mlir::triton::DotOp dot) {
  auto a = dyn_cast<RankedTensorType>(dot.getA().getType());
  auto b = dyn_cast<RankedTensorType>(dot.getB().getType());
  if (!a || !b || a.getRank() != 2 || b.getRank() != 2 ||
      !a.hasStaticShape() || !b.hasStaticShape() ||
      !b.getElementType().isF32() ||
      !dot.getB().getDefiningOp<::mlir::triton::LoadOp>() ||
      !dot.getC().getType().getElementType().isF32())
    return;
  const int64_t k = b.getDimSize(0);
  constexpr int64_t kSliceBytes = 32 * 1024;
  const int64_t bytes = b.getNumElements() * sizeof(float);
  if (bytes <= kSliceBytes || bytes > 2 * kSliceBytes ||
      k % 32 != 0 || k != a.getDimSize(1) || a.getDimSize(0) > 16)
    return;

  OpBuilder builder(dot);
  auto loc = dot.getLoc();
  auto halves = [&](Value input, bool rhs) {
    auto shape = cast<RankedTensorType>(input.getType()).getShape();
    // Move the half selector to the last axis for tt.split.
    SmallVector<int64_t> sizes =
        rhs ? SmallVector<int64_t>{2, k / 2, shape[1]}
            : SmallVector<int64_t>{shape[0], 2, k / 2};
    Value view =
        ::mlir::triton::ReshapeOp::create(builder, loc, sizes, input);
    SmallVector<int32_t> order = rhs ? SmallVector<int32_t>{1, 2, 0}
                                     : SmallVector<int32_t>{0, 2, 1};
    Value transposed =
        ::mlir::triton::TransOp::create(builder, loc, view, order);
    auto type = cast<RankedTensorType>(transposed.getType());
    auto half = RankedTensorType::get(type.getShape().drop_back(),
                                      type.getElementType());
    OperationState state(loc, ::mlir::triton::SplitOp::getOperationName());
    state.addTypes({half, half});
    state.addOperands(transposed);
    Operation* split = builder.create(state);
    return std::pair<Value, Value>(split->getResult(0), split->getResult(1));
  };
  auto lhs = halves(dot.getA(), false);
  auto rhs = halves(dot.getB(), true);
  Operation* first = builder.clone(*dot.getOperation());
  first->setOperands(ValueRange{lhs.first, rhs.first, dot.getC()});
  dot->setOperands(ValueRange{lhs.second, rhs.second, first->getResult(0)});
}

// Coalescing may widen the normalized LHS from four half values per
// lane to eight after merging the dot. Preserve the reduction's original
// order by relaxing only the alignment hint for the load feeding its gate.
static void ConfigureGatedDots(ModuleOp module) {
  const char* flag = std::getenv("XLA_HCU_ENABLE_GATED_DOT_FUSION");
  if (!flag || StringRef(flag) != "1") return;
  module.walk([&](::mlir::triton::DotOp dot) {
    auto type = dot.getA().getType().getElementType();
    Value normalized = dot.getA();
    if (type.isF16() || type.isBF16()) {
      auto trunc = normalized.getDefiningOp<arith::TruncFOp>();
      if (!trunc) return;
      normalized = trunc.getIn();
    } else if (!type.isF32()) {
      return;
    }
    auto div = normalized.getDefiningOp<arith::DivFOp>();
    if (!div) return;
    auto product = div.getLhs().getDefiningOp<arith::MulFOp>();
    if (!product) return;
    auto gate = product.getRhs().getDefiningOp<arith::DivFOp>();
    auto input = product.getLhs().getDefiningOp<arith::ExtFOp>();
    if (!gate || (!type.isF32() && !input)) return;
    auto sum = gate.getRhs().getDefiningOp<arith::AddFOp>();
    if (!sum) return;
    auto exp = sum.getLhs().getDefiningOp<::mlir::triton::ExternElementwiseOp>();
    if (!exp || exp.getSymbol() != "__ocml_exp_f32") return;

    bool row_sum = false;
    for (Operation* user : product->getUsers()) {
      if (auto reduce = dyn_cast<::mlir::triton::ReduceOp>(user)) {
        auto src = dyn_cast<RankedTensorType>(product.getType());
        if (src && src.getElementType().isF32() &&
            reduce.getAxis() == src.getRank() - 1) row_sum = true;
      }
    }
    if (!row_sum) return;
    if (type.isF32()) {
      if (product.getLhs().getDefiningOp<::mlir::triton::LoadOp>())
        SliceGatedContraction(dot);
      return;
    }
    auto load = input.getIn().getDefiningOp<::mlir::triton::LoadOp>();
    if (!load) return;
    Value base = load.getPtr();
    while (auto* op = base.getDefiningOp()) {
      if (!isa<::mlir::triton::AddPtrOp, ::mlir::triton::SplatOp>(op)) return;
      base = op->getOperand(0);
    }
    auto arg = dyn_cast<BlockArgument>(base);
    auto fn = dot->getParentOfType<::mlir::triton::FuncOp>();
    if (!arg || !fn || arg.getOwner() != &fn.getBody().front()) return;
    unsigned index = arg.getArgNumber();
    auto attr = fn.getArgAttrOfType<IntegerAttr>(index, "tt.divisibility");
    constexpr int kVectorBytes = 4 * sizeof(uint16_t);
    if (attr && attr.getInt() > kVectorBytes)
      fn.setArgAttr(index, "tt.divisibility",
                    Builder(fn.getContext()).getI32IntegerAttr(kVectorBytes));
  });
}

class TritonXLAUnswitchLoopsPass
    : public impl::TritonXLAUnswitchLoopsPassBase<TritonXLAUnswitchLoopsPass> {
 public:
  void runOnOperation() override {
    mlir::RewritePatternSet patterns(&getContext());
    ConfigureGatedDots(getOperation());
    patterns.add(UnswitchLoop);
    patterns.add<ReplayRowReduction>(&getContext());
    mlir::scf::ForOp::getCanonicalizationPatterns(patterns, &getContext());
    mlir::scf::IfOp::getCanonicalizationPatterns(patterns, &getContext());
    if (mlir::failed(
            mlir::applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

}  // namespace

}  // namespace mlir::triton::xla
