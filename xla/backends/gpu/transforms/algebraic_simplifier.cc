// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Modified by Hygon Information Technology Co., Ltd., 2026.

/* Copyright 2024 The OpenXLA Authors.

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

#include "xla/backends/gpu/transforms/algebraic_simplifier.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/transforms/gfx936_algebraic_simplifier_helpers.h"
#include "xla/hlo/evaluator/hlo_evaluator.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/transforms/simplifiers/algebraic_simplifier.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/primitive_util.h"
#include "xla/service/gpu/cublas_cudnn.h"
#include "xla/service/gpu/matmul_utils.h"
#include "xla/service/pattern_matcher.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {

namespace m = ::xla::match;

namespace {

// Strip logical views only; differently laid-out bitcasts can permute elements and must not participate.
const HloInstruction* SkipRowReshapes(const HloInstruction* value) {
  while (value->opcode() == HloOpcode::kReshape &&
         !value->shape().is_dynamic()) {
    value = value->operand(0);
  }
  return value;
}

bool S32Splat(const HloInstruction* value, int32_t expected) {
  value = SkipRowReshapes(value);
  if (value->opcode() == HloOpcode::kBroadcast) value = value->operand(0);
  return value->opcode() == HloOpcode::kConstant &&
         value->shape().element_type() == S32 &&
         ShapeUtil::IsScalar(value->shape()) &&
         value->literal().GetFirstElement<int32_t>() == expected;
}

bool IsColumnIota(const HloInstruction* value) {
  if (value->shape().dimensions().size() != 2) return false;
  if (value->opcode() == HloOpcode::kBroadcast &&
      value->dimensions().size() == 1 && value->dimensions(0) == 1) {
    value = value->operand(0);
  }
  const auto* iota = DynCast<HloIotaInstruction>(value);
  return iota && iota->shape().element_type() == S32 &&
         iota->iota_dimension() == iota->shape().dimensions().size() - 1;
}

// A sort carries its iota, so values remain a permutation even for tied or arbitrary keys.
bool IsRowPermutation(const HloInstruction* value, int64_t rows) {
  if (value->opcode() != HloOpcode::kGetTupleElement ||
      value->tuple_index() != 1 || value->shape().is_dynamic() ||
      !ShapeUtil::Compatible(value->shape(), ShapeUtil::MakeShape(S32, {rows})))
    return false;
  const auto* sort = value->operand(0);
  if (sort->operand_count() < 2 ||
      sort->operand(1)->opcode() != HloOpcode::kIota ||
      !ShapeUtil::Compatible(sort->operand(1)->shape(), value->shape()))
    return false;
  if (sort->opcode() == HloOpcode::kSort) return true;
  if (sort->opcode() != HloOpcode::kCustomCall || sort->operand_count() != 2)
    return false;
  auto target = sort->custom_call_target();
  return target == kCubDeviceRadixSortUnassignedScratchSizeTarget ||
         target == kCubDeviceRadixSortPairsSingleSegmentTarget ||
         target == kCubDeviceRadixSortPairsTarget;
}

bool IsScalarAdd(const HloInstruction* op) {
  auto* root = op->to_apply()->root_instruction();
  // ReduceWindowRewriter can wrap a scan in a (carry, result) call.
  if (root->opcode() == HloOpcode::kGetTupleElement) {
    const auto* call = root->operand(0);
    if (call->opcode() != HloOpcode::kCall || call->operand_count() != 2 ||
        call->operand(0)->opcode() != HloOpcode::kParameter ||
        call->operand(1)->opcode() != HloOpcode::kParameter ||
        call->operand(0) == call->operand(1))
      return false;
    auto* tuple = call->to_apply()->root_instruction();
    if (tuple->opcode() != HloOpcode::kTuple) return false;
    root = tuple->mutable_operand(root->tuple_index());
  }
  return Match(root, m::AddAnyOrder(m::Parameter(0), m::Parameter(1)));
}

// A histogram of at most 'rows' unit updates is nonnegative and sums to at most 'rows'.
bool IsBoundedHistogram(const HloInstruction* value, int64_t rows) {
  const auto* counts = DynCast<HloScatterInstruction>(value);
  if (!counts || counts->scatter_operand_count() != 1 ||
      counts->shape().is_dynamic() || counts->shape().element_type() != S32 ||
      counts->shape().dimensions().size() != 1 ||
      !S32Splat(counts->operand(0), 0) || !S32Splat(counts->operand(2), 1) ||
      counts->operand(2)->shape().is_dynamic() ||
      ShapeUtil::ElementsIn(counts->operand(2)->shape()) > rows)
    return false;
  return IsScalarAdd(counts);
}

const HloInstruction* RowBroadcastInput(const HloInstruction* value) {
  if (value->opcode() != HloOpcode::kBroadcast ||
      value->dimensions().size() != 1 || value->dimensions(0) != 0 ||
      value->shape().dimensions().size() != 2)
    return nullptr;
  return value->operand(0);
}

bool IsPrefixWindow(const HloInstruction* sum, int axis, bool exclusive) {
  if (sum->opcode() != HloOpcode::kReduceWindow || sum->operand_count() != 2 ||
      sum->window().dimensions_size() <= axis ||
      !S32Splat(sum->operand(1), 0) || !IsScalarAdd(sum))
    return false;
  for (int i = 0; i < sum->window().dimensions_size(); ++i) {
    const auto& w = sum->window().dimensions(i);
    const int64_t size = i == axis ? sum->operand(0)->shape().dimensions(i) : 1;
    if (w.size() != size ||
        w.padding_low() != size - 1 + (exclusive && i == axis) ||
        w.padding_high() != 0 || w.stride() != 1 || w.base_dilation() != 1 ||
        w.window_dilation() != 1)
      return false;
  }
  return true;
}

// When the prefix sum is tiled, check within-tile sums plus preceding tile totals for both slices and window geometries.
bool IsExclusivePrefix(const HloInstruction* value,
                       const HloInstruction* counts) {
  if (!value || value->opcode() != HloOpcode::kSubtract ||
      value->operand(1) != counts)
    return false;
  const auto* sum = SkipRowReshapes(value->operand(0));
  if (IsPrefixWindow(sum, 0, false)) {
    return SkipRowReshapes(sum->operand(0)) == counts &&
           sum->shape().dimensions(0) == counts->shape().dimensions(0);
  }
  if (sum->opcode() != HloOpcode::kMap || sum->operand_count() != 2 ||
      sum->shape().dimensions().size() != 2 || !IsScalarAdd(sum))
    return false;
  const auto* within = sum->operand(0);
  if (!IsPrefixWindow(within, 1, false) ||
      SkipRowReshapes(within->operand(0)) != counts)
    return false;
  const auto* carry = RowBroadcastInput(sum->operand(1));
  if (!carry) return false;
  const auto* first = SkipRowReshapes(carry);
  if (first->opcode() != HloOpcode::kSlice ||
      first->shape().dimensions().size() != 2 || first->slice_starts(0) != 0 ||
      first->slice_starts(1) != 0 || first->slice_strides(0) != 1 ||
      first->slice_strides(1) != 1 ||
      first->shape().dimensions(0) != within->shape().dimensions(0) ||
      first->shape().dimensions(1) != 1)
    return false;
  const auto* previous = first->operand(0);
  if (!IsPrefixWindow(previous, 0, true)) return false;
  const auto* last = previous->operand(0);
  return last->opcode() == HloOpcode::kSlice && last->operand(0) == within &&
         last->shape().dimensions(1) == 1 &&
         last->shape().dimensions(0) == within->shape().dimensions(0) &&
         last->slice_starts(0) == 0 && last->slice_strides(0) == 1 &&
         last->slice_starts(1) == within->shape().dimensions(1) - 1;
}

// Each valid (group, slot) reads a distinct permutation position; out-of-bounds padding and missing destinations are handled separately.
bool HasDisjointRowIndices(const HloInstruction* indices, int64_t rows) {
  auto* order = SkipRowReshapes(indices);
  if (order->opcode() != HloOpcode::kSelect) return false;
  // Inner masked permutation is nonnegative, so the frontend's negative-index branch is unreachable.
  auto* pred = order->operand(0);
  if (pred->opcode() == HloOpcode::kCompare &&
      pred->comparison_direction() == ComparisonDirection::kLt &&
      pred->operand(0) == order->operand(2) && S32Splat(pred->operand(1), 0)) {
    order = SkipRowReshapes(order->operand(2));
  }
  if (order->opcode() != HloOpcode::kSelect ||
      order->shape().dimensions().size() != 2 ||
      !S32Splat(order->operand(2), rows))
    return false;
  pred = order->operand(0);
  if (pred->opcode() != HloOpcode::kCompare ||
      pred->comparison_direction() != ComparisonDirection::kLt ||
      !IsColumnIota(pred->operand(0)))
    return false;
  const auto* counts = RowBroadcastInput(pred->operand(1));
  if (!counts || !IsBoundedHistogram(counts, rows)) return false;
  const auto* gather = SkipRowReshapes(order->operand(1));
  if (gather->opcode() != HloOpcode::kGather ||
      !IsRowPermutation(gather->operand(0), rows) ||
      gather->gather_slice_sizes().size() != 1 ||
      gather->gather_slice_sizes()[0] != 1)
    return false;
  const auto& gd = gather->gather_dimension_numbers();
  if (gd.start_index_map_size() != 1 || gd.start_index_map(0) != 0 ||
      !gd.operand_batching_dims().empty() ||
      !gd.start_indices_batching_dims().empty())
    return false;
  const auto* pos = SkipRowReshapes(gather->operand(1));
  if (pos->opcode() != HloOpcode::kAdd ||
      !ShapeUtil::Compatible(pos->shape(), order->shape()))
    return false;
  for (int i : {0, 1}) {
    if (IsColumnIota(pos->operand(i)) &&
        IsExclusivePrefix(RowBroadcastInput(pos->operand(1 - i)), counts))
      return true;
  }
  return false;
}

// Fold one full-width single-use weighted slice per slot into its consumer instead of replacing a vector scatter with a gather.
bool HasWeightedSlotUsers(const HloInstruction* view) {
  const int64_t slots = view->shape().dimensions(1);
  if (view->IsRoot() || view->user_count() != slots) return false;
  absl::flat_hash_set<int64_t> seen;
  for (const HloInstruction* slice : view->users()) {
    if (slice->opcode() != HloOpcode::kSlice || slice->user_count() != 1 ||
        slice->shape().dimensions(0) != view->shape().dimensions(0) ||
        slice->shape().dimensions(1) != 1 ||
        slice->shape().dimensions(2) != view->shape().dimensions(2) ||
        !seen.insert(slice->slice_starts(1)).second)
      return false;
    const auto* user = slice->users().front();
    if (user->opcode() == HloOpcode::kReshape && user->user_count() == 1)
      user = user->users().front();
    if (user->opcode() != HloOpcode::kMultiply) return false;
  }
  return true;
}

bool CanInvertRowScatter(HloScatterInstruction* scatter) {
  if (scatter->scatter_operand_count() != 1 ||
      scatter->shape().element_type() != F32 || scatter->shape().is_dynamic() ||
      scatter->shape().dimensions().size() != 2 || scatter->has_sharding() ||
      scatter->HasSideEffect() || !scatter->control_predecessors().empty() ||
      !scatter->control_successors().empty() || scatter->user_count() != 1 ||
      scatter->IsRoot() ||
      scatter->users().front()->opcode() != HloOpcode::kReshape)
    return false;
  const int64_t rows = scatter->shape().dimensions(0);
  const int64_t width = scatter->shape().dimensions(1);
  const auto& view = scatter->users().front()->shape();
  const auto& ids = scatter->operand(1)->shape();
  const auto& updates = scatter->operand(2)->shape();
  // Restrict to wide vectors immediately split into slots after batched projection; scalar scatters do not profit.
  if (rows <= 0 || rows > std::numeric_limits<int32_t>::max() || width < 128 ||
      view.dimensions().size() != 3 || view.dimensions(1) < 2 ||
      view.dimensions(2) != width || ids.is_dynamic() ||
      ids.element_type() != S32 || ids.dimensions().size() != 2 ||
      ids.dimensions(1) != 1 || ids.dimensions(0) <= 0 ||
      ids.dimensions(0) > std::numeric_limits<int32_t>::max() ||
      updates.is_dynamic() || updates.dimensions().size() != 3 ||
      updates.dimensions(0) != ids.dimensions(0) ||
      updates.dimensions(1) != 1 || updates.dimensions(2) != width ||
      scatter->operand(0)->opcode() != HloOpcode::kBroadcast ||
      !ShapeUtil::IsScalar(scatter->operand(0)->operand(0)->shape()) ||
      scatter->to_apply()->instruction_count() != 2 ||
      !Match(scatter->to_apply()->root_instruction(), m::Parameter(1)))
    return false;
  const auto* dot = SkipRowReshapes(scatter->operand(2));
  if (dot->opcode() != HloOpcode::kDot ||
      dot->dot_dimension_numbers().lhs_batch_dimensions_size() != 1)
    return false;
  const auto& d = scatter->scatter_dimension_numbers();
  return d.index_vector_dim() == 1 &&
         d.scatter_dims_to_operand_dims_size() == 1 &&
         d.scatter_dims_to_operand_dims(0) == 0 &&
         d.input_batching_dims().empty() &&
         d.scatter_indices_batching_dims().empty() &&
         d.inserted_window_dims().empty() && d.update_window_dims_size() == 2 &&
         d.update_window_dims(0) == 1 && d.update_window_dims(1) == 2 &&
         HasWeightedSlotUsers(scatter->users().front()) &&
         HasDisjointRowIndices(scatter->operand(1), rows);
}

// Replace a vector scatter with source-row scatter so gather and missing-row select fuse with downstream per-slot arithmetic.
std::unique_ptr<HloInstruction> InvertRowScatter(
    HloScatterInstruction* scatter) {
  int64_t m = scatter->shape().dimensions(0);
  int64_t n = scatter->operand(1)->shape().dimensions(0);
  int64_t d = scatter->shape().dimensions(1);
  auto add = [&](std::unique_ptr<HloInstruction> op) {
    return scatter->AddInstruction(std::move(op));
  };
  const Shape scalar = ShapeUtil::MakeShape(S32, {});
  const Shape vector = ShapeUtil::MakeShape(S32, {m});
  const Shape source = ShapeUtil::MakeShape(S32, {n, 1});
  auto* missing =
      add(HloInstruction::CreateConstant(LiteralUtil::CreateR0<int32_t>(-1)));
  auto* init = add(HloInstruction::CreateBroadcast(vector, missing, {}));
  auto* iota = add(HloInstruction::CreateIota(source, 0));
  HloComputation::Builder builder("set_row_position");
  builder.AddInstruction(HloInstruction::CreateParameter(0, scalar, "old"));
  auto* row =
      builder.AddInstruction(HloInstruction::CreateParameter(1, scalar, "row"));
  auto* set = scatter->GetModule()->AddEmbeddedComputation(builder.Build(row));
  ScatterDimensionNumbers sd;
  sd.add_update_window_dims(1);
  sd.add_scatter_dims_to_operand_dims(0);
  sd.set_index_vector_dim(1);
  auto* back = add(HloInstruction::CreateScatter(
      vector, init, scatter->mutable_operand(1), iota, set, sd,
      /*indices_are_sorted=*/false, /*unique_indices=*/false));
  auto* valid = add(HloInstruction::CreateCompare(
      ShapeUtil::MakeShape(PRED, {m}), back, init, ComparisonDirection::kNe));
  auto* mask = add(HloInstruction::CreateBroadcast(
      ShapeUtil::MakeShape(PRED, {m, d}), valid, {0}));
  auto* positions = add(
      HloInstruction::CreateReshape(ShapeUtil::MakeShape(S32, {m, 1}), back));
  GatherDimensionNumbers gd;
  gd.add_offset_dims(1);
  gd.add_offset_dims(2);
  gd.add_start_index_map(0);
  gd.set_index_vector_dim(1);
  // HLO gather clamps -1 to a valid row; the select restores the exact fill value.
  auto* matrix = add(HloInstruction::CreateReshape(
      ShapeUtil::MakeShape(F32, {n, d}), scatter->mutable_operand(2)));
  auto* read =
      add(HloInstruction::CreateGather(ShapeUtil::MakeShape(F32, {m, 1, d}),
                                       matrix, positions, gd, {1, d}, false));
  auto* restored = add(HloInstruction::CreateReshape(scatter->shape(), read));
  return HloInstruction::CreateTernary(scatter->shape(), HloOpcode::kSelect,
                                       mask, restored,
                                       scatter->mutable_operand(0));
}

bool IsZeroInitial(const HloInstruction* value) {
  while (value->opcode() == HloOpcode::kBroadcast ||
         value->opcode() == HloOpcode::kReshape ||
         value->opcode() == HloOpcode::kBitcast ||
         value->opcode() == HloOpcode::kCopy) {
    value = value->operand(0);
  }
  const auto* constant = DynCast<HloConstantInstruction>(value);
  return constant != nullptr && constant->literal().IsAllFloat(0.0f);
}

// A bounded, input-independent integer expression can be checked exactly at compile time.
std::optional<Literal> EvaluateSmallStaticIndices(HloInstruction* indices) {
  constexpr int64_t kMaxIndexElements = 262144;
  absl::flat_hash_set<const HloInstruction*> visited;
  std::vector<const HloInstruction*> pending{indices};
  while (!pending.empty()) {
    const HloInstruction* op = pending.back();
    pending.pop_back();
    if (!visited.insert(op).second) continue;
    if (visited.size() > 128 || !op->shape().IsArray() ||
        op->shape().is_dynamic() ||
        ShapeUtil::ElementsIn(op->shape()) > kMaxIndexElements ||
        (!primitive_util::IsIntegralType(op->shape().element_type()) &&
         op->shape().element_type() != PRED)) {
      return std::nullopt;
    }
    switch (op->opcode()) {
      case HloOpcode::kConstant:
      case HloOpcode::kIota:
      case HloOpcode::kBroadcast:
      case HloOpcode::kReshape:
      case HloOpcode::kBitcast:
      case HloOpcode::kConvert:
      case HloOpcode::kCopy:
      case HloOpcode::kSlice:
      case HloOpcode::kConcatenate:
      case HloOpcode::kAdd:
      case HloOpcode::kSubtract:
      case HloOpcode::kMultiply:
      case HloOpcode::kDivide:
      case HloOpcode::kRemainder:
      case HloOpcode::kShiftLeft:
      case HloOpcode::kShiftRightArithmetic:
      case HloOpcode::kShiftRightLogical:
      case HloOpcode::kAnd:
      case HloOpcode::kOr:
      case HloOpcode::kXor:
      case HloOpcode::kNot:
      case HloOpcode::kCompare:
      case HloOpcode::kSelect:
      case HloOpcode::kSign:
      case HloOpcode::kNegate:
        break;
      default:
        return std::nullopt;
    }
    pending.insert(pending.end(), op->operands().begin(), op->operands().end());
  }
  HloEvaluator evaluator;
  Literal result;
  if (!evaluator.TryEvaluate(
          indices, &result,
          /*recursively_evaluate_nonconstant_operands=*/true)) {
    return std::nullopt;
  }
  return result;
}

// Match complete, equally-sized consecutive groups of row updates.
std::optional<int64_t> ConsecutiveScatterGroupSize(
    HloScatterInstruction* scatter) {
  if (scatter->scatter_operand_count() != 1 ||
      (scatter->shape().element_type() != F32 &&
       scatter->shape().element_type() != F16 &&
       scatter->shape().element_type() != BF16) ||
      scatter->shape().is_dynamic() ||
      !scatter->control_predecessors().empty() ||
      !scatter->control_successors().empty()) {
    return std::nullopt;
  }
  const auto& dims = scatter->scatter_dimension_numbers();
  const Shape& output = scatter->shape();
  const Shape& updates = scatter->scatter_updates()[0]->shape();
  const Shape& indices = scatter->scatter_indices()->shape();
  int64_t rank = output.dimensions().size();
  if (rank < 1 || rank > 4 || updates.is_dynamic() || indices.is_dynamic() ||
      output.dimensions(0) <= 0 || updates.dimensions().size() != rank + 1 ||
      updates.dimensions(1) != 1 || indices.dimensions().size() != 2 ||
      indices.dimensions(1) != 1 ||
      indices.dimensions(0) != updates.dimensions(0) ||
      dims.index_vector_dim() != 1 || !dims.inserted_window_dims().empty() ||
      !dims.input_batching_dims().empty() ||
      !dims.scatter_indices_batching_dims().empty() ||
      dims.scatter_dims_to_operand_dims_size() != 1 ||
      dims.scatter_dims_to_operand_dims(0) != 0 ||
      dims.update_window_dims_size() != rank) {
    return std::nullopt;
  }
  for (int64_t d = 0; d < rank; ++d) {
    if (dims.update_window_dims(d) != d + 1 ||
        (d > 0 && updates.dimensions(d + 1) != output.dimensions(d))) {
      return std::nullopt;
    }
  }
  int64_t groups = updates.dimensions(0) / output.dimensions(0);
  if (groups < 2 || groups > 16 ||
      updates.dimensions(0) % output.dimensions(0) != 0) {
    return std::nullopt;
  }
  HloComputation* combiner = scatter->to_apply();
  if (combiner->instruction_count() != 3 ||
      !Match(combiner->root_instruction(),
             m::AddAnyOrder(m::Parameter(0), m::Parameter(1)))) {
    return std::nullopt;
  }
  std::optional<Literal> values =
      EvaluateSmallStaticIndices(scatter->scatter_indices());
  if (!values.has_value()) return std::nullopt;
  for (int64_t row = 0; row < indices.dimensions(0); ++row) {
    if (values->GetIntegralAsS64({row, 0}) != row / groups) {
      return std::nullopt;
    }
  }
  return groups;
}

}  // namespace

// Replace a proven regular row gather by a broadcast and reshape.
absl::Status GpuAlgebraicSimplifierVisitor::HandleGather(
    HloInstruction* gather) {
  const auto* rocm = compute_capability_.rocm_compute_capability();
  const Shape& input = gather->operand(0)->shape();
  const Shape& output = gather->shape();
  const Shape& indices = gather->operand(1)->shape();
  const auto& dims = gather->gather_dimension_numbers();
  const int64_t rank = input.dimensions().size();
  if (rocm == nullptr || !rocm->hcu_768_vgpr() ||
      options_.is_layout_sensitive() || !input.IsArray() || !output.IsArray() ||
      input.element_type() != F32 || input.is_dynamic() ||
      output.is_dynamic() || rank < 1 || input.dimensions(0) <= 0 ||
      indices.is_dynamic() || indices.dimensions().size() != 2 ||
      indices.dimensions(1) != 1 || dims.index_vector_dim() != 1 ||
      dims.start_index_map_size() != 1 || dims.start_index_map(0) != 0 ||
      !dims.operand_batching_dims().empty() ||
      !dims.start_indices_batching_dims().empty() ||
      !gather->control_predecessors().empty() ||
      !gather->control_successors().empty()) {
    return AlgebraicSimplifierVisitor::HandleGather(gather);
  }
  const bool collapsed = dims.collapsed_slice_dims_size() == 1 &&
                         dims.collapsed_slice_dims(0) == 0;
  if ((!collapsed && !dims.collapsed_slice_dims().empty()) ||
      dims.offset_dims_size() != rank - (collapsed ? 1 : 0) ||
      gather->gather_slice_sizes()[0] != 1) {
    return AlgebraicSimplifierVisitor::HandleGather(gather);
  }
  for (int64_t d = 0; d < dims.offset_dims_size(); ++d) {
    if (dims.offset_dims(d) != d + 1) {
      return AlgebraicSimplifierVisitor::HandleGather(gather);
    }
  }
  for (int64_t d = 1; d < rank; ++d) {
    if (gather->gather_slice_sizes()[d] != input.dimensions(d)) {
      return AlgebraicSimplifierVisitor::HandleGather(gather);
    }
  }
  const int64_t repeats = indices.dimensions(0) / input.dimensions(0);
  // Power-of-two repeats fit the downstream symbolic GEMM tiles.
  if (repeats < 2 || (repeats & (repeats - 1)) != 0 ||
      indices.dimensions(0) % input.dimensions(0) != 0) {
    return AlgebraicSimplifierVisitor::HandleGather(gather);
  }
  std::optional<Literal> values =
      EvaluateSmallStaticIndices(gather->mutable_operand(1));
  if (!values.has_value()) {
    return AlgebraicSimplifierVisitor::HandleGather(gather);
  }
  for (int64_t row = 0; row < indices.dimensions(0); ++row) {
    if (values->GetIntegralAsS64({row, 0}) != row / repeats) {
      return AlgebraicSimplifierVisitor::HandleGather(gather);
    }
  }
  std::vector<int64_t> repeated_dims{input.dimensions(0), repeats};
  repeated_dims.insert(repeated_dims.end(), input.dimensions().begin() + 1,
                       input.dimensions().end());
  std::vector<int64_t> broadcast_dims{0};
  for (int64_t d = 1; d < rank; ++d) broadcast_dims.push_back(d + 1);
  HloInstruction* repeated =
      gather->AddInstruction(HloInstruction::CreateBroadcast(
          ShapeUtil::MakeShape(input.element_type(), repeated_dims),
          gather->mutable_operand(0), broadcast_dims));
  HloInstruction* result =
      gather->AddInstruction(HloInstruction::CreateReshape(output, repeated));
  result->set_metadata(gather->metadata());
  return ReplaceInstruction(gather, result);
}

absl::Status GpuAlgebraicSimplifierVisitor::HandleScatter(HloInstruction* hlo) {
  const auto* rocm = compute_capability_.rocm_compute_capability();
  auto* scatter = Cast<HloScatterInstruction>(hlo);
  if (rocm == nullptr || rocm->gfx_version() != "gfx936" ||
      options_.is_layout_sensitive()) {
    return AlgebraicSimplifierVisitor::HandleScatter(hlo);
  }
  if (CanInvertRowScatter(scatter)) {
    return ReplaceWithNewInstruction(scatter, InvertRowScatter(scatter));
  }
  std::optional<int64_t> group_size = ConsecutiveScatterGroupSize(scatter);
  if (!group_size.has_value()) {
    return AlgebraicSimplifierVisitor::HandleScatter(hlo);
  }
  const Shape& output = scatter->shape();
  const PrimitiveType element_type = output.element_type();
  std::vector<int64_t> grouped_dims{output.dimensions(0), *group_size};
  grouped_dims.insert(grouped_dims.end(), output.dimensions().begin() + 1,
                      output.dimensions().end());
  HloInstruction* grouped =
      scatter->AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(element_type, grouped_dims),
          scatter->scatter_updates()[0]));
  HloInstruction* result = scatter->scatter_operands()[0];
  // Preserve a valid sequential scatter update order, including the initial operand.
  for (int64_t i = 0; i < *group_size; ++i) {
    std::vector<int64_t> starts(grouped_dims.size(), 0);
    std::vector<int64_t> limits = grouped_dims;
    std::vector<int64_t> strides(grouped_dims.size(), 1);
    starts[1] = i;
    limits[1] = i + 1;
    std::vector<int64_t> slice_dims = grouped_dims;
    slice_dims[1] = 1;
    HloInstruction* slice = scatter->AddInstruction(HloInstruction::CreateSlice(
        ShapeUtil::MakeShape(element_type, slice_dims), grouped, starts, limits,
        strides));
    HloInstruction* update =
        scatter->AddInstruction(HloInstruction::CreateReshape(output, slice));
    if (element_type == BF16) {
      // FloatNormalization promotes BF16 adds to F32.
      const Shape wide_shape = ShapeUtil::ChangeElementType(output, F32);
      HloInstruction* lhs = scatter->AddInstruction(
          HloInstruction::CreateConvert(wide_shape, result));
      HloInstruction* rhs = scatter->AddInstruction(
          HloInstruction::CreateConvert(wide_shape, update));
      HloInstruction* sum = scatter->AddInstruction(
          HloInstruction::CreateBinary(wide_shape, HloOpcode::kAdd, lhs, rhs));
      HloInstruction* rounded = scatter->AddInstruction(
          HloInstruction::CreateReducePrecision(wide_shape, sum,
                                                /*exponent_bits=*/8,
                                                /*mantissa_bits=*/7));
      result = scatter->AddInstruction(
          HloInstruction::CreateConvert(output, rounded));
    } else {
      result = scatter->AddInstruction(HloInstruction::CreateBinary(
          output, HloOpcode::kAdd, result, update));
    }
  }
  if (IsZeroInitial(scatter->scatter_operands()[0])) {
    // Later simplification may remove the initial +0 addition.
    HloInstruction* zero = scatter->AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0(element_type, 0)));
    zero = scatter->AddInstruction(
        HloInstruction::CreateBroadcast(output, zero, {}));
    const PrimitiveType bits_type = element_type == F32 ? S32 : S16;
    Shape bits_shape = ShapeUtil::ChangeElementType(output, bits_type);
    HloInstruction* bits = scatter->AddInstruction(
        HloInstruction::CreateBitcastConvert(bits_shape, result));
    HloInstruction* mask = scatter->AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0(
            bits_type, element_type == F32 ? 0x7fffffff : 0x7fff)));
    mask = scatter->AddInstruction(
        HloInstruction::CreateBroadcast(bits_shape, mask, {}));
    bits = scatter->AddInstruction(
        HloInstruction::CreateBinary(bits_shape, HloOpcode::kAnd, bits, mask));
    HloInstruction* zero_bits = scatter->AddInstruction(
        HloInstruction::CreateBitcastConvert(bits_shape, zero));
    HloInstruction* is_zero =
        scatter->AddInstruction(HloInstruction::CreateCompare(
            ShapeUtil::ChangeElementType(output, PRED), bits, zero_bits,
            ComparisonDirection::kEq));
    HloInstruction* initial_bits =
        scatter->AddInstruction(HloInstruction::CreateBitcastConvert(
            bits_shape, scatter->scatter_operands()[0]));
    HloInstruction* initial_positive_zero =
        scatter->AddInstruction(HloInstruction::CreateCompare(
            ShapeUtil::ChangeElementType(output, PRED), initial_bits, zero_bits,
            ComparisonDirection::kEq));
    is_zero = scatter->AddInstruction(HloInstruction::CreateBinary(
        ShapeUtil::ChangeElementType(output, PRED), HloOpcode::kAnd, is_zero,
        initial_positive_zero));
    result = scatter->AddInstruction(HloInstruction::CreateTernary(
        output, HloOpcode::kSelect, is_zero, zero, result));
  }
  result->set_metadata(scatter->metadata());
  return ReplaceInstruction(scatter, result);
}

absl::StatusOr<bool>
GpuAlgebraicSimplifierVisitor::TryToSinkBroadcastOperandsOfChainedAdds(
    HloInstruction* add) {
  if (!options_.enable_sink_broadcast()) {
    return false;
  }

  HloInstruction *conv, *constant_0, *broadcast_0, *add_0, *constant_1,
      *broadcast_1;
  if (!Match(add, m::AddAnyOrder(
                      m::AddAnyOrder(
                          &add_0, m::Convolution(&conv, m::Op(), m::Op()),
                          m::Broadcast(&broadcast_0, m::Constant(&constant_0))),
                      m::Broadcast(&broadcast_1, m::Constant(&constant_1))))) {
    return false;
  }

  // Skip when the broadcast shapes and dimensions don't match.
  if (!ShapeUtil::Equal(constant_0->shape(), constant_1->shape()) ||
      broadcast_0->dimensions() != broadcast_1->dimensions()) {
    return false;
  }

  HloInstruction* new_constant_add =
      add->AddInstruction(HloInstruction::CreateBinary(
          constant_0->shape(), HloOpcode::kAdd, constant_0, constant_1));
  HloInstruction* new_bcast =
      add->AddInstruction(HloInstruction::CreateBroadcast(
          broadcast_0->shape(), new_constant_add, broadcast_0->dimensions()));
  ABSL_RETURN_IF_ERROR(ReplaceWithNewInstruction(
      add, HloInstruction::CreateBinary(add->shape(), HloOpcode::kAdd,
                                        new_bcast, conv)));
  return true;
}

absl::Status GpuAlgebraicSimplifierVisitor::HandleAdd(HloInstruction* add) {
  ABSL_ASSIGN_OR_RETURN(bool replaced,
                        TryToSinkBroadcastOperandsOfChainedAdds(add));
  if (replaced) {
    return absl::OkStatus();
  }

  return AlgebraicSimplifierVisitor::HandleAdd(add);
}

absl::Status GpuAlgebraicSimplifierVisitor::HandleGetTupleElement(
    HloInstruction* result) {
  if (options_.is_layout_sensitive()) {
    if (auto fusion = gfx936::TryCreateDirectDepthwiseFusion(
            result, compute_capability_)) {
      return ReplaceWithNewInstruction(result, std::move(fusion));
    }
  }
  return AlgebraicSimplifierVisitor::HandleGetTupleElement(result);
}

absl::Status GpuAlgebraicSimplifierVisitor::HandleConvert(
    HloInstruction* convert) {
  if (options_.is_layout_sensitive()) {
    ABSL_ASSIGN_OR_RETURN(
        bool changed,
        gfx936::TryFoldBoundedS8RoundTrip(
            convert, compute_capability_,
            [this](HloInstruction* old, std::unique_ptr<HloInstruction> next) {
              return ReplaceWithNewInstruction(old, std::move(next));
            }));
    if (changed) {
      return absl::OkStatus();
    }
  }
  return AlgebraicSimplifierVisitor::HandleConvert(convert);
}

bool GpuAlgebraicSimplifierVisitor::SupportedDotPrecisionConfig(
    const PrecisionConfig& config, bool has_contracting_dim) {
  if (!has_contracting_dim) {
    return config.algorithm() == PrecisionConfig::ALG_UNSET ||
           config.algorithm() == PrecisionConfig::ALG_DOT_F32_F32_F32;
  }
  return config.algorithm() == PrecisionConfig::ALG_UNSET ||
         config.algorithm() == PrecisionConfig::ALG_DOT_BF16_BF16_F32 ||
         config.algorithm() == PrecisionConfig::ALG_DOT_BF16_BF16_F32_X3 ||
         config.algorithm() == PrecisionConfig::ALG_DOT_BF16_BF16_F32_X6 ||
         config.algorithm() == PrecisionConfig::ALG_DOT_BF16_BF16_F32_X9 ||
         config.algorithm() == PrecisionConfig::ALG_DOT_TF32_TF32_F32 ||
         config.algorithm() == PrecisionConfig::ALG_DOT_TF32_TF32_F32_X3 ||
         config.algorithm() == PrecisionConfig::ALG_DOT_F32_F32_F32;
}

absl::StatusOr<HloInstruction*>
GpuAlgebraicSimplifierVisitor::MakeMultiplyForPrecisionAlgorithm(
    HloInstruction* dot, HloInstruction* lhs, HloInstruction* rhs) {
  return MakeMultiplyForDotPrecisionAlgorithm(
      lhs, rhs, dot->precision_config().algorithm());
}

absl::StatusOr<bool> GpuAlgebraicSimplifier::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  XLA_VLOG_LINES(
      2, "GpuAlgebraicSimplifier::RunImpl(), before:\n" + module->ToString());
  bool changed = false;
  GpuAlgebraicSimplifierVisitor visitor(options_, compute_capability_, this);
  for (auto* comp : module->MakeNonfusionComputations(execution_threads)) {
    if (visitor.Run(comp, options_, this)) {
      changed = true;
    }
  }
  XLA_VLOG_LINES(
      2, "GpuAlgebraicSimplifier::RunImpl(), after:\n" + module->ToString());
  return changed;
}

}  // namespace xla::gpu
