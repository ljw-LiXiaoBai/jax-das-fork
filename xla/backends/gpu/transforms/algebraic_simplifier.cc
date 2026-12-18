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
#include "xla/service/gpu/matmul_utils.h"
#include "xla/service/pattern_matcher.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {

namespace m = ::xla::match;

namespace {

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
