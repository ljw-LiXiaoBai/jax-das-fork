// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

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

#include "xla/backends/gpu/transforms/fold_shared_reduction_epilogue.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/transforms/plain_instruction.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/literal.h"
#include "xla/service/gpu/hlo_fusion_analysis.h"
#include "xla/service/gpu/rocm_optimization_profile.h"
#include "xla/service/pattern_matcher.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

namespace m = ::xla::match;

bool IsScaleEpilogueOp(HloOpcode opcode) {
  switch (opcode) {
    case HloOpcode::kBitcast:
    case HloOpcode::kBroadcast:
    case HloOpcode::kConstant:
    case HloOpcode::kConvert:
    case HloOpcode::kMultiply:
      return true;
    default:
      return false;
  }
}

// The supported epilogue is a short elementwise chain of bitcasts, conversions and multiplication by a broadcast constant.
constexpr int kMaxEpilogueDepth = 5;

bool SameEpilogue(const HloInstruction* scale, const HloInstruction* quantized,
                  const HloInstruction* quantized_parameter, int depth) {
  if (depth < 0 || !HasPlainSemantics(*scale) ||
      !HasPlainSemantics(*quantized)) {
    return false;
  }
  if (scale->opcode() == HloOpcode::kParameter) {
    return quantized == quantized_parameter &&
           ShapeUtil::Equal(scale->shape(), quantized->shape());
  }
  if (scale->opcode() == HloOpcode::kConstant) {
    return quantized->opcode() == HloOpcode::kConstant &&
           ShapeUtil::IsScalar(scale->shape()) &&
           ShapeUtil::Equal(scale->shape(), quantized->shape()) &&
           std::memcmp(scale->literal().untyped_data(),
                       quantized->literal().untyped_data(),
                       scale->literal().size_bytes()) == 0;
  }
  if (!IsScaleEpilogueOp(scale->opcode())) {
    return false;
  }
  return scale->Identical(
      *quantized, [&](const HloInstruction* lhs, const HloInstruction* rhs) {
        return SameEpilogue(lhs, rhs, quantized_parameter, depth - 1);
      });
}

absl::StatusOr<bool> TryFold(HloInstruction* scale,
                             const stream_executor::DeviceDescription& device) {
  if (!scale->IsLoopFusion() || scale->operand_count() != 1 ||
      scale->shape().element_type() != BF16 || !scale->shape().is_static() ||
      !scale->shape().has_layout() ||
      !scale->output_operand_aliasing().empty() ||
      scale->fused_expression_root()->opcode() != HloOpcode::kConvert ||
      scale->HasSideEffect() || !HasPlainSemantics(*scale)) {
    return false;
  }

  HloInstruction* reduction = scale->mutable_operand(0);
  if (!reduction->IsInputFusion() ||
      reduction->shape().element_type() != BF16 ||
      !reduction->shape().is_static() ||
      reduction->shape().dimensions().size() != 1 ||
      !reduction->shape().has_layout() || reduction->user_count() != 2 ||
      !reduction->output_operand_aliasing().empty() ||
      reduction == reduction->parent()->root_instruction() ||
      reduction->HasSideEffect() || !HasPlainSemantics(*reduction) ||
      reduction->shape().layout().memory_space() !=
          scale->shape().layout().memory_space() ||
      !ShapeUtil::ReshapeIsBitcast(reduction->shape(), scale->shape())) {
    return false;
  }
  HloInstruction* quantized =
      reduction->users()[reduction->users().front() == scale ? 1 : 0];
  if (quantized->opcode() != HloOpcode::kFusion ||
      quantized->IsCustomFusion() || quantized->shape().element_type() != S8 ||
      !quantized->output_operand_aliasing().empty() ||
      !HasPlainSemantics(*quantized) ||
      absl::c_count(quantized->operands(), reduction) != 1) {
    return false;
  }

  int64_t operand_number = quantized->operand_index(reduction);
  HloInstruction* parameter = quantized->fused_parameter(operand_number);
  HloInstruction* copy = parameter;
  bool found = false;
  for (int step = 0; step < kMaxEpilogueDepth; ++step) {
    if (copy->user_count() != 1) {
      return false;
    }
    copy = copy->users().front();
    if (SameEpilogue(scale->fused_expression_root(), copy, parameter,
                     kMaxEpilogueDepth)) {
      found = true;
      break;
    }
    if (!IsScaleEpilogueOp(copy->opcode())) {
      return false;
    }
  }
  if (!found || HloFusionAnalysis::Create(*reduction, *scale, device)
                        .emitter_fusion_kind() !=
                    HloFusionAnalysis::EmitterFusionKind::kReduction) {
    return false;
  }

  // Keep the existing quantization operand layout.
  HloComputation* quantized_body = quantized->fused_instructions_computation();
  HloInstruction* scale_in_quantized = quantized_body->AddInstruction(
      HloInstruction::CreateBitcast(copy->shape(), parameter));
  ABSL_RETURN_IF_ERROR(copy->ReplaceAllUsesWith(scale_in_quantized));
  ABSL_RETURN_IF_ERROR(
      quantized_body->RemoveInstructionAndUnusedOperands(copy));

  HloComputation* computation = scale->parent();
  HloInstruction* scale_view = computation->AddInstruction(
      HloInstruction::CreateBitcast(reduction->shape(), scale));
  ABSL_RETURN_IF_ERROR(
      quantized->ReplaceOperandWith(operand_number, scale_view));

  scale->set_fusion_kind(HloInstruction::FusionKind::kInput);
  HloComputation* old_reduction = reduction->fused_instructions_computation();
  scale->MergeFusionInstruction(reduction);
  ABSL_RETURN_IF_ERROR(computation->RemoveInstruction(reduction));
  ABSL_RETURN_IF_ERROR(
      computation->parent()->RemoveEmbeddedComputation(old_reduction));
  return true;
}

bool IsPlainFusion(const HloInstruction& fusion) {
  const HloComputation* body = fusion.fused_instructions_computation();
  return HasPlainSemantics(fusion) &&
         fusion.output_operand_aliasing().empty() && !fusion.HasSideEffect() &&
         body->caller_instructions().size() == 1 &&
         absl::c_all_of(body->instructions(), [](const HloInstruction* i) {
           return HasPlainSemantics(*i);
         });
}

bool IsDenseRowMajor(const Shape& shape) {
  return shape.IsArray() && shape.is_static() &&
         ShapeUtil::Equal(
             shape, ShapeUtil::MakeShape(shape.element_type(),
                                         shape.dimensions()));
}

bool MatchesGroupReciprocal(const HloInstruction& hlo, int64_t group_size) {
  const HloInstruction* constant = nullptr;
  if (!Match(&hlo, m::Broadcast(m::ConstantScalar(&constant).WithShape(F32, {})))) {
    return false;
  }
  const float value = constant->literal().GetFirstElement<float>();
  const float f32_inv = 1.0f / static_cast<float>(group_size);
  const float f64_inv = static_cast<float>(1.0 / static_cast<double>(group_size));
  return value == f32_inv || value == f64_inv;
}

bool MatchScaleGroupSum(const HloInstruction* expr, int64_t group_size) {
  const HloInstruction* coeff = nullptr;
  return Match(expr, m::MultiplyAnyOrder(m::Parameter(0), m::Op(&coeff))) &&
         coeff != nullptr && MatchesGroupReciprocal(*coeff, group_size);
}

bool MatchGroupInput(const HloInstruction* expr, int64_t parameter_number,
                     PrimitiveType input_type, const Shape& split_shape) {
  if (!ShapeUtil::Equal(expr->shape(), split_shape)) {
    return false;
  }
  if (input_type == F32) {
    return Match(expr, m::Bitcast(m::Parameter(parameter_number)));
  }
  return Match(expr, m::Convert(m::Bitcast(m::Parameter(parameter_number))));
}

const HloInstruction* GroupSum(const HloInstruction& fusion, int64_t batch,
                               int64_t groups, int64_t group_size) {
  if (!fusion.IsInputFusion() ||
      !ShapeUtil::Equal(fusion.shape(),
                        ShapeUtil::MakeShape(F32, {batch, groups})) ||
      !IsPlainFusion(fusion)) {
    return nullptr;
  }
  const HloInstruction* sum = fusion.fused_expression_root();
  const HloInstruction* reducer_root =
      sum->opcode() == HloOpcode::kReduce ? sum->to_apply()->root_instruction()
                                          : nullptr;
  if (!Match(sum, m::Reduce(m::Bitcast(), m::ConstantScalar(0.0f))) ||
      !ShapeUtil::Equal(
          sum->operand(0)->shape(),
          ShapeUtil::MakeShape(F32, {batch, groups, group_size})) ||
      !absl::c_equal(sum->dimensions(), std::array<int64_t, 1>{2}) ||
      reducer_root == nullptr ||
      !Match(reducer_root, m::AddAnyOrder(m::Parameter(0), m::Parameter(1)))) {
    return nullptr;
  }
  return sum;
}

const HloInstruction* SingleGroupBroadcast(const HloInstruction& consumer,
                                           const HloInstruction* value,
                                           const Shape& image_shape,
                                           int64_t batch, int64_t groups,
                                           const Shape* expected_split,
                                           int64_t group_size = 0) {
  if (absl::c_count(consumer.operands(), value) != 1) {
    return nullptr;
  }
  const HloInstruction* parameter =
      consumer.fused_parameter(consumer.operand_index(value));
  if (parameter->user_count() != 1) {
    return nullptr;
  }
  const HloInstruction* broadcast = parameter->users().front();
  if (group_size != 0) {
    const HloInstruction* coeff = nullptr;
    if (!Match(broadcast,
               m::MultiplyAnyOrder(m::Op().Is(parameter), m::Op(&coeff))) ||
        !MatchesGroupReciprocal(*coeff, group_size) ||
        broadcast->user_count() != 1) {
      return nullptr;
    }
    broadcast = broadcast->users().front();
  }
  if (broadcast->opcode() != HloOpcode::kBroadcast ||
      !absl::c_equal(broadcast->dimensions(), std::array<int64_t, 2>{0, 1}) ||
      !IsDenseRowMajor(broadcast->shape()) ||
      broadcast->shape().element_type() != F32 ||
      broadcast->shape().dimensions().size() < 3 ||
      broadcast->shape().dimensions(0) != batch ||
      broadcast->shape().dimensions(1) != groups) {
    return nullptr;
  }
  if (expected_split != nullptr) {
    if (!ShapeUtil::Equal(broadcast->shape(), *expected_split)) {
      return nullptr;
    }
  } else {
    const Shape image_f32 = ShapeUtil::ChangeElementType(image_shape, F32);
    if (!ShapeUtil::ReshapeIsBitcast(image_f32, broadcast->shape())) {
      return nullptr;
    }
  }
  return broadcast;
}

absl::StatusOr<bool> TryFoldGroupNorm(HloInstruction* output,
                                      const se::DeviceDescription& device,
                                      int64_t max_group_norm_size) {
  const Shape& image_shape = output->shape();
  const PrimitiveType input_type = image_shape.element_type();
  if (!output->IsLoopFusion() || output->operand_count() < 3 ||
      !IsDenseRowMajor(image_shape) || image_shape.dimensions().size() < 2 ||
      (input_type != BF16 && input_type != F16 && input_type != F32) ||
      device.threads_per_warp() != 64 || !IsPlainFusion(*output)) {
    return false;
  }
  const int64_t total_elements = ShapeUtil::ElementsIn(image_shape);

  HloInstruction* mean = nullptr;
  HloInstruction* inverse_stddev = nullptr;
  bool mean_is_sum = false;
  int64_t batch = 0;
  int64_t groups = 0;
  int64_t group_size = 0;
  Shape split_shape;
  for (HloInstruction* operand : output->operands()) {
    if ((!operand->IsLoopFusion() && !operand->IsInputFusion()) ||
        operand->operand_count() != 1 || !IsDenseRowMajor(operand->shape()) ||
        operand->shape().element_type() != F32 ||
        operand->shape().dimensions().size() != 2 || !IsPlainFusion(*operand)) {
      continue;
    }
    const int64_t cand_batch = operand->shape().dimensions(0);
    const int64_t cand_groups = operand->shape().dimensions(1);
    if (cand_batch <= 0 || cand_groups <= 0 ||
        total_elements % (cand_batch * cand_groups) != 0) {
      continue;
    }
    const int64_t cand_group_size = total_elements / (cand_batch * cand_groups);
    if (cand_group_size <= 0 || cand_group_size > max_group_norm_size) {
      continue;
    }
    const bool is_sum = operand->IsInputFusion();
    const HloInstruction* bcast = SingleGroupBroadcast(
        *output, operand, image_shape, cand_batch, cand_groups,
        batch == 0 ? nullptr : &split_shape, is_sum ? cand_group_size : 0);
    if (bcast == nullptr) {
      continue;
    }
    const HloInstruction* root = operand->fused_expression_root();
    const HloInstruction* scaled = nullptr;
    const HloInstruction* eps = nullptr;
    if (is_sum ? GroupSum(*operand, cand_batch, cand_groups, cand_group_size) !=
                     nullptr
               : MatchScaleGroupSum(root, cand_group_size)) {
      mean = operand;
      mean_is_sum = is_sum;
      batch = cand_batch;
      groups = cand_groups;
      group_size = cand_group_size;
      split_shape = bcast->shape();
    } else if (!is_sum &&
               Match(root, m::Rsqrt(m::AddAnyOrder(
                               m::Op(&scaled),
                               m::Broadcast(m::ConstantScalar(&eps).WithShape(
                                   F32, {}))))) &&
               MatchScaleGroupSum(scaled, cand_group_size)) {
      const std::optional<double> eps_value = eps->literal().GetAsDouble({});
      if (eps_value.has_value() && std::isfinite(*eps_value) &&
          *eps_value > 0.0) {
        inverse_stddev = operand;
        batch = cand_batch;
        groups = cand_groups;
        group_size = cand_group_size;
        split_shape = bcast->shape();
      }
    }
  }
  if (mean == nullptr || inverse_stddev == nullptr ||
      !ShapeUtil::Equal(mean->shape(), inverse_stddev->shape()) ||
      mean->user_count() != 2 || inverse_stddev->user_count() != 1) {
    return false;
  }
  HloInstruction* variance = inverse_stddev->mutable_operand(0);
  const HloInstruction* variance_sum =
      GroupSum(*variance, batch, groups, group_size);
  HloInstruction* mean_reduction =
      mean_is_sum ? mean : mean->mutable_operand(0);
  const HloInstruction* mean_sum =
      GroupSum(*mean_reduction, batch, groups, group_size);
  if (mean_sum == nullptr || variance_sum == nullptr ||
      mean_reduction->operand_count() != 1 || variance->operand_count() != 2 ||
      mean_sum->operand(0)->opcode() != HloOpcode::kBitcast ||
      !MatchGroupInput(mean_sum->operand(0)->operand(0), 0, input_type,
                       split_shape)) {
    return false;
  }
  const HloInstruction* x = mean_reduction->operand(0);
  const HloInstruction* variance_mean =
      SingleGroupBroadcast(*variance, mean, image_shape, batch, groups,
                           &split_shape, mean_is_sum ? group_size : 0);
  if (!IsDenseRowMajor(x->shape()) || x->shape().element_type() != input_type ||
      !ShapeUtil::ReshapeIsBitcast(x->shape(), image_shape) ||
      !absl::c_contains(output->operands(), x) ||
      !absl::c_contains(variance->operands(), x) || variance_mean == nullptr) {
    return false;
  }
  const HloInstruction* centered = nullptr;
  const HloInstruction* other = nullptr;
  const HloInstruction* centered_input = nullptr;
  if (!Match(variance_sum->operand(0),
             m::Bitcast(m::Multiply(m::Op(&centered), m::Op(&other)))) ||
      centered != other ||
      !Match(centered,
             m::Subtract(m::Op(&centered_input), m::Op().Is(variance_mean))) ||
      !MatchGroupInput(centered_input, variance->operand_index(x), input_type,
                       split_shape) ||
      (!mean_is_sum && HloFusionAnalysis::Create(*mean, *variance, device)
                               .FindHeroReduction() != variance_sum)) {
    return false;
  }

  // Copy mean only to centered variance and output; keep both FP32 reduction layouts to preserve sum order.
  if (!mean_is_sum) {
    variance->MergeFusionInstruction(mean);
    output->MergeFusionInstruction(mean);
  }
  output->MergeFusionInstruction(inverse_stddev);
  HloComputation* parent = output->parent();
  for (HloInstruction* epilogue : {mean, inverse_stddev}) {
    if (epilogue == mean && mean_is_sum) {
      continue;
    }
    HloComputation* body = epilogue->fused_instructions_computation();
    ABSL_RETURN_IF_ERROR(parent->RemoveInstruction(epilogue));
    ABSL_RETURN_IF_ERROR(parent->parent()->RemoveEmbeddedComputation(body));
  }
  return true;
}

}  // namespace

absl::StatusOr<bool> FoldSharedReductionEpilogue::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  const auto& policy =
      GetRocmOptimizationProfile(device_info_.gpu_compute_capability()).policy;
  if ((!policy.enable_scaled_reduction_epilogue_fold &&
       !policy.enable_group_norm_epilogue_fold) ||
      module->has_schedule()) {
    return false;
  }
  bool changed = false;
  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    for (HloInstruction* instruction :
         computation->MakeInstructionPostOrder()) {
      if (policy.enable_scaled_reduction_epilogue_fold) {
        ABSL_ASSIGN_OR_RETURN(bool folded, TryFold(instruction, device_info_));
        changed |= folded;
      }
      if (policy.enable_group_norm_epilogue_fold) {
        ABSL_ASSIGN_OR_RETURN(
            bool group_norm,
            TryFoldGroupNorm(instruction, device_info_,
                             policy.max_group_norm_size));
        changed |= group_norm;
      }
    }
  }
  return changed;
}

}  // namespace xla::gpu
