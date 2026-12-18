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

constexpr std::array<int64_t, 4> kGroupNormImage = {8, 256, 32, 32};
constexpr std::array<int64_t, 5> kGroupNormSplit = {8, 32, 8, 32, 32};
constexpr int64_t kGroupSize = 8 * 32 * 32;

auto ScaleGroupSum() {
  return m::MultiplyAnyOrder(
      m::Parameter(0), m::Broadcast(m::ConstantScalar(1.0f / kGroupSize)));
}

auto GroupInput(int64_t parameter_number) {
  return m::Convert(m::Bitcast(m::Parameter(parameter_number)))
      .WithShape(F32, kGroupNormSplit);
}

const HloInstruction* GroupSum(const HloInstruction& fusion) {
  if (!fusion.IsInputFusion() ||
      !ShapeUtil::Equal(fusion.shape(), ShapeUtil::MakeShape(F32, {8, 32})) ||
      !IsPlainFusion(fusion)) {
    return nullptr;
  }
  const HloInstruction* sum = fusion.fused_expression_root();
  if (!Match(sum, m::Reduce(m::Bitcast(), m::ConstantScalar(0.0f))) ||
      !ShapeUtil::Equal(sum->operand(0)->shape(),
                        ShapeUtil::MakeShape(F32, {8, 32, kGroupSize})) ||
      !absl::c_equal(sum->dimensions(), std::array<int64_t, 1>{2}) ||
      !Match(sum->to_apply()->root_instruction(),
             m::Add(m::Parameter(0), m::Parameter(1)))) {
    return nullptr;
  }
  return sum;
}

const HloInstruction* SingleGroupBroadcast(const HloInstruction& consumer,
                                           const HloInstruction* value) {
  if (absl::c_count(consumer.operands(), value) != 1) {
    return nullptr;
  }
  const HloInstruction* parameter =
      consumer.fused_parameter(consumer.operand_index(value));
  if (parameter->user_count() != 1) {
    return nullptr;
  }
  const HloInstruction* broadcast = parameter->users().front();
  if (broadcast->opcode() != HloOpcode::kBroadcast ||
      !ShapeUtil::Equal(broadcast->shape(),
                        ShapeUtil::MakeShape(F32, kGroupNormSplit)) ||
      !absl::c_equal(broadcast->dimensions(), std::array<int64_t, 2>{0, 1})) {
    return nullptr;
  }
  return broadcast;
}

absl::StatusOr<bool> TryFoldGroupNorm(HloInstruction* output,
                                      const se::DeviceDescription& device) {
  if (!output->IsLoopFusion() || output->operand_count() != 5 ||
      !ShapeUtil::Equal(output->shape(),
                        ShapeUtil::MakeShape(BF16, kGroupNormImage)) ||
      device.threads_per_warp() != 64 || !IsPlainFusion(*output)) {
    return false;
  }

  HloInstruction* mean = nullptr;
  HloInstruction* inverse_stddev = nullptr;
  for (HloInstruction* operand : output->operands()) {
    if (!operand->IsLoopFusion() || operand->operand_count() != 1 ||
        !ShapeUtil::Equal(operand->shape(),
                          ShapeUtil::MakeShape(F32, {8, 32})) ||
        !IsPlainFusion(*operand) || !SingleGroupBroadcast(*output, operand)) {
      continue;
    }
    const HloInstruction* root = operand->fused_expression_root();
    const HloInstruction* eps = nullptr;
    if (Match(root, ScaleGroupSum())) {
      mean = operand;
    } else if (Match(root,
                     m::Rsqrt(m::AddAnyOrder(
                         ScaleGroupSum(),
                         m::Broadcast(
                             m::ConstantScalar(&eps).WithShape(F32, {})))))) {
      const std::optional<double> eps_value = eps->literal().GetAsDouble({});
      if (eps_value.has_value() && std::isfinite(*eps_value) &&
          *eps_value > 0.0) {
        inverse_stddev = operand;
      }
    }
  }
  if (mean == nullptr || inverse_stddev == nullptr || mean->user_count() != 2 ||
      inverse_stddev->user_count() != 1) {
    return false;
  }
  HloInstruction* variance = inverse_stddev->mutable_operand(0);
  const HloInstruction* variance_sum = GroupSum(*variance);
  const HloInstruction* mean_sum = GroupSum(*mean->operand(0));
  if (mean_sum == nullptr || variance_sum == nullptr ||
      mean->operand(0)->operand_count() != 1 ||
      variance->operand_count() != 2 ||
      !Match(mean_sum->operand(0), m::Bitcast(GroupInput(0)))) {
    return false;
  }
  const HloInstruction* x = mean->operand(0)->operand(0);
  const HloInstruction* variance_mean = SingleGroupBroadcast(*variance, mean);
  if (!ShapeUtil::Equal(x->shape(),
                        ShapeUtil::MakeShape(BF16, kGroupNormImage)) ||
      !absl::c_contains(output->operands(), x) ||
      !absl::c_contains(variance->operands(), x) || variance_mean == nullptr) {
    return false;
  }
  const HloInstruction* centered = nullptr;
  const HloInstruction* other = nullptr;
  if (!Match(variance_sum->operand(0),
             m::Bitcast(m::Multiply(m::Op(&centered), m::Op(&other)))) ||
      centered != other ||
      !Match(centered, m::Subtract(GroupInput(variance->operand_index(x)),
                                   m::Op().Is(variance_mean))) ||
      HloFusionAnalysis::Create(*mean, *variance, device).FindHeroReduction() !=
          variance_sum) {
    return false;
  }

  // Copy mean only to centered variance and output; keep both FP32 reduction layouts to preserve sum order.
  variance->MergeFusionInstruction(mean);
  output->MergeFusionInstruction(mean);
  output->MergeFusionInstruction(inverse_stddev);
  HloComputation* parent = output->parent();
  for (HloInstruction* epilogue : {mean, inverse_stddev}) {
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
        ABSL_ASSIGN_OR_RETURN(bool group_norm,
                              TryFoldGroupNorm(instruction, device_info_));
        changed |= group_norm;
      }
    }
  }
  return changed;
}

}  // namespace xla::gpu
