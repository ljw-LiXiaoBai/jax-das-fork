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

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/transforms/triton_row_quantization_common.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/literal_util.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/service/pattern_matcher.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/types.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu::row_quantization {

constexpr int64_t kMinRmsRows = 256;
constexpr int64_t kMinRmsWidth = 128;
constexpr int64_t kMaxRmsWidth = 4096;
// Fix two rows per CTA to match upstream num_warps=8 column reduction (warpsPerCTA[1]=2) and preserve FP32 reduction order.
constexpr int64_t kRmsRowTile = 2;

bool IsSupportedRmsShape(int64_t rows, int64_t width) {
  return rows >= kMinRmsRows && rows % kRmsRowTile == 0 &&
         width >= kMinRmsWidth && width <= kMaxRmsWidth && width % 16 == 0;
}

bool MatchesReciprocalWidth(const HloInstruction& hlo, int64_t width) {
  const HloInstruction* constant = nullptr;
  if (!Match(&hlo,
             m::AnyOf<const HloInstruction>(
                 m::Broadcast(m::ConstantScalar(&constant)),
                 m::Broadcast(m::Convert(m::ConstantScalar(&constant))),
                 m::Convert(m::Broadcast(m::ConstantScalar(&constant)))))) {
    return false;
  }
  const std::optional<double> value = constant->literal().GetAsDouble({});
  if (!value.has_value()) {
    return false;
  }
  const float f32_inv = 1.0f / static_cast<float>(width);
  const float f64_inv = static_cast<float>(1.0 / static_cast<double>(width));
  return static_cast<float>(*value) == f32_inv ||
         static_cast<float>(*value) == f64_inv;
}

HloInstruction* MatchFp32QuantizationDivide(HloInstruction& quantization,
                                            const HloInstruction& scale,
                                            int64_t rows, int64_t* width_out) {
  const Shape& shape = quantization.shape();
  if (!shape.IsArray() || shape.element_type() != S8 ||
      !IsColumnContiguousMatrix(shape) ||
      shape.dimensions(0) != rows ||
      !IsSupportedRmsShape(rows, shape.dimensions(1))) {
    return nullptr;
  }
  HloInstruction* divide = nullptr;
  HloInstruction* divisor = nullptr;
  if (!Match(quantization.fused_expression_root(),
             m::Convert(m::Clamp(
                 BroadcastedScalar(-127),
                 m::RoundNearestEven(m::Divide(
                     &divide, m::Op(),
                     m::Broadcast(
                         &divisor,
                         m::Parameter(quantization.operand_index(&scale))))),
                 BroadcastedScalar(127)))) ||
      divide->shape().element_type() != F32 ||
      !absl::c_equal(divisor->dimensions(), std::array<int64_t, 1>{0})) {
    return nullptr;
  }
  if (width_out != nullptr) {
    *width_out = shape.dimensions(1);
  }
  return divide;
}

bool IsFinitePositiveScalar(const HloInstruction& hlo) {
  if (hlo.opcode() != HloOpcode::kConstant ||
      !ShapeUtil::IsScalar(hlo.shape())) {
    return false;
  }
  const std::optional<double> value = hlo.literal().GetAsDouble({});
  return value.has_value() && std::isfinite(*value) && *value > 0.0;
}

struct RmsParameters {
  int64_t input;
  int64_t weight;
};

std::optional<RmsParameters> MatchFp32RmsNormalization(
    HloInstruction* normalized, int64_t rows, int64_t width) {
  HloInstruction* input = nullptr;
  HloInstruction* weight = nullptr;
  HloInstruction* weight_broadcast = nullptr;
  HloInstruction* norms = nullptr;
  if (!Match(
          normalized,
          m::MultiplyAnyOrder(
              m::MultiplyAnyOrder(
                  m::Op(&input).WithOpcode(HloOpcode::kParameter),
                  m::Broadcast(&norms)),
              m::Broadcast(&weight_broadcast, m::Op(&weight).WithOpcode(
                                                  HloOpcode::kParameter)))) ||
      !HasShape(*normalized, F32, {rows, width}) ||
      !HasShape(*input, F32, {rows, width}) ||
      !HasShape(*weight, F32, {width}) ||
      !absl::c_equal(norms->dimensions(), std::array<int64_t, 1>{0}) ||
      !absl::c_equal(weight_broadcast->dimensions(),
                     std::array<int64_t, 1>{1})) {
    return std::nullopt;
  }

  HloInstruction* sum = nullptr;
  HloInstruction* inv_width = nullptr;
  HloInstruction* eps = nullptr;
  auto eps_pattern = m::AnyOf<HloInstruction>(
      m::Broadcast(m::ConstantScalar(&eps)),
      m::Broadcast(m::Convert(m::ConstantScalar(&eps))),
      m::Convert(m::Broadcast(m::ConstantScalar(&eps))));
  if (!Match(
          norms->mutable_operand(0),
          m::Rsqrt(m::AddAnyOrder(
              m::MultiplyAnyOrder(
                  m::Reduce(&sum,
                            m::Multiply(m::Op().Is(input), m::Op().Is(input)),
                            m::ConstantScalar(0)),
                  m::Op(&inv_width)),
              eps_pattern))) ||
      inv_width == nullptr || !MatchesReciprocalWidth(*inv_width, width) ||
      eps == nullptr || !IsFinitePositiveScalar(*eps) ||
      !absl::c_equal(sum->dimensions(), std::array<int64_t, 1>{1}) ||
      !IsScalarReducer(*sum->to_apply(), HloOpcode::kAdd, F32)) {
    return std::nullopt;
  }
  return RmsParameters{input->parameter_number(), weight->parameter_number()};
}

bool IsOriginalRmsBlockConfig(const xtile::BlockLevelFusionConfig& config,
                              int expected_rank,
                              std::optional<int64_t> expected_width,
                              int64_t min_row_tile = 1) {
  if (config.num_warps() != 8 || config.num_ctas() != 1 ||
      config.num_stages() != 1 || config.num_tiles_per_pid() > 1 ||
      config.group_size() != 0 || config.is_tma_allowed() ||
      config.is_warp_specialization_allowed() || config.waves_per_eu() != 0 ||
      config.output_tiles_size() != 1) {
    return false;
  }
  const auto& sizes = config.output_tiles(0).sizes();
  if (sizes.size() != expected_rank || sizes[0] < min_row_tile) {
    return false;
  }
  if (expected_rank == 2 &&
      (!expected_width.has_value() || sizes[1] != *expected_width)) {
    return false;
  }
  return true;
}

absl::Status UseRowReciprocal(HloInstruction* divide) {
  HloComputation* body = divide->parent();
  HloInstruction* values = divide->mutable_operand(0);
  HloInstruction* broadcast = divide->mutable_operand(1);
  HloInstruction* scale = broadcast->mutable_operand(0);

  // Use FP64 reciprocal and widened F32 for F16, then apply original RNE; other scale readers keep original values.
  const PrimitiveType wide = divide->shape().element_type() == F16 ? F32 : F64;
  const Shape wide_row = ShapeUtil::ChangeElementType(scale->shape(), wide);
  const Shape wide_matrix = ShapeUtil::ChangeElementType(divide->shape(), wide);
  HloInstruction* wide_scale =
      body->AddInstruction(HloInstruction::CreateConvert(wide_row, scale));
  HloInstruction* one = body->AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0(wide, 1.0)));
  HloInstruction* ones =
      body->AddInstruction(HloInstruction::CreateBroadcast(wide_row, one, {}));
  HloInstruction* reciprocal =
      body->AddInstruction(HloInstruction::CreateBinary(
          wide_row, HloOpcode::kDivide, ones, wide_scale));
  HloInstruction* reciprocal_broadcast =
      body->AddInstruction(HloInstruction::CreateBroadcast(
          wide_matrix, reciprocal, broadcast->dimensions()));
  HloInstruction* wide_values =
      body->AddInstruction(HloInstruction::CreateConvert(wide_matrix, values));
  HloInstruction* product = body->AddInstruction(HloInstruction::CreateBinary(
      wide_matrix, HloOpcode::kMultiply, wide_values, reciprocal_broadcast));
  HloInstruction* quotient = body->AddInstruction(
      HloInstruction::CreateConvert(divide->shape(), product));
  return body->ReplaceInstruction(divide, quotient);
}

absl::StatusOr<bool> TryTuneRmsQuantization(HloInstruction* quantization,
                                            HloInstruction* divide,
                                            const HloInstruction& scale,
                                            RmsParameters scale_parameters,
                                            int64_t rows, int64_t width,
                                            int64_t orig_row_tile,
                                            const se::DeviceDescription& device,
                                            mlir::MLIRContext* context) {
  std::optional<GpuBackendConfig> parsed = TritonBlockConfig(*quantization);
  if (!parsed.has_value() || quantization->operand_count() != 3 ||
      !IsPlainFusion(*quantization, /*allow_backend=*/true) ||
      parsed->fusion_backend_config()
          .has_fp32_rms_quantization_scale_operand()) {
    return false;
  }
  constexpr int64_t row_tile = kRmsRowTile;
  auto& config = *parsed->mutable_fusion_backend_config()
                      ->mutable_block_level_fusion_config();
  // Also support upstream tile feasibility directly selecting row_tile=2 with num_warps=8.
  if (!IsOriginalRmsBlockConfig(config, /*expected_rank=*/2, width,
                                /*min_row_tile=*/row_tile) ||
      config.output_tiles(0).sizes(0) != orig_row_tile) {
    return false;
  }
  HloComputation* body = quantization->fused_instructions_computation();
  if (divide->user_count() != 1) {
    return false;
  }
  std::optional<RmsParameters> parameters =
      MatchFp32RmsNormalization(divide->mutable_operand(0), rows, width);
  if (!parameters.has_value() ||
      quantization->operand(parameters->input) !=
          scale.operand(scale_parameters.input) ||
      quantization->operand(parameters->weight) !=
          scale.operand(scale_parameters.weight)) {
    return false;
  }

  // Preserve the column reduction mapping while quantizing with four Wave64 groups.
  config.mutable_output_tiles(0)->set_sizes(0, row_tile);
  config.set_num_warps(4);
  if (!SupportsTiling(*body, config, device, context)) {
    return false;
  }
  ABSL_RETURN_IF_ERROR(UseRowReciprocal(divide));
  parsed->mutable_fusion_backend_config()
      ->set_fp32_rms_quantization_scale_operand(
          quantization->operand_index(&scale));
  ABSL_RETURN_IF_ERROR(quantization->set_backend_config(*parsed));
  return true;
}

absl::StatusOr<bool> TryTuneRmsScale(HloInstruction* fusion,
                                     const se::DeviceDescription& device,
                                     mlir::MLIRContext* context) {
  if (fusion->GetModule()->config().debug_options().xla_enable_fast_math() ||
      !fusion->shape().IsArray() || fusion->shape().element_type() != F32 ||
      fusion->shape().dimensions().size() != 1 ||
      !fusion->shape().is_static() || fusion->operand_count() != 2 ||
      device.threads_per_block_limit() < 512) {
    return false;
  }
  const int64_t rows = fusion->shape().dimensions(0);
  if (rows < kMinRmsRows || rows % kRmsRowTile != 0 ||
      !HasShape(*fusion, F32, {rows})) {
    return false;
  }
  std::optional<GpuBackendConfig> parsed = TritonBlockConfig(*fusion);
  if (!parsed.has_value() || !IsPlainFusion(*fusion, /*allow_backend=*/true)) {
    return false;
  }
  int64_t width = 0;
  for (HloInstruction* user : fusion->users()) {
    int64_t candidate_width = 0;
    if (TritonBlockConfig(*user).has_value() &&
        MatchFp32QuantizationDivide(*user, *fusion, rows, &candidate_width) !=
            nullptr) {
      width = candidate_width;
      break;
    }
  }
  if (width == 0) {
    return false;
  }
  constexpr int64_t row_tile = kRmsRowTile;
  auto& config = *parsed->mutable_fusion_backend_config()
                      ->mutable_block_level_fusion_config();
  // Allow original row tile to equal target row_tile; actual rewrites guarantee idempotency.
  if (!IsOriginalRmsBlockConfig(config, /*expected_rank=*/1, std::nullopt,
                                /*min_row_tile=*/row_tile)) {
    return false;
  }

  HloComputation* body = fusion->fused_instructions_computation();
  HloInstruction* max_abs = nullptr;
  HloInstruction* normalized = nullptr;
  if (!Match(
          body->root_instruction(),
          m::MultiplyAnyOrder(
              m::Reduce(&max_abs, m::Abs(m::Op(&normalized)),
                        m::ConstantScalar(
                            -std::numeric_limits<float>::infinity())),
              BroadcastedScalar(1.0f / 127.0f))) ||
      !absl::c_equal(max_abs->dimensions(), std::array<int64_t, 1>{1}) ||
      !IsScalarReducer(*max_abs->to_apply(), HloOpcode::kMaximum, F32)) {
    return false;
  }
  std::optional<RmsParameters> parameters =
      MatchFp32RmsNormalization(normalized, rows, width);
  if (!parameters.has_value()) {
    return false;
  }

  const int64_t orig_row_tile = config.output_tiles(0).sizes(0);
  bool changed = false;
  if (orig_row_tile != row_tile) {
    // Reuse the verified eight-Wave64 reduction mapping for the scale tile.
    config.mutable_output_tiles(0)->set_sizes(0, row_tile);
    if (!SupportsTiling(*body, config, device, context)) {
      return false;
    }
    ABSL_RETURN_IF_ERROR(fusion->set_backend_config(*parsed));
    changed = true;
  }
  for (HloInstruction* user : fusion->users()) {
    if (!user->IsCustomFusion()) {
      continue;
    }
    int64_t user_width = 0;
    HloInstruction* divide =
        MatchFp32QuantizationDivide(*user, *fusion, rows, &user_width);
    if (divide != nullptr && user_width == width) {
      ABSL_ASSIGN_OR_RETURN(
          bool tuned_q,
          TryTuneRmsQuantization(user, divide, *fusion, *parameters, rows,
                                 width, orig_row_tile, device, context));
      changed |= tuned_q;
    }
  }
  return changed;
}

bool PlainLowPrecisionRmsFusion(const I& fusion, int expected_rank,
                                std::optional<int64_t> expected_width) {
  const auto backend = TritonBlockConfig(fusion);
  if (!backend || !fusion.shape().IsArray() ||
      !IsPlainFusion(fusion, /*allow_backend=*/true) ||
      backend->operation_queue_id() != 0 ||
      backend->force_earliest_schedule() ||
      backend->reification_cost_size() != 0 ||
      backend->device_type() != DEVICE_TYPE_INVALID) {
    return false;
  }
  const auto& config = backend->fusion_backend_config();
  return !config.allow_gfx936_triton_mof() &&
         IsOriginalRmsBlockConfig(config.block_level_fusion_config(),
                                  expected_rank, expected_width) &&
         absl::c_all_of(fusion.fused_instructions_computation()->instructions(),
                        [](const I* op) {
                          return op->shape().IsArray() &&
                                 HasShape(*op, op->shape().element_type(),
                                          op->shape().dimensions()) &&
                                 (op->IsRoot() || op->user_count() != 0);
                        });
}

bool MatchLowPrecisionRmsNormalization(I* normalized, PrimitiveType type,
                                       int64_t rows, int64_t width,
                                       bool* bf16_narrowed_out) {
  I* input = nullptr;
  I* norms = nullptr;
  I* weights = nullptr;
  I* sum = nullptr;
  I* inv_width = nullptr;
  auto x = m::Op(&input)
               .WithOpcode(HloOpcode::kParameter)
               .WithShape(type, {rows, width});
  auto w = m::Op().WithOpcode(HloOpcode::kParameter).WithShape(type, {width});
  auto mean = [&](auto squares) {
    return m::MultiplyAnyOrder(
        m::Reduce(&sum, squares, m::ConstantScalar(0.0f).WithShape(F32, {})),
        m::Op(&inv_width));
  };
  I* factor = nullptr;
  bool bf16_narrowed = false;
  if (type == BF16) {
    const auto bf16_product =
        m::MultiplyAnyOrder(m::Convert(x).WithShape(F32, {rows, width}),
                            m::Convert(m::Broadcast(&norms, m::Op(&factor))));
    const auto bf16_narrow =
        m::Convert(bf16_product).WithShape(BF16, {rows, width});
    if (Match(normalized,
              m::MultiplyAnyOrder(m::Convert(bf16_narrow),
                                  m::Broadcast(&weights, m::Convert(w))))) {
      bf16_narrowed = true;
    } else if (!Match(normalized,
                      m::MultiplyAnyOrder(
                          m::MultiplyAnyOrder(
                              m::Convert(x).WithShape(F32, {rows, width}),
                              m::Broadcast(&norms, m::Op(&factor))),
                          m::Broadcast(&weights, m::Convert(w))))) {
      return false;
    }
  } else if (!Match(normalized,
                    m::MultiplyAnyOrder(
                        m::MultiplyAnyOrder(
                            x, m::Broadcast(&norms, m::Op(&factor))),
                        m::Broadcast(&weights, w)))) {
    return false;
  }
  const auto promoted =
      m::Convert(m::Op().Is(input)).WithShape(F32, {rows, width});
  const auto bf16_mean = mean(m::Multiply(promoted, promoted));
  I* eps = nullptr;
  const auto bf16_eps =
      m::AnyOf<I>(m::Convert(m::Broadcast(m::ConstantScalar(&eps))),
                  m::Broadcast(m::Convert(m::ConstantScalar(&eps))),
                  m::Broadcast(m::ConstantScalar(&eps)));
  const auto fp16_mean = m::Convert(
      mean(m::Convert(m::Multiply(m::Op().Is(input), m::Op().Is(input)))));
  const auto fp16_eps =
      m::Broadcast(m::ConstantScalar(&eps).WithShape(F16, {}));
  const bool matched =
      type == BF16
          ? (bf16_narrowed
                 ? Match(factor, m::Convert(m::Rsqrt(m::AddAnyOrder(bf16_mean,
                                                                    bf16_eps)))
                                     .WithShape(BF16, {rows}))
                 : Match(factor, m::Rsqrt(m::AddAnyOrder(bf16_mean, bf16_eps))
                                     .WithShape(F32, {rows})))
          : Match(factor, m::Rsqrt(m::AddAnyOrder(fp16_mean, fp16_eps)));
  *bf16_narrowed_out = bf16_narrowed;
  return matched && inv_width != nullptr &&
         MatchesReciprocalWidth(*inv_width, width) && eps != nullptr &&
         IsFinitePositiveScalar(*eps) && IsRowBroadcast(*norms) &&
         absl::c_equal(weights->dimensions(), std::array<int64_t, 1>{1}) &&
         absl::c_equal(sum->dimensions(), std::array<int64_t, 1>{1}) &&
         IsScalarReducer(*sum->to_apply(), HloOpcode::kAdd, F32) &&
         !std::signbit(sum->operand(1)->literal().Get<float>({}));
}

// Match nodes in the same DAG, including shared subexpressions and bound external parameters.
bool SameLowPrecisionRmsNormalization(const I* q, const I* scale,
                                      const I& q_fusion,
                                      const I& scale_fusion) {
  absl::flat_hash_map<const I*, const I*> matched_q;
  absl::flat_hash_set<const I*> matched_scale;
  auto same = [&](auto&& self, const I* lhs, const I* rhs) -> bool {
    auto [it, inserted] = matched_q.try_emplace(lhs, rhs);
    if (!inserted) {
      return it->second == rhs;
    }
    if (!matched_scale.insert(rhs).second) {
      return false;
    }
    if (lhs->opcode() == HloOpcode::kParameter ||
        rhs->opcode() == HloOpcode::kParameter) {
      return lhs->opcode() == rhs->opcode() &&
             ShapeUtil::Equal(lhs->shape(), rhs->shape()) &&
             q_fusion.operand(lhs->parameter_number()) ==
                 scale_fusion.operand(rhs->parameter_number());
    }
    return lhs->Identical(
        *rhs, [&](const I* a, const I* b) { return self(self, a, b); },
        [](const HloComputation* a, const HloComputation* b) {
          return a == b || *a == *b;
        });
  };
  return same(same, q, scale);
}

absl::StatusOr<bool> TryFuseLowPrecisionRmsQuantization(
    I* scale, const se::DeviceDescription& device, mlir::MLIRContext* context) {
  if (scale->operand_count() != 2 || !scale->shape().IsArray() ||
      scale->shape().dimensions().size() != 1 || !scale->shape().is_static() ||
      !PlainLowPrecisionRmsFusion(*scale, /*expected_rank=*/1, std::nullopt)) {
    return false;
  }
  const int64_t rows = scale->shape().dimensions(0);
  const PrimitiveType scale_type = scale->shape().element_type();
  const bool inline_scale = scale_type == BF16;
  const PrimitiveType arithmetic = inline_scale ? F32 : scale_type;
  const PrimitiveType type = arithmetic == F32 ? BF16 : F16;
  if ((arithmetic != F32 && arithmetic != F16) || rows < kMinRmsRows ||
      rows % kRmsRowTile != 0 || !HasShape(*scale, scale_type, {rows}) ||
      scale->user_count() != (inline_scale ? 1 : 2)) {
    return false;
  }

  I* quantization = nullptr;
  I* external_scale = nullptr;
  auto is_quantization = [&](const I* user) {
    return user->IsCustomFusion() &&
           user->operand_count() == (inline_scale ? 2 : 3) &&
           user->shape().IsArray() && user->shape().element_type() == S8 &&
           IsColumnContiguousMatrix(user->shape()) &&
           user->shape().dimensions(0) == rows &&
           IsSupportedRmsShape(rows, user->shape().dimensions(1)) &&
           PlainLowPrecisionRmsFusion(*user, /*expected_rank=*/2,
                                      user->shape().dimensions(1));
  };
  if (inline_scale) {
    external_scale = scale->users().front();
    // Small-row upstream code inlines scale computation into q and emits a separate public BF16 scale.
    for (I* candidate : scale->parent()->root_instruction()->operands()) {
      if (is_quantization(candidate) &&
          absl::c_all_of(scale->operands(), [&](const I* operand) {
            return absl::c_count(candidate->operands(), operand) == 1;
          })) {
        if (quantization != nullptr) {
          return false;
        }
        quantization = candidate;
      }
    }
  } else {
    for (I* user : scale->users()) {
      if (is_quantization(user)) {
        quantization = user;
      } else {
        external_scale = user;
      }
    }
  }
  if (!quantization || !external_scale || quantization->user_count() != 1 ||
      (!inline_scale && absl::c_count(quantization->operands(), scale) != 1)) {
    return false;
  }
  const int64_t width = quantization->shape().dimensions(1);
  int64_t row_tile = kRmsRowTile;
  int64_t warps = 4;
  if (type == BF16) {
    // BF16 FP32 reductions are sensitive to Triton vectorization and warp layout; keep shared row tile and warp counts.
    const auto scale_config = TritonBlockConfig(*scale);
    const auto q_config = TritonBlockConfig(*quantization);
    row_tile = scale_config->fusion_backend_config()
                   .block_level_fusion_config()
                   .output_tiles(0)
                   .sizes(0);
    if (row_tile != q_config->fusion_backend_config()
                        .block_level_fusion_config()
                        .output_tiles(0)
                        .sizes(0)) {
      return false;
    }
    warps = 8;
  }
  if (device.threads_per_block_limit() < warps * device.threads_per_warp()) {
    return false;
  }
  I* scale_2d = external_scale;
  if (type == BF16 && !inline_scale) {
    if (external_scale->opcode() != HloOpcode::kConvert ||
        !HasShape(*external_scale, BF16, {rows}) ||
        !HasPlainSemantics(*external_scale) ||
        external_scale->user_count() != 1) {
      return false;
    }
    scale_2d = external_scale->users().front();
  }
  I* root = scale->parent()->root_instruction();
  if (scale_2d->opcode() != HloOpcode::kBitcast ||
      !HasShape(*scale_2d, type, {rows, 1}) || !HasPlainSemantics(*scale_2d) ||
      scale_2d->user_count() != 1 || root->opcode() != HloOpcode::kTuple ||
      root->operand_count() < 2 ||
      absl::c_count(root->operands(), quantization) != 1 ||
      absl::c_count(root->operands(), scale_2d) != 1 ||
      root->HasControlDependencies()) {
    return false;
  }

  // Both fusions share inputs; check module options and input shapes only once.
  if (scale->GetModule()->config().debug_options().xla_enable_fast_math() ||
      scale->GetModule()
          ->config()
          .debug_options()
          .xla_gpu_enable_fast_min_max() ||
      !absl::c_all_of(scale->operands(), [&](const I* operand) {
        return absl::c_count(quantization->operands(), operand) == 1;
      })) {
    return false;
  }

  I* scale_root = scale->fused_expression_root();
  I* scale_arithmetic = scale_root;
  if (inline_scale &&
      !Match(scale_root,
             m::Convert(m::Op(&scale_arithmetic).WithShape(F32, {rows})))) {
    return false;
  }
  I* max_abs = nullptr;
  I* scale_values = nullptr;
  bool bf16_narrowed = false;
  const float negative_infinity = -std::numeric_limits<float>::infinity();
  auto max_scale = [&](auto init, auto multiplier) {
    return m::MultiplyAnyOrder(
        m::Reduce(&max_abs, m::Abs(m::Op(&scale_values)), init), multiplier);
  };
  const auto bf16_init = m::AnyOf<I>(
      m::Convert(m::ConstantScalar(negative_infinity).WithShape(BF16, {})),
      m::ConstantScalar(negative_infinity).WithShape(F32, {}));
  const auto bf16_mult = m::AnyOf<I>(BroadcastedScalar(kRotaryScaleFactor),
                                     BroadcastedScalar(1.0f / 127.0f));
  if (!(type == BF16
            ? Match(scale_arithmetic, max_scale(bf16_init, bf16_mult))
            : Match(scale_root,
                    max_scale(
                        m::ConstantScalar(negative_infinity).WithShape(F16, {}),
                        m::Broadcast(m::ConstantScalar(static_cast<float>(
                                                           half(1.0f / 127.0f)))
                                         .WithShape(F16, {}))))) ||
      !absl::c_equal(max_abs->dimensions(), std::array<int64_t, 1>{1}) ||
      !IsScalarReducer(*max_abs->to_apply(), HloOpcode::kMaximum, arithmetic) ||
      !MatchLowPrecisionRmsNormalization(scale_values, type, rows, width,
                                         &bf16_narrowed)) {
    return false;
  }

  I* divide = nullptr;
  I* values = nullptr;
  I* divisor = nullptr;
  const int64_t scale_index =
      inline_scale ? -1 : quantization->operand_index(scale);
  I* q_scale = nullptr;
  auto quotient = m::RoundNearestEven(m::Divide(
      &divide, m::Op(&values), m::Broadcast(&divisor, m::Op(&q_scale))));
  auto fp16_bound = [](float value) {
    return m::Broadcast(m::ConstantScalar(value).WithShape(F16, {}));
  };
  I* q_root = quantization->fused_expression_root();
  if (!(type == BF16
            ? Match(q_root,
                    m::Convert(
                        m::Convert(m::Clamp(BroadcastedScalar(-127), quotient,
                                            BroadcastedScalar(127)))
                            .WithShape(BF16, {rows, width})))
            : Match(q_root, m::Convert(m::Clamp(fp16_bound(-127), quotient,
                                                fp16_bound(127))))) ||
      !IsRowBroadcast(*divisor) || divisor->user_count() != 1 ||
      divide->user_count() != 1) {
    return false;
  }
  if (!SameLowPrecisionRmsNormalization(values, scale_values, *quantization,
                                        *scale) ||
      (inline_scale ? !SameLowPrecisionRmsNormalization(
                          q_scale, scale_arithmetic, *quantization, *scale)
                    : q_scale != quantization->fused_parameter(scale_index))) {
    return false;
  }

  if (type == BF16 && !inline_scale && !bf16_narrowed) {
    // Independent scale and q coalescing may differ; preserve both original reductions and configs, hoisting only q row reciprocal.
    auto backend = TritonBlockConfig(*quantization);
    backend->mutable_fusion_backend_config()->set_lower_bounded_f16_to_s8(true);
    ABSL_RETURN_IF_ERROR(UseRowReciprocal(divide));
    ABSL_RETURN_IF_ERROR(quantization->set_backend_config(*backend));
    return true;
  }

  HloComputation::Builder builder("low_precision_rms_quantization");
  std::vector<I*> arguments;
  ClonedInstructions quant_nodes;
  for (const I* param : quantization->fused_instructions_computation()
                            ->parameter_instructions()) {
    if (param->parameter_number() == scale_index) {
      continue;
    }
    I* input = quantization->mutable_operand(param->parameter_number());
    if (!HasShape(*input, param->shape().element_type(),
                  param->shape().dimensions())) {
      return false;
    }
    quant_nodes.emplace(param, builder.AddInstruction(I::CreateParameter(
                                   arguments.size(), param->shape(), "input")));
    arguments.push_back(input);
  }
  ClonedInstructions scale_nodes;
  for (const I* param :
       scale->fused_instructions_computation()->parameter_instructions()) {
    I* input = scale->mutable_operand(param->parameter_number());
    const int64_t index = quantization->operand_index(input);
    scale_nodes.emplace(param,
                        quant_nodes.at(quantization->fused_parameter(index)));
  }
  HloComputation* parent = scale->parent();
  HloModule* module = parent->parent();
  auto clone = [&](auto&& self, const I* op, ClonedInstructions& nodes) -> I* {
    if (auto it = nodes.find(op); it != nodes.end()) {
      return it->second;
    }
    std::vector<I*> operands;
    for (const I* operand : op->operands()) {
      operands.push_back(self(self, operand, nodes));
    }
    I* result =
        builder.AddInstruction(op->CloneWithNewOperands(op->shape(), operands));
    nodes.emplace(op, result);
    return result;
  };
  I* new_scale = nullptr;
  if (inline_scale) {
    // Triton multi-output requires scale to be an ancestor of q; keep the public BF16 convert outside the fusion.
    new_scale = clone(clone, q_scale, quant_nodes);
  } else {
    new_scale = clone(clone, scale_root, scale_nodes);
    quant_nodes.emplace(values, scale_nodes.at(scale_values));
    quant_nodes.emplace(q_scale, new_scale);
  }

  // Clone the quantization tail of q and share the normalization DAG between scale and q.
  I* new_q = clone(clone, q_root, quant_nodes);
  HloComputation* body = module->AddEmbeddedComputation(builder.Build(
      builder.AddInstruction(I::CreateTuple({new_q, new_scale}))));
  ABSL_RETURN_IF_ERROR(UseRowReciprocal(quant_nodes.at(divide)));

  GpuBackendConfig backend;
  auto* config = backend.mutable_fusion_backend_config();
  config->set_kind(kTritonFusionKind);
  config->set_allow_gfx936_triton_mof(true);
  config->set_lower_bounded_f16_to_s8(true);
  auto* block = config->mutable_block_level_fusion_config();
  block->set_num_warps(warps);
  block->set_num_ctas(1);
  block->set_num_stages(1);
  block->set_waves_per_eu(type == BF16 ? 4 : 0);
  auto* q_tile = block->add_output_tiles();
  q_tile->add_sizes(row_tile);
  q_tile->add_sizes(width);
  block->add_output_tiles()->add_sizes(row_tile);

  const Shape& shape = body->root_instruction()->shape();
  ABSL_ASSIGN_OR_RETURN(HloInstruction * fused,
                        CreateTiledFusion(*parent, body, shape, arguments,
                                          backend, device, context, "", false));
  if (fused == nullptr) {
    return false;
  }
  fused->set_metadata(quantization->metadata());
  I* q = parent->AddInstruction(
      I::CreateGetTupleElement(shape.tuple_shapes(0), fused, 0));
  I* scales = parent->AddInstruction(
      I::CreateGetTupleElement(shape.tuple_shapes(1), fused, 1));
  HloComputation* old_q_body = quantization->fused_instructions_computation();
  HloComputation* old_scale_body = scale->fused_instructions_computation();
  ABSL_RETURN_IF_ERROR(parent->ReplaceInstruction(quantization, q));
  if (inline_scale) {
    scales = parent->AddInstruction(
        scale_root->CloneWithNewOperands(scale_root->shape(), {scales}));
    scales->set_metadata(scale->metadata());
  }
  ABSL_RETURN_IF_ERROR(parent->ReplaceInstruction(scale, scales));
  ABSL_RETURN_IF_ERROR(module->RemoveEmbeddedComputation(old_q_body));
  ABSL_RETURN_IF_ERROR(module->RemoveEmbeddedComputation(old_scale_body));
  return true;
}

}  // namespace xla::gpu::row_quantization
