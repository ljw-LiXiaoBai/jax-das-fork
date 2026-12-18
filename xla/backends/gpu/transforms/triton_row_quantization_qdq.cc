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

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/codegen/triton/support.h"
#include "xla/backends/gpu/transforms/triton_row_quantization_common.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/transforms/simplifiers/hlo_dce.h"
#include "xla/literal_util.h"
#include "xla/primitive_util.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/service/pattern_matcher.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu::row_quantization {

// Use contiguous column axes for up to 128-bit per-lane access with tail-free, CTA-sufficient grids; RunImpl enforces architecture limits.
std::optional<GpuBackendConfig> RowDequantizationConfig(
    const HloInstruction& fusion, const se::DeviceDescription& device) {
  constexpr int64_t kWavesPerBlock = 4;
  constexpr int64_t kMinBlocksPerCore = 4;
  const Shape& shape = fusion.shape();
  const int64_t lanes = kWavesPerBlock * device.threads_per_warp();
  if (!fusion.IsLoopFusion() || !IsColumnContiguousMatrix(shape) ||
      fusion.HasControlDependencies() || fusion.has_sharding() ||
      !fusion.frontend_attributes().map().empty() ||
      !fusion.output_operand_aliasing().empty() ||
      lanes > device.threads_per_block_limit() || device.core_count() <= 0) {
    return std::nullopt;
  }
  if (shape.element_type() != F16 && shape.element_type() != BF16) {
    return std::nullopt;
  }
  const int64_t vector_columns =
      lanes * (128 / primitive_util::BitWidth(shape.element_type()));
  const int64_t columns = shape.dimensions(1);
  const int64_t tile_columns = std::min(columns, vector_columns);
  if (tile_columns < vector_columns / 2 ||
      !absl::has_single_bit(static_cast<uint64_t>(tile_columns)) ||
      columns % tile_columns != 0 ||
      ShapeUtil::ElementsIn(shape) / tile_columns <
          kMinBlocksPerCore * device.core_count()) {
    return std::nullopt;
  }
  const HloComputation* body = fusion.fused_instructions_computation();
  absl::StatusOr<GpuBackendConfig> backend =
      fusion.backend_config<GpuBackendConfig>();
  if (!backend.ok() || backend->has_fusion_backend_config() ||
      backend->native_emitter_backend_config().type() !=
          NATIVE_EMITTER_TYPE_INVALID ||
      body->caller_instructions().size() != 1 || fusion.HasSideEffect() ||
      !absl::c_all_of(body->instructions(), [](const HloInstruction* instr) {
        return HasPlainSemantics(*instr);
      })) {
    return std::nullopt;
  }
  auto* config = backend->mutable_fusion_backend_config();
  config->set_kind(kTritonFusionKind);
  auto* block = config->mutable_block_level_fusion_config();
  block->set_num_warps(kWavesPerBlock);
  block->set_num_ctas(1);
  block->set_num_stages(1);
  auto* tile = block->add_output_tiles();
  tile->add_sizes(1);
  tile->add_sizes(tile_columns);
  return std::move(*backend);
}

// Support vector row scales and column-vector scales produced by layout-equivalent bitcasts.
auto RowScaleParameter(HloInstruction** parameter) {
  return m::AnyOf<HloInstruction>(m::Parameter(parameter),
                                  m::Bitcast(m::Parameter(parameter)));
}

bool IsDenseRowScale(const HloInstruction& scale, PrimitiveType type,
                     int64_t rows) {
  return HasShape(scale, type, {rows}) || HasShape(scale, type, {rows, 1});
}
absl::Status UseWideRowDequantization(HloInstruction* fusion,
                                      const GpuBackendConfig& backend) {
  ABSL_RETURN_IF_ERROR(fusion->set_backend_config(backend));
  fusion->set_fusion_kind(HloInstruction::FusionKind::kCustom);
  return absl::OkStatus();
}

// Compute row reciprocals in F32 and narrow to F16 before RNE; exact F16 quotients tolerate both F32 roundings.
template <typename Computation>
HloInstruction* InlineFp16RowReciprocal(Computation* body,
                                        HloInstruction* values,
                                        HloInstruction* scale) {
  const Shape rows = ShapeUtil::ChangeElementType(scale->shape(), F32);
  const Shape matrix = ShapeUtil::ChangeElementType(values->shape(), F32);
  HloInstruction* divisor =
      body->AddInstruction(HloInstruction::CreateConvert(rows, scale));
  HloInstruction* one = body->AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(1.0f)));
  HloInstruction* ones =
      body->AddInstruction(HloInstruction::CreateBroadcast(rows, one, {}));
  HloInstruction* reciprocal = body->AddInstruction(
      HloInstruction::CreateBinary(rows, HloOpcode::kDivide, ones, divisor));
  HloInstruction* reciprocals = body->AddInstruction(
      HloInstruction::CreateBroadcast(matrix, reciprocal, {0}));
  HloInstruction* wide =
      body->AddInstruction(HloInstruction::CreateConvert(matrix, values));
  HloInstruction* quotient = body->AddInstruction(HloInstruction::CreateBinary(
      matrix, HloOpcode::kMultiply, wide, reciprocals));
  return body->AddInstruction(
      HloInstruction::CreateConvert(values->shape(), quotient));
}

bool IsDequantizationOp(const HloInstruction* instr) {
  switch (instr->opcode()) {
    case HloOpcode::kAbs:
    case HloOpcode::kAdd:
    case HloOpcode::kAnd:
    case HloOpcode::kBitcast:
    case HloOpcode::kBroadcast:
    case HloOpcode::kClamp:
    case HloOpcode::kCompare:
    case HloOpcode::kConstant:
    case HloOpcode::kConvert:
    case HloOpcode::kDivide:
    case HloOpcode::kMultiply:
    case HloOpcode::kParameter:
    case HloOpcode::kRoundNearestEven:
    case HloOpcode::kSelect:
    case HloOpcode::kSubtract:
      return true;
    default:
      return false;
  }
}

std::optional<uint32_t> ConstantUnsignedShift(const HloInstruction* instr) {
  const HloInstruction* amount = nullptr;
  if ((instr->opcode() == HloOpcode::kShiftLeft ||
       instr->opcode() == HloOpcode::kShiftRightLogical) &&
      instr->shape().element_type() == U32 &&
      Match(instr->operand(1), m::Broadcast(m::ConstantScalar(&amount)))) {
    const uint32_t shift = amount->literal().GetFirstElement<uint32_t>();
    if (shift < 32) {
      return shift;
    }
  }
  return std::nullopt;
}

HloInstruction* BroadcastU32(HloComputation::Builder& builder,
                             const Shape& shape, uint32_t value) {
  auto* scalar = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<uint32_t>(value)));
  return builder.AddInstruction(
      HloInstruction::CreateBroadcast(shape, scalar, {}));
}

// Cover one row per tile and pack two adjacent row scales into aligned U32 halfwords for scalar gfx936 loads.
HloInstruction* UnpackRowScale(HloComputation::Builder& builder,
                               HloInstruction* packed, const Shape& scale_shape,
                               int64_t rows) {
  auto add = [&](std::unique_ptr<HloInstruction> instr) {
    return builder.AddInstruction(std::move(instr));
  };
  const Shape row = ShapeUtil::MakeShape(U32, {rows});
  const Shape pairs = ShapeUtil::MakeShape(U32, {rows / 2, 2});
  auto* repeated = add(HloInstruction::CreateBroadcast(pairs, packed, {0}));
  auto* words = add(HloInstruction::CreateBitcast(row, repeated));
  auto* indices = add(HloInstruction::CreateIota(row, 0));
  auto* one = BroadcastU32(builder, row, 1);
  auto* parity =
      add(HloInstruction::CreateBinary(row, HloOpcode::kAnd, indices, one));
  auto* odd =
      add(HloInstruction::CreateCompare(ShapeUtil::ChangeElementType(row, PRED),
                                        parity, one, ComparisonDirection::kEq));
  auto* high = add(HloInstruction::CreateBinary(
      row, HloOpcode::kDivide, words, BroadcastU32(builder, row, 1u << 16)));
  auto* selected = add(
      HloInstruction::CreateTernary(row, HloOpcode::kSelect, odd, high, words));
  auto* storage = add(HloInstruction::CreateConvert(
      ShapeUtil::ChangeElementType(row, U16), selected));
  return add(HloInstruction::CreateBitcast(scale_shape, storage));
}

// XTile BF16 conversion may canonicalize NaN; preserve payload and sign as the native conversion does.
HloInstruction* PreserveBf16Nan(HloComputation::Builder& builder,
                                HloInstruction* convert) {
  auto* input = convert->mutable_operand(0);
  const Shape& shape = convert->shape();
  const Shape u32_shape = ShapeUtil::ChangeElementType(shape, U32);
  auto add = [&](std::unique_ptr<HloInstruction> instr) {
    return builder.AddInstruction(std::move(instr));
  };
  auto* nan = add(
      HloInstruction::CreateCompare(ShapeUtil::ChangeElementType(shape, PRED),
                                    input, input, ComparisonDirection::kNe));
  auto* bits = add(HloInstruction::CreateBitcast(u32_shape, input));
  auto* high = add(
      HloInstruction::CreateBinary(u32_shape, HloOpcode::kDivide, bits,
                                   BroadcastU32(builder, u32_shape, 1u << 16)));
  auto* quiet = add(
      HloInstruction::CreateBinary(u32_shape, HloOpcode::kOr, high,
                                   BroadcastU32(builder, u32_shape, 1u << 6)));
  auto* storage = add(HloInstruction::CreateConvert(
      ShapeUtil::ChangeElementType(shape, U16), quiet));
  auto* nan_value = add(HloInstruction::CreateBitcast(shape, storage));
  return add(HloInstruction::CreateTernary(shape, HloOpcode::kSelect, nan,
                                           nan_value, convert));
}

// Clone nodes still reachable from inputs or replacement values; keep old-row dependencies in the original fusion.
HloInstruction* CloneDequantizationResult(
    HloComputation::Builder& builder, HloComputation& body,
    absl::flat_hash_map<const HloInstruction*, HloInstruction*>& values) {
  for (const HloInstruction* instr : body.MakeInstructionPostOrder()) {
    if (values.contains(instr) || instr->opcode() == HloOpcode::kParameter ||
        !absl::c_all_of(instr->operands(), [&](const HloInstruction* operand) {
          return values.contains(operand);
        })) {
      continue;
    }
    std::vector<HloInstruction*> operands;
    for (const HloInstruction* operand : instr->operands()) {
      operands.push_back(values.at(operand));
    }
    values.insert({instr, builder.AddInstruction(instr->CloneWithNewOperands(
                              instr->shape(), operands))});
  }
  auto result = values.find(body.root_instruction());
  return result == values.end() ? nullptr : result->second;
}

absl::StatusOr<bool> ReplaceWithPackedRowFusion(
    HloInstruction* fusion, HloInstruction* input, HloInstruction* input_scale,
    HloComputation* precompute, HloComputation::Builder& builder,
    HloInstruction* result, const Shape& packed_shape, GpuBackendConfig backend,
    const se::DeviceDescription& device, mlir::MLIRContext* context) {
  HloComputation* body = fusion->fused_instructions_computation();
  HloComputation* parent = fusion->parent();
  HloModule* module = parent->parent();
  HloComputation* rewritten =
      module->AddEmbeddedComputation(builder.Build(result));
  ABSL_RETURN_IF_ERROR(HloDCE::RunOnComputation(rewritten).status());
  if (!IsTritonSupportedComputation(*rewritten,
                                    device.gpu_compute_capability())) {
    ABSL_RETURN_IF_ERROR(module->RemoveEmbeddedComputation(rewritten));
    return false;
  }
  HloInstruction* packed = parent->AddInstruction(
      HloInstruction::CreateBitcast(packed_shape, input_scale));
  const Shape& shape = fusion->shape();
  if (shape.element_type() == BF16 && IsColumnContiguousMatrix(shape) &&
      shape.dimensions(1) >= 16 * 1024 / sizeof(uint16_t) &&
      shape.dimensions(0) >
          (128 * 1024 * 1024 / sizeof(uint16_t) - 1) / shape.dimensions(1)) {
    backend.mutable_fusion_backend_config()
        ->set_is_wide_bf16_packed_dequantization(true);
  }
  ABSL_ASSIGN_OR_RETURN(
      HloInstruction * candidate,
      CreateTiledFusion(*parent, rewritten, shape, {input, packed}, backend,
                        device, context, "", false));
  if (candidate == nullptr) {
    ABSL_RETURN_IF_ERROR(parent->RemoveInstruction(packed));
    return false;
  }
  ABSL_RETURN_IF_ERROR(parent->ReplaceInstruction(fusion, candidate));
  ABSL_RETURN_IF_ERROR(module->RemoveEmbeddedComputation(body));
  if (precompute != nullptr) {
    ABSL_RETURN_IF_ERROR(module->RemoveEmbeddedComputation(precompute));
  }
  return true;
}

absl::StatusOr<bool> TryPackWideFp16Dequantization(
    HloInstruction* fusion, HloInstruction* input, HloInstruction* scale,
    HloInstruction* scale_broadcast, HloInstruction* quotient,
    HloInstruction* inv_scale, HloInstruction* inv_broadcast,
    HloInstruction* reciprocal, const GpuBackendConfig& backend,
    const se::DeviceDescription& device, mlir::MLIRContext* context) {
  const int64_t rows = fusion->shape().dimensions(0);
  const HloInstruction* reciprocal_scale =
      reciprocal->fused_expression_root()->operand(1)->operand(0);
  // Keep producer and consumer configurations for the same queue and device; do not discard producer settings.
  if (rows % 2 != 0 || reciprocal->user_count() != 1 ||
      absl::c_count(fusion->operands(), reciprocal) != 1 ||
      reciprocal->IsRoot() || reciprocal->HasControlDependencies() ||
      reciprocal->HasSideEffect() || reciprocal->has_sharding() ||
      !reciprocal->frontend_attributes().map().empty() ||
      !reciprocal->output_operand_aliasing().empty() ||
      !SameRowProducerScheduling(*reciprocal, backend) ||
      reciprocal->fused_instructions_computation()
              ->caller_instructions()
              .size() != 1 ||
      !absl::c_all_of(
          reciprocal->fused_instructions_computation()->instructions(),
          [](const HloInstruction* instr) {
            return HasPlainSemantics(*instr);
          }) ||
      inv_scale->user_count() != 1 || inv_broadcast->user_count() != 1 ||
      quotient->operand(0)->user_count() != 1 || quotient->user_count() != 1 ||
      quotient->shape().element_type() != F16 ||
      quotient->operand(0)->operand(0)->shape().element_type() != F32 ||
      !HasShape(*reciprocal_scale, F16, {rows}) ||
      !HasShape(*scale_broadcast->operand(0), F16, {rows}) ||
      !HasShape(*inv_scale, F32, {rows})) {
    return false;
  }

  HloComputation* body = fusion->fused_instructions_computation();
  HloInstruction* input_value =
      fusion->mutable_operand(input->parameter_number());
  HloInstruction* scale_value =
      fusion->mutable_operand(scale->parameter_number());
  HloComputation::Builder builder("row_dequantization");
  auto* input_param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, input->shape(), "values"));
  const Shape packed_shape = ShapeUtil::MakeShape(U32, {rows / 2});
  auto* packed_param = builder.AddInstruction(
      HloInstruction::CreateParameter(1, packed_shape, "packed_scale"));
  auto* row_scale = UnpackRowScale(builder, packed_param,
                                   scale_broadcast->operand(0)->shape(), rows);
  auto* inline_quotient =
      InlineFp16RowReciprocal(&builder, input_param, row_scale);
  absl::flat_hash_map<const HloInstruction*, HloInstruction*> values = {
      {input, input_param},
      {scale_broadcast->operand(0), row_scale},
      {quotient, inline_quotient}};
  HloInstruction* result = CloneDequantizationResult(builder, *body, values);
  if (result == nullptr) {
    return false;
  }
  return ReplaceWithPackedRowFusion(
      fusion, input_value, scale_value,
      reciprocal->fused_instructions_computation(), builder, result,
      packed_shape, backend, device, context);
}

absl::StatusOr<bool> TryUseWideFp16Dequantization(
    HloInstruction* fusion, const GpuBackendConfig& backend,
    const se::DeviceDescription& device, mlir::MLIRContext* context) {
  HloComputation* body = fusion->fused_instructions_computation();
  HloInstruction* root = body->root_instruction();
  const auto& config =
      backend.fusion_backend_config().block_level_fusion_config();
  const int64_t tiles_per_row =
      root->shape().dimensions(1) / config.output_tiles(0).sizes(1);
  HloInstruction* clamped = nullptr;
  HloInstruction* compared = nullptr;
  HloInstruction* quotient = nullptr;
  HloInstruction* input = nullptr;
  HloInstruction* normalized = nullptr;
  HloInstruction* scale = nullptr;
  HloInstruction* scale_broadcast = nullptr;
  if (!Match(root,
             m::MultiplyAnyOrder(
                 m::Op(&normalized),
                 m::Broadcast(&scale_broadcast, RowScaleParameter(&scale)))) ||
      !IsRowBroadcast(*scale_broadcast) ||
      !IsDenseRowScale(*scale, F16, root->shape().dimensions(0))) {
    return false;
  }
  const bool folded =
      Match(normalized, NormalizedBoundedRne(&clamped, &compared, &quotient)) &&
      compared == clamped;
  HloInstruction* to_s8 = nullptr;
  if (!folded &&
      (!Match(normalized, m::Convert(m::Convert(
                              &to_s8, BoundedRne(&clamped, &quotient)))) ||
       to_s8->shape().element_type() != S8 || to_s8->user_count() != 1 ||
       !ShapeUtil::Equal(clamped->shape(), normalized->shape()))) {
    return false;
  }
  if (!HasInt8ClampBounds(*clamped)) {
    return false;
  }
  if (tiles_per_row != 1) {
    // For 2-4 tiles with folded S8 round-trip, pack row scales and inline reciprocals.
    if (tiles_per_row >= 2 && tiles_per_row <= 4 && folded &&
        Match(quotient,
              m::Divide(m::Parameter(&input), m::Op().Is(scale_broadcast))) &&
        ShapeUtil::Equal(input->shape(), root->shape()) &&
        quotient->user_count() == 1 && normalized->user_count() == 1) {
      const int64_t rows = root->shape().dimensions(0);
      if (rows % 2 == 0 && HasShape(*scale_broadcast->operand(0), F16, {rows})) {
        HloInstruction* input_value =
            fusion->mutable_operand(input->parameter_number());
        HloInstruction* scale_value =
            fusion->mutable_operand(scale->parameter_number());
        HloComputation::Builder builder("row_dequantization");
        auto* input_param = builder.AddInstruction(
            HloInstruction::CreateParameter(0, input->shape(), "values"));
        const Shape packed_shape = ShapeUtil::MakeShape(U32, {rows / 2});
        auto* packed_param = builder.AddInstruction(
            HloInstruction::CreateParameter(1, packed_shape, "packed_scale"));
        auto* row_scale = UnpackRowScale(
            builder, packed_param, scale_broadcast->operand(0)->shape(), rows);
        auto* inline_quotient =
            InlineFp16RowReciprocal(&builder, input_param, row_scale);
        absl::flat_hash_map<const HloInstruction*, HloInstruction*> values = {
            {input, input_param},
            {scale_broadcast->operand(0), row_scale},
            {quotient, inline_quotient}};
        HloInstruction* result =
            CloneDequantizationResult(builder, *body, values);
        if (result != nullptr) {
          ABSL_ASSIGN_OR_RETURN(
              bool packed,
              ReplaceWithPackedRowFusion(fusion, input_value, scale_value,
                                         /*precompute=*/nullptr, builder,
                                         result, packed_shape, backend, device,
                                         context));
          if (packed) {
            return true;
          }
        }
      }
      return false;
    }
    HloInstruction* inv_scale = nullptr;
    HloInstruction* inv_broadcast = nullptr;
    // Merge four-tile rows when the reciprocal is exclusive; keep standalone reciprocals for other wide rows.
    if (tiles_per_row < 4 || !folded ||
        !Match(quotient,
               m::Convert(m::MultiplyAnyOrder(
                   m::Convert(m::Parameter(&input)),
                   m::Broadcast(&inv_broadcast, m::Parameter(&inv_scale))))) ||
        !ShapeUtil::Equal(input->shape(), root->shape()) ||
        !IsRowBroadcast(*inv_broadcast) ||
        inv_scale->shape().element_type() != F32) {
      return false;
    }
    HloInstruction* reciprocal =
        fusion->mutable_operand(inv_scale->parameter_number());
    if (!reciprocal->IsLoopFusion() || reciprocal->operand_count() != 1 ||
        reciprocal->operand(0) != fusion->operand(scale->parameter_number()) ||
        !Match(reciprocal->fused_expression_root(),
               m::Divide(BroadcastedScalar(1), m::Convert(RowScaleParameter(
                                                   /*parameter=*/nullptr)))) ||
        !SupportsTiling(*body, config, device, context)) {
      return false;
    }
    if (tiles_per_row == 4) {
      ABSL_ASSIGN_OR_RETURN(
          bool packed,
          TryPackWideFp16Dequantization(fusion, input, scale, scale_broadcast,
                                        quotient, inv_scale, inv_broadcast,
                                        reciprocal, backend, device, context));
      if (packed) {
        return true;
      }
    }
    ABSL_RETURN_IF_ERROR(UseWideRowDequantization(fusion, backend));
    return true;
  }

  if (!Match(quotient,
             m::Divide(m::Parameter(&input), m::Op().Is(scale_broadcast))) ||
      !ShapeUtil::Equal(input->shape(), root->shape()) ||
      quotient->user_count() != 1 || normalized->user_count() != 1 ||
      !SupportsTiling(*body, config, device, context)) {
    return false;
  }
  // Compute the reciprocal inside one-tile rows to reuse the row scale without extra dispatch.
  HloInstruction* inline_quotient =
      InlineFp16RowReciprocal(body, input, scale_broadcast->mutable_operand(0));
  quotient->SetupDerivedInstruction(inline_quotient);
  ABSL_RETURN_IF_ERROR(body->ReplaceInstruction(quotient, inline_quotient));
  if (!folded) {
    // S8 round-trip canonicalizes clipped NaN and both signed zeros to positive zero.
    const Shape& shape = normalized->shape();
    HloInstruction* zero = body->AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::Zero(F16)));
    HloInstruction* zeros =
        body->AddInstruction(HloInstruction::CreateBroadcast(shape, zero, {}));
    HloInstruction* magnitude = body->AddInstruction(
        HloInstruction::CreateUnary(shape, HloOpcode::kAbs, clamped));
    HloInstruction* nonzero =
        body->AddInstruction(HloInstruction::CreateCompare(
            ShapeUtil::ChangeElementType(shape, PRED), magnitude, zeros,
            ComparisonDirection::kGt));
    ABSL_RETURN_IF_ERROR(body->ReplaceWithNewInstruction(
        normalized, HloInstruction::CreateTernary(shape, HloOpcode::kSelect,
                                                  nonzero, clamped, zeros)));
  }
  ABSL_RETURN_IF_ERROR(UseWideRowDequantization(fusion, backend));
  return true;
}

bool MatchesHoistedBf16RowDivide(HloInstruction* approx, HloInstruction* fusion,
                                 HloInstruction* input,
                                 HloInstruction* producer,
                                 HloInstruction* precompute_root,
                                 int64_t rows) {
  HloInstruction* values = nullptr;
  HloInstruction* input_param = nullptr;
  HloInstruction* factor = nullptr;
  HloInstruction* correction = nullptr;
  HloInstruction* reciprocal = nullptr;
  HloInstruction* factor_broadcast = nullptr;
  HloInstruction* correction_broadcast = nullptr;
  HloInstruction* reciprocal_broadcast = nullptr;
  if (precompute_root->operand_count() != 3 ||
      !Match(approx,
             m::Multiply(
                 m::Multiply(
                     m::Multiply(
                         m::Convert(&values, m::Parameter(&input_param))
                             .WithOneUser(),
                         m::Broadcast(
                             &factor_broadcast,
                             m::Bitcast(m::Parameter(&factor).WithOneUser())
                                 .WithOneUser())
                             .WithOneUser())
                         .WithOneUser(),
                     m::Broadcast(&correction_broadcast,
                                  m::Parameter(&correction).WithOneUser())
                         .WithOneUser())
                     .WithOneUser(),
                 m::Broadcast(&reciprocal_broadcast,
                              m::Parameter(&reciprocal).WithOneUser())
                     .WithOneUser())) ||
      fusion->operand(input_param->parameter_number()) != input ||
      !IsRowBroadcast(*factor_broadcast) ||
      !IsRowBroadcast(*correction_broadcast) ||
      !IsRowBroadcast(*reciprocal_broadcast) ||
      !HasShape(*factor, U32, {rows}) || !HasShape(*correction, F32, {rows}) ||
      !HasShape(*reciprocal, F32, {rows}) ||
      values->shape().element_type() != F32) {
    return false;
  }

  auto tuple_value = [&](HloInstruction* parameter) -> HloInstruction* {
    HloInstruction* operand =
        fusion->mutable_operand(parameter->parameter_number());
    if (operand->opcode() != HloOpcode::kGetTupleElement ||
        operand->operand(0) != producer) {
      return nullptr;
    }
    return precompute_root->mutable_operand(operand->tuple_index());
  };
  HloInstruction* factor_bits = tuple_value(factor);
  HloInstruction* scale = nullptr;
  HloInstruction* factor_f32 = nullptr;
  HloInstruction* correction_f32 = tuple_value(correction);
  HloInstruction* exponent = nullptr;
  auto u32 = [](uint32_t value) {
    return m::Broadcast(m::ConstantScalar(value));
  };
  HloInstruction* inv = tuple_value(reciprocal);
  return factor_bits != nullptr && correction_f32 != nullptr &&
         inv != nullptr &&
         Match(inv,
               m::Divide(
                   BroadcastedScalar(1),
                   m::Multiply(m::Multiply(m::Op(&scale),
                                           m::Bitcast(&factor_f32,
                                                      m::Op().Is(factor_bits))),
                               m::Op().Is(correction_f32)))) &&
         Match(scale, m::Convert(RowScaleParameter(nullptr))) &&
         HasShape(*scale, F32, {rows}) &&
         scale->operand(0)->shape().element_type() == BF16 &&
         HasShape(*factor_f32, F32, {rows}) &&
         Match(factor_bits,
               m::ShiftLeft(
                   m::Subtract(u32(254),
                               m::Clamp(u32(1), m::Op(&exponent), u32(253))),
                   u32(23))) &&
         Match(exponent, m::And(m::ShiftRightLogical(
                                    m::Bitcast(m::Op().Is(scale)), u32(23)),
                                u32(255))) &&
         Match(correction_f32,
               m::Select(m::Ge(m::Op().Is(exponent), u32(254)),
                         BroadcastedScalar(0.5f), BroadcastedScalar(1)));
}

HloInstruction* BuildBiasedBf16RowQuotient(HloComputation::Builder& builder,
                                           HloInstruction* input,
                                           HloInstruction* scale,
                                           int64_t rows) {
  auto add = [&](std::unique_ptr<HloInstruction> instr) {
    return builder.AddInstruction(std::move(instr));
  };
  auto splat = [&](const Shape& shape, float value) {
    auto* scalar = add(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(value)));
    return add(HloInstruction::CreateBroadcast(shape, scalar, {}));
  };
  auto binary = [&](HloOpcode opcode, HloInstruction* left,
                    HloInstruction* right) {
    return add(
        HloInstruction::CreateBinary(left->shape(), opcode, left, right));
  };
  const Shape row = ShapeUtil::MakeShape(F32, {rows});
  const Shape matrix = ShapeUtil::ChangeElementType(input->shape(), F32);
  auto* scale_row = add(HloInstruction::CreateBitcast(
      ShapeUtil::ChangeElementType(row, BF16), scale));
  auto* wide_scale = add(HloInstruction::CreateConvert(row, scale_row));
  auto* magnitude =
      add(HloInstruction::CreateUnary(row, HloOpcode::kAbs, wide_scale));
  const Shape pred = ShapeUtil::ChangeElementType(row, PRED);
  auto* small = add(HloInstruction::CreateCompare(
      pred, magnitude, splat(row, 0x1p-80f), ComparisonDirection::kLt));
  auto* large = add(HloInstruction::CreateCompare(
      pred, magnitude, splat(row, 0x1p80f), ComparisonDirection::kGt));
  auto* factor = add(HloInstruction::CreateTernary(
      row, HloOpcode::kSelect, small, splat(row, 0x1p32f),
      add(HloInstruction::CreateTernary(row, HloOpcode::kSelect, large,
                                        splat(row, 0x1p-32f), splat(row, 1)))));
  auto* normalized_scale = binary(HloOpcode::kMultiply, wide_scale, factor);
  auto* reciprocal =
      binary(HloOpcode::kDivide, splat(row, 1), normalized_scale);
  auto* wide_input = add(HloInstruction::CreateConvert(matrix, input));
  auto* factors = add(HloInstruction::CreateBroadcast(matrix, factor, {0}));
  auto* reciprocals =
      add(HloInstruction::CreateBroadcast(matrix, reciprocal, {0}));
  auto* approx =
      binary(HloOpcode::kMultiply,
             binary(HloOpcode::kMultiply, wide_input, factors), reciprocals);
  // The 24576 binade has 1/512 spacing; round independently then subtract the offset to stabilize half points.
  auto* bias = splat(matrix, 24576);
  auto* biased = binary(HloOpcode::kAdd, approx, bias);
  return binary(HloOpcode::kSubtract, biased, bias);
}

absl::StatusOr<bool> TryInlineBf16DequantizationRows(
    HloInstruction* fusion, const GpuBackendConfig& backend,
    const se::DeviceDescription& device, mlir::MLIRContext* context) {
  HloComputation* body = fusion->fused_instructions_computation();
  const auto& tile =
      backend.fusion_backend_config().block_level_fusion_config();
  const int64_t rows = fusion->shape().dimensions(0);
  // Recompute FP32 division in few column blocks to remove one dispatch and row intermediate memory traffic.
  const int64_t tiles_per_row =
      fusion->shape().dimensions(1) / tile.output_tiles(0).sizes(1);
  if (rows % 2 != 0 || tiles_per_row > 4 ||
      !absl::c_all_of(body->instructions(), IsDequantizationOp)) {
    return false;
  }
  HloInstruction* scale = nullptr;
  HloInstruction* broadcast = nullptr;
  HloInstruction* normalized = nullptr;
  HloInstruction* clamp = nullptr;
  HloInstruction* compared = nullptr;
  HloInstruction* snapped = nullptr;
  if (!Match(body->root_instruction(),
             m::Convert(m::MultiplyAnyOrder(
                 m::Op(&normalized),
                 m::Broadcast(&broadcast,
                              m::Convert(RowScaleParameter(&scale)))))) ||
      !Match(normalized, NormalizedBoundedRne(&clamp, &compared, &snapped)) ||
      clamp != compared || clamp->shape().element_type() != F32 ||
      !HasInt8ClampBounds(*clamp) || !IsDenseRowScale(*scale, BF16, rows) ||
      !IsRowBroadcast(*broadcast)) {
    return false;
  }
  HloInstruction* input_scale =
      fusion->mutable_operand(scale->parameter_number());
  HloInstruction* producer = nullptr;
  HloInstruction* input = nullptr;
  for (HloInstruction* operand : fusion->operands()) {
    if (operand == input_scale) {
      continue;
    }
    if (operand->opcode() != HloOpcode::kGetTupleElement) {
      if (input != nullptr ||
          !ShapeUtil::Equal(operand->shape(), fusion->shape())) {
        return false;
      }
      input = operand;
      continue;
    }
    HloInstruction* source = operand->mutable_operand(0);
    if (producer != nullptr && source != producer) {
      return false;
    }
    producer = source;
  }
  if (input == nullptr || producer == nullptr || producer->IsRoot() ||
      !producer->IsLoopFusion() || producer->operand_count() != 1 ||
      producer->operand(0) != input_scale ||
      !producer->output_operand_aliasing().empty() ||
      producer->HasSideEffect() || producer->HasControlDependencies() ||
      producer->has_sharding() ||
      !producer->frontend_attributes().map().empty() ||
      !absl::c_all_of(producer->users(), [&](const HloInstruction* result) {
        return result->opcode() == HloOpcode::kGetTupleElement &&
               !result->IsRoot() && HasPlainSemantics(*result) &&
               result->user_count() == 1 && result->users().front() == fusion;
      })) {
    return false;
  }
  if (!SameRowProducerScheduling(*producer, backend)) {
    return false;
  }
  HloComputation* precompute = producer->fused_instructions_computation();
  HloInstruction* precompute_root = precompute->root_instruction();
  constexpr int64_t kMaxRowInstructions = 32;
  if (precompute_root->opcode() != HloOpcode::kTuple ||
      precompute->caller_instructions().size() != 1 ||
      precompute->instruction_count() > kMaxRowInstructions ||
      !absl::c_all_of(precompute->instructions(), [&](const HloInstruction* i) {
        return HasPlainSemantics(*i) &&
               (i == precompute_root || i->opcode() == HloOpcode::kParameter ||
                ((ShapeUtil::IsScalar(i->shape()) ||
                  HasShape(*i, i->shape().element_type(), {rows})) &&
                 (IsDequantizationOp(i) ||
                  ConstantUnsignedShift(i).has_value())));
      })) {
    return false;
  }

  HloInstruction* approx = nullptr;
  HloInstruction* grid_round = nullptr;
  HloInstruction* grid_mul = nullptr;
  const bool hoisted_grid =
      precompute_root->operand_count() == 3 &&
      Match(snapped,
            m::MultiplyAnyOrder(
                m::RoundNearestEven(
                    &grid_round,
                    m::MultiplyAnyOrder(&grid_mul, m::Op(&approx),
                                        BroadcastedScalar(2048))),
                BroadcastedScalar(1.0f / 2048)));
  if (hoisted_grid) {
    if (clamp->operand(1)->user_count() != 1 ||
        Int8Bound(clamp->operand(0)) != -127 ||
        Int8Bound(clamp->operand(2)) != 127 ||
        normalized->operand(0)->comparison_order() !=
            ComparisonOrder::kPartial ||
        snapped->user_count() != 1 || grid_round->user_count() != 1 ||
        grid_mul->user_count() != 1 || approx->user_count() != 1 ||
        !MatchesHoistedBf16RowDivide(approx, fusion, input, producer,
                                     precompute_root, rows)) {
      return false;
    }
  } else if (tiles_per_row > 2) {
    return false;
  }

  HloComputation::Builder builder("row_dequantization");
  auto* input_param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, input->shape(), "values"));
  const Shape packed_shape = ShapeUtil::MakeShape(U32, {rows / 2});
  auto* packed_param = builder.AddInstruction(
      HloInstruction::CreateParameter(1, packed_shape, "packed_scale"));
  auto* scale_param =
      UnpackRowScale(builder, packed_param, input_scale->shape(), rows);
  if (hoisted_grid) {
    absl::flat_hash_map<const HloInstruction*, HloInstruction*> values;
    for (HloInstruction* param : body->parameter_instructions()) {
      const auto* operand = fusion->operand(param->parameter_number());
      if (operand == input) {
        values.insert({param, input_param});
      }
      if (operand == input_scale) {
        values.insert({param, scale_param});
      }
    }
    values.insert({snapped, BuildBiasedBf16RowQuotient(builder, input_param,
                                                       scale_param, rows)});
    HloInstruction* result = CloneDequantizationResult(builder, *body, values);
    if (result == nullptr) {
      return false;
    }
    return ReplaceWithPackedRowFusion(fusion, input, input_scale, precompute,
                                      builder, PreserveBf16Nan(builder, result),
                                      packed_shape, backend, device, context);
  }
  absl::flat_hash_map<const HloInstruction*, HloInstruction*> values;
  auto clone = [&](const HloInstruction* instr) {
    std::vector<HloInstruction*> operands;
    for (const HloInstruction* operand : instr->operands()) {
      operands.push_back(values.at(operand));
    }
    if (auto shift = ConstantUnsignedShift(instr); shift.has_value()) {
      // XTile supports U32 division and multiplication; powers of two lower to shifts in LLVM.
      return builder.AddInstruction(HloInstruction::CreateBinary(
          instr->shape(),
          instr->opcode() == HloOpcode::kShiftLeft ? HloOpcode::kMultiply
                                                   : HloOpcode::kDivide,
          operands[0],
          BroadcastU32(builder, instr->shape(), uint32_t{1} << *shift)));
    }
    return builder.AddInstruction(
        instr->CloneWithNewOperands(instr->shape(), operands));
  };
  values.insert({precompute->parameter_instruction(0), scale_param});
  for (const HloInstruction* instr : precompute->MakeInstructionPostOrder()) {
    if (instr->opcode() != HloOpcode::kParameter && instr != precompute_root) {
      values.insert({instr, clone(instr)});
    }
  }
  for (const HloInstruction* instr : body->MakeInstructionPostOrder()) {
    if (instr->opcode() == HloOpcode::kParameter) {
      const auto* operand = fusion->operand(instr->parameter_number());
      HloInstruction* value =
          operand == input ? input_param
          : operand == input_scale
              ? scale_param
              : values.at(precompute_root->operand(operand->tuple_index()));
      values.insert({instr, value});
    } else {
      values.insert({instr, clone(instr)});
    }
  }
  return ReplaceWithPackedRowFusion(
      fusion, input, input_scale, precompute, builder,
      PreserveBf16Nan(builder, values.at(body->root_instruction())),
      packed_shape, backend, device, context);
}

}  // namespace xla::gpu::row_quantization
