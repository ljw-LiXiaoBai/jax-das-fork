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

#include "xla/backends/gpu/transforms/triton_row_quantization_common.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <utility>
#include <variant>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/codegen/tiling/symbolic_tile_analysis.h"
#include "xla/codegen/tiling/tiling_specification.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/codegen/xtile/tiling_from_block_parameters.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/service/gpu/model/triton_emitter_constraints.h"
#include "xla/service/pattern_matcher.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu::row_quantization {

bool SupportsTiling(const HloComputation& body,
                    const xtile::BlockLevelFusionConfig& config,
                    const se::DeviceDescription& device,
                    mlir::MLIRContext* context) {
  SymbolicTileAnalysisOrError analysis_or =
      SymbolicTileAnalysis::AnalyzeComputation(
          body, context, TritonEmitterConstraints::GetBuilder(device));
  const SymbolicTileAnalysis* analysis =
      std::get_if<SymbolicTileAnalysis>(&analysis_or);
  if (analysis == nullptr || analysis->real_root_index() != 0) {
    return false;
  }
  absl::StatusOr<Tiling> tiling = xtile::TilingFromAnnotatedFusion(
      *analysis,
      xtile::BlockLevelParameters::FromBlockLevelFusionConfig(config));
  if (!tiling.ok()) {
    return false;
  }
  absl::StatusOr<bool> eligible =
      analysis->ParametersSatisfyConstraints(*tiling);
  return eligible.ok() && *eligible;
}

bool IsPlainFusion(const HloInstruction& fusion, bool allow_backend) {
  const HloComputation* body = fusion.fused_instructions_computation();
  return HasPlainSemantics(fusion, allow_backend) &&
         fusion.output_operand_aliasing().empty() &&
         body->caller_instructions().size() == 1 && !fusion.HasSideEffect() &&
         absl::c_all_of(body->instructions(), [](const HloInstruction* instr) {
           return HasPlainSemantics(*instr);
         });
}

bool HasShape(const HloInstruction& hlo, PrimitiveType type,
              absl::Span<const int64_t> dimensions) {
  return hlo.shape().element_type() == type &&
         absl::c_equal(hlo.shape().dimensions(), dimensions) &&
         ShapeUtil::Equal(hlo.shape(), ShapeUtil::MakeShape(type, dimensions));
}

bool IsRowBroadcast(const HloInstruction& hlo) {
  return absl::c_equal(hlo.dimensions(), std::array<int64_t, 1>{0});
}

bool IsColumnContiguousMatrix(const Shape& shape) {
  return shape.is_static() && shape.dimensions().size() == 2 &&
         ShapeUtil::Equal(shape, ShapeUtil::MakeShape(shape.element_type(),
                                                      shape.dimensions()));
}

std::optional<double> Int8Bound(const HloInstruction* value) {
  const HloInstruction* constant = nullptr;
  if (!Match(value,
             m::AnyOf<const HloInstruction>(
                 m::Broadcast(m::ConstantScalar(&constant)),
                 m::Broadcast(m::Convert(m::ConstantScalar(&constant))),
                 m::Convert(m::Broadcast(m::ConstantScalar(&constant)))))) {
    return std::nullopt;
  }
  auto v = constant->literal().GetAsDouble({});
  if (!v.has_value() || *v < -128 || *v > 127 || std::trunc(*v) != *v) {
    return std::nullopt;
  }
  return v;
}

bool HasInt8ClampBounds(const HloInstruction& clamp) {
  auto lo = Int8Bound(clamp.operand(0));
  auto hi = Int8Bound(clamp.operand(2));
  return lo.has_value() && hi.has_value() && *lo <= *hi;
}

bool IsScalarReducer(const HloComputation& reducer, HloOpcode opcode,
                     PrimitiveType type) {
  const bool commutative =
      opcode == HloOpcode::kAdd || opcode == HloOpcode::kMaximum;
  const HloInstruction* root = reducer.root_instruction();
  const bool matched_operands =
      Match(root, m::Op()
                      .WithOpcode(opcode)
                      .WithOperand(0, m::Parameter(0))
                      .WithOperand(1, m::Parameter(1))) ||
      (commutative && Match(root, m::Op()
                                      .WithOpcode(opcode)
                                      .WithOperand(0, m::Parameter(1))
                                      .WithOperand(1, m::Parameter(0))));
  return reducer.instruction_count() == 3 && matched_operands &&
         absl::c_all_of(reducer.instructions(), [&](const HloInstruction* i) {
           return HasPlainSemantics(*i) && HasShape(*i, type, {});
         });
}

std::optional<GpuBackendConfig> TritonBlockConfig(
    const HloInstruction& fusion) {
  if (!fusion.IsCustomFusion() || !fusion.has_backend_config()) {
    return std::nullopt;
  }
  absl::StatusOr<GpuBackendConfig> parsed =
      fusion.backend_config<GpuBackendConfig>();
  if (!parsed.ok() ||
      parsed->fusion_backend_config().kind() != kTritonFusionKind ||
      !parsed->fusion_backend_config().has_block_level_fusion_config()) {
    return std::nullopt;
  }
  return std::move(*parsed);
}

absl::StatusOr<HloInstruction*> CreateTiledFusion(
    HloComputation& parent, HloComputation* body, const Shape& output,
    absl::Span<HloInstruction* const> operands, const GpuBackendConfig& backend,
    const se::DeviceDescription& device, mlir::MLIRContext* context,
    absl::string_view name, bool remove_unused_operands) {
  auto candidate = HloInstruction::CreateFusion(
      output, HloInstruction::FusionKind::kCustom, operands, body);
  ABSL_RETURN_IF_ERROR(candidate->set_backend_config(backend));
  HloInstruction* fusion =
      name.empty() ? parent.AddInstruction(std::move(candidate))
                   : parent.AddInstruction(std::move(candidate), name);
  if (SupportsTiling(
          *body, backend.fusion_backend_config().block_level_fusion_config(),
          device, context)) {
    return fusion;
  }
  if (remove_unused_operands) {
    ABSL_RETURN_IF_ERROR(parent.RemoveInstructionAndUnusedOperands(fusion));
  } else {
    ABSL_RETURN_IF_ERROR(parent.RemoveInstruction(fusion));
  }
  ABSL_RETURN_IF_ERROR(parent.parent()->RemoveEmbeddedComputation(body));
  return nullptr;
}

bool SameRowProducerScheduling(const HloInstruction& producer,
                               const GpuBackendConfig& consumer) {
  auto config = producer.backend_config<GpuBackendConfig>();
  return config.ok() &&
         config->backend_config_case() ==
             GpuBackendConfig::BACKEND_CONFIG_NOT_SET &&
         config->operation_queue_id() == consumer.operation_queue_id() &&
         config->device_type() == consumer.device_type() &&
         !config->force_earliest_schedule() &&
         config->reification_cost_size() == 0;
}

}  // namespace xla::gpu::row_quantization
