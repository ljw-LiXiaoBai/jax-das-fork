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

#ifndef XLA_BACKENDS_GPU_TRANSFORMS_TRITON_ROW_QUANTIZATION_COMMON_H_
#define XLA_BACKENDS_GPU_TRANSFORMS_TRITON_ROW_QUANTIZATION_COMMON_H_

#include <cstdint>
#include <optional>

#include "absl/container/flat_hash_map.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/transforms/plain_instruction.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/pattern_matcher.h"
#include "xla/shape.h"
#include "xla/stream_executor/device_description.h"

namespace xla::gpu::row_quantization {
namespace m = ::xla::match;

using I = HloInstruction;
using ClonedInstructions = absl::flat_hash_map<const I*, I*>;

inline constexpr int64_t kIndexerRows = 4096;
inline constexpr int64_t kRmsScaleRows = 8192;
inline constexpr float kRotaryScaleFactor = 129.0f / 16384.0f;

inline float RotaryScaleFactor(PrimitiveType type) {
  return type == F32 ? 1.0f / 127.0f : kRotaryScaleFactor;
}

std::optional<double> Int8Bound(const HloInstruction* value);

bool SameRowProducerScheduling(const HloInstruction& producer,
                               const GpuBackendConfig& backend);

inline auto BroadcastedScalar(float value) {
  return m::AnyOf<HloInstruction>(
      m::Broadcast(m::ConstantScalar(value)),
      m::Broadcast(m::Convert(m::ConstantScalar(value))),
      m::Convert(m::Broadcast(m::ConstantScalar(value))));
}

inline auto BoundedRne(HloInstruction** clamp, HloInstruction** quotient) {
  return m::Clamp(clamp, m::Op(), m::RoundNearestEven(m::Op(quotient)),
                  m::Op());
}

inline auto NormalizedBoundedRne(HloInstruction** clamp,
                                 HloInstruction** compared,
                                 HloInstruction** quotient) {
  return m::Select(m::Gt(m::Abs(m::Op(compared)), BroadcastedScalar(0)),
                   BoundedRne(clamp, quotient), BroadcastedScalar(0));
}

bool SupportsTiling(const HloComputation& body,
                    const xtile::BlockLevelFusionConfig& config,
                    const se::DeviceDescription& device,
                    mlir::MLIRContext* context);

bool IsPlainFusion(const HloInstruction& fusion, bool allow_backend = false);

bool HasShape(const HloInstruction& hlo, PrimitiveType type,
              absl::Span<const int64_t> dimensions);

bool IsRowBroadcast(const HloInstruction& hlo);

bool IsColumnContiguousMatrix(const Shape& shape);

bool HasInt8ClampBounds(const HloInstruction& clamp);

bool IsScalarReducer(const HloComputation& reducer, HloOpcode opcode,
                     PrimitiveType type);

std::optional<GpuBackendConfig> TritonBlockConfig(const HloInstruction& fusion);

std::optional<GpuBackendConfig> RowDequantizationConfig(
    const HloInstruction& fusion, const se::DeviceDescription& device);

absl::StatusOr<bool> TryUseWideFp16Dequantization(
    HloInstruction* fusion, const GpuBackendConfig& backend,
    const se::DeviceDescription& device, mlir::MLIRContext* context);

absl::StatusOr<bool> TryInlineBf16DequantizationRows(
    HloInstruction* fusion, const GpuBackendConfig& backend,
    const se::DeviceDescription& device, mlir::MLIRContext* context);

bool IsRotaryScale(const HloInstruction& hlo);

absl::StatusOr<bool> TryFuseRotaryRowQuantization(
    I* quantizer, const se::DeviceDescription& device,
    mlir::MLIRContext* context);

absl::StatusOr<bool> TryFuseFp32RotaryIndexerQuantization(
    HloInstruction* scale, const se::DeviceDescription& device,
    mlir::MLIRContext* context);

absl::StatusOr<bool> TryFuseInverseRotaryQuantization(
    HloInstruction* scale, const se::DeviceDescription& device,
    mlir::MLIRContext* context, bool allow_low_precision_rewrite);

absl::StatusOr<bool> TryTuneRmsScale(HloInstruction* fusion,
                                     const se::DeviceDescription& device,
                                     mlir::MLIRContext* context);

absl::StatusOr<bool> TryFuseLowPrecisionRmsQuantization(
    I* scale, const se::DeviceDescription& device, mlir::MLIRContext* context);

absl::StatusOr<bool> TryFuseRowAbsmaxQuantization(
    HloComputation& parent, const se::DeviceDescription& device,
    mlir::MLIRContext* context);

absl::StatusOr<HloInstruction*> CreateTiledFusion(
    HloComputation& parent, HloComputation* body, const Shape& output,
    absl::Span<HloInstruction* const> operands, const GpuBackendConfig& backend,
    const se::DeviceDescription& device, mlir::MLIRContext* context,
    absl::string_view name = "", bool remove_unused_operands = false);

}  // namespace xla::gpu::row_quantization

#endif  // XLA_BACKENDS_GPU_TRANSFORMS_TRITON_ROW_QUANTIZATION_COMMON_H_
