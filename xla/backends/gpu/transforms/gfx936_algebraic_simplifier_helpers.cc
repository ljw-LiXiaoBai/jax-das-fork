// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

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

#include "xla/backends/gpu/transforms/gfx936_algebraic_simplifier_helpers.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>

#include "absl/algorithm/container.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "xla/comparison_util.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/literal_util.h"
#include "xla/service/decision.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/cublas_cudnn.h"
#include "xla/service/gpu/rocm_optimization_profile.h"
#include "xla/service/pattern_matcher.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu::gfx936 {
namespace m = ::xla::match;

namespace {

Decision ShouldUseDirectDepthwise(const HloInstruction& result) {
  const HloInstruction& call = *result.operand(0);
  if (result.tuple_index() != 0 || call.opcode() != HloOpcode::kCustomCall ||
      call.custom_call_target() != kCudnnConvForwardCallTarget ||
      call.operand_count() != 2 || call.user_count() != 1 ||
      !call.shape().IsTuple() || call.shape().tuple_shapes().size() != 2 ||
      !ShapeUtil::Equal(call.shape().tuple_shapes(1),
                        ShapeUtil::MakeShape(U8, {0})) ||
      call.HasSideEffect() || !call.output_operand_aliasing().empty() ||
      call.HasControlDependencies() || result.HasControlDependencies() ||
      call.has_sharding() || result.has_sharding() ||
      !call.frontend_attributes().map().empty()) {
    return Decision::Forbid(
        "Expected a plain convolution result with unused scratch.");
  }
  const DebugOptions& options = call.GetModule()->config().debug_options();
  const PrecisionConfig& precision = call.precision_config();
  const auto config = call.backend_config<GpuBackendConfig>();
  if (!config.ok() || !config->has_cudnn_conv_backend_config() ||
      config->cudnn_conv_backend_config().conv_result_scale() != 1 ||
      config->cudnn_conv_backend_config().has_algorithm() ||
      config->cudnn_conv_backend_config().side_input_scale() != 0 ||
      config->cudnn_conv_backend_config().activation_mode() !=
          se::dnn::ActivationMode::kNone ||
      options.xla_gpu_force_conv_nhwc() || options.xla_gpu_force_conv_nchw() ||
      options.xla_gpu_ftz() ||
      precision.algorithm() != PrecisionConfig::ALG_UNSET ||
      absl::c_any_of(precision.operand_precision(), [](int value) {
        return value != PrecisionConfig::DEFAULT;
      })) {
    return Decision::Forbid(
        "Expected an untuned, default-precision convolution.");
  }
  const Shape& input = call.operand(0)->shape();
  const Shape& kernel = call.operand(1)->shape();
  const PrimitiveType type = input.element_type();
  if (type != BF16 && type != F16) {
    return Decision::Forbid("Direct depthwise requires BF16 or F16.");
  }
  // Compare physical layouts and accept only covered low-precision NCHW geometries.
  const Shape image = ShapeUtil::MakeShape(type, {16, 64, 56, 56});
  const Shape filter = ShapeUtil::MakeShape(type, {64, 1, 3, 3});
  if (!ShapeUtil::Equal(input, image) ||
      !ShapeUtil::Equal(result.shape(), image) ||
      !ShapeUtil::Equal(kernel, filter) || call.feature_group_count() != 64) {
    return Decision::Forbid(
        "Depthwise type, geometry, or layout outside the measured range.");
  }
  const ConvolutionDimensionNumbers& dims =
      call.convolution_dimension_numbers();
  constexpr std::array<int64_t, 2> kSpatial = {2, 3};
  if (dims.input_batch_dimension() != 0 ||
      dims.input_feature_dimension() != 1 ||
      dims.kernel_output_feature_dimension() != 0 ||
      dims.kernel_input_feature_dimension() != 1 ||
      dims.output_batch_dimension() != 0 ||
      dims.output_feature_dimension() != 1 ||
      !absl::c_equal(dims.input_spatial_dimensions(), kSpatial) ||
      !absl::c_equal(dims.kernel_spatial_dimensions(), kSpatial) ||
      !absl::c_equal(dims.output_spatial_dimensions(), kSpatial) ||
      call.window().dimensions_size() != 2 ||
      !absl::c_all_of(
          call.window().dimensions(), [](const WindowDimension& dim) {
            return dim.size() == 3 && dim.stride() == 1 &&
                   dim.padding_low() == 1 && dim.padding_high() == 1 &&
                   dim.base_dilation() == 1 && dim.window_dilation() == 1 &&
                   !dim.window_reversal();
          })) {
    return Decision::Forbid("Depthwise window or dimension numbers.");
  }
  return Decision::Allow();
}

std::unique_ptr<HloInstruction> CreateDirectDepthwiseFusion(
    HloInstruction* result, const HloInstruction& call) {
  HloComputation::Builder body("direct_depthwise");
  auto add = [&](std::unique_ptr<HloInstruction> instruction) {
    return body.AddInstruction(std::move(instruction));
  };
  const Shape& input_shape = call.operand(0)->shape();
  const Shape& filter_shape = call.operand(1)->shape();
  const int64_t batch = input_shape.dimensions(0);
  const int64_t channels = input_shape.dimensions(1);
  const int64_t height = input_shape.dimensions(2);
  const int64_t width = input_shape.dimensions(3);
  const Shape accumulator = ShapeUtil::ChangeElementType(result->shape(), F32);
  auto* image = add(HloInstruction::CreateParameter(0, input_shape, "image"));
  auto* filter =
      add(HloInstruction::CreateParameter(1, filter_shape, "filter"));
  image = add(HloInstruction::CreateConvert(accumulator, image));
  filter = add(HloInstruction::CreateConvert(
      ShapeUtil::ChangeElementType(filter_shape, F32), filter));
  auto* zero = add(HloInstruction::CreateConstant(LiteralUtil::Zero(F32)));
  PaddingConfig padding;
  for (int axis = 0; axis < 4; ++axis) {
    auto* dim = padding.add_dimensions();
    dim->set_edge_padding_low(axis >= 2 ? 1 : 0);
    dim->set_edge_padding_high(axis >= 2 ? 1 : 0);
  }
  auto* padded = add(HloInstruction::CreatePad(
      ShapeUtil::MakeShape(F32, {batch, channels, height + 2, width + 2}),
      image, zero, padding));
  const Shape tap_shape = ShapeUtil::MakeShape(F32, {channels, 1, 1, 1});
  const Shape channel_shape = ShapeUtil::MakeShape(F32, {channels});
  HloInstruction* sum = nullptr;
  for (int64_t y = 0; y < 3; ++y) {
    for (int64_t x = 0; x < 3; ++x) {
      auto* values = add(HloInstruction::CreateSlice(
          accumulator, padded, {0, 0, y, x},
          {batch, channels, height + y, width + x}, {1, 1, 1, 1}));
      auto* tap = add(HloInstruction::CreateSlice(
          tap_shape, filter, {0, 0, y, x}, {channels, 1, y + 1, x + 1},
          {1, 1, 1, 1}));
      auto* coefficients = add(HloInstruction::CreateBroadcast(
          accumulator, add(HloInstruction::CreateBitcast(channel_shape, tap)),
          {1}));
      auto* product = add(HloInstruction::CreateBinary(
          accumulator, HloOpcode::kMultiply, values, coefficients));
      sum = sum == nullptr ? product
                           : add(HloInstruction::CreateBinary(
                                 accumulator, HloOpcode::kAdd, sum, product));
    }
  }
  auto* output = add(HloInstruction::CreateConvert(result->shape(), sum));
  HloComputation* computation =
      result->GetModule()->AddEmbeddedComputation(body.Build(output));
  return HloInstruction::CreateFusion(
      result->shape(), HloInstruction::FusionKind::kLoop, call.operands(),
      computation, "direct_depthwise");
}

bool IsF16RoundTripShape(const Shape& shape, int64_t min_dimension) {
  return shape.element_type() == F16 && shape.is_static() &&
         shape.dimensions().size() == 2 &&
         shape.dimensions(0) >= min_dimension &&
         shape.dimensions(1) >= min_dimension && shape.has_layout() &&
         shape.layout().minor_to_major(0) == 1;
}

HloInstruction* HoistRoundedBf16RowDivide(HloInstruction* clamp) {
  HloInstruction* round = clamp->mutable_operand(1);
  HloInstruction* divide = nullptr;
  HloInstruction* values = nullptr;
  HloInstruction* input = nullptr;
  HloInstruction* divisor = nullptr;
  HloInstruction* broadcast = nullptr;
  HloInstruction* scale = nullptr;
  HloInstruction* input_scale = nullptr;
  if (!Match(round, m::RoundNearestEven(
                        m::Divide(&divide, m::Convert(&values, m::Op(&input)),
                                  m::Op(&divisor))))) {
    return clamp;
  }
  if (!Match(divisor, m::Broadcast(&broadcast,
                                   m::Convert(&scale, m::Op(&input_scale)))) &&
      !Match(divisor,
             m::Convert(m::Broadcast(&broadcast, m::Op(&input_scale))))) {
    return clamp;
  }
  const Shape& shape = divide->shape();
  const Shape scale_shape =
      ShapeUtil::ChangeElementType(input_scale->shape(), F32);
  if (shape.element_type() != F32 || !shape.is_static() ||
      shape.dimensions().size() != 2 || !shape.has_layout() ||
      shape.layout().minor_to_major(0) != 1 || shape.dimensions(1) < 2048 ||
      ShapeUtil::ElementsIn(shape) < (int64_t{1} << 24) ||
      input->shape().element_type() != BF16 ||
      input_scale->shape().element_type() != BF16 ||
      scale_shape.dimensions().size() != 1 ||
      broadcast->dimensions().size() != 1 || broadcast->dimensions(0) != 0 ||
      divide->user_count() != 1 || round->user_count() != 1 ||
      divide->HasControlDependencies() || round->HasControlDependencies() ||
      clamp->HasControlDependencies() || divide->has_backend_config() ||
      !divide->frontend_attributes().map().empty()) {
    return clamp;
  }

  HloComputation* computation = clamp->parent();
  if (scale == nullptr) {
    scale = computation->AddInstruction(
        HloInstruction::CreateConvert(scale_shape, input_scale));
  }
  auto splat = [&](const Shape& target, Literal literal) {
    HloInstruction* scalar = computation->AddInstruction(
        HloInstruction::CreateConstant(std::move(literal)));
    return computation->AddInstruction(
        HloInstruction::CreateBroadcast(target, scalar, {}));
  };
  auto binary = [&](HloOpcode opcode, HloInstruction* left,
                    HloInstruction* right) {
    return computation->AddInstruction(
        HloInstruction::CreateBinary(left->shape(), opcode, left, right));
  };
  auto broadcast_row = [&](HloInstruction* value) {
    return computation->AddInstruction(
        HloInstruction::CreateBroadcast(shape, value, {0}));
  };

  // Scale the divisor by a power of two into normal FP32 range, splitting the exponent to avoid subnormal factors.
  const Shape exponent_shape = ShapeUtil::ChangeElementType(scale_shape, U32);
  auto exponent_constant = [&](uint32_t value) {
    return splat(exponent_shape, LiteralUtil::CreateR0<uint32_t>(value));
  };
  HloInstruction* scale_bits = computation->AddInstruction(
      HloInstruction::CreateBitcastConvert(exponent_shape, scale));
  HloInstruction* shift = exponent_constant(23);
  HloInstruction* exponent = binary(
      HloOpcode::kAnd, binary(HloOpcode::kShiftRightLogical, scale_bits, shift),
      exponent_constant(255));
  HloInstruction* field_limit = exponent_constant(254);
  HloInstruction* safe_exponent =
      computation->AddInstruction(HloInstruction::CreateTernary(
          exponent_shape, HloOpcode::kClamp, exponent_constant(1), exponent,
          exponent_constant(253)));
  HloInstruction* factor_bits =
      binary(HloOpcode::kShiftLeft,
             binary(HloOpcode::kSubtract, field_limit, safe_exponent), shift);
  HloInstruction* factor = computation->AddInstruction(
      HloInstruction::CreateBitcastConvert(scale_shape, factor_bits));
  HloInstruction* large_exponent =
      computation->AddInstruction(HloInstruction::CreateCompare(
          ShapeUtil::ChangeElementType(exponent_shape, PRED), exponent,
          field_limit, ComparisonDirection::kGe));
  HloInstruction* ones = splat(scale_shape, LiteralUtil::CreateR0<float>(1));
  HloInstruction* correction =
      computation->AddInstruction(HloInstruction::CreateTernary(
          scale_shape, HloOpcode::kSelect, large_exponent,
          splat(scale_shape, LiteralUtil::CreateR0<float>(0.5f)), ones));
  HloInstruction* scaled_divisor =
      binary(HloOpcode::kMultiply, binary(HloOpcode::kMultiply, scale, factor),
             correction);
  HloInstruction* reciprocal = binary(HloOpcode::kDivide, ones, scaled_divisor);
  HloInstruction* scaled_values =
      binary(HloOpcode::kMultiply,
             binary(HloOpcode::kMultiply, values, broadcast_row(factor)),
             broadcast_row(correction));
  HloInstruction* quotient =
      binary(HloOpcode::kMultiply, scaled_values, broadcast_row(reciprocal));

  // Near clipped half-integers, round BF16 ratios on a 1/2048 grid to remove reciprocal tie errors without flipping sides.
  HloInstruction* grid =
      binary(HloOpcode::kMultiply, quotient,
             splat(shape, LiteralUtil::CreateR0<float>(2048)));
  HloInstruction* rounded_grid = computation->AddInstruction(
      HloInstruction::CreateUnary(shape, HloOpcode::kRoundNearestEven, grid));
  HloInstruction* snapped =
      binary(HloOpcode::kMultiply, rounded_grid,
             splat(shape, LiteralUtil::CreateR0<float>(1.0f / 2048)));
  HloInstruction* rounded = computation->AddInstruction(
      round->CloneWithNewOperands(shape, {snapped}));
  return computation->AddInstruction(clamp->CloneWithNewOperands(
      shape, {clamp->mutable_operand(0), rounded, clamp->mutable_operand(2)}));
}

absl::Status HoistQuantizedRowReciprocal(HloInstruction* convert,
                                         ReplaceInstruction replace) {
  HloInstruction* clamp = nullptr;
  HloInstruction* round = nullptr;
  HloInstruction* divide = nullptr;
  HloInstruction* values = nullptr;
  HloInstruction* broadcast = nullptr;
  HloInstruction* scale = nullptr;
  if (!Match(
          convert,
          m::Convert(m::Clamp(
              &clamp, m::Broadcast(m::ConstantScalar(-127)),
              m::RoundNearestEven(
                  &round, m::Divide(&divide, m::Op(&values),
                                    m::Broadcast(&broadcast, m::Op(&scale)))),
              m::Broadcast(m::ConstantScalar(127)))))) {
    return absl::OkStatus();
  }

  const Shape& shape = divide->shape();
  if (shape.element_type() != F16 || !shape.is_static() ||
      shape.dimensions().size() != 2 || shape.dimensions(0) == 0 ||
      shape.dimensions(1) < 128 || !shape.has_layout() ||
      shape.layout().minor_to_major(0) != 1 ||
      scale->shape().dimensions().size() != 1 ||
      broadcast->dimensions(0) != 0 || divide->user_count() != 1 ||
      round->user_count() != 1 || clamp->user_count() != 1 ||
      divide->HasControlDependencies() ||
      !divide->frontend_attributes().map().empty() ||
      divide->has_backend_config()) {
    return absl::OkStatus();
  }

  // Preserve F16 quotient rounding using FP32 precision; replace only RNE and saturated values, keeping other scale readers original.
  const Shape scale_f32 = ShapeUtil::ChangeElementType(scale->shape(), F32);
  const Shape values_f32 = ShapeUtil::ChangeElementType(shape, F32);
  HloInstruction* promoted_scale =
      divide->AddInstruction(HloInstruction::CreateConvert(scale_f32, scale));
  HloInstruction* one = divide->AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(1.0f)));
  HloInstruction* row_ones = divide->AddInstruction(
      HloInstruction::CreateBroadcast(scale_f32, one, {}));
  HloInstruction* reciprocal =
      divide->AddInstruction(HloInstruction::CreateBinary(
          scale_f32, HloOpcode::kDivide, row_ones, promoted_scale));
  HloInstruction* reciprocal_broadcast =
      divide->AddInstruction(HloInstruction::CreateBroadcast(
          values_f32, reciprocal, broadcast->dimensions()));
  HloInstruction* promoted_values =
      divide->AddInstruction(HloInstruction::CreateConvert(values_f32, values));
  HloInstruction* product = divide->AddInstruction(HloInstruction::CreateBinary(
      values_f32, HloOpcode::kMultiply, promoted_values, reciprocal_broadcast));
  return replace(divide, HloInstruction::CreateConvert(shape, product));
}

absl::StatusOr<bool> FoldBoundedS8RoundTrip(HloInstruction* convert,
                                            ReplaceInstruction replace) {
  HloInstruction* to_s8 = convert->mutable_operand(0);
  if (to_s8->shape().element_type() != S8 || to_s8->user_count() != 1 ||
      !convert->shape().is_static() || convert->HasControlDependencies() ||
      to_s8->HasControlDependencies() || to_s8->has_sharding() ||
      to_s8->has_backend_config() ||
      !to_s8->frontend_attributes().map().empty()) {
    return false;
  }

  HloInstruction* clamped = to_s8->mutable_operand(0);
  // Float normalization may keep BF16 narrowing: bounded integers are exact and preserve NaN and signed-zero semantics before S8.
  const bool narrows_to_bf16 = clamped->opcode() == HloOpcode::kConvert &&
                               clamped->shape().element_type() == BF16 &&
                               !clamped->HasControlDependencies() &&
                               !clamped->has_sharding() &&
                               !clamped->has_backend_config() &&
                               clamped->frontend_attributes().map().empty();
  if (narrows_to_bf16) {
    clamped = clamped->mutable_operand(0);
  }
  auto get_int8_bound = [](const HloInstruction* value) -> std::optional<double> {
    const HloInstruction* constant = nullptr;
    if (!Match(value,
               m::AnyOf<const HloInstruction>(
                   m::Broadcast(m::ConstantScalar(&constant)),
                   m::Broadcast(m::Convert(m::ConstantScalar(&constant))),
                   m::Convert(m::Broadcast(m::ConstantScalar(&constant)))))) {
      return std::nullopt;
    }
    const std::optional<double> v = constant->literal().GetAsDouble({});
    if (!v.has_value() || !std::isfinite(*v) || std::trunc(*v) != *v ||
        *v < -128.0 || *v > 127.0) {
      return std::nullopt;
    }
    return v;
  };
  auto is_plain = [](const HloInstruction& instr) {
    return !instr.HasControlDependencies() && !instr.has_sharding() &&
           !instr.has_backend_config() &&
           instr.frontend_attributes().map().empty();
  };
  std::optional<double> lo_bound;
  std::optional<double> hi_bound;
  bool is_sym_127_clamp = false;
  if (clamped->opcode() == HloOpcode::kClamp &&
      clamped->operand(1)->opcode() == HloOpcode::kRoundNearestEven) {
    lo_bound = get_int8_bound(clamped->operand(0));
    hi_bound = get_int8_bound(clamped->operand(2));
    is_sym_127_clamp = lo_bound == -127.0 && hi_bound == 127.0;
  } else if (clamped->opcode() == HloOpcode::kMinimum && is_plain(*clamped)) {
    for (int hi_idx = 0; hi_idx < 2; ++hi_idx) {
      std::optional<double> hi = get_int8_bound(clamped->operand(hi_idx));
      const HloInstruction* inner = clamped->operand(1 - hi_idx);
      if (!hi.has_value() || inner->opcode() != HloOpcode::kMaximum ||
          inner->user_count() != 1 || !is_plain(*inner)) {
        continue;
      }
      for (int lo_idx = 0; lo_idx < 2; ++lo_idx) {
        std::optional<double> lo = get_int8_bound(inner->operand(lo_idx));
        if (lo.has_value() && *lo <= *hi &&
            inner->operand(1 - lo_idx)->opcode() ==
                HloOpcode::kRoundNearestEven) {
          lo_bound = lo;
          hi_bound = hi;
          break;
        }
      }
      if (lo_bound.has_value()) {
        break;
      }
    }
  } else if (clamped->opcode() == HloOpcode::kMaximum && is_plain(*clamped)) {
    for (int lo_idx = 0; lo_idx < 2; ++lo_idx) {
      std::optional<double> lo = get_int8_bound(clamped->operand(lo_idx));
      const HloInstruction* inner = clamped->operand(1 - lo_idx);
      if (!lo.has_value() || inner->opcode() != HloOpcode::kMinimum ||
          inner->user_count() != 1 || !is_plain(*inner)) {
        continue;
      }
      for (int hi_idx = 0; hi_idx < 2; ++hi_idx) {
        std::optional<double> hi = get_int8_bound(inner->operand(hi_idx));
        if (hi.has_value() && *lo <= *hi &&
            inner->operand(1 - hi_idx)->opcode() ==
                HloOpcode::kRoundNearestEven) {
          lo_bound = lo;
          hi_bound = hi;
          break;
        }
      }
      if (lo_bound.has_value()) {
        break;
      }
    }
  }
  if (!lo_bound.has_value() || !hi_bound.has_value() || *lo_bound > *hi_bound ||
      !ShapeUtil::Equal(clamped->shape(), convert->shape())) {
    return false;
  }
  // Keep reciprocal and grid hoisting on the proven [-127,127] clamp path, not on [-128,127].
  if (is_sym_127_clamp && narrows_to_bf16 && clamped->user_count() == 1 &&
      to_s8->operand(0)->user_count() == 1) {
    clamped = HoistRoundedBf16RowDivide(clamped);
  } else if (is_sym_127_clamp && IsF16RoundTripShape(clamped->shape(), 8192) &&
             clamped->user_count() == 1 && !clamped->HasControlDependencies() &&
             !clamped->operand(1)->HasControlDependencies()) {
    // 4096-squared already benefits from round-trip removal; hoisting reciprocals needs larger sizes to offset dispatch.
    ABSL_RETURN_IF_ERROR(HoistQuantizedRowReciprocal(to_s8, replace));
  }

  // RNE and clamp leave integers representable in S8, or NaN.
  const Shape& shape = convert->shape();
  HloComputation* computation = convert->parent();
  HloInstruction* zero = computation->AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::Zero(shape.element_type())));
  HloInstruction* zeros = computation->AddInstruction(
      HloInstruction::CreateBroadcast(shape, zero, {}));
  HloInstruction* magnitude = computation->AddInstruction(
      HloInstruction::CreateUnary(shape, HloOpcode::kAbs, clamped));
  HloInstruction* ordered_nonzero =
      computation->AddInstruction(HloInstruction::CreateCompare(
          ShapeUtil::ChangeElementType(shape, PRED), magnitude, zeros,
          ComparisonDirection::kGt));
  ABSL_RETURN_IF_ERROR(replace(
      convert, HloInstruction::CreateTernary(shape, HloOpcode::kSelect,
                                             ordered_nonzero, clamped, zeros)));
  return true;
}

}  // namespace

std::unique_ptr<HloInstruction> TryCreateDirectDepthwiseFusion(
    HloInstruction* result, const se::GpuComputeCapability& capability) {
  if (GetRocmOptimizationProfile(capability)
          .policy.enable_l2_direct_depthwise_3x3 &&
      ShouldUseDirectDepthwise(*result).IsAllowed()) {
    return CreateDirectDepthwiseFusion(result, *result->operand(0));
  }
  return nullptr;
}

absl::StatusOr<bool> TryFoldBoundedS8RoundTrip(
    HloInstruction* convert, const se::GpuComputeCapability& capability,
    ReplaceInstruction replace) {
  if (!GetRocmOptimizationProfile(capability)
           .policy.enable_bounded_s8_roundtrip_fold) {
    return false;
  }
  const DebugOptions& options = convert->GetModule()->config().debug_options();
  if (options.xla_gpu_enable_fast_min_max() || options.xla_gpu_ftz() ||
      (convert->shape().element_type() != F32 &&
       !IsF16RoundTripShape(convert->shape(), 4096))) {
    return false;
  }
  return FoldBoundedS8RoundTrip(convert, replace);
}

}  // namespace xla::gpu::gfx936
