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
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/numeric/bits.h"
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

constexpr int64_t kRotaryTokens = 8192;
constexpr int64_t kRotaryHeads = 8;
constexpr int64_t kRotaryHalf = 64;
constexpr int64_t kRotaryWidth = 2 * kRotaryHalf;
bool IsRotaryScale(const HloInstruction& hlo) {
  const PrimitiveType type = hlo.shape().element_type();
  return hlo.IsLoopFusion() && hlo.operand_count() == 1 &&
         (type == BF16 || type == F16 || type == F32) &&
         HasShape(hlo, type, {kRotaryTokens, kRotaryHeads});
}

bool IsRotaryHalfSlice(const HloInstruction& slice, int64_t begin) {
  return absl::c_equal(slice.slice_starts(),
                       std::array<int64_t, 3>{0, 0, begin}) &&
         absl::c_equal(slice.slice_limits(),
                       std::array<int64_t, 3>{kRotaryTokens, kRotaryHeads,
                                              begin + kRotaryHalf}) &&
         absl::c_equal(slice.slice_strides(), std::array<int64_t, 3>{1, 1, 1});
}

auto RotaryCoefficient(HloInstruction** broadcast, int64_t parameter) {
  return m::Broadcast(broadcast,
                      m::Convert(m::Bitcast(m::Parameter(parameter)))
                          .WithShape(F32, {kRotaryTokens, kRotaryWidth}));
}

bool MatchInverseRotation(HloInstruction* rotation) {
  HloInstruction* cosine = nullptr;
  HloInstruction* sine = nullptr;
  HloInstruction* paired = nullptr;
  if (!Match(rotation,
             m::Subtract(m::MultiplyAnyOrder(m::Convert(m::Parameter(0)),
                                             RotaryCoefficient(&cosine, 1)),
                         m::MultiplyAnyOrder(m::Convert(m::Op(&paired)),
                                             RotaryCoefficient(&sine, 2)))) ||
      !HasShape(*rotation, F32, {kRotaryTokens, kRotaryHeads, kRotaryWidth}) ||
      !absl::c_equal(cosine->dimensions(), std::array<int64_t, 2>{0, 2}) ||
      !absl::c_equal(sine->dimensions(), std::array<int64_t, 2>{0, 2})) {
    return false;
  }
  HloInstruction* high = nullptr;
  HloInstruction* low = nullptr;
  auto high_as_f32 =
      m::Convert(m::Slice(&high, m::Parameter(0)))
          .WithShape(F32, {kRotaryTokens, kRotaryHeads, kRotaryHalf});
  auto negative =
      m::Convert(m::Negate(high_as_f32))
          .WithShape(BF16, {kRotaryTokens, kRotaryHeads, kRotaryHalf});
  return Match(paired,
               m::Concatenate(negative, m::Slice(&low, m::Parameter(0)))) &&
         paired->operand_count() == 2 && paired->concatenate_dimension() == 2 &&
         IsRotaryHalfSlice(*high, kRotaryHalf) && IsRotaryHalfSlice(*low, 0);
}

bool SameRotation(const HloInstruction* left, const HloInstruction* right,
                  const HloInstruction& left_fusion,
                  const HloInstruction& right_fusion, int depth = 12) {
  if (depth == 0) {
    return false;
  }
  if (left->opcode() == HloOpcode::kParameter &&
      right->opcode() == HloOpcode::kParameter) {
    return ShapeUtil::Equal(left->shape(), right->shape()) &&
           left_fusion.operand(left->parameter_number()) ==
               right_fusion.operand(right->parameter_number());
  }
  return left->Identical(
      *right, [&](const HloInstruction* lhs, const HloInstruction* rhs) {
        return SameRotation(lhs, rhs, left_fusion, right_fusion, depth - 1);
      });
}

HloComputation* MatchRotaryReduction(HloInstruction& reduction,
                                     const HloInstruction& quantization,
                                     const HloInstruction* quant_values,
                                     PrimitiveType type) {
  HloInstruction* max = reduction.fused_expression_root();
  HloInstruction* reduce_values = nullptr;
  auto negative_infinity =
      m::ConstantScalar(-std::numeric_limits<float>::infinity());
  if (!Match(max, m::Reduce(
                      m::Abs(m::Op(&reduce_values)),
                      m::AnyOf<HloInstruction>(
                          negative_infinity, m::Convert(negative_infinity)))) ||
      !absl::c_equal(max->dimensions(), std::array<int64_t, 1>{2}) ||
      !SameRotation(quant_values, reduce_values, quantization, reduction)) {
    return nullptr;
  }
  HloComputation* reducer = max->to_apply();
  return IsScalarReducer(*reducer, HloOpcode::kMaximum, type) ? reducer
                                                              : nullptr;
}

HloComputation* MatchBf16RotaryQuantizer(HloInstruction& scale,
                                         HloInstruction& reduction,
                                         HloInstruction& quantization) {
  if (!quantization.IsInputFusion() || quantization.operand_count() != 4 ||
      quantization.operand(3) != &reduction || reduction.operand_count() != 3 ||
      !absl::c_equal(
          reduction.operands(),
          absl::MakeConstSpan(quantization.operands()).subspan(0, 3)) ||
      !HasShape(quantization, S8,
                {kRotaryTokens, kRotaryHeads, kRotaryWidth}) ||
      !HasShape(reduction, F32, {kRotaryTokens, kRotaryHeads}) ||
      !HasShape(*quantization.operand(0), BF16,
                {kRotaryTokens, kRotaryHeads, kRotaryWidth}) ||
      !HasShape(*quantization.operand(1), BF16,
                {kRotaryTokens, 1, kRotaryWidth}) ||
      !HasShape(*quantization.operand(2), BF16,
                {kRotaryTokens, 1, kRotaryWidth}) ||
      !IsPlainFusion(scale) || !IsPlainFusion(reduction) ||
      !IsPlainFusion(quantization)) {
    return nullptr;
  }

  HloInstruction* quant_values = nullptr;
  HloInstruction* divisor = nullptr;
  auto original_scale =
      m::MultiplyAnyOrder(m::Parameter(3), BroadcastedScalar(kRotaryScaleFactor))
          .WithShape(F32, {kRotaryTokens, kRotaryHeads});
  auto quotient =
      m::Divide(m::Op(&quant_values), m::Broadcast(&divisor, original_scale))
          .WithShape(F32, {kRotaryTokens, kRotaryHeads, kRotaryWidth});
  auto rounded = m::RoundNearestEven(quotient);
  auto clamp =
      m::Clamp(BroadcastedScalar(-127), rounded, BroadcastedScalar(127));
  if (!Match(quantization.fused_expression_root(),
             m::Convert(m::Convert(clamp).WithShape(
                 BF16, {kRotaryTokens, kRotaryHeads, kRotaryWidth}))) ||
      !absl::c_equal(divisor->dimensions(), std::array<int64_t, 2>{0, 1}) ||
      !MatchInverseRotation(quant_values) ||
      !Match(scale.fused_expression_root(),
             m::Convert(m::MultiplyAnyOrder(m::Parameter(0),
                                    BroadcastedScalar(kRotaryScaleFactor))))) {
    return nullptr;
  }

  return MatchRotaryReduction(reduction, quantization, quant_values, F32);
}

HloComputation* MatchDirectRotaryQuantizer(
    HloInstruction& scale, HloInstruction& reduction,
    HloInstruction& quantization, const HloInstruction& scale_input,
    std::array<HloInstruction*, 3>& inputs) {
  const PrimitiveType type = scale.shape().element_type();
  if (quantization.operand_count() != 4 || reduction.operand_count() != 3 ||
      !HasShape(reduction, type, {kRotaryTokens, kRotaryHeads}) ||
      !IsPlainFusion(scale) || !IsPlainFusion(reduction) ||
      !IsPlainFusion(quantization) ||
      !Match(scale.fused_expression_root(),
             m::MultiplyAnyOrder(m::Parameter(0),
                         BroadcastedScalar(RotaryScaleFactor(type))))) {
    return nullptr;
  }
  HloInstruction* values = nullptr;
  HloInstruction* divisor = nullptr;
  HloInstruction* scale_value = nullptr;
  if (!Match(
          quantization.fused_expression_root(),
          m::Convert(m::Clamp(
              BroadcastedScalar(-127),
              m::RoundNearestEven(m::Divide(
                  m::Op(&values), m::Broadcast(&divisor, m::Op(&scale_value)))),
              BroadcastedScalar(127)))) ||
      !absl::c_equal(divisor->dimensions(), std::array<int64_t, 2>{0, 1}) ||
      !HasShape(*values, type, {kRotaryTokens, kRotaryHeads, kRotaryWidth})) {
    return nullptr;
  }
  const auto scale_parameter =
      m::Parameter(quantization.operand_index(&scale_input));
  if (&scale_input == &reduction) {
    // Default fusion may inline scale multiplication into quantization; keep it equal to the returned scale.
    if (!Match(scale_value,
               m::MultiplyAnyOrder(scale_parameter,
                           BroadcastedScalar(RotaryScaleFactor(type)))) ||
        !HasShape(*scale_value, type, {kRotaryTokens, kRotaryHeads})) {
      return nullptr;
    }
  } else if (!Match(scale_value, scale_parameter)) {
    return nullptr;
  }

  HloInstruction* keys = nullptr;
  HloInstruction* cos = nullptr;
  HloInstruction* sin = nullptr;
  HloInstruction* cos_parameter = nullptr;
  HloInstruction* sin_parameter = nullptr;
  HloInstruction* paired = nullptr;
  auto parameter = [](HloInstruction** result) {
    return m::Op(result).WithOpcode(HloOpcode::kParameter);
  };
  auto coefficient = [&](HloInstruction** broadcast, HloInstruction** value) {
    return m::Broadcast(broadcast, m::Bitcast(parameter(value)));
  };
  if (!Match(values,
             m::Subtract(
                 m::MultiplyAnyOrder(parameter(&keys),
                                     coefficient(&cos, &cos_parameter)),
                 m::MultiplyAnyOrder(m::Op(&paired),
                                     coefficient(&sin, &sin_parameter))))) {
    return nullptr;
  }
  const int64_t key_number = keys->parameter_number();
  HloInstruction* high = nullptr;
  HloInstruction* low = nullptr;
  if (!Match(paired, m::Concatenate(
                         m::Negate(m::Slice(&high, m::Parameter(key_number))),
                         m::Slice(&low, m::Parameter(key_number)))) ||
      paired->operand_count() != 2 || paired->concatenate_dimension() != 2 ||
      !IsRotaryHalfSlice(*high, kRotaryHalf) || !IsRotaryHalfSlice(*low, 0) ||
      !absl::c_equal(cos->dimensions(), std::array<int64_t, 2>{0, 2}) ||
      !absl::c_equal(sin->dimensions(), std::array<int64_t, 2>{0, 2}) ||
      !HasShape(*cos->operand(0), type, {kRotaryTokens, kRotaryWidth}) ||
      !HasShape(*sin->operand(0), type, {kRotaryTokens, kRotaryWidth})) {
    return nullptr;
  }

  inputs = {quantization.mutable_operand(key_number),
            quantization.mutable_operand(cos_parameter->parameter_number()),
            quantization.mutable_operand(sin_parameter->parameter_number())};
  if (!HasShape(*inputs[0], type,
                {kRotaryTokens, kRotaryHeads, kRotaryWidth}) ||
      !HasShape(*inputs[1], type, {kRotaryTokens, 1, kRotaryWidth}) ||
      !HasShape(*inputs[2], type, {kRotaryTokens, 1, kRotaryWidth})) {
    return nullptr;
  }
  return MatchRotaryReduction(reduction, quantization, values, type);
}

std::unique_ptr<HloComputation> BuildRotaryQuantizer(HloComputation* reducer,
                                                     PrimitiveType type,
                                                     bool use_f32_reciprocal) {
  const PrimitiveType arithmetic = type == BF16 ? F32 : type;
  const Shape keys =
      ShapeUtil::MakeShape(type, {kRotaryTokens, kRotaryHeads, 2, kRotaryHalf});
  const Shape coefficient =
      ShapeUtil::MakeShape(type, {kRotaryTokens, 2, kRotaryHalf});
  const Shape half =
      ShapeUtil::MakeShape(type, {kRotaryTokens, kRotaryHeads, kRotaryHalf});
  const Shape rows =
      ShapeUtil::MakeShape(arithmetic, {kRotaryTokens, kRotaryHeads});
  HloComputation::Builder b("inverse_rotary_row_quantization");
  auto promote = [&](HloInstruction* operand, PrimitiveType type) {
    if (operand->shape().element_type() == type) {
      return operand;
    }
    return b.AddInstruction(I::CreateConvert(
        ShapeUtil::ChangeElementType(operand->shape(), type), operand));
  };
  auto bc = [&](HloInstruction* operand, const Shape& shape,
                absl::Span<const int64_t> dimensions) {
    return b.AddInstruction(I::CreateBroadcast(
        ShapeUtil::ChangeElementType(shape, operand->shape().element_type()),
        operand, dimensions));
  };
  auto scalar = [&](Literal literal) {
    return b.AddInstruction(I::CreateConstant(std::move(literal)));
  };
  auto unary = [&](HloOpcode opcode, HloInstruction* value) {
    return b.AddInstruction(I::CreateUnary(value->shape(), opcode, value));
  };
  auto binary = [&](HloOpcode opcode, HloInstruction* left,
                    HloInstruction* right) {
    return b.AddInstruction(
        I::CreateBinary(left->shape(), opcode, left, right));
  };
  auto compare = [&](HloInstruction* left, HloInstruction* right,
                     ComparisonDirection direction) {
    return b.AddInstruction(
        I::CreateCompare(ShapeUtil::ChangeElementType(left->shape(), PRED),
                         left, right, direction));
  };
  auto select = [&](HloInstruction* predicate, HloInstruction* yes,
                    HloInstruction* no) {
    return b.AddInstruction(
        I::CreateTernary(yes->shape(), HloOpcode::kSelect, predicate, yes, no));
  };

  HloInstruction* k = b.AddInstruction(I::CreateParameter(0, keys, "keys"));
  HloInstruction* cos =
      b.AddInstruction(I::CreateParameter(1, coefficient, "cos"));
  HloInstruction* sin =
      b.AddInstruction(I::CreateParameter(2, coefficient, "sin"));
  const Shape slice_shape =
      ShapeUtil::MakeShape(type, {kRotaryTokens, kRotaryHeads, 1, kRotaryHalf});
  auto slice_half = [&](int64_t index) {
    auto* slice = b.AddInstruction(I::CreateSlice(
        slice_shape, k, {0, 0, index, 0},
        {kRotaryTokens, kRotaryHeads, index + 1, kRotaryHalf}, {1, 1, 1, 1}));
    return b.AddInstruction(I::CreateBitcast(half, slice));
  };
  HloInstruction* low = slice_half(0);
  HloInstruction* high = slice_half(1);
  HloInstruction* negative =
      promote(unary(HloOpcode::kNegate, promote(high, arithmetic)), type);
  const Shape axis = ShapeUtil::MakeShape(S32, {2});
  HloInstruction* pair = b.AddInstruction(I::CreateIota(axis, 0));
  HloInstruction* first =
      compare(pair, bc(scalar(LiteralUtil::CreateR0<int32_t>(0)), axis, {}),
              ComparisonDirection::kEq);
  // Keep the half-axis explicit so every static slice of the reduction tile has affine indexing.
  HloInstruction* rotated =
      select(bc(first, keys, {2}), bc(negative, keys, {0, 1, 3}),
             bc(low, keys, {0, 1, 3}));
  HloInstruction* kc = binary(HloOpcode::kMultiply, promote(k, arithmetic),
                              bc(promote(cos, arithmetic), keys, {0, 2, 3}));
  HloInstruction* rs =
      binary(HloOpcode::kMultiply, promote(rotated, arithmetic),
             bc(promote(sin, arithmetic), keys, {0, 2, 3}));
  HloInstruction* values = binary(HloOpcode::kSubtract, kc, rs);
  HloInstruction* init = scalar(LiteralUtil::CreateR0(
      arithmetic, -std::numeric_limits<float>::infinity()));
  HloInstruction* half_max = b.AddInstruction(I::CreateReduce(
      ShapeUtil::MakeShape(arithmetic, {kRotaryTokens, kRotaryHeads, 2}),
      unary(HloOpcode::kAbs, values), init, {3}, reducer));
  HloInstruction* maximum =
      b.AddInstruction(I::CreateReduce(rows, half_max, init, {2}, reducer));
  HloInstruction* scale = binary(
      HloOpcode::kMultiply, maximum,
      bc(scalar(LiteralUtil::CreateR0(arithmetic, RotaryScaleFactor(type))),
         rows, {}));

  HloInstruction* quotient = nullptr;
  if (type == BF16) {
    // Preserve the original FP32 quotient boundary of the BF16 path.
    HloInstruction* reciprocal =
        binary(HloOpcode::kDivide,
               bc(scalar(LiteralUtil::CreateR0<double>(1)), rows, {}),
               promote(scale, F64));
    quotient = promote(binary(HloOpcode::kMultiply, promote(values, F64),
                              bc(reciprocal, keys, {0, 1})),
                       F32);
  } else if (use_f32_reciprocal) {
    HloInstruction* reciprocal =
        binary(HloOpcode::kDivide,
               bc(scalar(LiteralUtil::CreateR0<float>(1)), rows, {}),
               promote(scale, F32));
    quotient = promote(binary(HloOpcode::kMultiply, promote(values, F32),
                              bc(reciprocal, keys, {0, 1})),
                       F16);
  } else {
    quotient = binary(HloOpcode::kDivide, values, bc(scale, keys, {0, 1}));
  }
  HloInstruction* rounded = unary(HloOpcode::kRoundNearestEven, quotient);
  HloInstruction* bound_lo =
      bc(scalar(LiteralUtil::CreateR0(arithmetic, -127.0f)), keys, {});
  HloInstruction* bound_hi =
      bc(scalar(LiteralUtil::CreateR0(arithmetic, 127.0f)), keys, {});
  HloInstruction* clamped = b.AddInstruction(I::CreateTernary(
      rounded->shape(), HloOpcode::kClamp, bound_lo, rounded, bound_hi));
  HloInstruction* q = promote(promote(clamped, type), S8);
  if (type != BF16) {
    return b.Build(b.AddInstruction(I::CreateTuple({q, scale})));
  }

  // Standalone absmax/scale returns canonical BF16 NaN; direct Triton narrowing may emit 0x7fff, so NaN scale yields zero rows.
  HloInstruction* returned_scale =
      select(compare(scale, scale, ComparisonDirection::kNe),
             bc(scalar(LiteralUtil::CreateR0<bfloat16>(
                    std::numeric_limits<bfloat16>::quiet_NaN())),
                rows, {}),
             promote(scale, BF16));
  HloInstruction* nan_rows =
      bc(compare(returned_scale, returned_scale, ComparisonDirection::kNe),
         keys, {0, 1});
  HloInstruction* output = select(
      nan_rows, bc(scalar(LiteralUtil::CreateR0<int8_t>(0)), keys, {}), q);
  return b.Build(b.AddInstruction(I::CreateTuple({output, returned_scale})));
}

absl::StatusOr<bool> TryFuseInverseRotaryQuantization(
    HloInstruction* scale, const se::DeviceDescription& device,
    mlir::MLIRContext* context, bool allow_low_precision_rewrite) {
  const PrimitiveType type = scale->shape().element_type();
  HloInstruction* reduction = scale->mutable_operand(0);
  if (!reduction->IsInputFusion() ||
      reduction == reduction->parent()->root_instruction() ||
      device.threads_per_block_limit() < 256) {
    return false;
  }
  HloInstruction* quantization = nullptr;
  HloComputation* reducer = nullptr;
  std::array<HloInstruction*, 3> inputs;
  if (type == BF16) {
    if (reduction->user_count() != 2) {
      return false;
    }
    quantization =
        reduction->users()[reduction->users().front() == scale ? 1 : 0];
    reducer = MatchBf16RotaryQuantizer(*scale, *reduction, *quantization);
    if (reducer != nullptr) {
      for (int i = 0; i < inputs.size(); ++i) {
        inputs[i] = quantization->mutable_operand(i);
      }
    }
  } else {
    // Quantization reads a separately generated scale or computes it inline from the same absmax.
    const bool inlined_scale = reduction->user_count() == 2;
    if (!inlined_scale &&
        (reduction->user_count() != 1 || scale->user_count() < 2)) {
      return false;
    }
    HloInstruction* scale_input = inlined_scale ? reduction : scale;
    for (HloInstruction* user : scale_input->users()) {
      if (user->IsInputFusion() &&
          HasShape(*user, S8, {kRotaryTokens, kRotaryHeads, kRotaryWidth})) {
        if (quantization != nullptr) {
          return false;
        }
        quantization = user;
      }
    }
    if (quantization != nullptr) {
      reducer = MatchDirectRotaryQuantizer(*scale, *reduction, *quantization,
                                           *scale_input, inputs);
    }
  }
  if (reducer == nullptr) {
    return false;
  }

  GpuBackendConfig backend;
  auto* config = backend.mutable_fusion_backend_config();
  config->set_kind(kTritonFusionKind);
  config->set_allow_gfx936_triton_mof(true);
  config->set_lower_bounded_f16_to_s8(type != F32);
  auto* block = config->mutable_block_level_fusion_config();
  block->set_num_warps(4);
  block->set_num_ctas(1);
  block->set_num_stages(1);
  const int64_t token_tile = type == F32 ? 1 : 2;
  auto* quant_tile = block->add_output_tiles();
  quant_tile->add_sizes(token_tile);
  quant_tile->add_sizes(kRotaryHeads);
  quant_tile->add_sizes(2);
  quant_tile->add_sizes(kRotaryHalf);
  auto* scale_tile = block->add_output_tiles();
  scale_tile->add_sizes(token_tile);
  scale_tile->add_sizes(kRotaryHeads);

  HloComputation* parent = scale->parent();
  HloModule* module = parent->parent();
  const HloInstruction* root = parent->root_instruction();
  const bool use_f32_reciprocal =
      type == F16 && allow_low_precision_rewrite && !parent->HasSideEffect() &&
      root->opcode() == HloOpcode::kTuple && root->operand_count() == 2 &&
      root->operand(0) == quantization && !root->HasControlDependencies() &&
      absl::c_all_of(scale->users(), [&](const HloInstruction* user) {
        if (user == quantization) {
          return true;
        }
        if (user == root) {
          return root->operand(1) == scale;
        }
        return user == root->operand(1) &&
               user->opcode() == HloOpcode::kBitcast &&
               HasShape(*user, F16, {kRotaryTokens, kRotaryHeads, 1}) &&
               HasPlainSemantics(*user) && user->user_count() == 1;
      });
  HloComputation* body = module->AddEmbeddedComputation(
      BuildRotaryQuantizer(reducer, type, use_f32_reciprocal));
  std::array<HloInstruction*, 3> arguments;
  for (int i = 0; i < 3; ++i) {
    arguments[i] = parent->AddInstruction(HloInstruction::CreateBitcast(
        body->parameter_instruction(i)->shape(), inputs[i]));
  }
  const Shape& shape = body->root_instruction()->shape();
  ABSL_ASSIGN_OR_RETURN(HloInstruction * fusion,
                        CreateTiledFusion(*parent, body, shape, arguments,
                                          backend, device, context, "", true));
  if (fusion == nullptr) {
    return false;
  }
  fusion->set_metadata(quantization->metadata());
  HloInstruction* q = parent->AddInstruction(
      HloInstruction::CreateGetTupleElement(shape.tuple_shapes(0), fusion, 0));
  HloInstruction* scales = parent->AddInstruction(
      HloInstruction::CreateGetTupleElement(shape.tuple_shapes(1), fusion, 1));
  HloComputation* old_q = quantization->fused_instructions_computation();
  HloComputation* old_scale = scale->fused_instructions_computation();
  HloComputation* old_max = reduction->fused_instructions_computation();
  ABSL_RETURN_IF_ERROR(parent->ReplaceWithNewInstruction(
      quantization, HloInstruction::CreateBitcast(quantization->shape(), q)));
  ABSL_RETURN_IF_ERROR(parent->ReplaceInstruction(scale, scales));
  ABSL_RETURN_IF_ERROR(module->RemoveEmbeddedComputation(old_q));
  ABSL_RETURN_IF_ERROR(module->RemoveEmbeddedComputation(old_scale));
  ABSL_RETURN_IF_ERROR(module->RemoveEmbeddedComputation(old_max));
  return true;
}

bool IsPlainIndexerFusion(const HloInstruction& fusion) {
  return IsPlainFusion(fusion) &&
         absl::c_all_of(fusion.fused_instructions_computation()->instructions(),
                        [](const HloInstruction* i) {
                          const Shape& shape = i->shape();
                          return shape.IsArray() && shape.is_static() &&
                                 ShapeUtil::Equal(
                                     shape,
                                     ShapeUtil::MakeShape(shape.element_type(),
                                                          shape.dimensions()));
                        });
}

bool IsIndexerHalfSlice(const HloInstruction& slice, int64_t start) {
  return HasShape(slice, F32, {kIndexerRows, 1, kRotaryHalf}) &&
         absl::c_equal(slice.slice_starts(),
                       std::array<int64_t, 3>{0, 0, start}) &&
         absl::c_equal(
             slice.slice_limits(),
             std::array<int64_t, 3>{kIndexerRows, 1, start + kRotaryHalf}) &&
         absl::c_equal(slice.slice_strides(), std::array<int64_t, 3>{1, 1, 1});
}

auto IndexerScale(HloInstruction** parameter, HloInstruction** factor) {
  return m::MultiplyAnyOrder(m::Bitcast(m::Parameter(parameter)),
                     m::Broadcast(m::Constant(factor)));
}

HloInstruction* MatchIndexerQuantizer(const HloInstruction& scale,
                                      HloInstruction& reduction,
                                      const HloInstruction& quantization,
                                      std::array<HloInstruction*, 3>& inputs) {
  if (!quantization.IsInputFusion() || quantization.operand_count() != 4 ||
      !HasShape(quantization, S8, {kIndexerRows, 1, kRotaryWidth}) ||
      !IsPlainIndexerFusion(quantization)) {
    return nullptr;
  }
  HloInstruction *scale_input = nullptr, *scale_factor = nullptr;
  if (!Match(scale.fused_expression_root(),
             IndexerScale(&scale_input, &scale_factor))) {
    return nullptr;
  }

  HloInstruction *values = nullptr, *divisor = nullptr;
  HloInstruction *q_input = nullptr, *q_factor = nullptr;
  if (!Match(quantization.fused_expression_root(),
             m::Convert(m::Clamp(
                 m::Broadcast(m::ConstantScalar(-127.0f)),
                 m::RoundNearestEven(m::Divide(
                     m::Op(&values),
                     m::Broadcast(&divisor, m::Bitcast(IndexerScale(
                                                &q_input, &q_factor))))),
                 m::Broadcast(m::ConstantScalar(127.0f))))) ||
      !IsRowBroadcast(*divisor) || !HasShape(*scale_factor, F32, {}) ||
      !HasShape(*q_factor, F32, {}) ||
      !HasShape(*divisor->operand(0), F32, {kIndexerRows}) ||
      !HasShape(*divisor->operand(0)->operand(0), F32, {kIndexerRows, 1}) ||
      quantization.operand(q_input->parameter_number()) != &reduction ||
      !HasShape(*q_input, F32, {kIndexerRows}) ||
      !HasShape(*scale_input, F32, {kIndexerRows})) {
    return nullptr;
  }
  constexpr float kScaleFactor = 1.0f / 127.0f;
  const float public_factor = scale_factor->literal().GetFirstElement<float>();
  const float quant_factor = q_factor->literal().GetFirstElement<float>();
  if (std::memcmp(&public_factor, &kScaleFactor, sizeof(float)) != 0 ||
      std::memcmp(&public_factor, &quant_factor, sizeof(float)) != 0) {
    return nullptr;
  }

  HloInstruction *keys = nullptr, *cos = nullptr, *sin = nullptr;
  HloInstruction *pair = nullptr, *high = nullptr, *low = nullptr;
  if (!Match(values,
             m::AddAnyOrder(
                 m::Multiply(m::Parameter(&keys), m::Parameter(&cos)),
                 m::MultiplyAnyOrder(
                     m::Concatenate(
                         &pair, m::Negate(m::Slice(&high, m::Parameter())),
                         m::Slice(&low, m::Parameter())),
                     m::Parameter(&sin)))) ||
      pair->concatenate_dimension() != 2 || high->operand(0) != keys ||
      low->operand(0) != keys || !IsIndexerHalfSlice(*high, kRotaryHalf) ||
      !IsIndexerHalfSlice(*low, 0)) {
    return nullptr;
  }
  inputs = {quantization.operands()[sin->parameter_number()],
            quantization.operands()[keys->parameter_number()],
            quantization.operands()[cos->parameter_number()]};
  if (!absl::c_all_of(inputs, [](const HloInstruction* input) {
        return HasShape(*input, F32, {kIndexerRows, 1, kRotaryWidth});
      })) {
    return nullptr;
  }

  HloInstruction* max = reduction.fused_expression_root();
  HloInstruction* reduce_values = nullptr;
  if (!Match(max, m::Reduce(m::Bitcast(m::Abs(m::Op(&reduce_values))),
                            m::ConstantScalar(
                                -std::numeric_limits<float>::infinity()))) ||
      !HasShape(*max->operand(0), F32, {kIndexerRows, kRotaryWidth}) ||
      !absl::c_equal(max->dimensions(), std::array<int64_t, 1>{1}) ||
      !SameRotation(values, reduce_values, quantization, reduction) ||
      !IsScalarReducer(*max->to_apply(), HloOpcode::kMaximum, F32)) {
    return nullptr;
  }
  return max;
}

std::unique_ptr<HloComputation> BuildIndexerQuantizer(
    const std::array<HloInstruction*, 3>& inputs, HloInstruction& max) {
  HloComputation::Builder b("rotary_indexer_quantization");
  const Shape half = ShapeUtil::MakeShape(F32, {kIndexerRows, 1, kRotaryHalf});
  const Shape matrix = ShapeUtil::MakeShape(F32, {kIndexerRows, kRotaryHalf});
  const Shape rows = max.shape();
  const Shape tile =
      ShapeUtil::MakeShape(F32, {kIndexerRows, 1, 2, kRotaryHalf});
  auto scalar = [&](Literal value) {
    return b.AddInstruction(I::CreateConstant(std::move(value)));
  };
  auto bc = [&](I* value, const Shape& shape, absl::Span<const int64_t> dims) {
    return b.AddInstruction(I::CreateBroadcast(shape, value, dims));
  };
  auto unary = [&](HloOpcode op, I* value) {
    return b.AddInstruction(I::CreateUnary(value->shape(), op, value));
  };
  auto binary = [&](HloOpcode op, I* left, I* right) {
    return b.AddInstruction(I::CreateBinary(left->shape(), op, left, right));
  };
  auto slice = [&](I* value, int64_t offset) {
    return b.AddInstruction(
        I::CreateSlice(half, value, {0, 0, offset},
                       {kIndexerRows, 1, offset + kRotaryHalf}, {1, 1, 1}));
  };
  I* sin = b.AddInstruction(I::CreateParameter(0, inputs[0]->shape(), "sin"));
  I* keys = b.AddInstruction(I::CreateParameter(1, inputs[1]->shape(), "keys"));
  I* cos = b.AddInstruction(I::CreateParameter(2, inputs[2]->shape(), "cos"));
  I* low = slice(keys, 0);
  I* high = slice(keys, kRotaryHalf);
  auto rotate = [&](I* direct, I* rotated, int64_t offset) {
    I* kc = binary(HloOpcode::kMultiply, direct, slice(cos, offset));
    I* rs = binary(HloOpcode::kMultiply, rotated, slice(sin, offset));
    return binary(HloOpcode::kAdd, kc, rs);
  };
  I* low_rotated = rotate(low, unary(HloOpcode::kNegate, high), 0);
  I* high_rotated = rotate(high, low, kRotaryHalf);

  // Half-split reduction preserves max semantics; the explicit half axis provides affine tile indexing for q.
  I* init = b.AddInstruction(max.operand(1)->Clone());
  auto reduce_half = [&](I* rotated) {
    I* abs = unary(HloOpcode::kAbs, rotated);
    I* values = b.AddInstruction(I::CreateBitcast(matrix, abs));
    return b.AddInstruction(
        I::CreateReduce(rows, values, init, {1}, max.to_apply()));
  };
  I* low_max = reduce_half(low_rotated);
  I* high_max = reduce_half(high_rotated);
  I* maximum = binary(HloOpcode::kMaximum, low_max, high_max);
  I* scale =
      binary(HloOpcode::kMultiply, maximum,
             bc(scalar(LiteralUtil::CreateR0<float>(1.0f / 127.0f)), rows, {}));

  const Shape axis = ShapeUtil::MakeShape(S32, {2});
  I* iota = b.AddInstruction(I::CreateIota(axis, 0));
  I* zero = bc(scalar(LiteralUtil::CreateR0<int32_t>(0)), axis, {});
  I* first = b.AddInstruction(
      I::CreateCompare(ShapeUtil::ChangeElementType(axis, PRED), iota, zero,
                       ComparisonDirection::kEq));
  I* pred = bc(first, ShapeUtil::ChangeElementType(tile, PRED), {2});
  I* tile_lo = bc(low_rotated, tile, {0, 1, 3});
  I* tile_hi = bc(high_rotated, tile, {0, 1, 3});
  I* values = b.AddInstruction(
      I::CreateTernary(tile, HloOpcode::kSelect, pred, tile_lo, tile_hi));
  I* divisor = bc(scale, tile, {0});
  I* quotient = binary(HloOpcode::kDivide, values, divisor);
  I* rounded = unary(HloOpcode::kRoundNearestEven, quotient);
  I* lower = bc(scalar(LiteralUtil::CreateR0<float>(-127)), tile, {});
  I* upper = bc(scalar(LiteralUtil::CreateR0<float>(127)), tile, {});
  I* clamped = b.AddInstruction(
      I::CreateTernary(tile, HloOpcode::kClamp, lower, rounded, upper));
  I* q = b.AddInstruction(
      I::CreateConvert(ShapeUtil::ChangeElementType(tile, S8), clamped));
  return b.Build(b.AddInstruction(I::CreateTuple({q, scale})));
}

absl::StatusOr<bool> TryFuseFp32RotaryIndexerQuantization(
    HloInstruction* scale, const se::DeviceDescription& device,
    mlir::MLIRContext* context) {
  if (!scale->IsLoopFusion() || scale->operand_count() != 1 ||
      scale->user_count() == 0 || !HasShape(*scale, F32, {kIndexerRows, 1}) ||
      !IsPlainIndexerFusion(*scale) || device.threads_per_block_limit() < 256) {
    return false;
  }
  HloInstruction* reduction = scale->mutable_operand(0);
  if (!reduction->IsInputFusion() || reduction->operand_count() != 3 ||
      reduction->user_count() != 2 ||
      reduction == scale->parent()->root_instruction() ||
      !HasShape(*reduction, F32, {kIndexerRows}) ||
      !IsPlainIndexerFusion(*reduction)) {
    return false;
  }
  HloInstruction* quantization =
      reduction->users()[reduction->users().front() == scale ? 1 : 0];
  HloComputation* parent = scale->parent();
  HloModule* module = parent->parent();
  bool has_alias = false;
  module->input_output_alias_config().ForEachAlias(
      [&](const ShapeIndex&, const auto&) { has_alias = true; });
  if (has_alias || quantization->user_count() == 0 ||
      module->config().debug_options().xla_enable_fast_math() ||
      !SameRowProducerScheduling(*scale, GpuBackendConfig()) ||
      !SameRowProducerScheduling(*reduction, GpuBackendConfig()) ||
      !SameRowProducerScheduling(*quantization, GpuBackendConfig())) {
    return false;
  }
  std::array<HloInstruction*, 3> inputs;
  HloInstruction* max =
      MatchIndexerQuantizer(*scale, *reduction, *quantization, inputs);
  if (max == nullptr) {
    return false;
  }

  GpuBackendConfig backend;
  auto* config = backend.mutable_fusion_backend_config();
  config->set_kind(kTritonFusionKind);
  config->set_allow_gfx936_triton_mof(true);
  auto* block = config->mutable_block_level_fusion_config();
  block->set_num_warps(4);
  block->set_num_ctas(1);
  block->set_num_stages(1);
  auto* q_tile = block->add_output_tiles();
  for (int64_t size : std::array<int64_t, 4>{4, 1, 2, kRotaryHalf}) {
    q_tile->add_sizes(size);
  }
  block->add_output_tiles()->add_sizes(4);

  HloComputation* body =
      module->AddEmbeddedComputation(BuildIndexerQuantizer(inputs, *max));
  const Shape& shape = body->root_instruction()->shape();
  ABSL_ASSIGN_OR_RETURN(HloInstruction * fusion,
                        CreateTiledFusion(*parent, body, shape, inputs, backend,
                                          device, context, "", false));
  if (fusion == nullptr) {
    return false;
  }

  fusion->set_metadata(quantization->metadata());
  HloInstruction* q = parent->AddInstruction(
      HloInstruction::CreateGetTupleElement(shape.tuple_shapes(0), fusion, 0));
  HloInstruction* s = parent->AddInstruction(
      HloInstruction::CreateGetTupleElement(shape.tuple_shapes(1), fusion, 1));
  HloComputation* old_q = quantization->fused_instructions_computation();
  HloComputation* old_scale = scale->fused_instructions_computation();
  HloComputation* old_max = reduction->fused_instructions_computation();
  ABSL_RETURN_IF_ERROR(parent->ReplaceWithNewInstruction(
      quantization, HloInstruction::CreateBitcast(quantization->shape(), q)));
  ABSL_RETURN_IF_ERROR(parent->ReplaceWithNewInstruction(
      scale, HloInstruction::CreateBitcast(scale->shape(), s)));
  ABSL_RETURN_IF_ERROR(module->RemoveEmbeddedComputation(old_q));
  ABSL_RETURN_IF_ERROR(module->RemoveEmbeddedComputation(old_scale));
  ABSL_RETURN_IF_ERROR(module->RemoveEmbeddedComputation(old_max));
  return true;
}

// Four-dimensional tiles cover the original row and expose the rotary pairing axis explicitly.
struct RotaryRow {
  std::array<int64_t, 3> dims;
  int64_t chunks;
  int64_t width() const { return dims[2] / chunks; }
  Shape shape(PrimitiveType type) const {
    return ShapeUtil::MakeShape(type, {dims[0], dims[1], chunks, width()});
  }
  bool FullRow(const HloInstruction& instr) const {
    return HasShape(instr, instr.shape().element_type(), dims);
  }
};


bool PlainRotaryFusion(const I& fusion) {
  if (fusion.opcode() != HloOpcode::kFusion || !fusion.shape().IsArray() ||
      !IsPlainFusion(fusion, /*allow_backend=*/true)) {
    return false;
  }
  if (!fusion.has_backend_config()) {
    return !fusion.IsCustomFusion();
  }
  auto config = fusion.backend_config<GpuBackendConfig>();
  if (!config.ok() || config->operation_queue_id() != 0 ||
      config->force_earliest_schedule() ||
      config->reification_cost_size() != 0 ||
      config->device_type() != DEVICE_TYPE_INVALID) {
    return false;
  }
  if (!fusion.IsCustomFusion()) {
    return config->backend_config_case() ==
           GpuBackendConfig::BACKEND_CONFIG_NOT_SET;
  }
  auto triton = TritonBlockConfig(fusion);
  if (!triton) {
    return false;
  }
  const auto& f = triton->fusion_backend_config();
  const auto& b = f.block_level_fusion_config();
  return !f.allow_gfx936_triton_mof() && b.num_ctas() == 1 &&
         b.num_stages() == 1 && b.group_size() == 0 && !b.is_tma_allowed() &&
         !b.is_warp_specialization_allowed() && b.num_tiles_per_pid() == 0 &&
         b.waves_per_eu() == 0;
}

bool HasFullRowTile(const I& fusion, const RotaryRow& row) {
  auto config = TritonBlockConfig(fusion);
  if (!config) {
    return false;
  }
  const auto& block =
      config->fusion_backend_config().block_level_fusion_config();
  return block.output_tiles_size() == 1 &&
         absl::c_equal(block.output_tiles(0).sizes(),
                       std::array<int64_t, 3>{1, 1, row.dims[2]});
}

const I* SkipConverts(const I* op) {
  while (op->opcode() == HloOpcode::kConvert) {
    op = op->operand(0);
  }
  return op;
}

bool IsSupportedRotaryReduction(const I& op, const RotaryRow& row) {
  if (op.operand_count() != 2 || !row.FullRow(*op.operand(0)) ||
      !absl::c_equal(op.dimensions(), std::array<int64_t, 1>{2})) {
    return false;
  }
  const PrimitiveType type = op.shape().element_type();
  if (IsScalarReducer(*op.to_apply(), HloOpcode::kMaximum, type)) {
    return Match(SkipConverts(op.operand(1)),
                 m::ConstantScalar(-std::numeric_limits<float>::infinity()));
  }
  const I* squared = SkipConverts(op.operand(0));
  const I* zero = op.operand(1);
  return IsScalarReducer(*op.to_apply(), HloOpcode::kAdd, F32) &&
         squared->opcode() == HloOpcode::kMultiply &&
         squared->operand(0) == squared->operand(1) &&
         Match(zero, m::ConstantScalar(0.0f)) &&
         !std::signbit(zero->literal().GetFirstElement<float>());
}

bool CanReshapeRotaryBody(const I& fusion, const RotaryRow& row,
                          const I* swap = nullptr) {
  const HloComputation* body = fusion.fused_instructions_computation();
  // Bound cloning and structural-equivalence checks to limit compile time.
  if (body->instruction_count() > 96) {
    return false;
  }
  int slices = 0;
  for (const I* op : body->instructions()) {
    if (!op->shape().IsArray() || !op->shape().is_static() ||
        !HasShape(*op, op->shape().element_type(), op->shape().dimensions())) {
      return false;
    }
    switch (op->opcode()) {
      case HloOpcode::kParameter:
        break;
      case HloOpcode::kConstant:
        if (op->shape().dimensions().size() != 0) {
          return false;
        }
        break;
      case HloOpcode::kReduce:
        if (!IsSupportedRotaryReduction(*op, row)) {
          return false;
        }
        break;
      case HloOpcode::kBroadcast:
        if (!row.FullRow(*op)) {
          break;
        }
        if (!op->dimensions().empty() &&
            !absl::c_equal(op->dimensions(), std::array<int64_t, 2>{0, 1}) &&
            !absl::c_equal(op->dimensions(), std::array<int64_t, 1>{2})) {
          return false;
        }
        break;
      case HloOpcode::kBitcast:
        if (row.FullRow(*op) || row.FullRow(*op->operand(0))) {
          return false;
        }
        break;
      case HloOpcode::kConcatenate:
        if (op != swap) {
          return false;
        }
        break;
      case HloOpcode::kSlice:
        if (swap == nullptr || row.FullRow(*op) || ++slices > 2) {
          return false;
        }
        break;
      default:
        if (!op->IsElementwise() || op->operand_count() == 0 ||
            op->HasSideEffect() || !op->called_computations().empty()) {
          return false;
        }
    }
  }
  return true;
}

bool IsRowQuantizer(const I& fusion) {
  const I* clamp = SkipConverts(fusion.fused_expression_root());
  if (!Match(clamp, m::Clamp(m::Op(), m::Op(), m::Op())) ||
      !HasInt8ClampBounds(*clamp)) {
    return false;
  }
  const I* rounded = SkipConverts(clamp->operand(1));
  if (rounded->opcode() != HloOpcode::kRoundNearestEven) {
    return false;
  }
  const I* quotient = SkipConverts(rounded->operand(0));
  if (quotient->opcode() != HloOpcode::kDivide) {
    return false;
  }
  const I* tile = SkipConverts(quotient->operand(1));
  if (tile->opcode() != HloOpcode::kBroadcast ||
      !absl::c_equal(tile->dimensions(), std::array<int64_t, 2>{0, 1})) {
    return false;
  }
  const I* scale = SkipConverts(tile->operand(0));
  if (scale->opcode() != HloOpcode::kMultiply) {
    return false;
  }
  const I* reduce = SkipConverts(scale->operand(0));
  return reduce->opcode() == HloOpcode::kReduce &&
         IsScalarReducer(*reduce->to_apply(), HloOpcode::kMaximum,
                         reduce->shape().element_type()) &&
         Match(reduce->operand(0), m::Abs(m::Op())) &&
         SkipConverts(reduce->operand(0)->operand(0)) ==
             SkipConverts(quotient->operand(0));
}

bool IsChannelSlice(const I* slice, const I* input, int64_t start,
                    int64_t size) {
  if (slice->opcode() != HloOpcode::kSlice || slice->operand(0) != input) {
    return false;
  }
  auto dims = input->shape().dimensions();
  std::vector<int64_t> starts(dims.size(), 0);
  std::vector<int64_t> limits(dims.begin(), dims.end());
  std::vector<int64_t> strides(dims.size(), 1);
  starts.back() = start;
  limits.back() = start + size;
  if (!absl::c_equal(slice->slice_starts(), starts) ||
      !absl::c_equal(slice->slice_limits(), limits) ||
      !absl::c_equal(slice->slice_strides(), strides)) {
    return false;
  }
  limits.back() = size;
  return HasShape(*slice, input->shape().element_type(), limits);
}

struct HalfSwap {
  const I* input;
  const I* negative;
  const I* high;
  bool widened;
};

std::optional<HalfSwap> MatchHalfSwap(const I* concat, int64_t start,
                                      int64_t half, bool widened) {
  if (concat->opcode() != HloOpcode::kConcatenate ||
      concat->concatenate_dimension() != 2 || concat->operand_count() != 2 ||
      concat->operand(1)->opcode() != HloOpcode::kSlice) {
    return std::nullopt;
  }
  const I* low = concat->operand(1);
  const I* input = low->operand(0);
  const I* negative = concat->operand(0);
  const I* math = negative;
  if (widened) {
    if (math->opcode() != HloOpcode::kConvert ||
        math->shape().element_type() != BF16 ||
        math->operand(0)->shape().element_type() != F32) {
      return std::nullopt;
    }
    math = math->operand(0);
  }
  if (math->opcode() != HloOpcode::kNegate) {
    return std::nullopt;
  }
  const I* high = math->operand(0);
  if (widened) {
    if (high->opcode() != HloOpcode::kConvert ||
        high->shape().element_type() != F32 ||
        high->operand(0)->shape().element_type() != BF16) {
      return std::nullopt;
    }
    high = high->operand(0);
  }
  if (!IsChannelSlice(low, input, start, half) ||
      !IsChannelSlice(high, input, start + half, half)) {
    return std::nullopt;
  }
  return HalfSwap{input, negative, high, widened};
}

bool SameSubgraph(const I* left, const I* right, const I& left_fusion,
                  const I& right_fusion, int& budget) {
  if (--budget <= 0) {
    return false;
  }
  if (left->opcode() == HloOpcode::kParameter ||
      right->opcode() == HloOpcode::kParameter) {
    return left->opcode() == right->opcode() &&
           ShapeUtil::Equal(left->shape(), right->shape()) &&
           left_fusion.operand(left->parameter_number()) ==
               right_fusion.operand(right->parameter_number());
  }
  return left->Identical(
      *right,
      [&](const I* lhs, const I* rhs) {
        return SameSubgraph(lhs, rhs, left_fusion, right_fusion, budget);
      },
      [](const HloComputation* lhs, const HloComputation* rhs) {
        return lhs == rhs || *lhs == *rhs;
      });
}

bool HasSingleRowSum(const I& fusion, const RotaryRow& row) {
  return absl::c_count_if(
             fusion.fused_instructions_computation()->instructions(),
             [&](const I* op) {
               return op->opcode() == HloOpcode::kReduce &&
                      IsSupportedRotaryReduction(*op, row) &&
                      op->to_apply()->root_instruction()->opcode() ==
                          HloOpcode::kAdd;
             }) == 1 &&
         absl::c_count_if(
             fusion.fused_instructions_computation()->instructions(),
             [](const I* op) { return op->opcode() == HloOpcode::kReduce; }) ==
             1;
}

class RotaryRowBuilder {
 public:
  explicit RotaryRowBuilder(RotaryRow row)
      : builder("rotary_row_quantization"), row_(row) {}

  I* Parameter(I* input) {
    const Shape shape = row_.FullRow(*input)
                            ? row_.shape(input->shape().element_type())
                            : input->shape();
    I* parameter = builder.AddInstruction(
        I::CreateParameter(arguments.size(), shape, "input"));
    arguments.push_back(input);
    return parameter;
  }

  void Bind(I& fusion, ClonedInstructions& values) {
    for (const I* param :
         fusion.fused_instructions_computation()->parameter_instructions()) {
      if (!values.contains(param)) {
        values.emplace(
            param,
            Parameter(fusion.mutable_operand(param->parameter_number())));
      }
    }
  }

  I* Clone(const I* op, ClonedInstructions& values) {
    if (auto iter = values.find(op); iter != values.end()) {
      return iter->second;
    }
    std::vector<I*> operands;
    for (const I* operand : op->operands()) {
      operands.push_back(Clone(operand, values));
    }
    const PrimitiveType type = op->shape().element_type();
    I* result;
    if (op->opcode() == HloOpcode::kReduce) {
      const Shape partial =
          ShapeUtil::MakeShape(type, {row_.dims[0], row_.dims[1], row_.chunks});
      I* inner = builder.AddInstruction(I::CreateReduce(
          partial, operands[0], operands[1], {3}, op->to_apply()));
      result = builder.AddInstruction(I::CreateReduce(
          op->shape(), inner, operands[1], {2}, op->to_apply()));
    } else if (row_.FullRow(*op) && op->opcode() == HloOpcode::kBroadcast &&
               absl::c_equal(op->dimensions(), std::array<int64_t, 1>{2})) {
      I* pairs = builder.AddInstruction(I::CreateBitcast(
          ShapeUtil::MakeShape(type, {row_.chunks, row_.width()}),
          operands[0]));
      result = Broadcast(row_.shape(type), pairs, {2, 3});
    } else {
      result = builder.AddInstruction(op->CloneWithNewOperands(
          row_.FullRow(*op) ? row_.shape(type) : op->shape(), operands));
    }
    values.emplace(op, result);
    return result;
  }

  I* Swap(I* input, absl::Span<const int64_t> sections, bool widened) {
    const PrimitiveType type = input->shape().element_type();
    const Shape part_shape = ShapeUtil::MakeShape(
        type, {row_.dims[0], row_.dims[1], 1, row_.width()});
    const Shape lane_shape =
        ShapeUtil::MakeShape(type, {row_.dims[0], row_.dims[1], row_.width()});
    const Shape shape = row_.shape(type);
    std::vector<I*> parts;
    int64_t start = 0;
    for (int64_t end : sections) {
      const int64_t half = (end - start) / 2;
      for (int64_t chunk = start; chunk < end; ++chunk) {
        const bool negative = chunk < start + half;
        const int64_t partner = chunk + (negative ? half : -half);
        I* part = builder.AddInstruction(I::CreateSlice(
            part_shape, input, {0, 0, partner, 0},
            {row_.dims[0], row_.dims[1], partner + 1, row_.width()},
            {1, 1, 1, 1}));
        part = builder.AddInstruction(I::CreateBitcast(lane_shape, part));
        if (negative) {
          part = Convert(part, widened ? F32 : type);
          part = builder.AddInstruction(
              I::CreateUnary(part->shape(), HloOpcode::kNegate, part));
          part = Convert(part, type);
        }
        parts.push_back(Broadcast(shape, part, {0, 1, 3}));
      }
      start = end;
    }
    I* result = parts.back();
    for (int64_t i = static_cast<int64_t>(parts.size()) - 2; i >= 0; --i) {
      I* pred = Broadcast(row_.shape(PRED),
                          AxisCompare(i, ComparisonDirection::kEq), {2});
      result = builder.AddInstruction(
          I::CreateTernary(shape, HloOpcode::kSelect, pred, parts[i], result));
    }
    return result;
  }

  I* Coefficient(I* table, absl::Span<const int64_t> sections) {
    const PrimitiveType type = table->shape().element_type();
    const Shape shape = ShapeUtil::MakeShape(type, {row_.chunks, row_.width()});
    const Shape axis_slice =
        ShapeUtil::MakeShape(type, {1, 1, 1, row_.dims[2]});
    I* result = nullptr;
    for (int64_t i = static_cast<int64_t>(sections.size()) - 1; i >= 0; --i) {
      I* take = builder.AddInstruction(
          I::CreateSlice(axis_slice, table, {i, 0, 0, 0},
                         {i + 1, 1, 1, row_.dims[2]}, {1, 1, 1, 1}));
      I* part = builder.AddInstruction(I::CreateBitcast(shape, take));
      if (result != nullptr) {
        I* pred =
            Broadcast(ShapeUtil::ChangeElementType(shape, PRED),
                      AxisCompare(sections[i], ComparisonDirection::kLt), {0});
        part = builder.AddInstruction(
            I::CreateTernary(shape, HloOpcode::kSelect, pred, part, result));
      }
      result = part;
    }
    return Broadcast(row_.shape(type), result, {2, 3});
  }

  I* Convert(I* op, PrimitiveType target) {
    return target == op->shape().element_type()
               ? op
               : builder.AddInstruction(I::CreateConvert(
                     ShapeUtil::ChangeElementType(op->shape(), target), op));
  }

  I* Binary(HloOpcode opcode, I* lhs, I* rhs) {
    return builder.AddInstruction(
        I::CreateBinary(lhs->shape(), opcode, lhs, rhs));
  }

  HloComputation::Builder builder;
  std::vector<I*> arguments;

 private:
  I* Broadcast(const Shape& shape, I* op, absl::Span<const int64_t> dims) {
    return builder.AddInstruction(I::CreateBroadcast(shape, op, dims));
  }

  I* AxisCompare(int32_t index, ComparisonDirection direction) {
    const Shape shape = ShapeUtil::MakeShape(S32, {row_.chunks});
    if (axis_ == nullptr) {
      axis_ = builder.AddInstruction(I::CreateIota(shape, 0));
    }
    I* scalar =
        builder.AddInstruction(I::CreateConstant(LiteralUtil::CreateR0(index)));
    return builder.AddInstruction(
        I::CreateCompare(ShapeUtil::MakeShape(PRED, {row_.chunks}), axis_,
                         Broadcast(shape, scalar, {}), direction));
  }

  RotaryRow row_;
  I* axis_ = nullptr;
};

struct RotaryAdd {
  const I* direct;
  const I* swapped;
  const I* cosine;
  const I* sine;
};

std::optional<RotaryAdd> MatchRotaryAdd(const I* value, PrimitiveType type,
                                        bool widened) {
  const PrimitiveType math = widened ? F32 : type;
  if (widened) {
    if (value->opcode() != HloOpcode::kConvert ||
        value->shape().element_type() != type) {
      return std::nullopt;
    }
    value = value->operand(0);
  }
  if (value->opcode() != HloOpcode::kAdd ||
      value->shape().element_type() != math ||
      value->operand(0)->opcode() != HloOpcode::kMultiply ||
      value->operand(1)->opcode() != HloOpcode::kMultiply) {
    return std::nullopt;
  }
  const I* lhs = value->operand(0);
  const I* rhs = value->operand(1);
  return RotaryAdd{lhs->operand(0), rhs->operand(0), lhs->operand(1),
                   rhs->operand(1)};
}

const I* MatchWidening(const I* value, bool widened) {
  if (!widened) {
    return value;
  }
  return value->opcode() == HloOpcode::kConvert &&
                 value->shape().element_type() == F32 &&
                 value->operand(0)->shape().element_type() == BF16
             ? value->operand(0)
             : nullptr;
}

bool IsSectionCoefficient(const I* value, const I* table, int64_t axis,
                          int64_t start, int64_t size, bool widened) {
  if (value->opcode() != HloOpcode::kBroadcast ||
      !absl::c_equal(value->dimensions(), std::array<int64_t, 1>{2})) {
    return false;
  }
  const I* vec = MatchWidening(value->operand(0), widened);
  const PrimitiveType type = table->shape().element_type();
  const int64_t width = table->shape().dimensions(3);
  if (vec == nullptr || vec->opcode() != HloOpcode::kBitcast ||
      !HasShape(*vec, type, {size})) {
    return false;
  }
  const I* section = vec->operand(0);
  if (section->opcode() != HloOpcode::kSlice) {
    return false;
  }
  const I* axis_view = section->operand(0);
  if (axis_view->opcode() != HloOpcode::kBitcast ||
      !HasShape(*axis_view, type, {1, 1, width}) ||
      !IsChannelSlice(section, axis_view, start, size)) {
    return false;
  }
  const I* axis_slice = axis_view->operand(0);
  return axis_slice->opcode() == HloOpcode::kSlice &&
         axis_slice->operand(0) == table &&
         HasShape(*axis_slice, type, {1, 1, 1, width}) &&
         absl::c_equal(axis_slice->slice_starts(),
                       std::array<int64_t, 4>{axis, 0, 0, 0}) &&
         absl::c_equal(axis_slice->slice_limits(),
                       std::array<int64_t, 4>{axis + 1, 1, 1, width}) &&
         absl::c_equal(axis_slice->slice_strides(),
                       std::array<int64_t, 4>{1, 1, 1, 1});
}

std::vector<int64_t> MatchMrope(const I& producer, const RotaryRow& row) {
  const I* root = producer.fused_expression_root();
  const int64_t sections = root->operand_count();
  const PrimitiveType type = root->shape().element_type();
  if (producer.operand_count() != 3 ||
      root->opcode() != HloOpcode::kConcatenate ||
      root->concatenate_dimension() != 2 || sections < 2 || sections > 4) {
    return {};
  }
  const HloComputation* body = producer.fused_instructions_computation();
  const I* input = body->parameter_instruction(0);
  const I* cosine = body->parameter_instruction(1);
  const I* sine = body->parameter_instruction(2);
  if (!row.FullRow(*input) ||
      !HasShape(*cosine, type, {sections, 1, 1, row.dims[2]}) ||
      !HasShape(*sine, type, {sections, 1, 1, row.dims[2]})) {
    return {};
  }

  const bool widened = type == BF16;
  int64_t start = 0;
  std::vector<int64_t> widths;
  for (int64_t i = 0; i < sections; ++i) {
    const I* piece = root->operand(i);
    const int64_t size = piece->shape().dimensions(2);
    const auto add = MatchRotaryAdd(piece, type, widened);
    if (size <= 0 || size % 2 != 0 || !add) {
      return {};
    }
    const I* direct = MatchWidening(add->direct, widened);
    const I* swapped = MatchWidening(add->swapped, widened);
    if (direct == nullptr || swapped == nullptr ||
        !IsChannelSlice(direct, input, start, size) ||
        !IsSectionCoefficient(add->cosine, cosine, i, start, size, widened) ||
        !IsSectionCoefficient(add->sine, sine, i, start, size, widened)) {
      return {};
    }
    const auto swap = MatchHalfSwap(swapped, start, size / 2, widened);
    if (!swap || swap->input != input) {
      return {};
    }
    widths.push_back(size);
    start += size;
  }
  return widths;
}

absl::StatusOr<bool> PublishRotaryRow(
    I* quantizer, const RotaryRow& row, RotaryRowBuilder& b, I* result,
    absl::Span<HloComputation* const> dead_bodies,
    const se::DeviceDescription& device, mlir::MLIRContext* context) {
  HloComputation* parent = quantizer->parent();
  HloModule* module = parent->parent();
  HloComputation* body =
      module->AddEmbeddedComputation(b.builder.Build(result));
  auto args = b.arguments;
  for (int64_t i = 0; i < args.size(); ++i) {
    const Shape& shape = body->parameter_instruction(i)->shape();
    if (!ShapeUtil::Equal(args[i]->shape(), shape)) {
      args[i] = parent->AddInstruction(I::CreateBitcast(shape, args[i]));
    }
  }
  GpuBackendConfig backend;
  auto* config = backend.mutable_fusion_backend_config();
  config->set_kind(kTritonFusionKind);
  auto* block = config->mutable_block_level_fusion_config();
  block->set_num_warps(1);
  block->set_num_ctas(1);
  block->set_num_stages(1);
  auto* tile = block->add_output_tiles();
  tile->add_sizes(1);
  tile->add_sizes(1);
  tile->add_sizes(row.chunks);
  tile->add_sizes(row.width());
  ABSL_ASSIGN_OR_RETURN(
      HloInstruction * candidate,
      CreateTiledFusion(*parent, body, result->shape(), args, backend, device,
                        context, "rotary_row_quantization", true));
  if (candidate == nullptr) {
    return false;
  }
  candidate->set_metadata(quantizer->metadata());
  HloComputation* old_q = quantizer->fused_instructions_computation();
  ABSL_RETURN_IF_ERROR(parent->ReplaceWithNewInstruction(
      quantizer, I::CreateBitcast(quantizer->shape(), candidate)));
  ABSL_RETURN_IF_ERROR(module->RemoveEmbeddedComputation(old_q));
  for (HloComputation* dead : dead_bodies) {
    ABSL_RETURN_IF_ERROR(module->RemoveEmbeddedComputation(dead));
  }
  return true;
}

absl::StatusOr<bool> TryFuseMropeRow(I* quantizer, I* producer, RotaryRow row,
                                     const se::DeviceDescription& device,
                                     mlir::MLIRContext* context) {
  const PrimitiveType type = producer->shape().element_type();
  // F16 B2 showed no net gain in fixed-N interleaved timing.
  if (quantizer->operand_count() != 1 || type == F16) {
    return false;
  }
  auto widths = MatchMrope(*producer, row);
  if (widths.empty()) {
    return false;
  }
  int64_t width = 0;
  for (int64_t section : widths) {
    width = std::gcd(width, section / 2);
  }
  row.chunks = row.dims[2] / width;
  if (row.chunks > 8 || !absl::has_single_bit(static_cast<uint64_t>(width)) ||
      !absl::has_single_bit(static_cast<uint64_t>(row.chunks))) {
    return false;
  }
  std::vector<int64_t> sections;
  int64_t end = 0;
  for (int64_t size : widths) {
    end += size / width;
    sections.push_back(end);
  }

  RotaryRowBuilder b(row);
  I* input = producer->mutable_operand(0);
  std::vector<HloComputation*> dead{producer->fused_instructions_computation()};
  I* normalized;
  // 16-bit candidates on Wave64 can share normalization; F32 keeps a materialized boundary to limit registers.
  if (type != F32 && input->user_count() == 1 && PlainRotaryFusion(*input) &&
      HasFullRowTile(*input, row) && HasSingleRowSum(*input, row) &&
      CanReshapeRotaryBody(*input, row)) {
    ClonedInstructions vals;
    b.Bind(*input, vals);
    normalized = b.Clone(input->fused_expression_root(), vals);
    dead.push_back(input->fused_instructions_computation());
  } else {
    normalized = b.Parameter(input);
  }
  const bool widened = type == BF16;
  const PrimitiveType math = widened ? F32 : type;
  I* partner = b.Swap(normalized, sections, widened);
  I* cosine =
      b.Coefficient(b.Parameter(producer->mutable_operand(1)), sections);
  I* sine = b.Coefficient(b.Parameter(producer->mutable_operand(2)), sections);
  I* lhs = b.Binary(HloOpcode::kMultiply, b.Convert(normalized, math),
                    b.Convert(cosine, math));
  I* rhs = b.Binary(HloOpcode::kMultiply, b.Convert(partner, math),
                    b.Convert(sine, math));
  I* rotated = b.Convert(b.Binary(HloOpcode::kAdd, lhs, rhs), type);
  HloComputation* q = quantizer->fused_instructions_computation();
  ClonedInstructions vals{{q->parameter_instruction(0), rotated}};
  return PublishRotaryRow(quantizer, row, b,
                          b.Clone(q->root_instruction(), vals), dead, device,
                          context);
}

absl::StatusOr<bool> TryFuseOrdinaryRotaryRow(
    I* quantizer, I* producer, int64_t operand, const RotaryRow& row,
    const se::DeviceDescription& device, mlir::MLIRContext* context) {
  const I* root = producer->fused_expression_root();
  const PrimitiveType type = root->shape().element_type();
  const bool widened = type == BF16;
  HloComputation* q = quantizer->fused_instructions_computation();
  const I* param = q->parameter_instruction(operand);
  RotaryRowBuilder b(row);
  ClonedInstructions qvals;
  I* value;
  if (root->opcode() == HloOpcode::kConcatenate) {
    auto swap = MatchHalfSwap(root, 0, row.width(), widened);
    if (!swap || !HasSingleRowSum(*producer, row) ||
        !CanReshapeRotaryBody(*producer, row, root)) {
      return false;
    }
    const I* clamp = SkipConverts(q->root_instruction());
    const I* quotient =
        SkipConverts(SkipConverts(clamp->operand(1))->operand(0));
    auto add = MatchRotaryAdd(quotient->operand(0), type, widened);
    if (!add || MatchWidening(add->swapped, widened) != param) {
      return false;
    }
    const I* direct = MatchWidening(add->direct, widened);
    int budget = 768;
    if (direct == nullptr || !row.FullRow(*direct) ||
        !SameSubgraph(swap->input, direct, *producer, *quantizer, budget)) {
      return false;
    }
    // Reserve parameters that will be replaced and bind the rest to original arguments.
    qvals.emplace(param, nullptr);
    b.Bind(*quantizer, qvals);
    value = b.Swap(b.Clone(direct, qvals), {2}, swap->widened);
  } else {
    if (!producer->IsCustomFusion() || quantizer->operand_count() != 1 ||
        quantizer->user_count() > 1) {
      return false;
    }
    auto add = MatchRotaryAdd(root, type, widened);
    if (!add) {
      return false;
    }
    const I* concat = MatchWidening(add->swapped, widened);
    if (concat == nullptr) {
      return false;
    }
    auto swap = MatchHalfSwap(concat, 0, row.width(), widened);
    if (!swap || !CanReshapeRotaryBody(*producer, row, concat) ||
        !row.FullRow(*swap->input) || swap->negative->user_count() != 1 ||
        concat->operand(1)->user_count() != 1 ||
        swap->high->user_count() != 1) {
      return false;
    }
    if (widened &&
        (swap->negative->operand(0)->user_count() != 1 ||
         swap->negative->operand(0)->operand(0)->user_count() != 1)) {
      return false;
    }
    ClonedInstructions pvals;
    b.Bind(*producer, pvals);
    pvals.emplace(concat,
                  b.Swap(b.Clone(swap->input, pvals), {2}, swap->widened));
    value = b.Clone(root, pvals);
  }
  qvals.insert_or_assign(param, value);
  const std::array<HloComputation*, 1> dead{
      producer->fused_instructions_computation()};
  return PublishRotaryRow(quantizer, row, b,
                          b.Clone(q->root_instruction(), qvals), dead, device,
                          context);
}

absl::StatusOr<bool> TryFuseRotaryRowQuantization(
    I* quantizer, const se::DeviceDescription& device,
    mlir::MLIRContext* context) {
  if (quantizer->shape().element_type() != S8 || !quantizer->IsCustomFusion()) {
    return false;
  }
  const auto dims = quantizer->shape().dimensions();
  if (dims.size() != 3 || dims[0] <= 0 || dims[1] <= 0 || dims[2] < 2 ||
      !absl::has_single_bit(static_cast<uint64_t>(dims[2])) ||
      !HasShape(*quantizer, S8, dims)) {
    return false;
  }
  const RotaryRow row{{dims[0], dims[1], dims[2]}, 2};
  if (!PlainRotaryFusion(*quantizer) || !HasFullRowTile(*quantizer, row) ||
      !CanReshapeRotaryBody(*quantizer, row) || !IsRowQuantizer(*quantizer)) {
    return false;
  }
  for (int64_t i = 0; i < quantizer->operand_count(); ++i) {
    I* producer = quantizer->mutable_operand(i);
    const auto type = producer->shape().element_type();
    if ((type != BF16 && type != F16 && type != F32) ||
        !row.FullRow(*producer) || producer->user_count() != 1 ||
        absl::c_count(quantizer->operands(), producer) != 1 ||
        !PlainRotaryFusion(*producer)) {
      continue;
    }
    if (producer->IsInputFusion() && quantizer->operand_count() == 1) {
      return TryFuseMropeRow(quantizer, producer, row, device, context);
    }
    if (producer->IsCustomFusion() || producer->IsLoopFusion()) {
      ABSL_ASSIGN_OR_RETURN(
          bool fused, TryFuseOrdinaryRotaryRow(quantizer, producer, i, row,
                                               device, context));
      if (fused) {
        return true;
      }
    }
  }
  return false;
}

}  // namespace xla::gpu::row_quantization
