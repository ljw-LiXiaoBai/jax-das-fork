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
#include <cstdint>
#include <limits>
#include <vector>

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
#include "xla/xla_data.pb.h"

namespace xla::gpu::row_quantization {

bool IsRowView(const I& op) {
  return op.opcode() == HloOpcode::kBitcast ||
         op.opcode() == HloOpcode::kReshape;
}

I* SkipRowViews(I* op, bool require_one_user = false) {
  for (; IsRowView(*op); op = op->mutable_operand(0)) {
    const Shape& input = op->operand(0)->shape();
    const Shape& output = op->shape();
    if (!HasPlainSemantics(*op) ||
        (require_one_user && op->user_count() != 1) || !input.is_static() ||
        !output.is_static() || input.element_type() != output.element_type() ||
        !ShapeUtil::ReshapeIsBitcast(input, output)) {
      return nullptr;
    }
  }
  return op;
}

bool HasOnlyRowViewUsers(const I* view, const I* input, int direct_users) {
  for (; view != input; view = view->operand(0)) {
    if (view->user_count() != direct_users) {
      return false;
    }
    direct_users = 1;
  }
  return true;
}

bool IsPlainNativeRowFusion(const I& fusion) {
  if (!(fusion.IsLoopFusion() || fusion.IsInputFusion()) ||
      !IsPlainFusion(fusion, /*allow_backend=*/true) ||
      !absl::c_all_of(fusion.fused_instructions_computation()->instructions(),
                      [](const I* op) {
                        const Shape& shape = op->shape();
                        return shape.IsArray() && shape.is_static() &&
                               ShapeUtil::Equal(shape, ShapeUtil::MakeShape(
                                                           shape.element_type(),
                                                           shape.dimensions()));
                      })) {
    return false;
  }
  if (!fusion.has_backend_config()) {
    return true;
  }
  auto backend = fusion.backend_config<GpuBackendConfig>();
  // Support plain fusions with an empty native emitter config.
  if (!backend.ok() ||
      backend->native_emitter_backend_config().ByteSizeLong() != 0) {
    return false;
  }
  backend->clear_native_emitter_backend_config();
  return backend->ByteSizeLong() == 0;
}

absl::StatusOr<bool> TryFuseRowAbsmaxPair(
    HloComputation& parent, I* public_q, I* public_scale,
    const se::DeviceDescription& device, mlir::MLIRContext* context) {
  if (!IsColumnContiguousMatrix(public_q->shape()) ||
      public_q->shape().element_type() != S8) {
    return false;
  }
  const auto dims = public_q->shape().dimensions();
  const int64_t rows = dims[0];
  const int64_t width = dims[1];
  // Process one full row per CTA and cap registers using the prototype-validated maximum tile.
  constexpr int64_t kWarps = 8;
  if (rows == 0 || width < 128 || width > 4096 ||
      device.threads_per_block_limit() < kWarps * device.threads_per_warp()) {
    return false;
  }
  I* quantization = SkipRowViews(public_q, /*require_one_user=*/true);
  I* scale = SkipRowViews(public_scale, /*require_one_user=*/true);
  if (!quantization || !scale || !quantization->IsLoopFusion() ||
      !scale->IsLoopFusion() || quantization->operand_count() != 2 ||
      quantization->user_count() != 1 || scale->operand_count() != 1 ||
      scale->user_count() != 2 || !IsPlainNativeRowFusion(*quantization) ||
      !IsPlainNativeRowFusion(*scale) ||
      absl::c_count(quantization->operands(), scale) != 1) {
    return false;
  }
  const PrimitiveType type = scale->shape().element_type();
  if ((type != BF16 && type != F16 && type != F32) ||
      !HasShape(*public_scale, type, {rows, 1}) ||
      !HasShape(*scale, type, {rows})) {
    return false;
  }
  const bool narrow_scale = type == BF16;
  const PrimitiveType arithmetic = narrow_scale ? F32 : type;
  I* reduction = scale->mutable_operand(0);
  if (!reduction->IsInputFusion() || reduction->operand_count() != 1 ||
      reduction->user_count() != 1 || !IsPlainNativeRowFusion(*reduction) ||
      !HasShape(*reduction, arithmetic, {rows})) {
    return false;
  }

  const int64_t scale_index = quantization->operand_index(scale);
  const int64_t values_index = 1 - scale_index;
  I* values = quantization->mutable_operand(values_index);
  I* reduce_input = reduction->mutable_operand(0);
  I* input = SkipRowViews(values);
  const bool shared_view = values == reduce_input;
  const auto* aliasable = dynamic_cast<const HloAliasible*>(input);
  if (!input || SkipRowViews(reduce_input) != input ||
      input->HasControlDependencies() || input->HasSideEffect() ||
      (aliasable && !aliasable->output_to_operand_aliasing().empty()) ||
      !HasOnlyRowViewUsers(values, input, shared_view ? 2 : 1) ||
      (!shared_view && !HasOnlyRowViewUsers(reduce_input, input, 1)) ||
      input->user_count() != (shared_view && input != values ? 1 : 2) ||
      !IsColumnContiguousMatrix(values->shape()) ||
      !HasShape(*reduce_input, type, values->shape().dimensions()) ||
      !HasShape(*values, type, values->shape().dimensions()) ||
      !HasShape(*quantization, S8, values->shape().dimensions()) ||
      !ShapeUtil::ReshapeIsBitcast(values->shape(),
                                   ShapeUtil::MakeShape(type, dims))) {
    return false;
  }

  I* max = reduction->fused_expression_root();
  I* reduced_values = nullptr;
  const auto negative_inf =
      m::ConstantScalar(-std::numeric_limits<float>::infinity());
  if (!Match(max,
             m::Reduce(m::Op(&reduced_values),
                       m::AnyOf<I>(negative_inf, m::Convert(negative_inf)))) ||
      !absl::c_equal(max->dimensions(), std::array<int64_t, 1>{1}) ||
      !HasShape(*reduced_values, arithmetic, dims) ||
      !IsScalarReducer(*max->to_apply(), HloOpcode::kMaximum, arithmetic)) {
    return false;
  }
  if (narrow_scale && reduced_values->opcode() != HloOpcode::kConvert) {
    return false;
  }
  I* abs = SkipRowViews(narrow_scale ? reduced_values->mutable_operand(0)
                                     : reduced_values);
  if (!abs ||
      (narrow_scale
           ? !Match(abs,
                    m::Convert(m::Abs(
                        m::Convert(m::Parameter(0))
                            .WithShape(F32, values->shape().dimensions()))))
           : !Match(abs, m::Abs(m::Parameter(0))))) {
    return false;
  }

  I* scale_root = scale->fused_expression_root();
  I* raw_scale = nullptr;
  const float scale_factor = RotaryScaleFactor(type);
  auto multiply = m::MultiplyAnyOrder(&raw_scale, m::Parameter(0),
                                      BroadcastedScalar(scale_factor));
  if (!(narrow_scale ? Match(scale_root, m::Convert(multiply))
                     : Match(scale_root, multiply)) ||
      !HasShape(*raw_scale, arithmetic, {rows})) {
    return false;
  }

  I* q_root = quantization->fused_expression_root();
  I* divide = nullptr;
  I* broadcast_view = nullptr;
  auto dividend = m::Parameter(values_index);
  auto quotient = m::RoundNearestEven(m::Divide(&divide, m::Op(), m::Op()));
  auto clamp =
      m::Clamp(BroadcastedScalar(-127), quotient, BroadcastedScalar(127));
  if (!(narrow_scale ? Match(q_root, m::Convert(m::Convert(clamp)))
                     : Match(q_root, m::Convert(clamp))) ||
      !HasShape(*divide, arithmetic, values->shape().dimensions())) {
    return false;
  }
  if (narrow_scale) {
    if (!Match(divide, m::Divide(m::Convert(dividend),
                                 m::Convert(m::Op(&broadcast_view)))) ||
        divide->operand(0)->shape().element_type() != F32 ||
        q_root->operand(0)->shape().element_type() != BF16) {
      return false;
    }
  } else if (!Match(divide, m::Divide(dividend, m::Op(&broadcast_view)))) {
    return false;
  }
  I* broadcast = SkipRowViews(broadcast_view);
  if (!broadcast ||
      !Match(broadcast, m::Broadcast(m::Parameter(scale_index))) ||
      !IsRowBroadcast(*broadcast) || !HasShape(*broadcast, type, dims)) {
    return false;
  }

  const Shape row_shape = ShapeUtil::MakeShape(type, dims);
  HloModule* module = parent.parent();
  auto build_body = [&](bool use_reciprocal) {
    HloComputation::Builder builder("row_absmax_quantization");
    I* param =
        builder.AddInstruction(I::CreateParameter(0, row_shape, "values"));
    ClonedInstructions cloned{{reduction->fused_parameter(0), param},
                        {quantization->fused_parameter(values_index), param}};
    auto clone = [&](auto&& self, const I* op) -> I* {
      if (auto it = cloned.find(op); it != cloned.end()) {
        return it->second;
      }
      std::vector<I*> operands;
      for (const I* operand : op->operands()) {
        operands.push_back(self(self, operand));
      }
      // Use logical row shapes uniformly for these views, which preserve linear element order.
      I* result;
      if (IsRowView(*op)) {
        result = operands.front();
      } else {
        const Shape& old_shape = op->shape();
        Shape new_shape =
            old_shape.dimensions().size() == 2
                ? ShapeUtil::MakeShape(old_shape.element_type(), dims)
                : old_shape;
        result = builder.AddInstruction(
            op->CloneWithNewOperands(new_shape, operands));
      }
      cloned.emplace(op, result);
      return result;
    };
    cloned.emplace(scale->fused_parameter(0), clone(clone, max));
    I* rounded_scale = clone(clone, scale_root);
    cloned.emplace(quantization->fused_parameter(scale_index), rounded_scale);
    if (use_reciprocal) {
      // Both operands are BF16-rounded; FP64 reciprocal and multiply stay within FP32 rounding bounds before original integer RNE.
      const Shape wide_row = ShapeUtil::MakeShape(F64, {rows});
      const Shape wide_matrix = ShapeUtil::MakeShape(F64, dims);
      I* wide_scale =
          builder.AddInstruction(I::CreateConvert(wide_row, rounded_scale));
      I* one = builder.AddInstruction(
          I::CreateConstant(LiteralUtil::CreateR0<double>(1.0)));
      I* ones = builder.AddInstruction(I::CreateBroadcast(wide_row, one, {}));
      I* inverse = builder.AddInstruction(
          I::CreateBinary(wide_row, HloOpcode::kDivide, ones, wide_scale));
      I* inverses =
          builder.AddInstruction(I::CreateBroadcast(wide_matrix, inverse, {0}));
      I* wide_values =
          builder.AddInstruction(I::CreateConvert(wide_matrix, param));
      I* product = builder.AddInstruction(I::CreateBinary(
          wide_matrix, HloOpcode::kMultiply, wide_values, inverses));
      cloned.emplace(divide, builder.AddInstruction(I::CreateConvert(
                                 ShapeUtil::MakeShape(F32, dims), product)));
    }
    I* new_q = clone(clone, q_root);
    I* new_scale = cloned.at(raw_scale);
    return module->AddEmbeddedComputation(builder.Build(
        builder.AddInstruction(I::CreateTuple({new_q, new_scale}))));
  };

  GpuBackendConfig backend;
  auto* config = backend.mutable_fusion_backend_config();
  config->set_kind(kTritonFusionKind);
  config->set_allow_gfx936_triton_mof(true);
  config->set_lower_bounded_f16_to_s8(true);
  auto* block = config->mutable_block_level_fusion_config();
  block->set_num_warps(kWarps);
  block->set_num_ctas(1);
  block->set_num_stages(1);
  auto* q_tile = block->add_output_tiles();
  q_tile->add_sizes(1);
  q_tile->add_sizes(width);
  block->add_output_tiles()->add_sizes(1);
  I* argument = values;
  if (!ShapeUtil::Equal(argument->shape(), row_shape)) {
    argument = parent.AddInstruction(I::CreateBitcast(row_shape, values));
  }
  auto build_candidate = [&](bool reciprocal) -> absl::StatusOr<I*> {
    HloComputation* body = build_body(reciprocal);
    return CreateTiledFusion(parent, body, body->root_instruction()->shape(),
                             {argument}, backend, device, context);
  };
  ABSL_ASSIGN_OR_RETURN(I * fused, build_candidate(narrow_scale));
  if (fused == nullptr && narrow_scale) {
    ABSL_ASSIGN_OR_RETURN(fused, build_candidate(false));
  }
  if (fused == nullptr) {
    if (argument != values) {
      ABSL_RETURN_IF_ERROR(parent.RemoveInstruction(argument));
    }
    return false;
  }
  const Shape& shape = fused->shape();
  fused->set_metadata(quantization->metadata());
  I* q = parent.AddInstruction(
      I::CreateGetTupleElement(shape.tuple_shapes(0), fused, 0));
  I* scales = parent.AddInstruction(
      I::CreateGetTupleElement(shape.tuple_shapes(1), fused, 1));
  if (!ShapeUtil::Equal(q->shape(), quantization->shape())) {
    q = parent.AddInstruction(I::CreateBitcast(quantization->shape(), q));
  }
  if (narrow_scale) {
    // Public BF16 scale keeps native convert NaN payload bits.
    HloComputation::Builder convert("row_absmax_public_scale");
    I* raw = convert.AddInstruction(
        I::CreateParameter(0, scales->shape(), "raw_scale"));
    I* converted =
        convert.AddInstruction(I::CreateConvert(scale->shape(), raw));
    HloComputation* convert_body =
        module->AddEmbeddedComputation(convert.Build(converted));
    scales = parent.AddInstruction(I::CreateFusion(
        scale->shape(), I::FusionKind::kLoop, {scales}, convert_body));
  }
  HloComputation* old_q = quantization->fused_instructions_computation();
  HloComputation* old_scale = scale->fused_instructions_computation();
  HloComputation* old_reduce = reduction->fused_instructions_computation();
  ABSL_RETURN_IF_ERROR(parent.ReplaceInstruction(quantization, q));
  ABSL_RETURN_IF_ERROR(parent.ReplaceInstruction(scale, scales));
  ABSL_RETURN_IF_ERROR(module->RemoveEmbeddedComputation(old_q));
  ABSL_RETURN_IF_ERROR(module->RemoveEmbeddedComputation(old_scale));
  ABSL_RETURN_IF_ERROR(module->RemoveEmbeddedComputation(old_reduce));
  return true;
}

absl::StatusOr<bool> TryFuseRowAbsmaxQuantization(
    HloComputation& parent, const se::DeviceDescription& device,
    mlir::MLIRContext* context) {
  I* root = parent.root_instruction();
  if (root->opcode() != HloOpcode::kTuple || root->operand_count() < 2 ||
      !HasPlainSemantics(*root)) {
    return false;
  }
  bool changed = false;
  // Support arbitrary q/scale tuple slots with unrelated outputs; replace only an exclusive (q, scale) chain.
  for (int64_t q_idx = 0; q_idx < root->operand_count(); ++q_idx) {
    I* public_q = root->mutable_operand(q_idx);
    if (!IsColumnContiguousMatrix(public_q->shape()) ||
        public_q->shape().element_type() != S8 ||
        absl::c_count(root->operands(), public_q) != 1) {
      continue;
    }
    for (int64_t s_idx = 0; s_idx < root->operand_count(); ++s_idx) {
      if (s_idx == q_idx) {
        continue;
      }
      I* public_scale = root->mutable_operand(s_idx);
      if (absl::c_count(root->operands(), public_scale) != 1) {
        continue;
      }
      ABSL_ASSIGN_OR_RETURN(
          bool fused,
          TryFuseRowAbsmaxPair(parent, public_q, public_scale, device, context));
      if (fused) {
        changed = true;
        break;
      }
    }
  }
  return changed;
}

}  // namespace xla::gpu::row_quantization
