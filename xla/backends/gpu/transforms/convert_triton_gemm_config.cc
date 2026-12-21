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

#include "xla/backends/gpu/transforms/convert_triton_gemm_config.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/codegen/triton/support.h"
#include "xla/codegen/tiling/experimental/tiled_hlo.h"
#include "xla/codegen/tiling/experimental/tiling_space.h"
#include "xla/codegen/tiling/experimental/tiling_space_utils.h"
#include "xla/codegen/tiling/symbolic_tile.h"
#include "xla/codegen/tiling/symbolic_tile_analysis.h"
#include "xla/codegen/tiling/symbolic_tiled_hlo_instruction.h"
#include "xla/codegen/tiling/tiling_specification.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/ir/dfs_hlo_visitor_with_default.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/literal_util.h"
#include "xla/service/call_graph.h"
#include "xla/service/decision.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/service/gpu/matmul_utils.h"
#include "xla/service/gpu/model/triton_emitter_constraints.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/instruction_fusion.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tools/hlo_decomposer.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

using ::mlir::MLIRContext;
using ::xla::xtile::BlockLevelParameters;

// Extracts the TritonGemmConfig from the given fusion's backend config.
absl::StatusOr<TritonGemmConfig> GetTritonGemmConfig(
    const HloFusionInstruction& fusion) {
  ABSL_ASSIGN_OR_RETURN(auto gpu_config, fusion.backend_config<GpuBackendConfig>());
  const FusionBackendConfig& backend_config =
      gpu_config.fusion_backend_config();
  if (!backend_config.has_triton_gemm_config()) {
    return absl::NotFoundError(
        "The fusion's backend config doesn't have a triton_gemm_config.");
  }
  return TritonGemmConfig::FromProto(backend_config.triton_gemm_config());
}

absl::Status IsDot(const HloInstruction& dot) {
  if (HloPredicateIsNotOp<HloOpcode::kDot, HloOpcode::kScaledDot>(&dot)) {
    return absl::InternalError(
        absl::StrCat("Expected a dot instruction but got ", dot.ToString()));
  }
  return absl::OkStatus();
}

bool IsScaledDotWithTritonEnabled(const HloModuleConfig& module_config) {
  const DebugOptions& debug_options = module_config.debug_options();
  return debug_options.xla_gpu_experimental_scaled_dot_with_triton();
}

// Fuse repeated-row input producers only after backend and tiling selection so autotuning candidates stay unchanged.
absl::StatusOr<bool> FuseSelectedRegularRowBroadcast(
    HloFusionInstruction* fusion, HloInstruction* dot,
    const TritonGemmConfig& config,
    const se::GpuComputeCapability& gpu_version) {
  const auto* rocm = gpu_version.rocm_compute_capability();
  if (rocm == nullptr || !rocm->hcu_768_vgpr() ||
      dot->opcode() != HloOpcode::kDot ||
      dot->shape().element_type() != F32 || dot->shape().is_dynamic() ||
      dot->shape().dimensions().size() != 2) {
    return false;
  }
  const auto& dims = dot->dot_dimension_numbers();
  if (!dims.lhs_batch_dimensions().empty() ||
      !dims.rhs_batch_dimensions().empty() ||
      dims.lhs_contracting_dimensions_size() != 1 ||
      dims.lhs_contracting_dimensions(0) != 1 ||
      dims.rhs_contracting_dimensions_size() != 1 ||
      dims.rhs_contracting_dimensions(0) != 0) {
    return false;
  }
  HloInstruction* lhs = dot->mutable_operand(0);
  if (lhs->opcode() != HloOpcode::kParameter) return false;
  HloInstruction* input = fusion->mutable_operand(lhs->parameter_number());
  HloInstruction* rows = input;
  HloFusionInstruction* producer = nullptr;
  if (input->opcode() == HloOpcode::kFusion) {
    producer = Cast<HloFusionInstruction>(input);
    if (producer->fusion_kind() != HloInstruction::FusionKind::kLoop ||
        producer->operand_count() != 1 ||
        producer->called_computation()->instruction_count() != 3) {
      return false;
    }
    rows = producer->called_computation()->root_instruction();
  }
  if (!HloPredicateIsOp<HloOpcode::kBitcast, HloOpcode::kReshape>(rows) ||
      rows->shape().is_dynamic() || rows->shape().element_type() != F32 ||
      rows->shape().dimensions().size() != 2) {
    return false;
  }
  HloInstruction* broadcast = rows->mutable_operand(0);
  const bool wrapped_broadcast = broadcast->opcode() == HloOpcode::kFusion;
  if (wrapped_broadcast) {
    producer = Cast<HloFusionInstruction>(broadcast);
    if (producer->fusion_kind() != HloInstruction::FusionKind::kLoop ||
        producer->operand_count() != 1 ||
        producer->called_computation()->instruction_count() != 2) {
      return false;
    }
    broadcast = producer->called_computation()->root_instruction();
  }
  if (broadcast->opcode() != HloOpcode::kBroadcast ||
      broadcast->shape().is_dynamic() ||
      broadcast->shape().dimensions().size() != 3 ||
      broadcast->dimensions().size() != 2 ||
      broadcast->dimensions(0) != 0 || broadcast->dimensions(1) != 2 ||
      broadcast->operand(0)->shape().dimensions().size() != 2 ||
      (producer != nullptr &&
       broadcast->operand(0)->opcode() != HloOpcode::kParameter)) {
    return false;
  }
  const int64_t repeats = broadcast->shape().dimensions(1);
  if (repeats <= 1 || (repeats & (repeats - 1)) != 0 ||
      config.block_m % repeats != 0 ||
      rows->shape().dimensions(0) !=
          broadcast->shape().dimensions(0) * repeats ||
      rows->shape().dimensions(1) != broadcast->shape().dimensions(2)) {
    return false;
  }
  if (producer != nullptr) {
    if (wrapped_broadcast) fusion->FuseInstruction(rows);
    fusion->MergeFusionInstruction(producer);
  } else {
    fusion->FuseInstruction(rows);
    fusion->FuseInstruction(broadcast);
  }
  return true;
}

class ConvertTritonGemmConfigVisitor : public DfsHloRewriteVisitor {
 public:
  explicit ConvertTritonGemmConfigVisitor(
      MLIRContext* mlir_context,
      const se::DeviceDescription& device_description)
      : mlir_context_(mlir_context), device_description_(device_description) {}

 private:
  absl::Status HandleFusion(HloInstruction* instruction) override {
    HloFusionInstruction* fusion = Cast<HloFusionInstruction>(instruction);
    // Check if we target this fusion.
    absl::StatusOr<TritonGemmConfig> config = GetTritonGemmConfig(*fusion);
    if (absl::IsNotFound(config.status())) {
      VLOG(2) << "Skipping fusion as it does not have a TritonGemmConfig";
      return absl::OkStatus();
    }
    ABSL_RETURN_IF_ERROR(config.status());
    return RewriteFusion(fusion, *config);
  }

  absl::Status RewriteFusion(HloFusionInstruction* fusion,
                             const TritonGemmConfig& config) {
    HloComputation* computation = fusion->called_computation();

    std::vector<HloOpcode> dot_opcodes = {HloOpcode::kDot};
    bool scaled_dot_enabled =
        IsScaledDotWithTritonEnabled(fusion->GetModule()->config());
    if (scaled_dot_enabled) {
      dot_opcodes.push_back(HloOpcode::kScaledDot);
    }
    HloInstruction* dot =
        hlo_query::GetFirstInstructionWithOpcode(*computation, dot_opcodes);
    if (dot == nullptr) {
      VLOG(2) << "Skipping fusion as it has no dot instruction";
      return absl::OkStatus();
    }

    ABSL_RETURN_IF_ERROR(FuseSelectedRegularRowBroadcast(
        fusion, dot, config, device_description_.gpu_compute_capability()).status());

    // Annotate the dot with the contraction tile size.
    ABSL_ASSIGN_OR_RETURN(xla::xtile::Tile tile_sizes,
                     dot->backend_config<xla::xtile::Tile>());
    tile_sizes.add_sizes(config.block_k);
    ABSL_RETURN_IF_ERROR(dot->set_backend_config(tile_sizes));

    // Annotate the fusion itself with the block-level parameters.
    ABSL_ASSIGN_OR_RETURN(GpuBackendConfig gpu_config,
                     fusion->backend_config<GpuBackendConfig>());
    FusionBackendConfig& backend_config =
        *gpu_config.mutable_fusion_backend_config();
    backend_config.clear_triton_gemm_config();
    backend_config.set_kind(kTritonNestedGemmFusionKind);

    ABSL_ASSIGN_OR_RETURN(BlockLevelParameters block_level_parameters,
                     FindBlockLevelParameters(dot, config, mlir_context_,
                                              device_description_));

    *backend_config.mutable_block_level_fusion_config() =
        block_level_parameters.ToBlockLevelFusionConfig();
    if (config.group_size > 1) {
      backend_config.mutable_block_level_fusion_config()->set_group_size(
          config.group_size);
    }
    ABSL_RETURN_IF_ERROR(fusion->set_backend_config(gpu_config));

    MarkAsChanged();
    if (CodegenDecision can_codegen_computation = IsTritonSupportedComputation(
            *fusion->called_computation(),
            device_description_.gpu_compute_capability());
        !scaled_dot_enabled && !can_codegen_computation) {
      return absl::InternalError(absl::StrCat(
          "Computation of fusion ", fusion->ToString(),
          " is not supported by Triton: ", can_codegen_computation.Explain()));
    }
    return absl::OkStatus();
  }

  MLIRContext* mlir_context_;
  const se::DeviceDescription& device_description_;
};

bool HasDenseRows(const Shape& shape) {
  if (!shape.IsArray() || !shape.has_layout() || !shape.is_static() ||
      shape.layout().tiles_size() != 0)
    return false;
  int rank = shape.dimensions().size();
  for (int i = 0; i < rank; ++i)
    if (shape.layout().minor_to_major(i) != rank - 1 - i) return false;
  return true;
}

// Match a complete normalized row on the contracting side of a batched
// matrix multiplication. A partial contraction would repeat or split the
// reduction. Restrict the fusion to dense, single-use values.
bool IsGatedRow(const HloInstruction* norm, int64_t k) {
  if (norm->opcode() != HloOpcode::kFusion || norm->user_count() != 1 ||
      norm->operand_count() != 1 || !HasDenseRows(norm->shape()) ||
      !HasDenseRows(norm->operand(0)->shape()) ||
      norm->shape().element_type() !=
          norm->operand(0)->shape().element_type() ||
      norm->shape().dimensions().size() < 2 ||
      norm->shape().dimensions().back() != k)
    return false;
  const auto* root = norm->fused_expression_root();
  if (root->opcode() == HloOpcode::kConvert) root = root->operand(0);
  if (root->opcode() != HloOpcode::kDivide ||
      root->shape().element_type() != F32)
    return false;
  auto* product = root->operand(0);
  auto* denominator = root->operand(1);
  if (product->opcode() != HloOpcode::kMultiply ||
      denominator->opcode() != HloOpcode::kBroadcast ||
      denominator->operand(0)->opcode() != HloOpcode::kAdd)
    return false;
  auto* reduction = denominator->operand(0)->operand(0);
  if (reduction->opcode() != HloOpcode::kReduce ||
      reduction->operand(0) != product || reduction->dimensions().size() != 1 ||
      reduction->dimensions()[0] != product->shape().dimensions().size() - 1 ||
      reduction->to_apply()->root_instruction()->opcode() != HloOpcode::kAdd)
    return false;
  auto* gate = product->operand(1);
  if (gate->opcode() != HloOpcode::kDivide ||
      gate->operand(1)->opcode() != HloOpcode::kAdd)
    return false;
  auto* exp = gate->operand(1)->operand(0);
  if (exp->opcode() != HloOpcode::kExp ||
      exp->operand(0)->opcode() != HloOpcode::kNegate ||
      exp->operand(0)->operand(0) != product->operand(0))
    return false;
  const HloInstruction* x = product->operand(0);
  if (x->opcode() == HloOpcode::kConvert) x = x->operand(0);
  if (x->opcode() == HloOpcode::kBitcast) x = x->operand(0);
  if (x->opcode() != HloOpcode::kParameter || !HasDenseRows(x->shape()) ||
      x->shape().dimensions().empty() || x->shape().dimensions().back() != k)
    return false;
  for (auto* inst : norm->fused_instructions()) {
    if (!HasDenseRows(inst->shape())) return false;
    if (!inst->IsElementwise() && inst->opcode() != HloOpcode::kParameter &&
        inst->opcode() != HloOpcode::kBitcast &&
        inst->opcode() != HloOpcode::kBroadcast &&
        inst->opcode() != HloOpcode::kConstant && inst != reduction)
      return false;
  }
  return true;
}

absl::StatusOr<bool> FuseGatedDot(HloInstruction* op,
                                  const se::DeviceDescription& device) {
  if (op->opcode() != HloOpcode::kFusion || op->operand_count() != 2)
    return false;
  auto* consumer = Cast<HloFusionInstruction>(op);
  auto* dot = consumer->fused_expression_root();
  if (dot->opcode() != HloOpcode::kDot || !HasDenseRows(dot->shape()) ||
      dot->shape().dimensions().size() != 3 ||
      !HasDenseRows(dot->operand(0)->shape()) ||
      !HasDenseRows(dot->operand(1)->shape()) ||
      dot->operand(1)->shape().dimensions().size() != 3 ||
      dot->precision_config().algorithm() != PrecisionConfig::ALG_UNSET ||
      dot->operand_count() != 2 ||
      dot->operand(0)->opcode() != HloOpcode::kParameter ||
      dot->operand(1)->opcode() != HloOpcode::kParameter ||
      dot->operand(0)->parameter_number() != 0 ||
      dot->operand(1)->parameter_number() != 1)
    return false;
  auto& dims = dot->dot_dimension_numbers();
  if (dims.lhs_batch_dimensions_size() != 1 ||
      dims.rhs_batch_dimensions_size() != 1 ||
      dims.lhs_batch_dimensions(0) != 0 || dims.rhs_batch_dimensions(0) != 0 ||
      dims.lhs_contracting_dimensions_size() != 1 ||
      dims.rhs_contracting_dimensions_size() != 1 ||
      dims.lhs_contracting_dimensions(0) != 2 ||
      dims.rhs_contracting_dimensions(0) != 1)
    return false;
  auto* view = consumer->mutable_operand(0);
  if (view->opcode() != HloOpcode::kBitcast || view->user_count() != 1 ||
      view->shape().dimensions().size() != 3 || view->HasControlDependencies())
    return false;
  auto type = dot->shape().element_type();
  if ((type != F16 && type != BF16 && type != F32) ||
      view->shape().element_type() != type ||
      consumer->operand(1)->shape().element_type() != type)
    return false;
  int64_t m = dot->shape().dimensions(1), n = dot->shape().dimensions(2);
  int64_t k = view->shape().dimensions(2);
  int64_t wave = device.threads_per_warp();
  bool is_f32 = type == F32;
  // Normalize each row once. For large FP32 RHS tiles use a smaller
  // group of rows so the two consecutive K slices fit the dot layout.
  // BF16 benefits from more work per wave at the same load vector width.
  constexpr int64_t kSliceBytes = 32 * 1024;
  const bool slice_rhs = is_f32 && k * n > kSliceBytes / sizeof(float);
  int64_t rows = is_f32 ? (slice_rhs ? wave / 4 : wave) : wave / 2;
  int64_t warps = rows / (type == BF16 ? 8 : 4);
  // Limit the row to two or four elements per lane and avoid partial
  // tiles or spilling the full K tile out of shared memory.
  if (wave != 64 || k < 2 * wave || k > 4 * wave || (k & (k - 1)) || n < 32 ||
      n > wave || (n & (n - 1)) || m % rows || m < rows ||
      wave * warps > device.threads_per_block_limit() ||
      k * std::max(rows, n) * (is_f32 ? 4 : 2) >
          device.shared_memory_per_block())
    return false;
  auto* producer = view->mutable_operand(0);
  if (!IsGatedRow(producer, k) || producer->HasControlDependencies())
    return false;
  auto* norm = Cast<HloFusionInstruction>(producer);
  ABSL_ASSIGN_OR_RETURN(auto config,
                        consumer->backend_config<GpuBackendConfig>());
  auto* backend = config.mutable_fusion_backend_config();
  if (backend->kind() != kTritonNestedGemmFusionKind) return false;
  ABSL_ASSIGN_OR_RETURN(auto producer_config,
                        norm->backend_config<GpuBackendConfig>());
  auto& producer_backend = producer_config.fusion_backend_config();
  auto& producer_tile = producer_backend.block_level_fusion_config();
  if (producer_backend.kind() != kTritonFusionKind ||
      producer_tile.output_tiles_size() != 1 || producer_tile.num_warps() < 1)
    return false;
  auto& tile = producer_tile.output_tiles(0);
  int rank = tile.sizes_size();
  if (rank < 2 || tile.sizes(rank - 1) != k ||
      tile.sizes(rank - 2) % producer_tile.num_warps())
    return false;
  // Match the standalone reduction's vector width. A different grouping
  // changes the rounding of the floating-point sum.
  if (!is_f32 &&
      tile.sizes(rank - 2) * k != producer_tile.num_warps() * wave * 4)
    return false;
  for (int i = 0; i < rank - 2; ++i)
    if (tile.sizes(i) != 1) return false;
  xtile::Tile contraction;
  contraction.add_sizes(k);
  ABSL_RETURN_IF_ERROR(dot->set_backend_config(contraction));
  auto* block = backend->mutable_block_level_fusion_config();
  block->Clear();
  auto* sizes = block->add_output_tiles();
  sizes->add_sizes(1);
  sizes->add_sizes(rows);
  sizes->add_sizes(n);
  block->set_num_warps(warps);
  block->set_num_stages(1);
  block->set_num_ctas(1);
  ABSL_RETURN_IF_ERROR(consumer->set_backend_config(config));
  // Retain the producer's casts, FP32 reduction and quotient. The existing
  // nested GEMM emitter consumes the normalized LHS from the same tile.
  consumer->FuseInstruction(view);
  ABSL_RETURN_IF_ERROR(consumer->parent()->RemoveInstruction(view));
  consumer->MergeFusionInstruction(norm);
  ABSL_RETURN_IF_ERROR(consumer->parent()->RemoveInstruction(norm));
  return true;
}

// Give the native loop emitter four 32-bit words per lane instead of four
// BF16 values. The outer bitcasts only change the buffer view. Keep both
// conversions and the operand order of the original FP32 multiply so that
// NaNs and rounding behave exactly as in the native scalar loop.
absl::Status PackBf16Scale(HloInstruction* loop, HloInstruction* source,
                           HloInstruction* scale) {
  using I = HloInstruction;
  auto* parent = loop->parent();
  const int64_t pairs = ShapeUtil::ElementsIn(loop->shape()) / 2;
  const Shape word = ShapeUtil::MakeShape(U32, {pairs});
  const Shape half = ShapeUtil::MakeShape(U16, {pairs});
  const Shape bf = ShapeUtil::MakeShape(BF16, {pairs});
  const Shape fp = ShapeUtil::MakeShape(F32, {pairs});
  auto* raw = parent->AddInstruction(I::CreateBitcast(word, source));
  HloComputation::Builder body("packed_scale");
  auto add = [&](std::unique_ptr<I> inst) {
    return body.AddInstruction(std::move(inst));
  };
  auto* values = add(I::CreateParameter(0, word, "values"));
  auto* coeff = add(I::CreateParameter(1, scale->shape(), "coeff"));
  auto* scalar = add(I::CreateBroadcast(fp, coeff, {}));
  auto* bits = add(I::CreateConstant(LiteralUtil::CreateR0<uint32_t>(16)));
  auto* shift = add(I::CreateBroadcast(word, bits, {}));
  auto scale_half = [&](I* v) {
    auto* truncated = add(I::CreateConvert(half, v));
    auto* x = add(I::CreateBitcastConvert(bf, truncated));
    auto* wide = add(I::CreateConvert(fp, x));
    auto* y = add(I::CreateBinary(fp, HloOpcode::kMultiply, wide, scalar));
    auto* narrow = add(I::CreateConvert(bf, y));
    auto* converted = add(I::CreateBitcastConvert(half, narrow));
    return add(I::CreateConvert(word, converted));
  };
  auto* lo = scale_half(values);
  auto* hi = scale_half(
      add(I::CreateBinary(word, HloOpcode::kShiftRightLogical, values, shift)));
  auto* shifted = add(I::CreateBinary(word, HloOpcode::kShiftLeft, hi, shift));
  auto* root = add(I::CreateBinary(word, HloOpcode::kOr, lo, shifted));
  auto* comp = parent->parent()->AddEmbeddedComputation(body.Build(root));
  auto* packed = parent->AddInstruction(
      I::CreateFusion(word, I::FusionKind::kLoop, {raw, scale}, comp));
  packed->set_metadata(loop->metadata());
  auto* result = parent->AddInstruction(I::CreateBitcast(loop->shape(), packed));
  return parent->ReplaceInstruction(loop, result);
}

// A scalar coefficient can be produced by the same tile that reduces the
// norm. Wait until the reduction has a Triton configuration. Doing this in
// priority fusion can turn the reduction into a sequential loop instead.
absl::StatusOr<bool> FuseNormScale(HloInstruction* loop,
                                   const se::DeviceDescription& device) {
  using Kind = HloInstruction::FusionKind;
  // Visit the consumer in postorder. A rewrite can remove both the norm
  // and this loop, so neither should be visited after the replacement.
  if (loop->opcode() != HloOpcode::kFusion ||
      loop->fusion_kind() != Kind::kLoop || loop->operand_count() != 2 ||
      !loop->shape().IsArray() || loop->shape().dimensions().empty() ||
      !loop->shape().is_static()) {
    return false;
  }
  auto* scale = loop->mutable_operand(
      ShapeUtil::IsScalar(loop->operand(0)->shape()) ? 0 : 1);
  if (scale->opcode() != HloOpcode::kFusion ||
      scale->fusion_kind() != Kind::kLoop ||
      !ShapeUtil::IsScalar(scale->shape()) || scale->operand_count() != 2 ||
      scale->user_count() != 1 || scale->HasControlDependencies() ||
      scale->HasSideEffect() || scale->IsRoot()) {
    return false;
  }
  const auto* clip = scale->fused_expression_root();
  if (clip->opcode() == HloOpcode::kConvert) clip = clip->operand(0);
  if (clip->opcode() != HloOpcode::kMinimum ||
      clip->operand(1)->opcode() != HloOpcode::kConstant ||
      clip->operand(0)->opcode() != HloOpcode::kDivide) {
    return false;
  }
  const auto* ratio = clip->operand(0);
  const auto* denom = ratio->operand(1);
  if (ratio->shape().element_type() != F32 ||
      ratio->operand(0)->opcode() != HloOpcode::kParameter ||
      denom->opcode() != HloOpcode::kAdd ||
      denom->operand(1)->opcode() != HloOpcode::kConstant ||
      denom->operand(0)->opcode() != HloOpcode::kParameter) {
    return false;
  }

  auto* norm = scale->mutable_operand(denom->operand(0)->parameter_number());
  if (norm->opcode() != HloOpcode::kFusion ||
      norm->fusion_kind() != Kind::kCustom || norm->user_count() != 1 ||
      norm->IsRoot() || norm->HasControlDependencies() || norm->HasSideEffect() ||
      !ShapeUtil::IsScalar(norm->shape()) ||
      norm->fused_expression_root()->opcode() != HloOpcode::kSqrt ||
      norm->fused_expression_root()->operand(0)->opcode() != HloOpcode::kReduce) {
    return false;
  }
  const auto& shape = loop->shape();
  auto type = shape.element_type();
  if (type != F16 && type != BF16 && type != F32) return false;
  auto* mul = loop->fused_expression_root();
  if (mul->opcode() == HloOpcode::kConvert) mul = mul->mutable_operand(0);
  if (mul->opcode() != HloOpcode::kMultiply) return false;
  auto* input = mul->mutable_operand(0);
  auto* factor = mul->mutable_operand(1);
  if (input->opcode() == HloOpcode::kBroadcast) std::swap(input, factor);
  if (input->opcode() == HloOpcode::kConvert) input = input->mutable_operand(0);
  if (input->opcode() != HloOpcode::kParameter || input->shape() != shape ||
      factor->opcode() != HloOpcode::kBroadcast ||
      factor->operand(0)->opcode() != HloOpcode::kParameter ||
      loop->operand(factor->operand(0)->parameter_number()) != scale) {
    return false;
  }

  ABSL_ASSIGN_OR_RETURN(auto config, norm->backend_config<GpuBackendConfig>());
  ABSL_ASSIGN_OR_RETURN(auto epilogue, scale->backend_config<GpuBackendConfig>());
  const auto& backend = config.fusion_backend_config();
  const auto& tile = backend.block_level_fusion_config();
  if (backend.kind() != kTritonFusionKind || tile.output_tiles_size() != 1 ||
      tile.output_tiles(0).sizes_size() != 0 || tile.num_warps() <= 0 ||
      config.operation_queue_id() != epilogue.operation_queue_id() ||
      !IsTritonSupportedComputation(*scale->fused_instructions_computation(),
                                    device.gpu_compute_capability())) {
    return false;
  }
  // Preserve the reduction's grouping and the order of all scalar operations.
  *epilogue.mutable_fusion_backend_config() = backend;
  ABSL_RETURN_IF_ERROR(scale->set_backend_config(epilogue));
  scale->set_fusion_kind(Kind::kCustom);
  scale->MergeFusionInstruction(norm);
  ABSL_RETURN_IF_ERROR(scale->parent()->RemoveInstruction(norm));

  // Pack only dense, complete vectors with enough work to fill the device.
  // Keep scheduled, sharded and non-default memory layouts unchanged.
  if (type == BF16 && shape.has_layout() && shape.layout().tiles_size() == 0 &&
      shape.layout().memory_space() == 0 &&
      shape.layout().element_size_in_bits() == 0 &&
      shape.dimensions_minor(0) % 8 == 0 && !loop->has_sharding() &&
      !loop->HasControlDependencies() && !loop->HasSideEffect() &&
      mul->shape().element_type() == F32 &&
      mul->operand(0)->opcode() == HloOpcode::kConvert &&
      mul->operand(0)->operand(0) == input && mul->operand(1) == factor &&
      loop->fused_expression_root()->opcode() == HloOpcode::kConvert &&
      ShapeUtil::ElementsIn(shape) >=
          8LL * device.threads_per_core_limit() * device.core_count()) {
    ABSL_ASSIGN_OR_RETURN(auto output, loop->backend_config<GpuBackendConfig>());
    if (output.operation_queue_id() == 0 &&
        !output.force_earliest_schedule()) {
      auto* source = loop->mutable_operand(input->parameter_number());
      ABSL_RETURN_IF_ERROR(PackBf16Scale(loop, source, scale));
    }
    return true;
  }

  // Vectorize contiguous half-precision scaling using 16 bytes per lane.
  // Leave widening multiplies and partial tiles with the native emitter.
  constexpr int kWarps = 4;
  const int64_t lanes = kWarps * device.threads_per_warp();
  const int64_t width = lanes * 8;
  if (type != F16 || mul != loop->fused_expression_root() ||
      input != mul->operand(0) || lanes <= 0 ||
      lanes > device.threads_per_block_limit() || !shape.has_layout() ||
      shape.dimensions_minor(0) % width != 0 ||
      ShapeUtil::ElementsIn(shape) / width < device.core_count() ||
      !IsTritonSupportedComputation(*loop->fused_instructions_computation(),
                                    device.gpu_compute_capability())) {
    return true;
  }
  ABSL_ASSIGN_OR_RETURN(auto output, loop->backend_config<GpuBackendConfig>());
  auto* fusion = output.mutable_fusion_backend_config();
  fusion->set_kind(kTritonFusionKind);
  auto* block = fusion->mutable_block_level_fusion_config();
  block->Clear();
  auto* sizes = block->add_output_tiles();
  for (int i = 0; i < shape.dimensions().size(); ++i) {
    sizes->add_sizes(i == shape.layout().minor_to_major(0) ? width : 1);
  }
  block->set_num_warps(kWarps);
  block->set_num_stages(1);
  block->set_num_ctas(1);
  // When both operands are NaNs, the native half multiply retains the input
  // payload. Quiet the input explicitly to avoid backend operand reordering.
  auto* body = loop->fused_instructions_computation();
  Shape pred = shape;
  pred.set_element_type(PRED);
  auto* nan = body->AddInstruction(HloInstruction::CreateCompare(
      pred, input, input, Comparison::Direction::kNe));
  auto* quiet = body->AddInstruction(
      HloInstruction::CreateBinary(shape, HloOpcode::kAdd, input, input));
  body->set_root_instruction(body->AddInstruction(HloInstruction::CreateTernary(
      shape, HloOpcode::kSelect, nan, quiet, mul)));
  ABSL_RETURN_IF_ERROR(loop->set_backend_config(output));
  loop->set_fusion_kind(Kind::kCustom);
  return true;
}

}  // namespace

absl::StatusOr<bool> FuseRegularRowsInSelectedTritonGemm(
    HloInstruction* instruction, const se::GpuComputeCapability& gpu_version) {
  if (instruction->opcode() != HloOpcode::kFusion) return false;
  auto* fusion = Cast<HloFusionInstruction>(instruction);
  ABSL_ASSIGN_OR_RETURN(auto backend, fusion->backend_config<GpuBackendConfig>());
  if (backend.fusion_backend_config().kind() != kTritonGemmFusionKind ||
      !backend.fusion_backend_config().has_triton_gemm_config()) {
    return false;
  }
  HloInstruction* dot = hlo_query::GetFirstInstructionWithOpcode(
      *fusion->called_computation(), HloOpcode::kDot);
  if (dot == nullptr) return false;
  ABSL_ASSIGN_OR_RETURN(TritonGemmConfig config, GetTritonGemmConfig(*fusion));
  return FuseSelectedRegularRowBroadcast(fusion, dot, config, gpu_version);
}


absl::StatusOr<bool> ConvertTritonGemmConfig::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  auto call_graph = CallGraph::Build(module, execution_threads);
  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    ConvertTritonGemmConfigVisitor visitor(mlir_context_, device_description_);
    ABSL_RETURN_IF_ERROR(computation->Accept(&visitor));
    changed |= visitor.changed();
    if (device_description_.gpu_compute_capability().IsRocm()) {
      for (auto* instruction : computation->MakeInstructionPostOrder()) {
        ABSL_ASSIGN_OR_RETURN(bool fused,
                              FuseNormScale(instruction, device_description_));
        changed |= fused;
      }
    }
    const char* flag = std::getenv("XLA_HCU_ENABLE_GATED_DOT_FUSION");
    if (flag && absl::string_view(flag) == "1" &&
        device_description_.gpu_compute_capability().IsRocm()) {
      for (auto* root : computation->MakeInstructionPostOrder()) {
        ABSL_ASSIGN_OR_RETURN(bool fused,
                              FuseGatedDot(root, device_description_));
        changed |= fused;
      }
    }
  }
  return changed;
}

// Finds the block-level parameters using the experimental TilingSpace
// propagation framework.
absl::StatusOr<BlockLevelParameters> FindBlockLevelParametersWithTilingSpace(
    const HloInstruction* dot, const TritonGemmConfig& config,
    MLIRContext* mlir_context,
    const se::DeviceDescription& device_description) {
  // M and N block sizes are defined at the fusion root output. However, because
  // the output shape may be transposed, elementwise fused, or broadcasted, M
  // and N can correspond to arbitrary dimensions at the root. This function
  // loops through all pairs of output dimensions (i, j) to place `block_m` and
  // `block_n` respectively, and maps these candidate outputs along with
  // `block_k` to the fusion's tiling space. It verifies that all constraints
  // are satisfied and that backward-propagating the root tile results in the
  // expected tile sizes [1, ..., 1, block_m, block_n] at the core `dot`
  // instruction.
  // TODO(b/515334583): when supported, we can propagate tile from the dot
  // directly, avoiding the need to play with the output tiles.
  using TilingSpace = experimental::TilingSpace;
  using DimensionSemantics = TilingSpace::DimensionSemantics;
  using DimensionInfo = TilingSpace::DimensionInfo;
  const HloComputation* computation = dot->parent();
  std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
      HloFusionAdaptor::ForComputation(computation);

  int64_t dot_rank = dot->shape().dimensions().size();
  if (dot_rank < 2) {
    return absl::InternalError(absl::StrCat(
        "Expected dot instruction shape to have rank >= 2, got ", dot_rank));
  }
  llvm::SmallVector<int64_t> expected_dot_tile_sizes(dot_rank - 2, 1);
  expected_dot_tile_sizes.append({config.block_m, config.block_n});
  int64_t root_rank =
      computation->root_instruction()->shape().dimensions().size();
  if (root_rank < 2) {
    return absl::InternalError(absl::StrCat(
        "Expected computation root shape to have rank >= 2, got ", root_rank));
  }
  llvm::SmallVector<int64_t> parallel_tile_sizes(root_rank - 2, 1);
  parallel_tile_sizes.append({config.block_m, config.block_n});
  absl::c_sort(parallel_tile_sizes);

  do {
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<experimental::TilingSpace> ts,
        experimental::TilingSpace::Create(*fusion_adaptor, mlir_context));
    llvm::SmallVector<int64_t> tile_sizes(ts->num_dimensions(), 1);
    for (const DimensionInfo& dim : ts->dimensions()) {
      if (dim.type == DimensionSemantics::kParallel) {
        if (dim.dim_position >= parallel_tile_sizes.size()) {
          return absl::InternalError(
              "Parallel dimension position out of bounds");
        }
        tile_sizes[dim.id.value()] = parallel_tile_sizes[dim.dim_position];
      } else if (dim.type == DimensionSemantics::kSequential &&
                 dim.hlo == dot) {
        tile_sizes[dim.id.value()] = config.block_k;
      }
    }
    absl::Status assign_status = ts->AssignTileSizes(tile_sizes);
    if (!assign_status.ok()) {
      VLOG(8) << "Skipping output tile sizes "
              << absl::StrJoin(parallel_tile_sizes, ",")
              << " as tiling assignment failed: " << assign_status.message();
      continue;
    }
    absl::StatusOr<experimental::TiledHloComputation> tiled_computation =
        experimental::TiledHloComputation::Tile(*fusion_adaptor, std::move(ts));
    if (!tiled_computation.ok()) {
      VLOG(8) << "Failed to tile the computation with output tile sizes "
              << absl::StrJoin(parallel_tile_sizes, ",")
              << " with error: " << tiled_computation.status().message();
      continue;
    }

    Decision verification_status = experimental::VerifyTritonConstraints(
        *tiled_computation, device_description);
    if (!verification_status) {
      VLOG(8) << "Candidate tiling violates Triton constraints: "
              << verification_status.Explain();
      continue;
    }
    // Finds the corresponding tiled instruction for its original HLO
    // instruction.
    auto tiled_dot =
        absl::c_find_if(tiled_computation->tiled_root_region().instructions(),
                        [&](const auto& tiled) { return tiled->hlo() == dot; });
    // That should never happen.
    CHECK(tiled_dot !=
          tiled_computation->tiled_root_region().instructions().end())
        << "Dot tiled instruction not found in tiled computation";
    absl::StatusOr<llvm::SmallVector<int64_t>> static_tile_sizes =
        tiled_dot->get()->tile().GetStaticTileSizes();
    if (!static_tile_sizes.ok()) {
      VLOG(8) << "Failed to get static tile sizes for dot instruction "
              << dot->ToString()
              << " with error: " << static_tile_sizes.status().message();
      continue;
    }

    if (*static_tile_sizes != expected_dot_tile_sizes) {
      VLOG(8) << "Skipping output tile sizes "
              << absl::StrJoin(parallel_tile_sizes, ",")
              << " as they don't produce expected dot tile sizes "
              << absl::StrJoin(expected_dot_tile_sizes, ",");
      continue;
    }

    BlockLevelParameters params;
    params.output_tile_sizes = {std::vector<int64_t>(
        parallel_tile_sizes.begin(), parallel_tile_sizes.end())};
    params.num_warps = config.num_warps;
    params.num_ctas = config.num_ctas;
    params.num_stages = config.num_stages;
    params.is_tma_allowed = config.is_tma_allowed;
    params.is_warp_specialization_allowed =
        config.is_warp_specialization_allowed;
    params.waves_per_eu = config.waves_per_eu;
    return params;
  } while (absl::c_next_permutation(parallel_tile_sizes));

  return absl::InternalError(
      "Couldn't find output tile sizes that satisfy TilingSpace constraints");
}

absl::StatusOr<BlockLevelParameters> FindBlockLevelParameters(
    const HloInstruction* dot, const TritonGemmConfig& config,
    MLIRContext* mlir_context,
    const se::DeviceDescription& device_description) {
  ABSL_RETURN_IF_ERROR(IsDot(*dot));
  // This logic only works for a very narrow subset of fusions: dot is the only
  // instruction that have a contracting dimension and all tile sizes except
  // m, n, and k are 1.
  const HloComputation* computation = dot->parent();
  if (dot->GetModule()
          ->config()
          .debug_options()
          .xla_gpu_experimental_enable_tiling_propagation()) {
    return FindBlockLevelParametersWithTilingSpace(dot, config, mlir_context,
                                                   device_description);
  }

  VLOG(3) << "FindOutputTileSizesForEpilogue of computation: "
          << computation->ToString();
  SymbolicTileAnalysisOrError analysis_or =
      SymbolicTileAnalysis::AnalyzeComputation(
          *computation, mlir_context,
          TritonEmitterConstraints::GetBuilder(device_description));

  if (const auto* fusion_decision = std::get_if<FusionDecision>(&analysis_or)) {
    std::unique_ptr<HloModule> extracted_computation_module =
        ExtractInstructionIntoNewModule(*computation->FusionInstruction());
    return absl::InternalError(absl::StrCat(
        "Failed to analyze the computation (", fusion_decision->Explain(),
        "):\n", extracted_computation_module->ToString()));
  }

  const auto& analysis = std::get<SymbolicTileAnalysis>(analysis_or);
  const auto& tiled_instructions = analysis.GetSymbolicTiledHloComputation();
  auto is_dot = [&](const auto& instr) { return instr->hlo() == dot; };
  auto tiled_dot_it = absl::c_find_if(tiled_instructions, is_dot);
  if (tiled_dot_it == tiled_instructions.end()) {
    return absl::InternalError(absl::StrCat(
        "Couldn't find a symbolic tiled instruction for ", dot->ToString()));
  }
  const SymbolicTiledHloInstruction& tiled_dot = **tiled_dot_it;

  auto get_tile_sizes = [&](int64_t rank) {
    QCHECK_GE(rank, 2) << "Expected at least rank 2 for the dot, got " << rank
                       << " in computation " << computation->ToString();
    // We always expect the shape to be [1, ..., block_m, block_n], by
    // construction of GemmFusions.
    llvm::SmallVector<int64_t> tile_sizes(rank - 2, 1);
    tile_sizes.append({config.block_m, config.block_n});
    return tile_sizes;
  };

  VLOG(3) << "FindOutputTileSizesForEpilogue: dot shape: "
          << dot->shape().ToString();
  auto expected_dot_tile_sizes =
      get_tile_sizes(dot->shape().dimensions().size());
  VLOG(2) << "FindOutputTileSizesForEpilogue: " << tiled_dot.ToString()
          << "\nConstraints: "
          << analysis.GetTilingSpecification().constraints().ToString(
                 analysis.GetTilingSpecification().num_parameters())
          << "Expected dot tile sizes: "
          << absl::StrJoin(expected_dot_tile_sizes, " ");

  // Try all permutations of the dot tile sizes to see if any of them satisfy
  // the constraints of the analysis and map to the given config of the dot.
  int64_t out_rank =
      computation->root_instruction()->shape().dimensions().size();
  VLOG(3) << "FindOutputTileSizesForEpilogue: computation root shape: "
          << computation->root_instruction()->shape().ToString();
  llvm::SmallVector<int64_t> output_tile_sizes = get_tile_sizes(out_rank);

  absl::c_sort(output_tile_sizes);

  const TilingSpecification& tiling_specification =
      analysis.GetTilingSpecification();

  do {
    VLOG(4) << "trying output_tile_sizes = ("
            << absl::StrJoin(output_tile_sizes, ",") << ")";
    Tiling::TileMapping tile_mapping;
    tile_mapping[dot] = {config.block_k};
    // If the `dot` is a root, we need to assign both the hidden parameter and
    // the output parameters to it.
    if (dot->IsRoot()) {
      tile_mapping[dot].insert(tile_mapping[dot].end(),
                               output_tile_sizes.begin(),
                               output_tile_sizes.end());
    } else {
      tile_mapping[dot->parent()->root_instruction()] = {
          output_tile_sizes.begin(), output_tile_sizes.end()};
    }

    Tiling tiling(std::move(tile_mapping));
    ABSL_ASSIGN_OR_RETURN(bool parameters_satisfy_constraints,
                     analysis.ParametersSatisfyConstraints(tiling));
    if (!parameters_satisfy_constraints) {
      VLOG(4) << "Parameters don't satisfy constraints";
      continue;
    }
    ABSL_ASSIGN_OR_RETURN(FlatTiling flat_tiling_parameters,
                     tiling.Flatten(tiling_specification));
    llvm::SmallVector<int64_t> mapped_dot_tile_sizes =
        EvaluateTileSizes(tiled_dot.symbolic_tile(), flat_tiling_parameters);
    if (mapped_dot_tile_sizes == expected_dot_tile_sizes) {
      BlockLevelParameters params;
      params.output_tile_sizes = {std::vector<int64_t>(
          output_tile_sizes.begin(), output_tile_sizes.end())};
      params.num_warps = config.num_warps;
      params.num_ctas = config.num_ctas;
      params.num_stages = config.num_stages;
      params.is_tma_allowed = config.is_tma_allowed;
      params.is_warp_specialization_allowed =
          config.is_warp_specialization_allowed;
      params.waves_per_eu = config.waves_per_eu;
      return params;
    }
    VLOG(4) << "mapped_dot_tile_sizes: "
            << absl::StrJoin(mapped_dot_tile_sizes, ",")
            << " != " << absl::StrJoin(expected_dot_tile_sizes, ",");
  } while (absl::c_next_permutation(output_tile_sizes));

  return absl::InternalError(absl::StrCat(
      "Couldn't find output tile sizes that satisfy ", tiled_dot.ToString()));
}

}  // namespace xla::gpu
