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

#include "xla/backends/gpu/transforms/triton_row_quantization_rewriter.h"

#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/transforms/triton_row_quantization_common.h"
#include "xla/service/gpu/rocm_optimization_profile.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {

using namespace row_quantization;

absl::StatusOr<bool> TritonRowQuantizationRewriter::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  const DebugOptions& options = module->config().debug_options();
  if (!GetRocmOptimizationProfile(device_info_.gpu_compute_capability())
           .policy.enable_triton_row_quant_rewriter ||
      device_info_.threads_per_warp() != 64 ||
      device_info_.threads_per_block_limit() < 128 || module->has_schedule() ||
      options.xla_gpu_ftz() || options.xla_gpu_enable_fast_min_max() ||
      options.xla_gpu_experimental_enable_tiling_propagation()) {
    return false;
  }
  bool has_alias = false;
  module->input_output_alias_config().ForEachAlias(
      [&](const auto&, const auto&) { has_alias = true; });
  const bool allow_low_precision_rewrite =
      !has_alias && !options.xla_enable_fast_math();
  bool changed = false;
  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    std::vector<HloInstruction*> indexer_scales;
    std::vector<HloInstruction*> rotary_scales;
    std::vector<HloInstruction*> rotary_quantizers;
    std::vector<HloInstruction*> fp16_dequantizers;
    std::vector<HloInstruction*> bf16_dequantizers;
    std::vector<HloInstruction*> low_precision_rms_scales;
    for (HloInstruction* instruction : computation->instructions()) {
      if (instruction->IsCustomFusion() &&
          instruction->shape().element_type() == S8 &&
          instruction->shape().dimensions().size() == 3) {
        rotary_quantizers.push_back(instruction);
      }
      if (instruction->IsLoopFusion() &&
          HasShape(*instruction, F32, {kIndexerRows, 1})) {
        indexer_scales.push_back(instruction);
      }
      if (IsRotaryScale(*instruction)) {
        rotary_scales.push_back(instruction);
      }
      if (allow_low_precision_rewrite && instruction->IsCustomFusion() &&
          instruction->shape().IsArray() && instruction->shape().is_static() &&
          instruction->shape().dimensions().size() == 1 &&
          instruction->shape().dimensions(0) >= 256 &&
          instruction->shape().dimensions(0) % 2 == 0 &&
          (instruction->shape().element_type() == F16 ||
           instruction->shape().element_type() == F32 ||
           instruction->shape().element_type() == BF16)) {
        low_precision_rms_scales.push_back(instruction);
      }
      ABSL_ASSIGN_OR_RETURN(
          bool tuned,
          TryTuneRmsScale(instruction, device_info_, mlir_context_));
      changed |= tuned;
      if (instruction->shape().element_type() == F16 &&
          instruction->IsLoopFusion()) {
        fp16_dequantizers.push_back(instruction);
      }
      if (instruction->shape().element_type() == BF16 &&
          instruction->IsLoopFusion()) {
        bf16_dequantizers.push_back(instruction);
      }
    }
    for (HloInstruction* instruction : fp16_dequantizers) {
      auto backend = RowDequantizationConfig(*instruction, device_info_);
      if (backend.has_value()) {
        ABSL_ASSIGN_OR_RETURN(bool widened, TryUseWideFp16Dequantization(
                                                instruction, *backend,
                                                device_info_, mlir_context_));
        changed |= widened;
      }
    }
    for (HloInstruction* instruction : bf16_dequantizers) {
      auto backend = RowDequantizationConfig(*instruction, device_info_);
      if (backend.has_value()) {
        ABSL_ASSIGN_OR_RETURN(bool inlined, TryInlineBf16DequantizationRows(
                                                instruction, *backend,
                                                device_info_, mlir_context_));
        changed |= inlined;
      }
    }
    for (HloInstruction* quantizer : rotary_quantizers) {
      ABSL_ASSIGN_OR_RETURN(
          bool fused,
          TryFuseRotaryRowQuantization(quantizer, device_info_, mlir_context_));
      changed |= fused;
    }
    for (HloInstruction* scale : indexer_scales) {
      ABSL_ASSIGN_OR_RETURN(
          bool fused, TryFuseFp32RotaryIndexerQuantization(scale, device_info_,
                                                           mlir_context_));
      changed |= fused;
    }
    for (HloInstruction* scale : rotary_scales) {
      ABSL_ASSIGN_OR_RETURN(bool fused, TryFuseInverseRotaryQuantization(
                                            scale, device_info_, mlir_context_,
                                            allow_low_precision_rewrite));
      changed |= fused;
    }
    if (!low_precision_rms_scales.empty() && !computation->HasSideEffect()) {
      for (HloInstruction* scale : low_precision_rms_scales) {
        ABSL_ASSIGN_OR_RETURN(
            bool fused, TryFuseLowPrecisionRmsQuantization(scale, device_info_,
                                                           mlir_context_));
        changed |= fused;
      }
    }
    if (allow_low_precision_rewrite && !computation->HasSideEffect()) {
      ABSL_ASSIGN_OR_RETURN(
          bool fused, TryFuseRowAbsmaxQuantization(*computation, device_info_,
                                                   mlir_context_));
      changed |= fused;
    }
  }
  return changed;
}

}  // namespace xla::gpu
