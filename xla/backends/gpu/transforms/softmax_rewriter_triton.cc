// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Modified by Hygon Information Technology Co., Ltd., 2026.

/* Copyright 2023 The OpenXLA Authors.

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

#include "xla/backends/gpu/transforms/softmax_rewriter_triton.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/literal_util.h"
#include "xla/backends/gpu/codegen/triton/support.h"
#include "xla/backends/gpu/transforms/reduction_dimension_grouper.h"
#include "xla/backends/gpu/transforms/reduction_splitter.h"
#include "xla/backends/gpu/transforms/tree_reduction_rewriter.h"
#include "xla/codegen/tiling/experimental/tiled_hlo.h"
#include "xla/codegen/tiling/experimental/tiling_space.h"
#include "xla/codegen/tiling/symbolic_tile_analysis.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/pass/hlo_pass_fix.h"
#include "xla/hlo/pass/hlo_pass_pipeline.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/layout_util.h"
#include "xla/literal_util.h"
#include "xla/primitive_util.h"
#include "xla/service/decision.h"
#include "xla/service/gpu/alias_info.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/fusion_pipeline.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/service/gpu/model/fusion_analysis_cache.h"
#include "xla/service/gpu/model/gpu_hlo_cost_analysis.h"
#include "xla/service/gpu/model/gpu_indexing_performance_model.h"
#include "xla/service/gpu/model/gpu_performance_model.h"
#include "xla/service/gpu/model/gpu_performance_model_base.h"
#include "xla/service/gpu/model/triton_emitter_constraints.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/service/instruction_fusion.h"
#include "xla/shape.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tools/hlo_decomposer.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

using ::mlir::MLIRContext;

using hlo_query::IsBroadcastOfParameter;
using hlo_query::IsBroadcastOfScalarConstant;

bool HasDefaultLayout(const Shape& shape) {
  return shape.has_layout() &&
         LayoutUtil::IsMonotonicWithDim0Major(shape.layout());
}

inline bool HasOneUse(const HloInstruction* instr) {
  return instr->user_count() == 1;
}

// Chooses which operand to use for fusion processing. Taking in a unary or
// binary instruction, returns the first non-splat operand. If none is
// present, returns any operand.
HloInstruction* ChooseOperandForFusionProcessing(HloInstruction* instr) {
  CHECK_GT(instr->operand_count(), 0);
  CHECK_LE(instr->operand_count(), 2);

  if (instr->operand_count() > 1 &&
      (IsBroadcastOfScalarConstant(*instr->operand(0)) ||
       IsBroadcastOfParameter(*instr->operand(0)))) {
    return instr->mutable_operand(1);
  }
  return instr->mutable_operand(0);
}

bool IsTriviallyFusible(HloInstruction* instr,
                        const se::GpuComputeCapability& gpu_version,
                        int num_allowed_users = 1) {
  // Checks whether an op is trivially fusible. An op is said to be trivially
  // fusible if it does not increase the amount of memory read/written by the
  // resulting fusion, is compatible with any chosen tiling, and can be
  // codegen'd using Triton. The op is allowed to have up to num_allowed_users
  // users.
  if (instr->user_count() > num_allowed_users ||
      !HasDefaultLayout(instr->shape())) {
    return false;
  }

  if (HloPredicateIsOp<HloOpcode::kBitcast>(instr)) {
    return true;
  }

  if (instr->IsElementwise() && instr->operand_count() == 1) {
    return static_cast<bool>(IsTritonSupportedInstruction(*instr, gpu_version));
  }

  // Elementwise binary ops are trivially fusible if the operands are the same,
  // or if exactly one of the operands is a splat constant.
  if (instr->IsElementwiseBinary()) {
    const HloInstruction* operand_0 = instr->operand(0);
    const HloInstruction* operand_1 = instr->operand(1);

    // Elementwise binary ops should be fused if both operands are the same and
    // if the operand is triton supported.
    if (operand_0 == operand_1) {
      return static_cast<bool>(
          IsTritonSupportedInstruction(*instr, gpu_version));
    }

    // For simplicity we only fuse elementwise binary ops with splat operands
    // if they contain one non-splat operand.
    if ((IsBroadcastOfScalarConstant(*operand_0) ||
         IsBroadcastOfParameter(*operand_0)) ^
        (IsBroadcastOfScalarConstant(*operand_1) ||
         IsBroadcastOfParameter(*operand_1))) {
      return static_cast<bool>(
          IsTritonSupportedInstruction(*instr, gpu_version));
    }
  }

  return false;
}

// Returns true if a trivially connected producer of 'consumer' with opcode
// 'opcode' exists. If such an instruction is found, the value of 'producer' is
// set to it. The definition of "trivial" operations is as given in
// 'IsTriviallyFusible'.
bool TrivialEdge(HloInstruction** producer, HloInstruction* consumer,
                 HloOpcode opcode,
                 const se::GpuComputeCapability& gpu_version) {
  while (consumer->opcode() != opcode) {
    if (IsTriviallyFusible(consumer, gpu_version)) {
      consumer = ChooseOperandForFusionProcessing(consumer);
    } else {
      return false;
    }
  }

  *producer = consumer;
  return true;
}

bool IsTriviallyConnectedProducerOf(
    HloInstruction* producer, HloInstruction* consumer,
    const se::GpuComputeCapability& gpu_version) {
  if (producer == consumer) {
    return true;
  }

  HloInstruction* found_producer = consumer;
  while (
      TrivialEdge(&found_producer, consumer, producer->opcode(), gpu_version)) {
    if (found_producer == producer) {
      return true;
    }

    if (!IsTriviallyFusible(found_producer, gpu_version)) {
      return false;
    }

    consumer = found_producer->mutable_operand(0);
  }

  return false;
}

// Removes the round trips through the low precision type that `FloatNormalization` necessarily leaves behind inside a normalization epilogue, i.e.
bool CollapseRedundantLowPrecisionRoundTrips(HloComputation* computation) {
  bool changed = false;
  for (HloInstruction* wide : computation->MakeInstructionPostOrder()) {
    if (wide->opcode() != HloOpcode::kConvert) continue;
    const PrimitiveType wide_type = wide->shape().element_type();
    if (!primitive_util::IsFloatingPointType(wide_type)) continue;

    // Step through optional broadcast and bitcast between narrow and wide converts.
    HloInstruction* carrier = wide->mutable_operand(0);
    const HloInstruction* broadcast = nullptr;
    const HloInstruction* bitcast = nullptr;
    if (carrier->opcode() == HloOpcode::kBroadcast) {
      broadcast = carrier;
      carrier = carrier->mutable_operand(0);
    }
    if (carrier->opcode() == HloOpcode::kBitcast) {
      bitcast = carrier;
      carrier = carrier->mutable_operand(0);
    }

    if (carrier->opcode() != HloOpcode::kConvert) continue;
    const PrimitiveType narrow_type = carrier->shape().element_type();
    if (!primitive_util::IsFloatingPointType(narrow_type)) continue;
    if (primitive_util::BitWidth(narrow_type) >=
        primitive_util::BitWidth(wide_type)) {
      continue;
    }
    HloInstruction* source = carrier->mutable_operand(0);
    if (source->shape().element_type() != wide_type) continue;
    if (carrier->user_count() != 1 ||
        (bitcast != nullptr && bitcast->user_count() != 1) ||
        (broadcast != nullptr && broadcast->user_count() != 1)) {
      continue;
    }

    HloInstruction* replacement = source;
    if (bitcast != nullptr) {
      Shape bc_shape = bitcast->shape();
      bc_shape.set_element_type(wide_type);
      replacement = computation->AddInstruction(
          HloInstruction::CreateBitcast(bc_shape, replacement));
    }
    if (broadcast != nullptr) {
      replacement = computation->AddInstruction(HloInstruction::CreateBroadcast(
          wide->shape(), replacement, broadcast->dimensions()));
    }
    ABSL_CHECK_OK(computation->ReplaceInstruction(wide, replacement));
    changed = true;
  }
  return changed;
}

// Creates a fusion corresponding to the input diamond. The resulting
// fusion instruction is added to the module, but is not yet inserted into the
// graph as a replacement of the original instructions.
//
// TODO(b/347956491): this awkward abstraction is needed to work around
// limitations of HloFusionAdaptor, which underpins the implementation of
// SymbolicTileAnalysis. We need to come up with a better solution.
absl::StatusOr<HloFusionInstruction*> MakeFusionForDiamond(
    const DiamondDescriptor& diamond) {
  auto [root, producer] = diamond;

  std::string suggested_name = "triton_softmax";
  HloComputation::Builder builder(absl::StrCat(suggested_name, "_computation"));
  // Original instruction -> fused one.
  absl::flat_hash_map<const HloInstruction*, HloInstruction*>
      old_to_new_mapping;

  int param = 0;
  old_to_new_mapping[producer] =
      builder.AddInstruction(HloInstruction::CreateParameter(
          param, producer->shape(), absl::StrCat("parameter_", param)));
  param++;

  std::vector<HloInstruction*> parameters = {producer};

  std::function<void(HloInstruction*)> create_computation =
      [&](HloInstruction* instr) -> void {
    if (old_to_new_mapping.contains(instr)) {
      return;
    }
    std::vector<HloInstruction*> new_operands;
    for (HloInstruction* operand : instr->mutable_operands()) {
      create_computation(operand);
      new_operands.push_back(old_to_new_mapping[operand]);
    }
    if (HloPredicateIsOp<HloOpcode::kParameter>(instr)) {
      old_to_new_mapping[instr] =
          builder.AddInstruction(HloInstruction::CreateParameter(
              param, instr->shape(), absl::StrCat("parameter_", param)));
      parameters.push_back(instr);
      param++;
    } else {
      old_to_new_mapping[instr] = builder.AddInstruction(
          instr->CloneWithNewOperands(instr->shape(), new_operands));
    }
  };
  create_computation(root);

  HloComputation* computation =
      root->GetModule()->AddComputationAndUnifyNamesAndIds(builder.Build(),
                                                           /*is_entry=*/false);

  // Mirror `SimplifyFPConversions` inside the fusion, which cannot see it.
  if (root->GetModule()
          ->config()
          .debug_options()
          .xla_allow_excess_precision()) {
    CollapseRedundantLowPrecisionRoundTrips(computation);
  }

  HloInstruction* normalization_fusion =
      root->parent()->AddInstruction(HloInstruction::CreateFusion(
          root->shape(), HloInstruction::FusionKind::kCustom, parameters,
          computation));

  normalization_fusion->GetModule()->SetAndUniquifyInstrName(
      normalization_fusion, "triton_softmax");
  ABSL_ASSIGN_OR_RETURN(auto gpu_config,
                   normalization_fusion->backend_config<GpuBackendConfig>());
  FusionBackendConfig& backend_config =
      *gpu_config.mutable_fusion_backend_config();
  backend_config.set_kind(kTritonFusionKind);
  ABSL_RETURN_IF_ERROR(normalization_fusion->set_backend_config(gpu_config));
  return xla::Cast<HloFusionInstruction>(normalization_fusion);
}

// Runs an HLO pipeline to convert the `module` to the stage as it would look
// like in the main XLA:GPU compilation pipeline if the normalization diamond
// were not fused by SoftmaxRewriterTriton.
//
// Before the FusionPipeline, this function runs passes that are relevant to the
// instructions in the normalization diamond and are placed between
// SoftmaxRewriterTriton and PriorityFusion in the main compilation pipeline:
// passes that rewrite and split reductions.
absl::Status RunFusionPipeline(
    HloModule* module, const se::DeviceDescription& device_info,
    const HloCostAnalysis::ShapeSizeFunction& shape_size,
    const GpuAliasInfo* alias_info, MLIRContext* mlir_context) {
  HloPassPipeline reduction_pipeline("reduction_pipeline");
  // Passes that run after SoftmaxRewriterTriton and before PriorityFusion and
  // transform reductions.
  reduction_pipeline.AddPass<ReductionDimensionGrouper>();
  reduction_pipeline.AddPass<HloPassFix<ReductionSplitter>>(
      device_info,
      /*ignore_small_reduce_dims=*/false);
  reduction_pipeline.AddPass<HloPassFix<TreeReductionRewriter>>(device_info);

  ABSL_RETURN_IF_ERROR(reduction_pipeline.Run(module).status());

  return FusionPipeline(module->config().debug_options(), shape_size,
                        alias_info, /*thread_pool=*/nullptr, device_info,
                        mlir_context)
      .Run(module)
      .status();
}

// Returns a run time estimate for instructions in the `fusion` if they were
// fused without SoftmaxRewriterTriton.
//
// This can help us understand how effective `ReductionSplitter` and
// `PriorityFusion` are for this fusion.
//
// In the bigger module, the instructions in the normalization diamond will be
// fused with other instructions around it, so it's not an exact estimate, but
// should be a good enough approximation.
absl::StatusOr<absl::Duration>
EstimateOptimizedHloRunTimeWithoutSoftMaxRewriterTriton(
    const HloFusionInstruction* fusion,
    const se::DeviceDescription& device_info,
    const HloCostAnalysis::ShapeSizeFunction& shape_size,
    const GpuAliasInfo* alias_info, MLIRContext* mlir_context) {
  auto new_module = ExtractComputationIntoNewModule(
      *fusion->fused_instructions_computation());

  // After this call, the `new_module` will have instruction fused without
  // SoftmaxRewriterTriton.
  ABSL_RETURN_IF_ERROR(RunFusionPipeline(new_module.get(), device_info, shape_size,
                                    alias_info, mlir_context));

  VLOG(3) << "priority fusion module: " << new_module->ToString();

  HloComputation* entry_computation = new_module->entry_computation();
  GpuHloCostAnalysis::Options cost_analysis_options{
      shape_size,
      /*per_second_rates=*/{},
      /*min_latencies_seconds=*/{},
      /*count_multiple_input_accesses=*/true};
  GpuHloCostAnalysis cost_analysis(cost_analysis_options, device_info);
  ABSL_RETURN_IF_ERROR(entry_computation->Accept(&cost_analysis));

  absl::Duration total_run_time = absl::ZeroDuration();

  GpuPerformanceModelOwning gpu_performance_model(device_info);
  for (const HloInstruction* instr : entry_computation->instructions()) {
    total_run_time += gpu_performance_model.Get()
                          .EstimateRunTimeForInstruction(instr, &cost_analysis)
                          .exec_time;
  }

  return total_run_time;
}

// Returns an empty `FusionDecision` if the normalization diamond should be
// fused together. In that case, also chooses and tests the best block level
// parameters. Otherwise, returns a `FusionDecision` with an explanation why the
// normalization diamond should not be fused.
//
// If `use_cost_model_to_evaluate_fusions` is set to `true`, the function will
// also use the Cost Model to estimate the run time of the fused and unfused
// versions of the normalization diamond. If the fused version is slower,
// returns a `FusionDecision` to indicate that the function should not happen.
absl::StatusOr<FusionDecision>
DecideIfShouldFuseAndMaybeSetBlockLevelParameters(
    HloFusionInstruction* normalization_fusion,
    GpuPerformanceModelWithIndexingAnalysis& indexing_performance_model,
    const se::DeviceDescription& device_info,
    const HloCostAnalysis::ShapeSizeFunction& shape_size,
    const GpuAliasInfo* alias_info, MLIRContext* mlir_context,
    bool use_cost_model_to_evaluate_fusions) {
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(normalization_fusion);

  ABSL_ASSIGN_OR_RETURN(
      TiledRunTimeDataOrError tiled_runtime_data_or,
      indexing_performance_model.TryFindBestTilingForFusion(*fusion_adaptor));

  if (const auto* fusion_decision =
          std::get_if<FusionDecision>(&tiled_runtime_data_or)) {
    return FusionDecision::Forbid(absl::StrCat("SymbolicTileAnalysis failed: ",
                                               fusion_decision->Explain()));
  }

  TiledRunTimeData tiled_runtime_data =
      std::get<TiledRunTimeData>(std::move(tiled_runtime_data_or));

  if (use_cost_model_to_evaluate_fusions) {
    ABSL_ASSIGN_OR_RETURN(absl::Duration run_time_without_softmax_rewriter,
                     EstimateOptimizedHloRunTimeWithoutSoftMaxRewriterTriton(
                         normalization_fusion, device_info, shape_size,
                         alias_info, mlir_context));

    VLOG(2) << "run time estimate if normalization diamond fused together: "
            << tiled_runtime_data.runtime_data.exec_time;
    VLOG(2)
        << "run time estimate if normalization diamond is not fused together: "
        << run_time_without_softmax_rewriter;

    if (run_time_without_softmax_rewriter <
        tiled_runtime_data.runtime_data.exec_time) {
      return FusionDecision::Forbid(
          "Run time estimate for without applying the custom normalization "
          "rewrite is faster.");
    }
  }

  ABSL_ASSIGN_OR_RETURN(auto backend_config,
                   normalization_fusion->backend_config<GpuBackendConfig>());
  *backend_config.mutable_fusion_backend_config()
       ->mutable_block_level_fusion_config() =
      tiled_runtime_data.block_level_parameters.ToBlockLevelFusionConfig();
  ABSL_RETURN_IF_ERROR(normalization_fusion->set_backend_config(backend_config));
  VLOG(2) << "Fusing with backend config: " << backend_config.DebugString();

  return FusionDecision::Allow();
}

absl::StatusOr<bool> MaybeFuseDiamondImpl(
    const DiamondDescriptor& diamond,
    GpuPerformanceModelWithIndexingAnalysis& indexing_performance_model,
    const se::DeviceDescription& device_info,
    const HloCostAnalysis::ShapeSizeFunction& shape_size,
    const GpuAliasInfo* alias_info, MLIRContext* mlir_context,
    bool use_cost_model_to_evaluate_fusions) {
  ABSL_ASSIGN_OR_RETURN(HloFusionInstruction * normalization_fusion,
                   MakeFusionForDiamond(diamond));
  HloInstruction* root = diamond.root;

  VLOG(2) << "MaybeFuseDiamondImpl: " << normalization_fusion->ToString();

  ABSL_ASSIGN_OR_RETURN(FusionDecision fusion_decision,
                   DecideIfShouldFuseAndMaybeSetBlockLevelParameters(
                       normalization_fusion, indexing_performance_model,
                       device_info, shape_size, alias_info, mlir_context,
                       use_cost_model_to_evaluate_fusions));

  if (fusion_decision.IsForbidden()) {
    VLOG(2) << "Not fusing: " << fusion_decision.Explain();
    normalization_fusion->DetachFromOperandsAndUsers();
    ABSL_RETURN_IF_ERROR(normalization_fusion->parent()->RemoveInstruction(
        normalization_fusion));
    return false;
  }

  if (root->IsRoot()) {
    root->parent()->set_root_instruction(normalization_fusion);
    ABSL_RETURN_IF_ERROR(root->parent()->RemoveInstructionAndUnusedOperands(root));
  } else {
    ABSL_RETURN_IF_ERROR(
        root->parent()->ReplaceInstruction(root, normalization_fusion));
  }
  return true;
}

// Returns `true` if the diamond passed as a parameter can be tiled correctly
// using `SymbolicTileAnalysis`.
absl::StatusOr<bool> CanSymbolicTileAnalysisTileDiamond(
    const DiamondDescriptor& diamond,
    const se::DeviceDescription& device_info) {
  ABSL_ASSIGN_OR_RETURN(HloFusionInstruction * normalization_fusion,
                   MakeFusionForDiamond(diamond));
  mlir::MLIRContext mlir_context;
  bool use_experimental_tiling =
      normalization_fusion->GetModule()
          ->config()
          .debug_options()
          .xla_gpu_experimental_enable_tiling_propagation();

  bool can_tile = false;
  if (use_experimental_tiling) {
    using experimental::TiledHloComputation;
    using experimental::TilingSpace;
    std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
        HloFusionAdaptor::ForInstruction(normalization_fusion);
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<TilingSpace> tiling_space,
                     TilingSpace::Create(*fusion_adaptor, &mlir_context));
    absl::StatusOr<TiledHloComputation> tiled_computation_or =
        TiledHloComputation::Tile(*fusion_adaptor, std::move(tiling_space));
    // We don't have concrete tile sizes here and don't validate Triton
    // constraints here.
    if (!tiled_computation_or.ok()) {
      VLOG(2) << absl::StrCat("TiledHloComputation::Tile failed: ",
                              tiled_computation_or.status());
    }
    can_tile = tiled_computation_or.ok();
  } else {
    SymbolicTileAnalysisOrError symbolic_tile_analysis_or_error =
        SymbolicTileAnalysis::AnalyzeComputation(
            *normalization_fusion->called_computation(), &mlir_context,
            TritonEmitterConstraints::GetBuilder(device_info));
    if (std::holds_alternative<Decision>(symbolic_tile_analysis_or_error)) {
      VLOG(2) << "SymbolicTileAnalysis failed: "
              << std::get<Decision>(symbolic_tile_analysis_or_error).Explain();
    }
    can_tile = std::holds_alternative<SymbolicTileAnalysis>(
        symbolic_tile_analysis_or_error);
  }

  ABSL_RETURN_IF_ERROR(diamond.root->GetModule()->RemoveEmbeddedComputation(
      normalization_fusion->called_computation()));
  ABSL_RETURN_IF_ERROR(
      diamond.root->parent()->RemoveInstruction(normalization_fusion));

  return can_tile;
}

FusionDecision ShouldFuseReduction(const HloInstruction& reduce,
                                   const se::GpuComputeCapability& cc) {
  if (CodegenDecision is_supported = IsTritonSupportedInstruction(reduce, cc);
      !is_supported) {
    return FusionDecision::Forbid(is_supported.Explain());
  }

  if (reduce.dimensions().size() != 1 ||
      reduce.dimensions(0) !=
          reduce.operand(0)->shape().dimensions().size() - 1) {
    return FusionDecision::Forbid(
        "The reductions in the diamond must reduce 1 dimension and that "
        "dimension must be the last dimension of the operand.");
  }

  // Ensure that the reduction's identity is either a constant or a supported
  // convert of a constant.
  const HloInstruction* identity = reduce.operand(1);
  bool should_fuse_identity =
      HloPredicateIsOp<HloOpcode::kConstant>(identity) ||
      (HloPredicateIsOp<HloOpcode::kConvert>(identity) &&
       identity->operand(0)->opcode() == HloOpcode::kConstant &&
       IsTritonSupportedInstruction(*identity, cc));
  if (!should_fuse_identity) {
    return FusionDecision::Forbid(
        "Reduction identity is not a constant or a supported convert of a "
        "constant.");
  }

  return FusionDecision::Allow();
}

// Finds the first kRsqrt reachable from `start` without crossing a reduction, in breadth-first order so the closest one wins.
HloInstruction* FindRsqrtInClosure(HloInstruction* start,
                                   const se::GpuComputeCapability& cc) {
  std::vector<HloInstruction*> frontier{start};
  absl::flat_hash_set<HloInstruction*> seen;
  int budget = 256;
  while (!frontier.empty() && budget-- > 0) {
    HloInstruction* cur = frontier.front();
    frontier.erase(frontier.begin());
    if (!seen.insert(cur).second) continue;
    if (cur->opcode() == HloOpcode::kRsqrt) return cur;
    if (cur->opcode() == HloOpcode::kReduce ||
        cur->opcode() == HloOpcode::kParameter ||
        cur->opcode() == HloOpcode::kConstant) {
      continue;
    }
    if (!IsTritonSupportedInstruction(*cur, cc)) continue;
    for (HloInstruction* operand : cur->mutable_operands()) {
      frontier.push_back(operand);
    }
  }
  return nullptr;
}

// Walks down operand 0 through operations that a Triton fusion may absorb without changing the fusion's memory traffic, and returns the first instruction with `opcode`, or nullptr.
HloInstruction* FollowFirstOperand(HloInstruction* start, HloOpcode opcode,
                                   const se::GpuComputeCapability& cc,
                                   int max_depth = 12) {
  HloInstruction* cur = start;
  for (int i = 0; i < max_depth && cur != nullptr; ++i) {
    if (cur->opcode() == opcode) {
      return cur;
    }
    if (cur->opcode() == HloOpcode::kReduce ||
        cur->opcode() == HloOpcode::kParameter ||
        cur->opcode() == HloOpcode::kConstant) {
      return nullptr;
    }
    if (!IsTritonSupportedInstruction(*cur, cc)) {
      return nullptr;
    }
    cur = cur->operand_count() == 2
              ? ChooseOperandForFusionProcessing(cur)
              : (cur->operand_count() > 0 ? cur->mutable_operand(0) : nullptr);
  }
  return nullptr;
}

// Follows `kConvert`/`kBitcast` chains down to the instruction that actually reads the buffer.
HloInstruction* StripConvertWrappers(HloInstruction* start, int max_depth = 8) {
  HloInstruction* cur = start;
  for (int i = 0; i < max_depth && cur != nullptr; ++i) {
    if ((cur->opcode() != HloOpcode::kConvert &&
         cur->opcode() != HloOpcode::kBitcast) ||
        cur->operand_count() != 1) {
      return cur;
    }
    cur = cur->mutable_operand(0);
  }
  return cur;
}

// True if instr has the same row structure as the norm root, ignoring element type.
bool HasSameRowShape(const HloInstruction& instr, const HloInstruction& root) {
  return instr.shape().dimensions() == root.shape().dimensions();
}

// True if `needle` is reachable from `start` without crossing a reduction.
bool ReachesWithoutReduce(HloInstruction* start, HloInstruction* needle,
                          const se::GpuComputeCapability& cc) {
  absl::flat_hash_set<HloInstruction*> seen;
  std::vector<HloInstruction*> stack{start};
  while (!stack.empty()) {
    HloInstruction* cur = stack.back();
    stack.pop_back();
    if (!seen.insert(cur).second) continue;
    if (cur == needle) return true;
    if (cur->opcode() == HloOpcode::kReduce ||
        cur->opcode() == HloOpcode::kParameter ||
        cur->opcode() == HloOpcode::kConstant) {
      continue;
    }
    for (HloInstruction* operand : cur->mutable_operands()) {
      stack.push_back(operand);
    }
  }
  return false;
}

// Matches the LayerNorm diamond (full-row centering subtraction); returns producer or rejection reason.
DiamondMatchingDecision MatchesTritonCompatibleNormDiamondImpl(
    HloInstruction* root, const se::GpuComputeCapability& cc) {
  if (!root->IsElementwiseBinary() || !HasDefaultLayout(root->shape())) {
    return FusionDecision::Forbid("Norm root is not elementwise binary.");
  }
  if (root->shape().dimensions().empty() ||
      root->shape().dimensions().back() < 2) {
    return FusionDecision::Forbid("Norm root has no reducible last dimension.");
  }
  if (!IsTritonSupportedInstruction(*root, cc)) {
    return FusionDecision::Forbid("Norm root is not supported by Triton.");
  }
  // Degenerate-dim removal lowers reduce rank; match against operand's last dim.
  auto is_matching_last_dim_reduction = [&](const HloInstruction* reduce) {
    if (reduce == nullptr || reduce->dimensions().size() != 1) {
      return false;
    }
    const Shape& in_shape = reduce->operand(0)->shape();
    return reduce->dimensions(0) == in_shape.dimensions_size() - 1 &&
           in_shape.dimensions().back() == root->shape().dimensions().back() &&
           static_cast<bool>(ShouldFuseReduction(*reduce, cc));
  };

  // The rsqrt of the variance.
  HloInstruction* rsqrt = FindRsqrtInClosure(root, cc);
  if (rsqrt == nullptr) {
    return FusionDecision::Forbid("No rsqrt reachable from the root.");
  }

  HloInstruction* var_reduce =
      FollowFirstOperand(rsqrt->mutable_operand(0), HloOpcode::kReduce, cc);
  if (!is_matching_last_dim_reduction(var_reduce)) {
    return FusionDecision::Forbid(
        "rsqrt is not fed by a last-dimension reduction.");
  }

  // The centring subtraction: subtract(full_row_tensor, broadcast(mean)).
  HloInstruction* cur = root;
  HloInstruction* centring_sub = nullptr;
  for (int i = 0; i < 16 && cur != nullptr; ++i) {
    if (cur->opcode() == HloOpcode::kSubtract && cur->operand_count() == 2 &&
        HasSameRowShape(*cur, *root) &&
        cur->operand(0)->shape() == cur->shape() &&
        cur->operand(1)->shape() == cur->shape()) {
      centring_sub = cur;
      break;
    }
    if (cur->opcode() == HloOpcode::kReduce ||
        cur->opcode() == HloOpcode::kParameter ||
        cur->opcode() == HloOpcode::kConstant) {
      break;
    }
    if (!IsTritonSupportedInstruction(*cur, cc) || cur->operand_count() == 0) {
      break;
    }
    cur = cur->mutable_operand(0);
  }
  if (centring_sub == nullptr) {
    return FusionDecision::Forbid(
        "No full-row centring subtraction: not a LayerNorm diamond.");
  }

  HloInstruction* producer =
      StripConvertWrappers(centring_sub->mutable_operand(0));

  HloInstruction* mean_reduce = FollowFirstOperand(
      centring_sub->mutable_operand(1), HloOpcode::kReduce, cc);
  if (!is_matching_last_dim_reduction(mean_reduce)) {
    return FusionDecision::Forbid(
        "The centring subtraction is not fed by a last-dimension mean.");
  }

  if (!ReachesWithoutReduce(mean_reduce->mutable_operand(0), producer, cc)) {
    return FusionDecision::Forbid(
        "The mean reduction does not derive from the producer.");
  }
  if (!ReachesWithoutReduce(var_reduce->mutable_operand(0), producer, cc)) {
    return FusionDecision::Forbid(
        "The variance reduction does not derive from the producer.");
  }
  if (!HasDefaultLayout(producer->shape())) {
    return FusionDecision::Forbid("Norm producer has a non-default layout.");
  }
  if (producer->opcode() != HloOpcode::kParameter && !producer->IsElementwise()) {
    return FusionDecision::Forbid(
        "Norm producer is neither a parameter nor elementwise.");
  }

  VLOG(2) << "Matched norm diamond:";
  VLOG(2) << "  root: " << root->ToString();
  VLOG(2) << "  producer: " << producer->ToString();
  return producer;
}

DiamondMatchingDecision MatchesTritonCompatibleClosedReductionDiamondImpl(
    HloInstruction* instr, const se::GpuComputeCapability& cc) {
  if (!instr->IsElementwiseBinary()) {
    return FusionDecision::Forbid("Root is not elementwise binary.");
  }

  if (!IsTritonSupportedInstruction(*instr, cc)) {
    return FusionDecision::Forbid(
        "Root is not supported for Triton instruction.");
  }

  HloInstruction* producer;
  HloInstruction* broadcast;
  HloInstruction* reduce;

  if (!TrivialEdge(&broadcast, instr->mutable_operand(1), HloOpcode::kBroadcast,
                   cc)) {
    return FusionDecision::Forbid(
        "Could not find a trivial connection from root to a broadcast.");
  }

  if (!TrivialEdge(&reduce, broadcast->mutable_operand(0), HloOpcode::kReduce,
                   cc)) {
    return FusionDecision::Forbid(
        "Could not find a trivial connection from matched broadcast to a "
        "reduction.");
  }

  if (!(HasDefaultLayout(broadcast->shape()) &&
        HasDefaultLayout(reduce->shape()))) {
    return FusionDecision::Forbid(
        "Broadcast or reduce have non-default layouts.");
  }

  if (FusionDecision should_fuse_reduction = ShouldFuseReduction(*reduce, cc);
      !should_fuse_reduction) {
    VLOG(2) << should_fuse_reduction.Explain();
    return should_fuse_reduction;
  }

  // Ensure that the reduction's identity is either a constant or a supported
  // convert of a constant.
  const HloInstruction* identity = reduce->operand(1);
  bool should_fuse_identity =
      HloPredicateIsOp<HloOpcode::kConstant>(identity) ||
      (HloPredicateIsOp<HloOpcode::kConvert>(identity) &&
       identity->operand(0)->opcode() == HloOpcode::kConstant &&
       IsTritonSupportedInstruction(*identity, cc));
  if (!should_fuse_identity) {
    return FusionDecision::Forbid(
        "Reduction identity is not a constant or a supported convert of a "
        "constant.");
  }

  if (!HasOneUse(broadcast) || !HasOneUse(reduce)) {
    return FusionDecision::Forbid("More than one use of broadcast or reduce.");
  }

  producer = reduce->mutable_operand(0);

  if (absl::c_linear_search(broadcast->dimensions(),
                            broadcast->shape().dimensions().size() - 1)) {
    return FusionDecision::Forbid(
        "Broadcast is not along the reduction dimension.");
  }

  while (IsTriviallyFusible(producer, cc)) {
    producer = ChooseOperandForFusionProcessing(producer);
  }

  if (!HasDefaultLayout(producer->shape())) {
    return FusionDecision::Forbid("Producer has non-default layout.");
  }

  if (!IsTriviallyConnectedProducerOf(producer, instr->mutable_operand(0),
                                      cc)) {
    return FusionDecision::Forbid("Producer is not trivially connected.");
  }

  if (producer != instr->operand(0) && instr->operand(0)->user_count() != 1) {
    return FusionDecision::Forbid("Unsupported root-producer connection.");
  }

  VLOG(2) << "Matched Softmax diamond with: ";
  VLOG(2) << "root: " << instr->ToString();
  VLOG(2) << "producer: " << producer->ToString();
  VLOG(2) << "broadcast: " << broadcast->ToString();
  VLOG(2) << "reduce: " << reduce->ToString();

  return producer;
}

// Several attention blocks may share a row maximum and denominator. Keep the
// original trees and masks, but compute all outputs in one full-row tile.
absl::StatusOr<bool> TryFusePartitionedSoftmax(HloInstruction* denom) {
  using Op = HloOpcode;
  using Inst = HloInstruction;
  if (denom->opcode() != Op::kBroadcast ||
      denom->operand(0)->opcode() != Op::kAdd ||
      denom->user_count() < 2 || denom->user_count() > 4) return false;
  const Shape& shape = denom->shape();
  const int rank = shape.dimensions().size();
  if (rank < 2 || rank > 6 || !shape.is_static() || shape.element_type() != F32 ||
      !HasDefaultLayout(shape)) return false;
  const int64_t width = shape.dimensions(rank - 1);
  // Bound the per-program row footprint and avoid launching on empty rows.
  if (width < 512 || width > 4096 || ShapeUtil::ElementsIn(shape) == 0)
    return false;
  int padded = 1;
  while (padded < width) padded *= 2;
  if (padded * denom->user_count() > 16384) return false;

  auto row_broadcast = [&](Inst* b) {
    if (b->opcode() != Op::kBroadcast || b->shape() != shape ||
        b->dimensions().size() != rank - 1) return false;
    for (int i = 0; i < rank - 1; ++i)
      if (b->dimensions()[i] != i) return false;
    return true;
  };
  if (!row_broadcast(denom) || denom->IsRoot()) return false;
  std::vector<Inst*> roots;
  absl::flat_hash_set<Inst*> group, inputs, terms;
  Inst* max_bcast = nullptr;
  group.insert(denom);
  for (Inst* div : denom->users()) {
    if (div->opcode() != Op::kDivide || div->operand(1) != denom ||
        div->IsDead() || div->shape() != shape) return false;
    Inst* exp = div->mutable_operand(0);
    if (exp->opcode() != Op::kExp || exp->user_count() != 2 ||
        !terms.insert(exp).second) return false;
    Inst* sub = exp->mutable_operand(0);
    if (sub->opcode() != Op::kSubtract) return false;
    Inst* b = sub->mutable_operand(1);
    if (!row_broadcast(b) || (max_bcast && b != max_bcast)) return false;
    max_bcast = b;
    Inst* x = sub->mutable_operand(0);
    if (x->shape() != shape || !inputs.insert(x).second) return false;
    roots.push_back(div);
    group.insert(div);
    group.insert(exp);
    group.insert(sub);
    group.insert(b);
    // Include simple row-preserving bitcasts here. Deferring them to the
    // priority fusion pass may re-tile a full row with extra adjacent rows.
    auto include_row_view = [&](Inst* view) {
      if (view->opcode() != Op::kBitcast || view->HasControlDependencies() ||
          view->has_sharding() || !HasDefaultLayout(view->shape())) return;
      const Shape& src = view->operand(0)->shape();
      const Shape& dst = view->shape();
      if (src.dimensions().empty() || dst.dimensions().empty() ||
          !src.is_static() || !HasDefaultLayout(src) ||
          src.element_type() != dst.element_type() ||
          src.dimensions().back() != width || dst.dimensions().back() != width)
        return;
      group.insert(view);
    };
    include_row_view(x);
    if (x->opcode() == Op::kSelect &&
        x->operand(0)->opcode() == Op::kBroadcast &&
        x->operand(1)->shape() == shape &&
        IsBroadcastOfScalarConstant(*x->operand(2))) {
      include_row_view(x->mutable_operand(1));
      include_row_view(x->mutable_operand(0)->mutable_operand(0));
      group.insert(x);
      group.insert(x->mutable_operand(0));
      group.insert(x->mutable_operand(2));
      group.insert(x->mutable_operand(2)->mutable_operand(0));
    }
  }
  auto match_tree = [&](Inst* top, Op op, absl::flat_hash_set<Inst*> leaves) {
    std::vector<Inst*> stack{top};
    int remaining = 2 * leaves.size() - 1;
    while (!stack.empty()) {
      Inst* node = stack.back();
      stack.pop_back();
      if (--remaining < 0) return false;
      group.insert(node);
      if (node->opcode() == op) {
        stack.push_back(node->mutable_operand(0));
        stack.push_back(node->mutable_operand(1));
        continue;
      }
      if (node->opcode() != Op::kReduce || node->operand_count() != 2 ||
          node->dimensions().size() != 1 ||
          node->dimensions().front() != rank - 1 ||
          !leaves.erase(node->mutable_operand(0))) return false;
      Inst* root = node->to_apply()->root_instruction();
      if (root->opcode() != op || root->operand(0) == root->operand(1) ||
          root->operand(0)->opcode() != Op::kParameter ||
          root->operand(1)->opcode() != Op::kParameter) return false;
      Inst* init = node->mutable_operand(1);
      const float identity =
          op == Op::kAdd ? 0.f : -std::numeric_limits<float>::infinity();
      if (!init->IsConstant() || !init->literal().IsAllFloat(identity)) return false;
      group.insert(init);
    }
    return leaves.empty();
  };
  if (!match_tree(denom->mutable_operand(0), Op::kAdd, terms) ||
      !match_tree(max_bcast->mutable_operand(0), Op::kMaximum, inputs))
    return false;
  for (Inst* node : group) {
    if (node->IsRoot() || node->HasControlDependencies() || node->has_sharding() ||
        node->HasSideEffect() || !HasDefaultLayout(node->shape())) return false;
    if (node->opcode() == Op::kDivide || node->IsConstant() ||
        node->opcode() == Op::kBroadcast || node->opcode() == Op::kBitcast)
      continue;
    for (Inst* user : node->users())
      if (!group.contains(user)) return false;
  }
  // Respect explicit requests for deterministic reductions.
  const auto& options = denom->GetModule()->config().debug_options();
  if (options.xla_gpu_deterministic_ops() ||
      options.xla_gpu_exclude_nondeterministic_ops())
    return false;
  HloComputation::Builder builder("partitioned_softmax");
  absl::flat_hash_map<Inst*, Inst*> mapped;
  std::vector<Inst*> params, results;
  std::function<Inst*(Inst*)> clone = [&](Inst* node) -> Inst* {
    if (auto it = mapped.find(node); it != mapped.end()) return it->second;
    if (!group.contains(node)) {
      int index = params.size();
      params.push_back(node);
      return mapped[node] = builder.AddInstruction(HloInstruction::CreateParameter(
          index, node->shape(), absl::StrCat("arg", index)));
    }
    std::vector<Inst*> args;
    for (Inst* operand : node->mutable_operands()) args.push_back(clone(operand));
    return mapped[node] = builder.AddInstruction(
        node->CloneWithNewOperands(node->shape(), args));
  };
  for (Inst* div : roots) results.push_back(clone(div));
  for (Inst* param : params)
    if (!HasDefaultLayout(param->shape()) || !param->shape().is_static())
      return false;
  auto* tuple = builder.AddInstruction(Inst::CreateTuple(results));
  auto* comp = denom->parent();
  auto* module = comp->parent();
  auto* body = module->AddComputationAndUnifyNamesAndIds(builder.Build(), false);
  auto* fusion = comp->AddInstruction(Inst::CreateFusion(
      tuple->shape(), Inst::FusionKind::kCustom, params, body));
  module->SetAndUniquifyInstrName(fusion, "partitioned_softmax");
  GpuBackendConfig config;
  auto* backend = config.mutable_fusion_backend_config();
  backend->set_kind(kTritonFusionKind);
  auto* block = backend->mutable_block_level_fusion_config();
  for (int i = 0; i < static_cast<int>(roots.size()); ++i) {
    auto* tile = block->add_output_tiles();
    for (int j = 0; j < rank - 1; ++j) tile->add_sizes(1);
    tile->add_sizes(width);
  }
  block->set_num_ctas(1);
  block->set_num_stages(1);
  block->set_num_warps(padded >= 2048 ? 4 : 2);
  ABSL_RETURN_IF_ERROR(fusion->set_backend_config(config));
  for (int i = 0; i < static_cast<int>(roots.size()); ++i) {
    auto* output = comp->AddInstruction(
        Inst::CreateGetTupleElement(shape, fusion, i));
    ABSL_RETURN_IF_ERROR(roots[i]->ReplaceAllUsesWith(output));
  }
  return true;
}

}  // anonymous namespace

DiamondMatchingDecision
SoftmaxRewriterTriton::MatchesTritonCompatibleClosedReductionDiamond(
    HloInstruction* instr) const {
  return MatchesTritonCompatibleClosedReductionDiamondImpl(
      instr, device_info_.gpu_compute_capability());
}

DiamondMatchingDecision SoftmaxRewriterTriton::MatchesTritonCompatibleNormDiamond(
    HloInstruction* instr) const {
  return MatchesTritonCompatibleNormDiamondImpl(
      instr, device_info_.gpu_compute_capability());
}

absl::StatusOr<std::vector<DiamondDescriptor>>
SoftmaxRewriterTriton::FindAllFusibleNormalizationDiamonds(
    HloModule& module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) const {
  const se::GpuComputeCapability& cc = device_info_.gpu_compute_capability();
  std::vector<DiamondDescriptor> matched_diamonds;

  for (HloComputation* comp :
       module.MakeNonfusionComputations(execution_threads)) {
    if (!comp->caller_instructions(HloOpcode::kCustomCall).empty()) {
      continue;
    }
    for (HloInstruction* instr : comp->MakeInstructionPostOrder()) {
      DiamondMatchingDecision producer = FusionDecision::Forbid(
          "Norm and softmax rewriting are both disabled.");
      if (enable_norm_rewriter_) {
        producer = MatchesTritonCompatibleNormDiamondImpl(instr, cc);
      } else if (enable_softmax_rewriter_) {
        producer = MatchesTritonCompatibleClosedReductionDiamondImpl(instr, cc);
      }
      if (std::holds_alternative<HloInstruction*>(producer)) {
        DiamondDescriptor diamond{
            /*root=*/instr, /*producer=*/std::get<HloInstruction*>(producer)};
        // We filter out the diamonds that cannot be tiled correctly using
        // `SymbolicTileAnalysis`.
        ABSL_ASSIGN_OR_RETURN(
            bool can_tile_diamond,
            CanSymbolicTileAnalysisTileDiamond(diamond, device_info_));
        if (can_tile_diamond) {
          matched_diamonds.push_back(diamond);
        } else {
          VLOG(2) << "Cannot tile the diamond pattern described by "
                  << "instructions " << instr->ToString() << " and "
                  << std::get<HloInstruction*>(producer)->ToString() << ".";
          continue;
        }

      } else {
        VLOG(2) << "Cannot match the diamond pattern for instruction "
                << instr->ToString()
                << ". Reason: " << std::get<FusionDecision>(producer).Explain();
      }
    }
  }

  // Only the outermost LayerNorm epilogue instruction may be fused to avoid absorbing inner candidates.
  if (enable_norm_rewriter_) {
    absl::flat_hash_set<const HloInstruction*> matched_roots;
    for (const DiamondDescriptor& diamond : matched_diamonds) {
      matched_roots.insert(diamond.root);
    }
    std::vector<DiamondDescriptor> outermost;
    outermost.reserve(matched_diamonds.size());
    for (const DiamondDescriptor& diamond : matched_diamonds) {
      // Breadth-first walk up through same-shaped elementwise users, bounded so that a long epilogue chain cannot turn this into a whole-module scan.
      bool absorbed_by_outer_diamond = false;
      std::vector<HloInstruction*> frontier(diamond.root->users());
      absl::flat_hash_set<HloInstruction*> seen(frontier.begin(),
                                                frontier.end());
      int budget = 64;
      while (!frontier.empty() && budget-- > 0 && !absorbed_by_outer_diamond) {
        HloInstruction* user = frontier.back();
        frontier.pop_back();
        if (matched_roots.contains(user)) {
          absorbed_by_outer_diamond = true;
          break;
        }
        if (user->shape() != diamond.root->shape()) continue;
        if (!user->IsElementwise()) continue;
        for (HloInstruction* next : user->users()) {
          if (seen.insert(next).second) frontier.push_back(next);
        }
      }
      if (absorbed_by_outer_diamond) {
        VLOG(2) << "Skipping inner norm diamond rooted at "
                << diamond.root->name()
                << ": an outer diamond absorbs it.";
        continue;
      }
      outermost.push_back(diamond);
    }
    matched_diamonds = std::move(outermost);
  }

  return matched_diamonds;
}

absl::StatusOr<bool> SoftmaxRewriterTriton::MaybeFuseNormalizationDiamond(
    const DiamondDescriptor& diamond) {
  HloFusionAnalysisCache fusion_analysis_cache(device_info_);
  GpuPerformanceModelWithIndexingAnalysis indexing_performance_model(
      &device_info_, &fusion_analysis_cache, shape_size_, mlir_context_,
      use_experimental_tiling_,
      diamond.root->GetModule()
          ->config()
          .debug_options()
          .xla_gpu_experimental_enable_same_shape_multi_output_fusion());

  return MaybeFuseDiamondImpl(diamond, indexing_performance_model, device_info_,
                              shape_size_, alias_info_, mlir_context_,
                              use_cost_model_to_evaluate_fusions_);
}

absl::StatusOr<bool> SoftmaxRewriterTriton::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  ABSL_RETURN_IF_ERROR(EnsureTritonSupportsComputeCapability(
      device_info_.gpu_compute_capability()));

  const auto* rocm =
      device_info_.gpu_compute_capability().rocm_compute_capability();
  bool partitioned = false;
  const char* enable = std::getenv("XLA_HCU_MULTI_ROW_SOFTMAX");
  // Independent result tiles need the experimental tiling pipeline.
  // Keep the original computation on other pipelines or devices.
  if (enable_softmax_rewriter_ && rocm && enable && use_experimental_tiling_ &&
      module->config().debug_options()
          .xla_gpu_experimental_enable_same_shape_multi_output_fusion() &&
      absl::string_view(enable) == "1" && device_info_.threads_per_warp() == 64 &&
      device_info_.threads_per_block_limit() >= 256) {
    for (auto* comp : module->MakeNonfusionComputations(execution_threads)) {
      for (auto* instr : comp->MakeInstructionPostOrder()) {
        ABSL_ASSIGN_OR_RETURN(bool fused, TryFusePartitionedSoftmax(instr));
        partitioned |= fused;
      }
    }
  }

  // Use the device reduction rewriter to derive legal partitions. Preserve
  // a real HLO expression for every partial, even if the subsequent Triton
  // pass cannot combine the row loads.
  // ReplayRowReduction maps each partial to a 64-lane wave. The largest
  // configuration uses eight waves per workgroup.
  if (enable_softmax_rewriter_ && rocm &&
      device_info_.threads_per_warp() == 64 &&
      device_info_.threads_per_block_limit() >= 8 * 64) {
    for (auto* comp : module->MakeNonfusionComputations(execution_threads)) {
      for (auto* sum : comp->MakeInstructionPostOrder()) {
        if (sum->opcode() != HloOpcode::kReduce || sum->operand_count() != 2 ||
            !sum->shape().IsArray() || sum->shape().dimensions().size() != 1 ||
            sum->dimensions().size() != 1 || sum->dimensions().front() != 1 ||
            sum->to_apply()->root_instruction()->opcode() != HloOpcode::kAdd ||
            !sum->operand(1)->IsConstant() ||
            !sum->operand(1)->literal().IsAllFloat(0.f))
          continue;
        auto* exp = sum->mutable_operand(0);
        if (sum->shape().element_type() != F32) continue;
        if (exp->opcode() == HloOpcode::kConvert) exp = exp->mutable_operand(0);
        if (exp->opcode() != HloOpcode::kExp) continue;
        auto* sub = exp->mutable_operand(0);
        if (sub->opcode() != HloOpcode::kSubtract) continue;
        auto* x = sub->mutable_operand(0);
        const Shape& shape = x->shape();
        if (!shape.IsArray() || !shape.is_static() || !shape.has_layout() ||
            !shape.layout().tiles().empty() || shape.dimensions().size() != 2 ||
            shape.layout().minor_to_major(0) != 1 ||
            (shape.element_type() != F16 && shape.element_type() != BF16 &&
             shape.element_type() != F32) ||
            shape.dimensions(0) < device_info_.core_count())
          continue;
        auto* broad = sub->mutable_operand(1);
        if (broad->opcode() != HloOpcode::kBroadcast ||
            broad->dimensions().size() != 1 || broad->dimensions().front() != 0)
          continue;
        auto* mx = broad->mutable_operand(0);
        if (mx->opcode() != HloOpcode::kReduce || mx->operand_count() != 2 ||
            mx->operand(0) != x || mx->dimensions().size() != 1 ||
            mx->dimensions().front() != 1 || !mx->operand(1)->IsConstant() ||
            !mx->operand(1)->literal().IsAllFloat(
                -std::numeric_limits<float>::infinity()) ||
            mx->shape().dimensions() != sum->shape().dimensions() ||
            mx->to_apply()->root_instruction()->opcode() != HloOpcode::kMaximum)
          continue;
        const int64_t rows = x->shape().dimensions(0);
        const int64_t width = x->shape().dimensions(1);
        if (width <= 32768 || width > 65536 ||
            sum->operand(0)->shape().element_type() != F32 ||
            mx->user_count() != 1 || broad->user_count() != 1 ||
            exp->user_count() != 1)
          continue;
        const Shape row = ShapeUtil::MakeShape(F32, {rows});
        const bool bf16 = shape.element_type() == BF16;
        if (bf16 && device_info_.shared_memory_per_block() < 4096)
          continue;
        const Shape max_row =
            ShapeUtil::MakeShape(bf16 ? F32 : shape.element_type(), {rows});
        auto* sr_init = sum->mutable_operand(1);
        auto* reducer = sum->to_apply();
        auto* original_term = sum->mutable_operand(0);
        auto* pre_proto =
            comp->AddInstruction(HloInstruction::CreateTuple({mx, sum}));
        ABSL_ASSIGN_OR_RETURN(auto* preview,
                              MakeFusionForDiamond({pre_proto, x}));
        auto cloned = ExtractComputationIntoNewModule(
            *preview->fused_instructions_computation());
        ABSL_RETURN_IF_ERROR(
            module->RemoveEmbeddedComputation(preview->called_computation()));
        ABSL_RETURN_IF_ERROR(comp->RemoveInstruction(preview));
        ABSL_RETURN_IF_ERROR(comp->RemoveInstruction(pre_proto));
        TreeReductionRewriter tree(device_info_);
        ABSL_RETURN_IF_ERROR(
            tree.Run(cloned.get(), execution_threads).status());
        auto* rewritten =
            cloned->entry_computation()->root_instruction()->operand(1);
        if (rewritten->opcode() != HloOpcode::kReduce ||
            rewritten->operand(0)->opcode() != HloOpcode::kReduce ||
            rewritten->operand(0)->operand(0)->shape().dimensions().size() != 3)
          continue;
        int64_t parts = rewritten->operand(0)->shape().dimensions(1);
        int64_t inner =
            rewritten->operand(0)->operand(0)->shape().dimensions(2);
        if (parts <= 131 || parts >= 192 || inner <= 256 || inner > 512 ||
            (width + inner - 1) / inner != parts)
          continue;
        auto* max_output = mx;
        if (bf16) {
          const Shape scalar = ShapeUtil::MakeShape(F32, {});
          HloComputation::Builder builder("wide_max");
          auto* lhs = builder.AddInstruction(
              HloInstruction::CreateParameter(0, scalar, "lhs"));
          auto* rhs = builder.AddInstruction(
              HloInstruction::CreateParameter(1, scalar, "rhs"));
          builder.AddInstruction(HloInstruction::CreateBinary(
              scalar, HloOpcode::kMaximum, lhs, rhs));
          auto* widened = comp->AddInstruction(HloInstruction::CreateConvert(
              ShapeUtil::MakeShape(F32, {rows, width}), x));
          auto* init = comp->AddInstruction(
              HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(
                  -std::numeric_limits<float>::infinity())));
          max_output = comp->AddInstruction(HloInstruction::CreateReduce(
              row, widened, init, {1},
              module->AddEmbeddedComputation(builder.Build())));
          auto* narrow = comp->AddInstruction(
              HloInstruction::CreateConvert(mx->shape(), max_output));
          ABSL_RETURN_IF_ERROR(comp->ReplaceInstruction(mx, narrow));
        }
        const Shape result_shape = ShapeUtil::MakeShape(F32, {rows, parts});
        auto indices = [&](int64_t span) {
          return comp->AddInstruction(HloInstruction::CreateIota(
              ShapeUtil::MakeShape(S32, {rows, span}), 1));
        };
        auto i32s = [&](int64_t span, int32_t value) {
          auto* scalar = comp->AddInstruction(HloInstruction::CreateConstant(
              LiteralUtil::CreateR0<int32_t>(value)));
          return comp->AddInstruction(HloInstruction::CreateBroadcast(
              ShapeUtil::MakeShape(S32, {rows, span}), scalar, {}));
        };
        auto* select_index = indices(parts);
        HloInstruction* vector = nullptr;
        for (int64_t part = 0; part < parts; ++part) {
          HloInstruction* data = nullptr;
          if (part == 0) {
            auto* valid = comp->AddInstruction(HloInstruction::CreateCompare(
                ShapeUtil::MakeShape(PRED, {rows, width}), indices(width),
                i32s(width, inner), Comparison::Direction::kLt));
            auto* zeros = comp->AddInstruction(HloInstruction::CreateBroadcast(
                original_term->shape(), sr_init, {}));
            data = comp->AddInstruction(HloInstruction::CreateTernary(
                original_term->shape(), HloOpcode::kSelect, valid,
                original_term, zeros));
          } else {
            int64_t begin = part * inner,
                    end = std::min(width, (part + 1) * inner);
            data = comp->AddInstruction(HloInstruction::CreateSlice(
                ShapeUtil::MakeShape(F32, {rows, end - begin}), original_term,
                {0, begin}, {rows, end}, {1, 1}));
          }
          auto* p = comp->AddInstruction(
              HloInstruction::CreateReduce(row, data, sr_init, {1}, reducer));
          auto* b = comp->AddInstruction(
              HloInstruction::CreateBroadcast(result_shape, p, {0}));
          if (vector == nullptr) {
            vector = b;
          } else {
            auto* keep = comp->AddInstruction(HloInstruction::CreateCompare(
                ShapeUtil::MakeShape(PRED, {rows, parts}), select_index,
                i32s(parts, part), Comparison::Direction::kEq));
            vector = comp->AddInstruction(HloInstruction::CreateTernary(
                result_shape, HloOpcode::kSelect, keep, b, vector));
          }
        }
        auto* pair = comp->AddInstruction(
            HloInstruction::CreateTuple({max_output, vector}));
        ABSL_ASSIGN_OR_RETURN(auto* fusion, MakeFusionForDiamond({pair, x}));
        ABSL_RETURN_IF_ERROR(comp->RemoveInstruction(pair));
        ABSL_ASSIGN_OR_RETURN(auto config,
                              fusion->backend_config<GpuBackendConfig>());
        auto* block = config.mutable_fusion_backend_config()
                          ->mutable_block_level_fusion_config();
        block->add_output_tiles()->add_sizes(1);
        auto* tile = block->add_output_tiles();
        tile->add_sizes(1);
        tile->add_sizes(parts);
        block->set_num_ctas(1);
        block->set_num_stages(1);
        block->set_num_warps(shape.element_type() == F32 ? 8 : 4);
        ABSL_RETURN_IF_ERROR(fusion->set_backend_config(config));
        auto attrs = fusion->frontend_attributes();
        if (bf16) (*attrs.mutable_map())["xla_gpu.bf16_row_exp_lut"] = "true";
        (*attrs.mutable_map())["xla_gpu.row_norm_partial_tree"] =
            absl::StrCat(width, ",", inner);
        fusion->set_frontend_attributes(std::move(attrs));
        auto* fused_max = comp->AddInstruction(
            HloInstruction::CreateGetTupleElement(max_row, fusion, 0));
        auto* fused_parts = comp->AddInstruction(
            HloInstruction::CreateGetTupleElement(result_shape, fusion, 1));
        ABSL_RETURN_IF_ERROR(comp->ReplaceInstruction(max_output, fused_max));
        auto* outer =
            comp->AddInstruction(HloInstruction::CreateReduce(
                                     row, fused_parts, sr_init, {1}, reducer),
                                 &sum->metadata());
        ABSL_RETURN_IF_ERROR(comp->ReplaceInstruction(sum, outer));
        return true;
      }
    }
  }

  ABSL_ASSIGN_OR_RETURN(
      std::vector<DiamondDescriptor> diamonds,
      FindAllFusibleNormalizationDiamonds(*module, execution_threads));

  bool changed = partitioned;
  // The diamonds must be emitted in reverse order, to make sure that producer
  // instructions are emitted correctly when the root of diamond n is exactly
  // the producer of diamond n+1.
  for (auto diamond = diamonds.rbegin(); diamond != diamonds.rend();
       ++diamond) {
    auto fused_statusor = MaybeFuseNormalizationDiamond(*diamond);
    if (!fused_statusor.ok()) {
      VLOG(2) << "MaybeFuseNormalizationDiamond failed: "
              << fused_statusor.status();
      return fused_statusor.status();
    }
    changed |= fused_statusor.value();
  }

  // Rewrite half-swap RoPE concatenations fed by norm fusions into size-2 reverse so Triton can fuse norm + RoPE in a single full-row tile.
  if (enable_norm_rewriter_) {
    auto is_fed_by_norm_fusion = [](const HloInstruction* root) -> bool {
      std::vector<std::pair<const HloInstruction*, int>> worklist = {{root, 0}};
      absl::flat_hash_set<const HloInstruction*> visited;
      while (!worklist.empty()) {
        auto [cur, depth] = worklist.back();
        worklist.pop_back();
        if (!visited.insert(cur).second) continue;
        if (cur->opcode() == HloOpcode::kFusion &&
            cur->fusion_kind() == HloInstruction::FusionKind::kCustom) {
          auto cfg = cur->backend_config<GpuBackendConfig>();
          if (cfg.ok() && cfg->has_fusion_backend_config() &&
              cfg->fusion_backend_config().kind() == kTritonFusionKind) {
            return true;
          }
        }
        if (cur->opcode() == HloOpcode::kReduce) return true;
        if (depth >= 8) continue;
        if (cur->IsElementwise() || cur->opcode() == HloOpcode::kConvert ||
            cur->opcode() == HloOpcode::kBitcast ||
            cur->opcode() == HloOpcode::kReshape ||
            cur->opcode() == HloOpcode::kBroadcast) {
          for (const HloInstruction* op : cur->operands()) {
            worklist.push_back({op, depth + 1});
          }
        }
      }
      return false;
    };
    auto match_half_slice = [](HloInstruction* h, int64_t dim, int64_t start,
                                int64_t limit,
                                HloInstruction*& base_out) -> bool {
      if (h->opcode() != HloOpcode::kSlice) return false;
      const Shape& in_shape = h->operand(0)->shape();
      int64_t rank = in_shape.dimensions().size();
      for (int64_t i = 0; i < rank; ++i) {
        if (h->slice_strides(i) != 1) return false;
        if (i == dim) {
          if (h->slice_starts(i) != start || h->slice_limits(i) != limit) {
            return false;
          }
        } else if (h->slice_starts(i) != 0 ||
                   h->slice_limits(i) != in_shape.dimensions(i)) {
          return false;
        }
      }
      base_out = h->mutable_operand(0);
      return true;
    };
    auto build_half_swap = [](HloComputation* comp, HloInstruction* x,
                               int64_t concat_dim, int64_t half,
                               std::optional<PrimitiveType> neg_lhs,
                               std::optional<PrimitiveType> neg_rhs)
        -> std::pair<HloInstruction*, HloInstruction*> {
      const PrimitiveType compute_type = x->shape().element_type();
      std::vector<int64_t> split_dims;
      split_dims.reserve(x->shape().dimensions().size() + 1);
      for (int64_t i = 0; i < x->shape().dimensions().size(); ++i) {
        if (i == concat_dim) {
          split_dims.push_back(2);
          split_dims.push_back(half);
        } else {
          split_dims.push_back(x->shape().dimensions(i));
        }
      }
      Shape split_shape = ShapeUtil::MakeShape(compute_type, split_dims);
      HloInstruction* x_2d =
          comp->AddInstruction(HloInstruction::CreateReshape(split_shape, x));
      HloInstruction* rev = comp->AddInstruction(
          HloInstruction::CreateReverse(split_shape, x_2d, {concat_dim}));
      const std::optional<PrimitiveType> negate_type = neg_lhs ? neg_lhs : neg_rhs;
      if (negate_type) {
        HloInstruction* negated = rev;
        if (*negate_type != compute_type) {
          negated = comp->AddInstruction(HloInstruction::CreateConvert(
              ShapeUtil::ChangeElementType(split_shape, *negate_type), rev));
        }
        negated = comp->AddInstruction(HloInstruction::CreateUnary(
            negated->shape(), HloOpcode::kNegate, negated));
        if (*negate_type != compute_type) {
          negated = comp->AddInstruction(
              HloInstruction::CreateConvert(split_shape, negated));
        }
        if (neg_lhs && neg_rhs) {
          rev = negated;
        } else {
          HloInstruction* mask = comp->AddInstruction(
              HloInstruction::CreateConstant(LiteralUtil::CreateR1<bool>(
                  {neg_lhs.has_value(), neg_rhs.has_value()})));
          mask = comp->AddInstruction(HloInstruction::CreateBroadcast(
              ShapeUtil::ChangeElementType(split_shape, PRED), mask,
              {concat_dim}));
          rev = comp->AddInstruction(HloInstruction::CreateTernary(
              split_shape, HloOpcode::kSelect, mask, negated, rev));
        }
      }
      return {x_2d, rev};
    };

    for (HloComputation* comp :
         module->MakeNonfusionComputations(execution_threads)) {
      std::vector<HloInstruction*> concats;
      for (HloInstruction* instr : comp->instructions()) {
        if (instr->opcode() == HloOpcode::kConcatenate &&
            instr->operand_count() == 2 &&
            primitive_util::IsFloatingPointType(
                instr->shape().element_type())) {
          concats.push_back(instr);
        }
      }
      for (HloInstruction* concat : concats) {
        int64_t concat_dim = concat->concatenate_dimension();
        int64_t dim_size = concat->shape().dimensions(concat_dim);
        if (dim_size < 4 || dim_size % 2 != 0) continue;
        int64_t half = dim_size / 2;
        if (concat->operand(0)->shape().dimensions(concat_dim) != half ||
            concat->operand(1)->shape().dimensions(concat_dim) != half) {
          continue;
        }

        // Pattern 1: concat([-]slice(x, half:2*half), [-]slice(x, 0:half)).
        auto unwrap_neg = [](HloInstruction* h,
                             std::optional<PrimitiveType>& negate_type) {
          if (h->opcode() == HloOpcode::kNegate) {
            negate_type = h->shape().element_type();
            return h->mutable_operand(0);
          }
          // Float normalization can widen a negate and then convert back to the slice type.
          if (h->opcode() == HloOpcode::kConvert) {
            HloInstruction* negate = h->mutable_operand(0);
            if (negate->opcode() == HloOpcode::kNegate &&
                primitive_util::IsFloatingPointType(
                    negate->shape().element_type())) {
              HloInstruction* input = negate->mutable_operand(0);
              if (input->opcode() == HloOpcode::kConvert &&
                  input->operand(0)->shape().element_type() ==
                      h->shape().element_type()) {
                negate_type = negate->shape().element_type();
                return input->mutable_operand(0);
              }
            }
          }
          return h;
        };
        std::optional<PrimitiveType> neg0, neg1;
        HloInstruction* lhs = unwrap_neg(concat->mutable_operand(0), neg0);
        HloInstruction* rhs = unwrap_neg(concat->mutable_operand(1), neg1);
        HloInstruction *base0 = nullptr, *base1 = nullptr;
        // The two slices must see the same value, including any rounding in their input.
        if (match_half_slice(lhs, concat_dim, half, dim_size, base0) &&
            match_half_slice(rhs, concat_dim, 0, half, base1) &&
            base0 == base1 &&
            base0->shape().dimensions(concat_dim) == dim_size &&
            (!neg0 || !neg1 || neg0 == neg1) &&
            is_fed_by_norm_fusion(base0)) {
          auto [x_2d, rot_2d] = build_half_swap(
              comp, base0, concat_dim, half, neg0, neg1);
          HloInstruction* out = comp->AddInstruction(
              HloInstruction::CreateReshape(concat->shape(), rot_2d));
          ABSL_RETURN_IF_ERROR(comp->ReplaceInstruction(concat, out));
          changed = true;
          continue;
        }

        // Pattern 2: concat(x1*c - x2*s, x2*c + x1*s) for per-head RoPE.
        HloInstruction* p0 = concat->mutable_operand(0);
        HloInstruction* p1 = concat->mutable_operand(1);
        // Identical elementwise conversions commute with concatenation.
        std::vector<PrimitiveType> result_converts;
        while (p0->opcode() == HloOpcode::kConvert &&
               p1->opcode() == HloOpcode::kConvert &&
               p0->shape().element_type() == p1->shape().element_type()) {
          result_converts.push_back(p0->shape().element_type());
          p0 = p0->mutable_operand(0);
          p1 = p1->mutable_operand(0);
        }
        if (p0->opcode() != HloOpcode::kSubtract ||
            p1->opcode() != HloOpcode::kAdd ||
            p0->shape().element_type() != p1->shape().element_type()) {
          continue;
        }
        HloInstruction* p0_l = p0->mutable_operand(0);
        HloInstruction* p0_r = p0->mutable_operand(1);
        HloInstruction* p1_l = p1->mutable_operand(0);
        HloInstruction* p1_r = p1->mutable_operand(1);
        if (p0_l->opcode() != HloOpcode::kMultiply ||
            p0_r->opcode() != HloOpcode::kMultiply ||
            p1_l->opcode() != HloOpcode::kMultiply ||
            p1_r->opcode() != HloOpcode::kMultiply) {
          continue;
        }
        auto match_mul_slice = [&](HloInstruction* mul, int64_t start,
                                   int64_t limit, HloInstruction*& base,
                                   HloInstruction*& other) -> bool {
          if (match_half_slice(mul->mutable_operand(0), concat_dim, start,
                               limit, base)) {
            other = mul->mutable_operand(1);
            return true;
          }
          if (match_half_slice(mul->mutable_operand(1), concat_dim, start,
                               limit, base)) {
            other = mul->mutable_operand(0);
            return true;
          }
          return false;
        };
        HloInstruction *b_x1 = nullptr, *b_x2 = nullptr;
        HloInstruction *c_op = nullptr, *s_op = nullptr;
        if (!match_mul_slice(p0_l, 0, half, b_x1, c_op) ||
            !match_mul_slice(p0_r, half, dim_size, b_x2, s_op) ||
            b_x1 != b_x2 || !is_fed_by_norm_fusion(b_x1)) {
          continue;
        }
        auto match_p1_pair = [&](HloInstruction* m_x2c,
                                 HloInstruction* m_x1s) -> bool {
          HloInstruction *b1 = nullptr, *b2 = nullptr;
          HloInstruction *c1 = nullptr, *s1 = nullptr;
          return match_mul_slice(m_x2c, half, dim_size, b1, c1) &&
                 match_mul_slice(m_x1s, 0, half, b2, s1) &&
                 b1 == b_x1 && b2 == b_x1 && c1 == c_op && s1 == s_op;
        };
        if (!match_p1_pair(p1_l, p1_r) && !match_p1_pair(p1_r, p1_l)) {
          continue;
        }
        PrimitiveType compute_type = p0->shape().element_type();
        auto [x_2d, rot_2d] = build_half_swap(comp, b_x1, concat_dim, half,
                                              /*neg_lhs=*/compute_type,
                                              /*neg_rhs=*/std::nullopt);
        const Shape& split_shape = x_2d->shape();
        int64_t orig_rank = concat->shape().dimensions().size();
        std::vector<int64_t> bcast_dims;
        bcast_dims.reserve(orig_rank);
        for (int64_t i = 0; i < orig_rank; ++i) {
          bcast_dims.push_back(i < concat_dim ? i : i + 1);
        }
        HloInstruction* c_2d = comp->AddInstruction(
            HloInstruction::CreateBroadcast(split_shape, c_op, bcast_dims));
        HloInstruction* s_2d = comp->AddInstruction(
            HloInstruction::CreateBroadcast(split_shape, s_op, bcast_dims));
        HloInstruction* xc = comp->AddInstruction(HloInstruction::CreateBinary(
            split_shape, HloOpcode::kMultiply, x_2d, c_2d));
        HloInstruction* rs = comp->AddInstruction(HloInstruction::CreateBinary(
            split_shape, HloOpcode::kMultiply, rot_2d, s_2d));
        HloInstruction* out_2d = comp->AddInstruction(
            HloInstruction::CreateBinary(split_shape, HloOpcode::kAdd, xc, rs));
        Shape out_compute_shape =
            ShapeUtil::ChangeElementType(concat->shape(), compute_type);
        HloInstruction* out = comp->AddInstruction(
            HloInstruction::CreateReshape(out_compute_shape, out_2d));
        for (auto type = result_converts.rbegin();
             type != result_converts.rend(); ++type) {
          out = comp->AddInstruction(
              HloInstruction::CreateConvert(
                  ShapeUtil::ChangeElementType(concat->shape(), *type), out));
        }
        ABSL_RETURN_IF_ERROR(comp->ReplaceInstruction(concat, out));
        changed = true;
      }
    }
  }
  return changed;
}

}  // namespace gpu
}  // namespace xla
