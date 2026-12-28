// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Modified by Hygon Information Technology Co., Ltd., 2026.

/* Copyright 2025 The OpenXLA Authors.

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

#include "xla/service/gpu/autotuning/config_assigner_pass.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/autotuner/autotune_cache_store.h"
#include "xla/backends/autotuner/autotuner.h"
#include "xla/backends/autotuner/autotuner_cache_interface.h"
#include "xla/backends/autotuner/backends.pb.h"
#include "xla/backends/autotuner/codegen_backend.h"
#include "xla/backends/autotuner/codegen_orchestrator.h"
#include "xla/backends/autotuner/config_assigner.h"
#include "xla/backends/autotuner/directory_store.h"
#include "xla/backends/autotuner/hlo_extractor.h"
#include "xla/backends/autotuner/in_memory_store.h"
#include "xla/backends/autotuner/profiler.h"
#include "xla/backends/autotuner/tiered_cache.h"
#include "xla/backends/gpu/autotuner/factory.h"
#include "xla/backends/gpu/autotuner/gpu_codegen_backend.h"
#include "xla/backends/gpu/autotuner/gpu_profiler.h"
#include "xla/backends/gpu/autotuner/legacy_cache.h"
#include "xla/backends/gpu/transforms/convert_triton_gemm_config.h"
#include "xla/backends/gpu/transforms/fusion_wrapper.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/transforms/simplifiers/hlo_dce.h"
#include "xla/hlo/transforms/simplifiers/tuple_simplifier.h"
#include "xla/layout_util.h"
#include "xla/pjrt/distributed/key_value_store_interface.h"
#include "xla/service/compiler.h"
#include "xla/service/decision.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/cublas_cudnn.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/service/gpu/rocm_optimization_profile.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/device_address_allocator.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/platform/platform_object_registry.h"
#include "xla/stream_executor/platform_id.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/sycl/sycl_platform_id.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/util.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {

namespace {

using AutotuneDecision = Decision;

constexpr autotuner::Backend kBlasFissionBackends[] = {
    autotuner::CUBLASLT_FISSION, autotuner::HIPBLASLT_FISSION,
    autotuner::ROCBLAS_FISSION};

// Exclude disabled backends before building cache and orchestrator, covering cached and non-tuning paths.
void RemoveExcludedBlasFissionBackends(
    const DebugOptions& debug_options,
    std::vector<std::unique_ptr<CodegenBackend>>& backends) {
  if (debug_options.xla_gpu_cublas_fallback()) {
    return;
  }
  backends.erase(
      std::remove_if(backends.begin(), backends.end(),
                     [](const std::unique_ptr<CodegenBackend>& backend) {
                       return absl::c_linear_search(kBlasFissionBackends,
                                                    backend->backend());
                     }),
      backends.end());
}

// Register spilling is currently not allowed for GEMM/Conv fusions, but allowed
// for non-GEMM fusions. Register spilling configurations can be expensive to
// run and might lead to increased memory usage and potential compile-time
// regressions. These are allowed on non-GEMM fusions because sometimes these
// are the only viable configurations to try.
AutotuneDecision AllowRegSpillsForGpuInstruction(
    const HloInstruction& instruction, autotuner::Backend backend) {
  // CUBLASLT_FISSION creates loop fusions for the decomposed prologue and
  // epilogue of the GEMM fusion. These fusions are allowed to spill as they
  // have limited configs and can still be faster.
  if (backend == autotuner::Backend::CUBLASLT_FISSION) {
    return AutotuneDecision::Allow();
  }
  if (instruction.opcode() == HloOpcode::kCustomCall) {
    if (IsCublasGemm(instruction) ||
        IsCustomCallToDnnConvolution(instruction)) {
      return AutotuneDecision::Forbid(
          "Register spilling is not allowed for GEMM/Conv custom calls");
    }
  }
  if (instruction.opcode() == HloOpcode::kFusion) {
    auto gpu_config = instruction.backend_config<GpuBackendConfig>();
    if (gpu_config.ok()) {
      const FusionBackendConfig& backend_config =
          gpu_config->fusion_backend_config();
      if (backend_config.kind() == kTritonGemmFusionKind ||
          backend_config.kind() == kCuDnnFusionKind ||
          backend_config.kind() == kCustomFusionKind) {
        return AutotuneDecision::Forbid(
            "Register spilling is not allowed for GEMM/Conv fusions");
      }
    }
  }
  return AutotuneDecision::Allow();
}

AutotuneDecision ShouldAssignConfigToCustomCall(
    bool do_not_autotune_cublas, bool do_not_autotune_cudnn,
    const HloInstruction& instruction) {
  auto gpu_config = instruction.backend_config<GpuBackendConfig>();
  if (IsCublasGemm(instruction)) {
    if (do_not_autotune_cublas) {
      return AutotuneDecision::Forbid("Autotuning cuBLAS is disabled");
    }
    if (gpu_config.ok()) {
      // Grouped matmul stores the selected algorithm in the nested
      // grouped_gemm_backend_config, not the top-level gemm_backend_config.
      const GemmBackendConfig& gemm_config =
          IsCublasLtGroupedMatmul(instruction)
              ? gpu_config->grouped_gemm_backend_config().gemm_backend_config()
              : gpu_config->gemm_backend_config();
      if (gemm_config.has_selected_algorithm()) {
        return AutotuneDecision::Forbid(
            "cuBLAS GEMM already has a selected algorithm");
      }
    }
    return AutotuneDecision::Allow();
  }
  if (IsCustomCallToDnnConvolution(instruction)) {
    if (do_not_autotune_cudnn) {
      return AutotuneDecision::Forbid("Autotuning cuDNN is disabled");
    }
    if (gpu_config.ok() &&
        gpu_config->cudnn_conv_backend_config().has_algorithm()) {
      return AutotuneDecision::Forbid(
          "cuDNN convolution already has a selected algorithm");
    }
    return AutotuneDecision::Allow();
  }
  return AutotuneDecision::Forbid(
      "Instruction is not a supported custom call (GEMM or Conv)");
}

AutotuneDecision ShouldAssignConfigToGemmFusion(
    const HloInstruction& instruction) {
  auto gpu_config = instruction.backend_config<GpuBackendConfig>();
  if (!gpu_config.ok()) {
    return AutotuneDecision::Forbid(absl::StrCat(
        "Failed to get GPU backend config: ", gpu_config.status().message()));
  }
  const FusionBackendConfig& backend_config =
      gpu_config->fusion_backend_config();
  if (backend_config.kind() == kTritonGemmFusionKind) {
    if (backend_config.has_triton_gemm_config()) {
      return AutotuneDecision::Forbid(
          "Triton GEMM fusion already has a config");
    }
    return AutotuneDecision::Allow();
  }
  if (backend_config.kind() == kCuDnnFusionKind) {
    if (backend_config.has_cudnn_fusion_config() &&
        backend_config.cudnn_fusion_config().has_plan_id()) {
      return AutotuneDecision::Forbid("cuDNN fusion already has a config");
    }
    return AutotuneDecision::Allow();
  }
  if (backend_config.kind() == kCustomFusionKind) {
    if (backend_config.has_custom_fusion_config()) {
      return AutotuneDecision::Forbid("Custom fusion already has a config");
    }
    return AutotuneDecision::Allow();
  }
  return AutotuneDecision::Forbid(
      "Fusion kind is not supported for GEMM autotuning");
}

AutotuneDecision ShouldAssignConfigToGenericFusion(
    bool enable_fusion_autotuner, const HloInstruction& instruction) {
  if (!enable_fusion_autotuner) {
    return AutotuneDecision::Forbid("Fusion autotuner is disabled");
  }
  auto fusion = Cast<const HloFusionInstruction>(&instruction);
  if (fusion->fusion_kind() == HloInstruction::FusionKind::kCustom) {
    return AutotuneDecision::Forbid(
        "Custom fusions are not supported for generic fusion autotuning");
  }
  if (absl::c_any_of(fusion->fused_instructions_computation()->instructions(),
                     HloPredicateIsOp<HloOpcode::kScatter>)) {
    return AutotuneDecision::Forbid("Fusions with Scatter are not supported");
  }
  return AutotuneDecision::Allow();
}

AutotuneDecision ShouldAssignConfigToInstruction(
    bool do_not_autotune_cublas, bool do_not_autotune_cudnn,
    bool enable_fusion_autotuner, const HloInstruction& instruction) {
  // 1. Custom calls.
  if (instruction.opcode() == HloOpcode::kCustomCall) {
    return ShouldAssignConfigToCustomCall(do_not_autotune_cublas,
                                          do_not_autotune_cudnn, instruction);
  }
  if (instruction.opcode() == HloOpcode::kFusion) {
    // 2. GEMM fusions.
    auto gpu_config = instruction.backend_config<GpuBackendConfig>();
    if (!gpu_config.ok()) {
      return AutotuneDecision::Forbid(absl::StrCat(
          "Failed to get GPU backend config: ", gpu_config.status().message()));
    }
    const FusionBackendConfig& backend_config =
        gpu_config->fusion_backend_config();
    if (backend_config.kind() == kTritonGemmFusionKind ||
        backend_config.kind() == kCuDnnFusionKind ||
        backend_config.kind() == kCustomFusionKind) {
      return ShouldAssignConfigToGemmFusion(instruction);
    }
    // 3. Generic fusions.
    return ShouldAssignConfigToGenericFusion(enable_fusion_autotuner,
                                             instruction);
  }
  return AutotuneDecision::Forbid(
      "Instruction is neither custom call nor fusion");
}

CacheMode GetCacheMode(DebugOptions::AutotuneCacheMode mode) {
  switch (mode) {
    case DebugOptions::AUTOTUNE_CACHE_MODE_READ:
      return CacheMode::kReadOnly;
    case DebugOptions::AUTOTUNE_CACHE_MODE_WRITE_ONLY:
      return CacheMode::kWriteOnly;
    case DebugOptions::AUTOTUNE_CACHE_MODE_UPDATE:
    case DebugOptions::AUTOTUNE_CACHE_MODE_UNSPECIFIED:
    default:
      return CacheMode::kReadWrite;
  }
}

std::unique_ptr<AutotunerCacheInterface> CreateAutotunerCache(
    const DebugOptions& debug_options,
    const Compiler::GpuTargetConfig& target_config,
    const std::vector<std::unique_ptr<CodegenBackend>>& backends) {
  std::string cache_dir = debug_options.xla_gpu_per_fusion_autotune_cache_dir();

  if (!debug_options.xla_gpu_use_new_autotune_cache_format()) {
    return std::make_unique<LegacyCache>(
        cache_dir, debug_options.xla_gpu_experimental_autotune_cache_mode(),
        target_config.device_description);
  }

  AutotuneCacheContext cache_ctx =
      AutotuneCacheContext::Create(target_config.device_description, backends);
  auto primary = std::make_unique<InMemoryStore>();
  std::unique_ptr<AutotuneCacheStore> secondary = nullptr;
  if (!cache_dir.empty()) {
    secondary = std::make_unique<DirectoryStore>(
        cache_dir,
        GetCacheMode(debug_options.xla_gpu_experimental_autotune_cache_mode()));
  }
  return std::make_unique<TieredCache>(cache_ctx, KeyMatchingMode::kLoose,
                                       std::move(primary),
                                       std::move(secondary));
}

}  // namespace

ConfigAssigner::Options GetConfigAssignerOptions(
    const DebugOptions& debug_options, bool is_deviceless) {
  ConfigAssigner::Options options;
  options.allow_autotuning =
      !debug_options.xla_gpu_deterministic_ops() &&
      !debug_options.xla_gpu_exclude_nondeterministic_ops() &&
      debug_options.xla_gpu_autotune_level() > 0 && !is_deviceless;

  options.prefer_estimated_configs =
      debug_options.xla_gpu_experimental_cost_model_gemm_tiling_default() &&
      !debug_options.xla_gpu_exhaustive_tiling_search();

  options.expect_all_instructions_in_cache =
      debug_options.xla_gpu_require_complete_aot_autotune_results();
  options.dump_hlos = debug_options.xla_gpu_dump_autotuned_gemm_fusions() ||
                      debug_options.xla_gpu_dump_autotuned_instructions();
  options.use_new_cache_format =
      debug_options.xla_gpu_use_new_autotune_cache_format();
  options.compile_all_supported_configs =
      debug_options.xla_compile_all_supported_configs();
  options.force_config = debug_options.xla_force_config();

  return options;
}

CodegenOrchestrator::Options GetCodegenOrchestratorOptions(
    const DebugOptions& debug_options) {
  CodegenOrchestrator::Options options;
  if (!debug_options.xla_gpu_fail_ptx_compilation_on_register_spilling()) {
    options.allow_reg_spills_fn = [](const HloInstruction& instr,
                                     autotuner::Backend backend) {
      return static_cast<bool>(AllowRegSpillsForGpuInstruction(instr, backend));
    };
  }
  // xla_gpu_filter_kernels_spilling_registers_on_autotuning is true by default,
  // but some autotuner passes need to set it to false explicitly as there
  // aren't enough configs to guarantee that no config will spill. So we allow
  // allow_reg_spills to override the autotuner config unless this flag is
  // explicitly set to false.
  if (!debug_options
           .xla_gpu_filter_kernels_spilling_registers_on_autotuning()) {
    options.allow_reg_spills_fn = [](const HloInstruction&,
                                     autotuner::Backend) { return false; };
  }
  options.candidate_configs_file = debug_options.xla_candidate_configs_file();
  return options;
}

ProfileOptions GetProfileOptions(const DebugOptions& debug_options,
                                 bool is_buffer_check_supported) {
  ProfileOptions profile_options;
  bool check_buffers =
      is_buffer_check_supported && debug_options.xla_gpu_autotune_level() >= 4;
  if (check_buffers) {
    profile_options.redzone_padding_bytes =
        debug_options.xla_gpu_redzone_padding_bytes();
  } else {
    profile_options.redzone_padding_bytes = 0;
  }
  profile_options.should_init_buffers = check_buffers;
  return profile_options;
}

Autotuner::Options GetAutotunerOptions(const DebugOptions& debug_options,
                                       bool is_buffer_check_supported) {
  Autotuner::Options autotuner_options;
  if (!debug_options.xla_gpu_cublas_fallback()) {
    autotuner_options.excluded_backends.assign(std::begin(kBlasFissionBackends),
                                               std::end(kBlasFissionBackends));
  }
  autotuner_options.correctness_check_options.enable_correctness_check =
      is_buffer_check_supported && debug_options.xla_gpu_autotune_level() >= 4;
  autotuner_options.correctness_check_options.relative_tolerance =
      debug_options.xla_gpu_autotune_gemm_rtol();
  autotuner_options.correctness_check_options.crash_on_failure =
      debug_options.xla_gpu_crash_on_verification_failures();
  autotuner_options.dump_logs_to =
      debug_options.xla_gpu_dump_autotune_logs_to();
  autotuner_options.use_new_logging_format =
      debug_options.xla_gpu_use_new_autotune_cache_format();
  return autotuner_options;
}

InstructionFilterFn GetShouldAssignConfigToInstructionFn(
    const DebugOptions& debug_options,
    const se::GpuComputeCapability& gpu_version) {
  bool do_not_autotune_cublas =
      debug_options.xla_gpu_experimental_disable_binary_libraries() ||
      debug_options.xla_gpu_autotune_level() == 0;
  bool do_not_autotune_cudnn =
      debug_options.xla_gpu_experimental_disable_binary_libraries() ||
      (do_not_autotune_cublas && !gpu_version.IsRocm());

  bool enable_fusion_autotuner =
      debug_options.xla_gpu_autotune_level() != 0 &&
      !debug_options.xla_gpu_exclude_nondeterministic_ops() &&
      !debug_options.xla_gpu_deterministic_ops() &&
      debug_options.xla_gpu_experimental_enable_fusion_autotuner();

  return [do_not_autotune_cublas, do_not_autotune_cudnn,
          enable_fusion_autotuner](const HloInstruction& instruction) -> bool {
    AutotuneDecision decision = ShouldAssignConfigToInstruction(
        do_not_autotune_cublas, do_not_autotune_cudnn, enable_fusion_autotuner,
        instruction);
    if (!decision) {
      VLOG(3) << "Not assigning configs to " << instruction.name() << ": "
              << decision.Explain();
    }
    return decision.IsAllowed();
  };
}

absl::StatusOr<std::vector<std::unique_ptr<CodegenBackend>>>
ConfigAssignerPass::GetEnabledBackends(
    se::StreamExecutor* stream_exec,
    se::DeviceAddressAllocator* device_allocator,
    const Compiler::GpuTargetConfig* target_config, const AliasInfo* alias_info,
    const DebugOptions& debug_options, mlir::MLIRContext* mlir_context,
    HloCostAnalysis::ShapeSizeFunction shape_size_fn, Compiler* compiler,
    se::PlatformId platform_id) {
  std::vector<autotuner::Backend> autotune_backends;
  for (const auto& backend :
       debug_options.xla_gpu_experimental_autotune_backends()) {
    autotune_backends.push_back(static_cast<autotuner::Backend>(backend));
  }

  std::vector<autotuner::Backend> disabled_autotune_backends;
  if (!debug_options.xla_gpu_cublas_fallback()) {
    disabled_autotune_backends.assign(std::begin(kBlasFissionBackends),
                                      std::end(kBlasFissionBackends));
  }
  if (debug_options.xla_gpu_experimental_disable_binary_libraries()) {
    disabled_autotune_backends.push_back(autotuner::Backend::CUBLASLT);
    disabled_autotune_backends.push_back(autotuner::Backend::CUDNN);
    disabled_autotune_backends.push_back(autotuner::Backend::HIPBLASLT);
    disabled_autotune_backends.push_back(autotuner::Backend::MIOPEN);
    disabled_autotune_backends.push_back(autotuner::Backend::HIPBLASLT_FISSION);
    disabled_autotune_backends.push_back(autotuner::Backend::ROCBLAS_FISSION);
  }

  const bool enable_cublaslt = !debug_options.has_xla_gpu_enable_cublaslt() ||
                               debug_options.xla_gpu_enable_cublaslt();
  if (!enable_cublaslt) {
    disabled_autotune_backends.push_back(autotuner::Backend::CUBLASLT);
    disabled_autotune_backends.push_back(autotuner::Backend::CUBLASLT_FISSION);
    // NOTE(ROCm): Do not disable hipblaslt backends even with
    // xla_gpu_enable_cublaslt=false since we need them for fp8
  } else {
    if (!GetRocmOptimizationProfile(
             target_config->device_description.gpu_compute_capability())
             .codegen.rocblas_int8_gemm_fission) {
      disabled_autotune_backends.push_back(autotuner::Backend::ROCBLAS_FISSION);
    }
  }

  if (debug_options.xla_gpu_autotune_level() == 0 ||
      debug_options.xla_gpu_exclude_nondeterministic_ops() ||
      debug_options.xla_gpu_deterministic_ops() ||
      !debug_options.xla_gpu_experimental_enable_fusion_autotuner()) {
    disabled_autotune_backends.push_back(autotuner::Backend::NATIVE_EMITTER);
    disabled_autotune_backends.push_back(
        autotuner::Backend::BLOCK_LEVEL_EMITTER);
  }

  if (debug_options.xla_gpu_exclude_nondeterministic_ops() ||
      debug_options.xla_gpu_deterministic_ops()) {
    disabled_autotune_backends.push_back(autotuner::Backend::TRITON);
  }

  autotune_backends.erase(
      std::remove_if(autotune_backends.begin(), autotune_backends.end(),
                     [&](autotuner::Backend backend) {
                       return absl::c_linear_search(disabled_autotune_backends,
                                                    backend);
                     }),
      autotune_backends.end());

  // Factory spans use an empty list for the default backend set.
  if (!debug_options.xla_gpu_experimental_autotune_backends().empty() &&
      autotune_backends.empty()) {
    return std::vector<std::unique_ptr<CodegenBackend>>{};
  }

  auto& registry = stream_executor::PlatformObjectRegistry::GetGlobalRegistry();
  ABSL_ASSIGN_OR_RETURN(const GetCodegenBackends::Type& get_codegen_backends,
                   registry.FindObject<GetCodegenBackends>(platform_id));
  std::vector<std::unique_ptr<CodegenBackend>> backends = get_codegen_backends(
      stream_exec, device_allocator, &debug_options, compiler, target_config,
      alias_info, mlir_context, shape_size_fn, autotune_backends);

  RemoveExcludedBlasFissionBackends(debug_options, backends);
  return backends;
}

absl::StatusOr<HloInstruction*> DeduplicateRegularRowGemm(
    HloInstruction* instruction) {
  if (!IsCublasLtMatmul(*instruction) || instruction->operand_count() != 2 ||
      !instruction->shape().IsTuple() ||
      instruction->shape().tuple_shapes_size() != 2 ||
      instruction->has_sharding() ||
      Cast<HloCustomCallInstruction>(instruction)
          ->custom_call_has_side_effect() ||
      !instruction->output_operand_aliasing().empty() ||
      !instruction->control_predecessors().empty() ||
      !instruction->control_successors().empty())
    return instruction;
  const Shape output = instruction->shape().tuple_shapes(0);
  const auto dense_f32 = [](const Shape& shape, int rank) {
    return shape.IsArray() && shape.element_type() == F32 &&
           !shape.is_dynamic() && shape.dimensions().size() == rank &&
           shape.has_layout() &&
           LayoutUtil::IsMonotonicWithDim0Major(shape.layout());
  };
  if (!dense_f32(output, 2) ||
      !dense_f32(instruction->operand(0)->shape(), 2) ||
      !dense_f32(instruction->operand(1)->shape(), 2))
    return instruction;
  ABSL_ASSIGN_OR_RETURN(auto backend,
                        instruction->backend_config<GpuBackendConfig>());
  const auto& gemm = backend.gemm_backend_config();
  const auto& dims = gemm.dot_dimension_numbers();
  if (gemm.beta() != 0 || gemm.epilogue() != GemmBackendConfig::DEFAULT ||
      !dims.lhs_batch_dimensions().empty() ||
      !dims.rhs_batch_dimensions().empty() ||
      dims.lhs_contracting_dimensions_size() != 1 ||
      dims.lhs_contracting_dimensions(0) != 1 ||
      dims.rhs_contracting_dimensions_size() != 1 ||
      dims.rhs_contracting_dimensions(0) != 0)
    return instruction;
  HloInstruction* rows = instruction->mutable_operand(0);
  HloFusionInstruction* producer = nullptr;
  if (rows->opcode() == HloOpcode::kFusion) {
    producer = Cast<HloFusionInstruction>(rows);
    if (producer->fusion_kind() != HloInstruction::FusionKind::kLoop ||
        producer->operand_count() != 1 ||
        producer->called_computation()->instruction_count() != 3)
      return instruction;
    rows = producer->called_computation()->root_instruction();
  }
  if (!HloPredicateIsOp<HloOpcode::kBitcast, HloOpcode::kReshape>(rows))
    return instruction;
  HloInstruction* broadcast = rows->mutable_operand(0);
  if (broadcast->opcode() == HloOpcode::kFusion) {
    if (producer != nullptr) return instruction;
    producer = Cast<HloFusionInstruction>(broadcast);
    if (producer->fusion_kind() != HloInstruction::FusionKind::kLoop ||
        producer->operand_count() != 1 ||
        producer->called_computation()->instruction_count() != 2)
      return instruction;
    broadcast = producer->called_computation()->root_instruction();
  }
  if (broadcast->opcode() != HloOpcode::kBroadcast ||
      !dense_f32(broadcast->shape(), 3) ||
      broadcast->dimensions().size() != 2 || broadcast->dimensions(0) != 0 ||
      broadcast->dimensions(1) != 2 ||
      (producer != nullptr &&
       broadcast->operand(0)->opcode() != HloOpcode::kParameter))
    return instruction;
  HloInstruction* base = producer != nullptr ? producer->mutable_operand(0)
                                             : broadcast->mutable_operand(0);
  if (!dense_f32(base->shape(), 2)) return instruction;
  const int64_t count = base->shape().dimensions(0);
  const int64_t repeats = broadcast->shape().dimensions(1);
  if (count <= 0 || repeats <= 1 || output.dimensions(0) != count * repeats ||
      instruction->operand(0)->shape().dimensions(1) !=
          base->shape().dimensions(1))
    return instruction;
  // Run after reshape decomposition; restore layout as a bitcast to avoid a separate copy kernel.
  Shape expanded = ShapeUtil::MakeShapeWithDenseLayout(
      F32, {count, repeats, output.dimensions(1)}, {2, 1, 0});
  if (!ShapeUtil::ReshapeIsBitcast(expanded, output)) return instruction;
  Shape shape = instruction->shape();
  shape.mutable_tuple_shapes(0)->set_dimensions(0, count);
  auto* computation = instruction->parent();
  HloInstruction* compact =
      computation->AddInstruction(instruction->CloneWithNewOperands(
          shape, {base, instruction->mutable_operand(1)}));
  backend.mutable_gemm_backend_config()->set_lhs_stride(
      count * base->shape().dimensions(1));
  backend.mutable_gemm_backend_config()->clear_selected_algorithm();
  ABSL_RETURN_IF_ERROR(compact->set_backend_config(backend));
  HloInstruction* result = computation->AddInstruction(
      HloInstruction::CreateGetTupleElement(compact, 0));
  HloInstruction* repeated = computation->AddInstruction(
      HloInstruction::CreateBroadcast(expanded, result, {0, 2}));
  HloInstruction* values = computation->AddInstruction(
      HloInstruction::CreateBitcast(output, repeated));
  HloInstruction* workspace = computation->AddInstruction(
      HloInstruction::CreateGetTupleElement(compact, 1));
  HloInstruction* replacement = computation->AddInstruction(
      HloInstruction::CreateTuple({values, workspace}));
  ABSL_RETURN_IF_ERROR(
      computation->ReplaceInstruction(instruction, replacement));
  return compact;
}

// Select only improvements that persist across interleaved measurements.
Decision RegularRowGemmMeasuredBenefit(absl::Span<const double> original_ns,
                                       absl::Span<const double> candidate_ns) {
  if (original_ns.size() != candidate_ns.size() || original_ns.size() < 5) {
    return Decision::Forbid("Insufficient paired measurements");
  }
  std::vector<double> original(original_ns.begin(), original_ns.end());
  std::vector<double> candidate(candidate_ns.begin(), candidate_ns.end());
  for (int i = 0; i < original.size(); ++i) {
    if (!std::isfinite(original[i]) || !std::isfinite(candidate[i]) ||
        original[i] <= 0 || candidate[i] <= 0 || candidate[i] >= original[i]) {
      return Decision::Forbid("No consistent measured improvement");
    }
  }
  absl::c_sort(original);
  absl::c_sort(candidate);
  const int median = original.size() / 2;
  if (candidate[median] >= 0.95 * original[median] ||
      candidate[3 * candidate.size() / 4] >= original[original.size() / 4]) {
    return Decision::Forbid("Measured improvement overlaps timing variation");
  }
  return Decision::Allow();
}

Decision RegularRowGemmMeasurementAgreement(double original_ns,
                                            double candidate_ns,
                                            double captured_original_ns,
                                            double captured_candidate_ns) {
  for (double value : {original_ns, candidate_ns, captured_original_ns,
                       captured_candidate_ns}) {
    if (!std::isfinite(value) || value <= 0)
      return Decision::Forbid("Invalid measured cost");
  }
  const double gain = std::min(original_ns - candidate_ns,
                               captured_original_ns - captured_candidate_ns);
  // Account for both execution-mode discrepancies when comparing two independently measured costs.
  const double variation = std::abs(original_ns - captured_original_ns) +
                           std::abs(candidate_ns - captured_candidate_ns);
  return gain > variation
             ? Decision::Allow()
             : Decision::Forbid(
                   "Gain does not exceed execution-mode variation");
}

namespace {

std::unique_ptr<HloModule> IsolateRowGemm(
    const HloInstruction* instruction,
    const absl::flat_hash_set<const HloInstruction*>& selected) {
  HloModuleConfig isolated_config;
  isolated_config.set_debug_options(
      instruction->GetModule()->config().debug_options());
  auto original =
      std::make_unique<HloModule>("regular_row_gemm_cost", isolated_config);
  HloCloneContext context(original.get());
  HloComputation::Builder builder("entry");
  absl::flat_hash_map<const HloInstruction*, HloInstruction*> cloned;
  int64_t parameter = 0;
  std::function<HloInstruction*(const HloInstruction*)> clone =
      [&](const HloInstruction* value) -> HloInstruction* {
    auto found = cloned.find(value);
    if (found != cloned.end()) return found->second;
    HloInstruction* copy;
    if (selected.contains(value)) {
      std::vector<HloInstruction*> operands;
      for (const HloInstruction* operand : value->operands())
        operands.push_back(clone(operand));
      copy = builder.AddInstruction(
          value->CloneWithNewOperands(value->shape(), operands, &context));
    } else {
      copy = builder.AddInstruction(HloInstruction::CreateParameter(
          parameter++, value->shape(), value->name()));
    }
    cloned[value] = copy;
    return copy;
  };
  auto* root = clone(instruction);
  if (root->shape().IsTuple()) {
    root = builder.AddInstruction(HloInstruction::CreateGetTupleElement(root, 0));
  }
  original->AddEntryComputation(builder.Build(root));
  *original->mutable_entry_computation_layout() =
      original->compute_computation_layout();
  return original;
}

}  // namespace

absl::StatusOr<bool> SelectRegularRowGemm(
    HloInstruction* instruction,
    const std::function<absl::Status(HloInstruction*)>& tune_candidate,
    const RegularRowGemmEvaluator& evaluate) {
  if (!IsCublasLtMatmul(*instruction) || instruction->operand_count() != 2 ||
      !instruction->shape().IsTuple() ||
      instruction->shape().tuple_shapes_size() != 2 ||
      instruction->has_sharding() ||
      Cast<HloCustomCallInstruction>(instruction)
          ->custom_call_has_side_effect() ||
      !instruction->output_operand_aliasing().empty() ||
      !instruction->control_predecessors().empty() ||
      !instruction->control_successors().empty() ||
      instruction->user_count() == 0) {
    return false;
  }
  for (const HloInstruction* user : instruction->users()) {
    if (user->opcode() != HloOpcode::kGetTupleElement ||
        user->tuple_index() != 0) {
      return false;
    }
  }
  // Charge a shared producer once and stop at the common input for fused-producer or reshape/bitcast-broadcast patterns.
  HloInstruction* lhs = instruction->mutable_operand(0);
  if (lhs->operand_count() != 1 || lhs->user_count() != 1 ||
      !HloPredicateIsOp<HloOpcode::kFusion, HloOpcode::kBitcast,
                        HloOpcode::kReshape>(lhs)) {
    return false;
  }
  absl::flat_hash_set<const HloInstruction*> selected{instruction, lhs};
  if (lhs->opcode() != HloOpcode::kFusion) {
    const HloInstruction* broadcast = lhs->operand(0);
    if (broadcast->operand_count() != 1 || broadcast->user_count() != 1 ||
        !HloPredicateIsOp<HloOpcode::kBroadcast, HloOpcode::kFusion>(
            broadcast)) {
      return false;
    }
    selected.insert(broadcast);
  }
  for (const HloInstruction* value : selected) {
    if (value->has_sharding() || !value->control_predecessors().empty() ||
        !value->control_successors().empty() || value->HasSideEffect()) {
      return false;
    }
  }
  auto original = IsolateRowGemm(instruction, selected);
  std::unique_ptr<HloModule> candidate = original->Clone("row_reuse_candidate");
  HloInstruction* call =
      candidate->entry_computation()->root_instruction()->mutable_operand(0);
  ABSL_ASSIGN_OR_RETURN(HloInstruction * compact,
                        DeduplicateRegularRowGemm(call));
  if (compact == call) return false;
  // Drop the unused workspace result before autotuning and output validation.
  ABSL_RETURN_IF_ERROR(TupleSimplifier().Run(candidate.get()).status());
  ABSL_RETURN_IF_ERROR(HloDCE().Run(candidate.get()).status());
  absl::Status tuned = tune_candidate(compact);
  if (!tuned.ok()) {
    VLOG(1) << "Regular row GEMM retained original: " << tuned;
    return false;
  }
  absl::StatusOr<Decision> decision = evaluate(*original, *candidate);
  if (!decision.ok() || decision->IsForbidden()) {
    VLOG(1) << "Regular row GEMM retained original: "
            << (decision.ok() ? decision->Explain()
                              : std::string(decision.status().message()));
    return false;
  }
  ABSL_ASSIGN_OR_RETURN(GpuBackendConfig winner,
                        compact->backend_config<GpuBackendConfig>());
  // Match the measured workspace shape before replacement and keep the exact measured algorithm.
  *instruction->mutable_shape()->mutable_tuple_shapes(1) =
      compact->shape().tuple_shapes(1);
  ABSL_ASSIGN_OR_RETURN(HloInstruction * applied,
                        DeduplicateRegularRowGemm(instruction));
  TF_RET_CHECK(applied != instruction);
  ABSL_RETURN_IF_ERROR(applied->set_backend_config(winner));
  return true;
}

namespace {

// Compute each input row once on Triton and recreate row order and scale inside the sole loop consumer without reordering additions.
absl::StatusOr<HloInstruction*> CompactTritonRows(HloInstruction* gemm) {
  auto* loop = Cast<HloFusionInstruction>(gemm->users().front());
  auto* parent = gemm->parent();
  const HloInstruction* root = gemm->fused_expression_root();
  const bool scaled = root->opcode() == HloOpcode::kMultiply;
  const HloInstruction* dot = scaled ? root->operand(0) : root;
  const auto* broadcast = dot->operand(0)->operand(0);
  auto argument = [&](const HloInstruction* parameter) {
    return gemm->mutable_operand(parameter->parameter_number());
  };
  auto* x = argument(broadcast->operand(0));
  auto* w = argument(dot->operand(1));
  HloComputation::Builder body("compact_projection");
  auto* lhs =
      body.AddInstruction(HloInstruction::CreateParameter(0, x->shape(), "x"));
  auto* rhs =
      body.AddInstruction(HloInstruction::CreateParameter(1, w->shape(), "w"));
  const Shape& shape = loop->shape();
  auto* projection =
      body.AddInstruction(dot->CloneWithNewOperands(shape, {lhs, rhs}));
  auto* compact = parent->AddInstruction(HloInstruction::CreateFusion(
      shape, HloInstruction::FusionKind::kCustom, {x, w},
      gemm->GetModule()->AddEmbeddedComputation(body.Build(projection))));
  gemm->SetupDerivedInstruction(compact);
  compact->set_raw_backend_config_string(gemm->raw_backend_config_string());
  Shape repeated = ShapeUtil::MakeShape(
      F32, {shape.dimensions(0), broadcast->shape().dimensions(1),
            shape.dimensions(1)});
  auto* rows = parent->AddInstruction(
      HloInstruction::CreateBroadcast(repeated, compact, {0, 2}));
  auto* view = parent->AddInstruction(
      HloInstruction::CreateBitcast(gemm->shape(), rows));
  std::vector<HloInstruction*> to_fuse;
  if (scaled) {
    const auto* scale = root->operand(1);
    auto* weights = parent->AddInstruction(scale->CloneWithNewOperands(
        scale->shape(), {argument(scale->operand(0))}));
    to_fuse.push_back(parent->AddInstruction(
        root->CloneWithNewOperands(root->shape(), {view, weights})));
    to_fuse.push_back(weights);
  }
  to_fuse.push_back(view);
  to_fuse.push_back(rows);
  ABSL_RETURN_IF_ERROR(parent->ReplaceInstruction(gemm, to_fuse.front()));
  for (auto* value : to_fuse) {
    loop->FuseInstruction(value);
    ABSL_RETURN_IF_ERROR(parent->RemoveInstruction(value));
  }
  return compact;
}

bool CanCompactTritonRows(const HloInstruction* gemm, int64_t block_m) {
  const auto dense = [](const HloInstruction* value, int rank) {
    const Shape& shape = value->shape();
    return shape.IsArray() && shape.element_type() == F32 &&
           !shape.is_dynamic() && shape.dimensions().size() == rank &&
           shape.has_layout() &&
           LayoutUtil::IsMonotonicWithDim0Major(shape.layout()) &&
           shape.layout().tiles().empty() && shape.layout().memory_space() == 0;
  };
  if (gemm->user_count() != 1 || gemm->IsRoot() || !dense(gemm, 2))
    return false;
  const auto* loop = gemm->users().front();
  if (!loop->IsLoopFusion() || !dense(loop, 2) ||
      absl::c_count(loop->operands(), gemm) != 1)
    return false;
  for (const HloInstruction* op : {gemm, loop}) {
    if (op->has_sharding() || op->HasSideEffect() ||
        !op->control_predecessors().empty() ||
        !op->control_successors().empty() ||
        !op->output_operand_aliasing().empty())
      return false;
  }

  const auto* dot = gemm->fused_expression_root();
  if (dot->opcode() == HloOpcode::kMultiply) {
    const auto* gate = dot->operand(1);
    if (gate->opcode() != HloOpcode::kBroadcast ||
        gate->dimensions().size() != 1 || gate->dimensions(0) != 0 ||
        gate->operand(0)->opcode() != HloOpcode::kParameter ||
        !dense(gate->operand(0), 1))
      return false;
    dot = dot->operand(0);
  }
  if (dot->opcode() != HloOpcode::kDot || dot->operand_count() != 2 ||
      dot->operand(0)->opcode() != HloOpcode::kBitcast ||
      dot->operand(1)->opcode() != HloOpcode::kParameter || !dense(dot, 2) ||
      !dense(dot->operand(0), 2) || !dense(dot->operand(1), 2))
    return false;
  const auto& dims = dot->dot_dimension_numbers();
  const auto& precision = dot->precision_config();
  if (dims.lhs_batch_dimensions_size() != 0 ||
      dims.rhs_batch_dimensions_size() != 0 ||
      dims.lhs_contracting_dimensions_size() != 1 ||
      dims.lhs_contracting_dimensions(0) != 1 ||
      dims.rhs_contracting_dimensions_size() != 1 ||
      dims.rhs_contracting_dimensions(0) != 0 ||
      precision.algorithm() != PrecisionConfig::ALG_UNSET ||
      absl::c_any_of(precision.operand_precision(),
                     [](int p) { return p != PrecisionConfig::DEFAULT; }))
    return false;
  const auto* rows = dot->operand(0)->operand(0);
  if (rows->opcode() != HloOpcode::kBroadcast || !dense(rows, 3) ||
      rows->dimensions().size() != 2 || rows->dimensions(0) != 0 ||
      rows->dimensions(1) != 2 ||
      rows->operand(0)->opcode() != HloOpcode::kParameter ||
      !dense(rows->operand(0), 2))
    return false;
  const int64_t m = rows->shape().dimensions(0);
  return block_m > 0 && m >= block_m && rows->shape().dimensions(1) > 1 &&
         rows->shape().dimensions(2) > 0 && dot->shape().dimensions(1) > 0 &&
         rows->shape().dimensions(2) ==
             dot->operand(0)->shape().dimensions(1) &&
         loop->shape().dimensions(0) == m &&
         loop->shape().dimensions(1) == dot->shape().dimensions(1);
}

}  // namespace

absl::StatusOr<bool> SelectRepeatedTritonGemm(
    HloInstruction* gemm,
    const std::function<absl::Status(HloInstruction*)>& tune_candidate,
    const RegularRowGemmEvaluator& evaluate) {
  if (!tune_candidate || !evaluate || gemm->opcode() != HloOpcode::kFusion ||
      gemm->fusion_kind() != HloInstruction::FusionKind::kCustom)
    return false;
  ABSL_ASSIGN_OR_RETURN(auto backend, gemm->backend_config<GpuBackendConfig>());
  const auto& fusion = backend.fusion_backend_config();
  if (fusion.kind() != kTritonGemmFusionKind ||
      !fusion.has_triton_gemm_config() ||
      fusion.triton_gemm_config().split_k() > 1 ||
      !CanCompactTritonRows(gemm, fusion.triton_gemm_config().block_m()))
    return false;

  auto* loop = gemm->users().front();
  auto original = IsolateRowGemm(loop, {gemm, loop});
  auto candidate = original->Clone("compact_triton_rows");
  auto* cloned_loop = candidate->entry_computation()->root_instruction();
  auto compact_or = CompactTritonRows(
      cloned_loop->mutable_operand(loop->operand_index(gemm)));
  if (!compact_or.ok()) return false;
  auto* compact = *compact_or;
  const int64_t position = cloned_loop->operand_index(compact);
  // Tune the compact fusion independently because tiles tuned for repeated rows can be slower for distinct rows.
  backend.mutable_fusion_backend_config()->clear_triton_gemm_config();
  ABSL_RETURN_IF_ERROR(compact->set_backend_config(backend));
  auto status = tune_candidate(compact);
  if (!status.ok() || cloned_loop->operand(position) != compact ||
      !compact->IsCustomFusion())
    return false;
  ABSL_ASSIGN_OR_RETURN(auto winner,
                        compact->backend_config<GpuBackendConfig>());
  const auto& config = winner.fusion_backend_config();
  if (config.kind() != kTritonGemmFusionKind ||
      !config.has_triton_gemm_config() ||
      config.triton_gemm_config().split_k() > 1 ||
      compact->fused_expression_root()->opcode() != HloOpcode::kDot ||
      !ShapeUtil::Equal(compact->shape(), loop->shape()))
    return false;
  auto decision = evaluate(*original, *candidate);
  if (!decision.ok() || decision->IsForbidden()) {
    VLOG(1) << "Retained repeated Triton GEMM: "
            << (decision.ok() ? decision->Explain()
                              : std::string(decision.status().message()));
    return false;
  }
  ABSL_ASSIGN_OR_RETURN(auto* applied, CompactTritonRows(gemm));
  ABSL_RETURN_IF_ERROR(applied->set_backend_config(winner));
  return true;
}

namespace {

class RegularRowGemmProfiler {
 public:
  RegularRowGemmProfiler(std::unique_ptr<Compiler> compiler,
                         std::unique_ptr<GpuProfiler> profiler,
                         se::StreamExecutor* executor,
                         se::DeviceAddressAllocator* allocator,
                         mlir::MLIRContext* mlir_context, DebugOptions options)
      : mlir_context_(mlir_context),
        compiler_(std::move(compiler)),
        profiler_(std::move(profiler)),
        executor_(executor),
        allocator_(allocator),
        options_(std::move(options)) {}

  absl::StatusOr<Decision> Evaluate(const HloModule& original,
                                    const HloModule& candidate) {
    double original_ns = 0, candidate_ns = 0;
    ABSL_ASSIGN_OR_RETURN(Decision native,
                          EvaluateMode(original, candidate, false, 1,
                                       &original_ns, &candidate_ns));
    if (native.IsForbidden()) return native;
    double captured_original_ns = 0, captured_candidate_ns = 0;
    ABSL_ASSIGN_OR_RETURN(
        Decision captured,
        EvaluateMode(original, candidate, true, original_ns < 100000 ? 32 : 1,
                     &captured_original_ns, &captured_candidate_ns));
    if (captured.IsForbidden()) return captured;
    return RegularRowGemmMeasurementAgreement(
        original_ns, candidate_ns, captured_original_ns, captured_candidate_ns);
  }

 private:
  absl::StatusOr<Decision> EvaluateMode(const HloModule& original,
                                        const HloModule& candidate,
                                        bool capture, int repetitions,
                                        double* median_ns = nullptr,
                                        double* candidate_median_ns = nullptr) {
    std::unique_ptr<GpuProfiler> captured_profiler;
    GpuProfiler* profiler = profiler_.get();
    if (capture) {
      ProfileOptions timing_options = GetProfileOptions(options_);
      // Use the same allocator for warmup and measurement so graph updates do not dominate replay timing.
      timing_options.redzone_padding_bytes = 0;
      captured_profiler =
          GpuProfiler::Create(executor_, timing_options, allocator_);
      if (!captured_profiler) return Decision::Forbid("No capture profiler");
      profiler = captured_profiler.get();
    }
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<Executable> baseline,
                          Compile(original, capture, repetitions));
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<Executable> rewritten,
                          Compile(candidate, capture, repetitions));
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<InputBuffers> inputs,
                          profiler->CreateInputBuffers(baseline.get()));
    ABSL_ASSIGN_OR_RETURN(ProfileResult reference,
                          profiler->Profile(baseline.get(), *inputs));
    ABSL_ASSIGN_OR_RETURN(ProfileResult checked,
                          profiler->Profile(rewritten.get(), *inputs));
    TF_RET_CHECK(reference.output_buffer.has_value());
    TF_RET_CHECK(checked.output_buffer.has_value());
    ABSL_RETURN_IF_ERROR(profiler->CheckInputBuffers(*inputs));
    if (original.entry_computation()->root_instruction()->IsLoopFusion()) {
      // Compare every output byte, including signed zeros, before timing because Triton compaction can move multiplies across kernels.
      const auto& lhs = reference.output_buffer->root_buffer();
      const auto& rhs = checked.output_buffer->root_buffer();
      const int64_t bytes = ShapeUtil::ByteSizeOf(
          original.entry_computation()->root_instruction()->shape());
      if (bytes <= 0 || lhs.size() < bytes || rhs.size() < bytes)
        return Decision::Forbid("Unexpected Triton output size");
      const int64_t chunk = std::min<int64_t>(bytes, 4 * 1024 * 1024);
      std::vector<char> a(chunk), b(chunk);
      for (int64_t offset = 0; offset < bytes; offset += chunk) {
        const int64_t count = std::min(chunk, bytes - offset);
        ABSL_RETURN_IF_ERROR(executor_->SynchronousMemcpyD2H(
            lhs.GetByteSlice(offset, count), count, a.data()));
        ABSL_RETURN_IF_ERROR(executor_->SynchronousMemcpyD2H(
            rhs.GetByteSlice(offset, count), count, b.data()));
        if (!std::equal(a.begin(), a.begin() + count, b.begin()))
          return Decision::Forbid("Triton output differs bitwise");
      }
    } else {
      absl::Status accuracy = profiler->CheckOutputBuffer(
          *checked.output_buffer, *reference.output_buffer,
          8.0f * std::numeric_limits<float>::epsilon());
      if (!accuracy.ok()) return Decision::Forbid("Whole-graph output differs");
    }
    // Release output allocations before measuring both candidates repeatedly.
    reference.output_buffer.reset();
    checked.output_buffer.reset();
    std::vector<double> original_ns;
    std::vector<double> candidate_ns;
    for (int round = 0; round < 7; ++round) {
      for (int position = 0; position < 2; ++position) {
        const bool use_candidate = (round + position) % 2 != 0;
        ABSL_ASSIGN_OR_RETURN(
            ProfileResult profile,
            profiler->Profile(use_candidate ? rewritten.get() : baseline.get(),
                              *inputs));
        (use_candidate ? candidate_ns : original_ns)
            .push_back(absl::ToDoubleNanoseconds(profile.duration) /
                       repetitions);
      }
    }
    ABSL_RETURN_IF_ERROR(profiler->CheckInputBuffers(*inputs));
    Decision decision =
        RegularRowGemmMeasuredBenefit(original_ns, candidate_ns);
    if (median_ns) {
      std::vector<double> sorted = original_ns;
      absl::c_sort(sorted);
      *median_ns = sorted[sorted.size() / 2];
    }
    if (candidate_median_ns) {
      std::vector<double> sorted = candidate_ns;
      absl::c_sort(sorted);
      *candidate_median_ns = sorted[sorted.size() / 2];
    }
    VLOG(1) << "Regular row GEMM total cost: capture=" << capture
            << " original_ns=" << absl::StrJoin(original_ns, ",")
            << " candidate_ns=" << absl::StrJoin(candidate_ns, ",") << " "
            << decision.Explain();
    return decision;
  }

  absl::StatusOr<std::unique_ptr<Executable>> Compile(const HloModule& module,
                                                      bool capture,
                                                      int repetitions) {
    std::unique_ptr<HloModule> isolated = module.Clone();
    isolated->mutable_config().set_debug_options(options_);
    GpuCodegenBackend::AdjustDebugOptionsForAutotuning(
        isolated->mutable_config().mutable_debug_options());
    if (capture) {
      auto& options = isolated->mutable_config().mutable_debug_options();
      options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);
      options.add_xla_gpu_enable_command_buffer(DebugOptions::CUBLASLT);
      options.add_xla_gpu_enable_command_buffer(DebugOptions::CUBLAS);
      options.set_xla_gpu_graph_min_graph_size(1);
      options.set_xla_enable_command_buffers_during_profiling(true);
    }
    // Preserve the selected GEMM configurations and avoid recursive autotuning.
    ABSL_RETURN_IF_ERROR(TupleSimplifier().Run(isolated.get()).status());
    ABSL_RETURN_IF_ERROR(HloDCE().Run(isolated.get()).status());
    ABSL_RETURN_IF_ERROR(FusionWrapper(executor_->GetDeviceDescription())
                             .Run(isolated.get())
                             .status());
    // RunBackend bypasses the normal post-assignment Triton lowering.
    if (module.entry_computation()->root_instruction()->IsLoopFusion()) {
      ABSL_RETURN_IF_ERROR(
          ConvertTritonGemmConfig(executor_->GetDeviceDescription(), mlir_context_)
              .Run(isolated.get())
              .status());
    }
    if (repetitions > 1) {
      HloComputation* entry = isolated->entry_computation();
      const auto instructions = entry->MakeInstructionPostOrder();
      HloInstruction* const root = entry->root_instruction();
      HloInstruction* previous = root;
      // Batch short subgraphs in one captured launch with explicit dependencies preserving every repetition.
      for (int iteration = 1; iteration < repetitions; ++iteration) {
        HloCloneContext context(isolated.get());
        absl::flat_hash_map<HloInstruction*, HloInstruction*> cloned;
        for (HloInstruction* value : instructions) {
          if (value->opcode() == HloOpcode::kParameter) {
            cloned[value] = value;
            continue;
          }
          std::vector<HloInstruction*> operands;
          for (HloInstruction* operand : value->operands())
            operands.push_back(cloned.at(operand));
          auto* copy = entry->AddInstruction(
              value->CloneWithNewOperands(value->shape(), operands, &context));
          ABSL_RETURN_IF_ERROR(previous->AddControlDependencyTo(copy));
          cloned[value] = copy;
        }
        previous = cloned.at(root);
      }
      entry->set_root_instruction(previous);
    }
    *isolated->mutable_entry_computation_layout() =
        isolated->compute_computation_layout();
    Compiler::CompileOptions compile_options;
    compile_options.device_allocator = allocator_;
    compile_options.embed_hlo_module = capture;
    return compiler_->RunBackend(std::move(isolated), executor_,
                                 compile_options);
  }

  mlir::MLIRContext* mlir_context_;
  std::unique_ptr<Compiler> compiler_;
  std::unique_ptr<GpuProfiler> profiler_;
  se::StreamExecutor* executor_;
  se::DeviceAddressAllocator* allocator_;
  DebugOptions options_;
};

}  // namespace

absl::StatusOr<std::unique_ptr<ConfigAssignerPass>> ConfigAssignerPass::Create(
    ConfigAssignerPass::GetBackendsFn get_backends_fn,
    const DebugOptions& debug_options,
    const se::GpuComputeCapability& gpu_version,
    se::StreamExecutor* stream_executor, tsl::thread::ThreadPool* thread_pool,
    const Compiler::GpuTargetConfig* target_config, const AliasInfo* alias_info,
    mlir::MLIRContext* mlir_context,
    HloCostAnalysis::ShapeSizeFunction shape_size_fn,
    se::DeviceAddressAllocator* allocator,
    MultiProcessKeyValueStore key_value_store) {
  ABSL_ASSIGN_OR_RETURN(std::vector<std::unique_ptr<CodegenBackend>> backends,
                   get_backends_fn());
  RemoveExcludedBlasFissionBackends(debug_options, backends);

  InstructionFilterFn should_assign_config_to =
      GetShouldAssignConfigToInstructionFn(debug_options, gpu_version);

  bool is_deviceless = stream_executor == nullptr;
  ConfigAssigner::Options assigner_options =
      GetConfigAssignerOptions(debug_options, is_deviceless);
  CodegenOrchestrator::Options orchestrator_options =
      GetCodegenOrchestratorOptions(debug_options);
  std::unique_ptr<AutotunerCacheInterface> cache =
      CreateAutotunerCache(debug_options, *target_config, backends);

  ABSL_ASSIGN_OR_RETURN(
      auto orchestrator,
      CodegenOrchestrator::Create(std::move(backends), orchestrator_options));

  std::unique_ptr<Autotuner> autotuner = nullptr;
  if (!is_deviceless) {
      // TODO(intel-tf): Enable buffer checking for SYCL once
      // BufferComparatorKernel and RedzoneAllocatorKernel are registered for
      // SYCL platform.
      bool is_buffer_check_supported = stream_executor->GetPlatform()->id() !=
                                       stream_executor::sycl::kSyclPlatformId;
      std::unique_ptr<Profiler> profiler = GpuProfiler::Create(
          stream_executor,
          GetProfileOptions(debug_options, is_buffer_check_supported),
          allocator);
      Autotuner::Options autotuner_options =
          GetAutotunerOptions(debug_options, is_buffer_check_supported);
      autotuner_options.cache_context = AutotuneCacheContext::Create(
          target_config->device_description, orchestrator->codegen_backends());

      std::vector<std::unique_ptr<Profiler>> profilers;
      profilers.push_back(std::move(profiler));

      ABSL_ASSIGN_OR_RETURN(autotuner,
                       Autotuner::Create(*orchestrator, std::move(profilers),
                                         autotuner_options, thread_pool));
  }

  VLOG(1) << "ConfigAssigner options: " << assigner_options.ToString();

  ABSL_ASSIGN_OR_RETURN(auto config_assigner,
                   ConfigAssigner::Create(assigner_options, std::move(cache),
                                          std::move(orchestrator),
                                          std::move(autotuner), thread_pool));

  std::unique_ptr<ConfigAssigner> row_fusion_assigner;
  if (!is_deviceless && gpu_version.IsRocm() &&
      gpu_version.rocm_compute_capability()->hcu_768_vgpr() &&
      debug_options.xla_gpu_autotune_level() > 0 &&
      key_value_store.process_count <= 1 && assigner_options.force_config.empty()) {
    // Retune only Triton configurations after fusing an external repeated-row producer; keep the backend choice.
    ABSL_ASSIGN_OR_RETURN(auto row_backends, get_backends_fn());
    row_backends.erase(
        std::remove_if(row_backends.begin(), row_backends.end(),
                       [](const auto& backend) {
                         return backend->backend() != autotuner::Backend::TRITON;
                       }),
        row_backends.end());
    if (!row_backends.empty()) {
      auto row_cache = CreateAutotunerCache(debug_options, *target_config,
                                            row_backends);
      ABSL_ASSIGN_OR_RETURN(auto row_orchestrator, CodegenOrchestrator::Create(
          std::move(row_backends), orchestrator_options));
      auto row_options = GetAutotunerOptions(debug_options);
      row_options.cache_context = AutotuneCacheContext::Create(
          target_config->device_description, row_orchestrator->codegen_backends());
      std::vector<std::unique_ptr<Profiler>> row_profilers;
      row_profilers.push_back(GpuProfiler::Create(
          stream_executor, GetProfileOptions(debug_options), allocator));
      ABSL_ASSIGN_OR_RETURN(auto row_autotuner, Autotuner::Create(
          *row_orchestrator, std::move(row_profilers), row_options, thread_pool));
      ABSL_ASSIGN_OR_RETURN(row_fusion_assigner, ConfigAssigner::Create(
          assigner_options, std::move(row_cache), std::move(row_orchestrator),
          std::move(row_autotuner), thread_pool));
    }
  }

  std::unique_ptr<ConfigAssigner> library_check_assigner;
  if (!is_deviceless && gpu_version.IsRocm() &&
      gpu_version.rocm_compute_capability()->hcu_768_vgpr() &&
      assigner_options.allow_autotuning &&
      debug_options.xla_gpu_autotune_level() >= 4 &&
      !assigner_options.expect_all_instructions_in_cache &&
      key_value_store.process_count <= 1 &&
      assigner_options.force_config.empty()) {
    ABSL_ASSIGN_OR_RETURN(auto library_backends, get_backends_fn());
    library_backends.erase(
        std::remove_if(library_backends.begin(), library_backends.end(),
                       [](const auto& backend) {
                         return backend->backend() !=
                                autotuner::Backend::HIPBLASLT;
                       }),
        library_backends.end());
    if (!library_backends.empty()) {
      auto context = AutotuneCacheContext::Create(
          target_config->device_description, library_backends,
          "hcu-f32-library-consistency-v1");
      auto cache = std::make_unique<TieredCache>(
          context, KeyMatchingMode::kStrict, std::make_unique<InMemoryStore>(),
          nullptr);
      ABSL_ASSIGN_OR_RETURN(auto orchestrator, CodegenOrchestrator::Create(
                                                   std::move(library_backends),
                                                   orchestrator_options));
      auto options = GetAutotunerOptions(debug_options);
      options.correctness_check_options.relative_tolerance =
          std::min(options.correctness_check_options.relative_tolerance,
                   8.0f * std::numeric_limits<float>::epsilon());
      options.cache_context = context;
      std::vector<std::unique_ptr<Profiler>> profilers;
      profilers.push_back(GpuProfiler::Create(
          stream_executor, GetProfileOptions(debug_options), allocator));
      ABSL_ASSIGN_OR_RETURN(
          auto autotuner, Autotuner::Create(*orchestrator, std::move(profilers),
                                            options, thread_pool));
      ABSL_ASSIGN_OR_RETURN(
          library_check_assigner,
          ConfigAssigner::Create(assigner_options, std::move(cache),
                                 std::move(orchestrator), std::move(autotuner),
                                 thread_pool));
    }
  }

  RegularRowGemmEvaluator row_gemm_evaluator;
  if (library_check_assigner != nullptr) {
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<Compiler> compiler,
        Compiler::GetForPlatform(stream_executor->GetPlatform()->id()));
    std::unique_ptr<GpuProfiler> profiler = GpuProfiler::Create(
        stream_executor, GetProfileOptions(debug_options), allocator);
    if (profiler != nullptr) {
      auto evaluator = std::make_shared<RegularRowGemmProfiler>(
          std::move(compiler), std::move(profiler), stream_executor, allocator,
          mlir_context, debug_options);
      row_gemm_evaluator = [evaluator](const HloModule& original,
                                       const HloModule& candidate) {
        return evaluator->Evaluate(original, candidate);
      };
    }
  }

  return absl::WrapUnique(new ConfigAssignerPass(
      debug_options, std::move(config_assigner),
      std::move(should_assign_config_to), std::move(key_value_store),
      debug_options.xla_gpu_shard_autotuning(), std::move(row_fusion_assigner),
      std::move(library_check_assigner), gpu_version,
      std::move(row_gemm_evaluator)));
}

absl::StatusOr<bool> ConfigAssignerPass::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  XLA_SCOPED_LOGGING_TIMER("ConfigAssignerPass");
  VLOG(1) << "Running Config Assigner Pass";

  bool shard_autotuning =
      enable_sharding_ && key_value_store_.process_count > 1;
  if (shard_autotuning) {
    ABSL_RETURN_IF_ERROR(config_assigner_->AssignConfigs(
        module, should_assign_config_to_, key_value_store_));
  } else {
    ABSL_RETURN_IF_ERROR(
        config_assigner_->AssignConfigs(module, should_assign_config_to_));
  }
  if (row_fusion_assigner_ != nullptr) {
    for (HloComputation* computation : module->MakeNonfusionComputations(
             execution_threads)) {
      std::vector<HloInstruction*> repeated;
      for (HloInstruction* instruction : computation->MakeInstructionPostOrder()) {
        ABSL_ASSIGN_OR_RETURN(bool changed,
            FuseRegularRowsInSelectedTritonGemm(instruction, gpu_version_));
        if (!changed) continue;
        ABSL_ASSIGN_OR_RETURN(auto backend,
                             instruction->backend_config<GpuBackendConfig>());
        backend.mutable_fusion_backend_config()->clear_triton_gemm_config();
        ABSL_RETURN_IF_ERROR(instruction->set_backend_config(backend));
        ABSL_RETURN_IF_ERROR(row_fusion_assigner_->AssignConfig(instruction));
        if (row_gemm_evaluator_) repeated.push_back(instruction);
      }
      // The candidate changes the consumer. Finish the original walk first.
      for (HloInstruction* gemm : repeated) {
        ABSL_RETURN_IF_ERROR(
            SelectRepeatedTritonGemm(
                gemm,
                [this](HloInstruction* candidate) {
                  return row_fusion_assigner_->AssignConfig(candidate);
                },
                row_gemm_evaluator_)
                .status());
      }
    }
  }
  // The primary winner is already valid. Only replace it if the second
  // measurement wins with the same descriptor in both execution modes.
  const char* retune = std::getenv("XLA_HCU_F32_LT_RETUNE");
  if (retune && absl::string_view(retune) == "1" &&
      library_check_assigner_ && row_gemm_evaluator_) {
    absl::flat_hash_map<std::string, bool> comparisons;
    for (HloComputation* computation :
         module->MakeNonfusionComputations(execution_threads)) {
      for (HloInstruction* instruction :
           computation->MakeInstructionPostOrder()) {
        if (!IsCublasLtMatmul(*instruction) ||
            instruction->operand_count() < 2 ||
            instruction->operand(0)->shape().element_type() != F32 ||
            instruction->operand(1)->shape().element_type() != F32)
          continue;
        ABSL_ASSIGN_OR_RETURN(auto backend,
                              instruction->backend_config<GpuBackendConfig>());
        auto* gemm = backend.mutable_gemm_backend_config();
        const auto& precision = gemm->precision_config();
        if (!gemm->has_selected_algorithm() ||
            precision.algorithm() != PrecisionConfig::ALG_UNSET ||
            absl::c_any_of(precision.operand_precision(), [](int value) {
              return value != PrecisionConfig::DEFAULT;
            }))
          continue;
        if (instruction->operand_count() != 2 ||
            instruction->operand(0) == instruction->operand(1) ||
            !instruction->shape().IsTuple() ||
            instruction->shape().tuple_shapes_size() != 2 ||
            instruction->shape().tuple_shapes(0).element_type() != F32 ||
            gemm->epilogue() != GemmBackendConfig::DEFAULT ||
            gemm->beta() != 0 || instruction->has_sharding() ||
            instruction->HasControlDependencies() ||
            instruction->HasSideEffect() ||
            !instruction->output_operand_aliasing().empty()) {
          continue;
        }
        // Tune a clone so rejected or failed candidates cannot mutate live HLO.
        auto original = IsolateRowGemm(instruction, {instruction});
        auto candidate = original->Clone("lt_candidate");
        HloInstruction* trial =
            candidate->entry_computation()->root_instruction()->mutable_operand(0);
        const int64_t primary = gemm->selected_algorithm();
        gemm->clear_selected_algorithm();
        ABSL_RETURN_IF_ERROR(trial->set_backend_config(backend));
        absl::Status status = library_check_assigner_->AssignConfig(trial);
        if (!status.ok()) {
          VLOG(1) << "Retaining primary BLASLt selection: " << status;
          continue;
        }
        ABSL_ASSIGN_OR_RETURN(auto tuned, trial->backend_config<GpuBackendConfig>());
        const auto& challenger = tuned.gemm_backend_config();
        if (!challenger.has_selected_algorithm() ||
            primary == challenger.selected_algorithm() ||
            !ShapeUtil::Equal(trial->shape(), instruction->shape()) ||
            gemm->autotune_workspace_size() != challenger.autotune_workspace_size()) {
          continue;
        }
        // Cache decisions only within this module and for identical layouts,
        // precision, library configs, and pairs of solutions.
        const std::string key = absl::StrCat(
            instruction->operand(0)->shape().ToString(true), ";",
            instruction->operand(1)->shape().ToString(true), ";",
            instruction->shape().ToString(true), ";", primary, ";",
            tuned.SerializeAsString());
        auto [it, inserted] = comparisons.try_emplace(key, false);
        if (inserted) {
          auto decision = row_gemm_evaluator_(*original, *candidate);
          it->second = decision.ok() && !decision->IsForbidden();
          VLOG(1) << "BLASLt paired timing primary=" << primary
                  << " challenger=" << challenger.selected_algorithm()
                  << " accepted=" << it->second;
        }
        if (it->second) {
          ABSL_RETURN_IF_ERROR(instruction->set_backend_config(tuned));
        }
      }
    }
  }
  VLOG(1) << "Config assigner cache stats: "
          << config_assigner_->GetCacheStats().ToString();
  return true;
}

}  // namespace gpu
}  // namespace xla
