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

#ifndef XLA_SERVICE_GPU_ROCM_OPTIMIZATION_PROFILE_H_
#define XLA_SERVICE_GPU_ROCM_OPTIMIZATION_PROFILE_H_

#include <cstdint>

#include "xla/stream_executor/device_description.h"

namespace xla::gpu {

enum class AmdgpuRawBufferFlavor : uint8_t {
  kNone = 0,
  // Legacy GFX9 raw-buffer descriptor flags=(7<<12)|(4<<15) and store aux[1:0]=3 (SLC|GLC) used by Bowen HCU (gfx936/gfx938).
  kGfx9LegacyGlcSlc,
};

// Codegen-level capabilities that have been verified for a target architecture.
struct RocmCodegenFeatures {
  bool triton_verified_mof = false;
  bool bounded_f32_to_s8_arith = false;
  bool bounded_f16_bf16_to_s8_arith = false;
  bool strict_int8_gemm_carry_epilogue = false;
  bool rocblas_int8_gemm_fission = false;
  bool rocblas_strided_batched_int8 = false;
  AmdgpuRawBufferFlavor raw_buffer_flavor = AmdgpuRawBufferFlavor::kNone;
  const char* wide_fp32_dequant_waves_per_eu = nullptr;
};

// Optimization policy gates and target-specific heuristic thresholds.
struct RocmOptimizationPolicy {
  bool enable_bounded_s8_roundtrip_fold = false;
  bool enable_scaled_reduction_epilogue_fold = false;
  bool enable_group_norm_epilogue_fold = false;
  bool enable_l2_direct_depthwise_3x3 = false;
  bool enable_triton_row_quant_rewriter = false;
  int min_cta_per_core = 4;
  int max_group_norm_size = 65536;
  int64_t max_batched_s32_fission_bytes = 256LL << 20;
};

struct RocmOptimizationProfile {
  RocmCodegenFeatures codegen;
  RocmOptimizationPolicy policy;
};

// Prebuilt Bowen 768-VGPR (gfx936/gfx938 family) profile template.
RocmOptimizationProfile MakeBowen768VgprProfile();

// Returns the active optimization profile for `capability`.
const RocmOptimizationProfile& GetRocmOptimizationProfile(
    const stream_executor::GpuComputeCapability& capability);

}  // namespace xla::gpu

#endif  // XLA_SERVICE_GPU_ROCM_OPTIMIZATION_PROFILE_H_
