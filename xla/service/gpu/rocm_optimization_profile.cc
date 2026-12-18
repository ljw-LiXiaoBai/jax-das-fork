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

#include "xla/service/gpu/rocm_optimization_profile.h"

#include "absl/log/check.h"

namespace xla::gpu {
namespace {

// Verify capability linkage so new targets enabling HLO rewrites also enable XTile and Triton lowering.
void CheckProfileInvariants(const RocmOptimizationProfile& profile) {
  CHECK(!profile.policy.enable_triton_row_quant_rewriter ||
        (profile.codegen.triton_verified_mof &&
         profile.codegen.bounded_f16_bf16_to_s8_arith));
}

}  // namespace

RocmOptimizationProfile MakeBowen768VgprProfile() {
  RocmOptimizationProfile profile;
  profile.codegen.triton_verified_mof = true;
  profile.codegen.bounded_f32_to_s8_arith = true;
  profile.codegen.bounded_f16_bf16_to_s8_arith = true;
  profile.codegen.strict_int8_gemm_carry_epilogue = true;
  profile.codegen.rocblas_int8_gemm_fission = true;
  profile.codegen.rocblas_strided_batched_int8 = false;
  profile.codegen.raw_buffer_flavor = AmdgpuRawBufferFlavor::kGfx9LegacyGlcSlc;
  profile.codegen.wide_fp32_dequant_waves_per_eu = "8,8";

  profile.policy.enable_bounded_s8_roundtrip_fold = true;
  profile.policy.enable_scaled_reduction_epilogue_fold = true;
  profile.policy.enable_group_norm_epilogue_fold = true;
  profile.policy.enable_l2_direct_depthwise_3x3 = true;
  profile.policy.enable_triton_row_quant_rewriter = true;

  CheckProfileInvariants(profile);
  return profile;
}

const RocmOptimizationProfile& GetRocmOptimizationProfile(
    const stream_executor::GpuComputeCapability& capability) {
  static const RocmOptimizationProfile kDisabled{};
  static const RocmOptimizationProfile kBowen = MakeBowen768VgprProfile();
  const auto* rocm = capability.rocm_compute_capability();
  // Currently default only on gfx936; future gfx938 items can be enabled here after hardware validation.
  if (rocm != nullptr && rocm->gfx_version() == "gfx936") {
    return kBowen;
  }
  return kDisabled;
}

}  // namespace xla::gpu
