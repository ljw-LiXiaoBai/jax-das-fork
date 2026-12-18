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

#include <string>

#include <gtest/gtest.h>
#include "xla/stream_executor/device_description.h"

namespace xla::gpu {
namespace {

TEST(RocmOptimizationProfileTest, Gfx936UsesBowen768VgprProfile) {
  const stream_executor::GpuComputeCapability gfx936{
      stream_executor::RocmComputeCapability{"gfx936"}};
  const RocmOptimizationProfile& active = GetRocmOptimizationProfile(gfx936);
  const RocmOptimizationProfile expected = MakeBowen768VgprProfile();

  EXPECT_EQ(active.codegen.triton_verified_mof,
            expected.codegen.triton_verified_mof);
  EXPECT_EQ(active.codegen.bounded_f32_to_s8_arith,
            expected.codegen.bounded_f32_to_s8_arith);
  EXPECT_EQ(active.codegen.bounded_f16_bf16_to_s8_arith,
            expected.codegen.bounded_f16_bf16_to_s8_arith);
  EXPECT_EQ(active.codegen.strict_int8_gemm_carry_epilogue,
            expected.codegen.strict_int8_gemm_carry_epilogue);
  EXPECT_EQ(active.codegen.rocblas_int8_gemm_fission,
            expected.codegen.rocblas_int8_gemm_fission);
  EXPECT_EQ(active.codegen.rocblas_strided_batched_int8,
            expected.codegen.rocblas_strided_batched_int8);
  EXPECT_EQ(active.codegen.raw_buffer_flavor,
            expected.codegen.raw_buffer_flavor);
  ASSERT_NE(active.codegen.wide_fp32_dequant_waves_per_eu, nullptr);
  EXPECT_EQ(std::string(active.codegen.wide_fp32_dequant_waves_per_eu),
            std::string(expected.codegen.wide_fp32_dequant_waves_per_eu));

  EXPECT_TRUE(active.codegen.triton_verified_mof);
  EXPECT_TRUE(active.codegen.bounded_f32_to_s8_arith);
  EXPECT_TRUE(active.codegen.bounded_f16_bf16_to_s8_arith);
  EXPECT_TRUE(active.codegen.strict_int8_gemm_carry_epilogue);
  EXPECT_TRUE(active.codegen.rocblas_int8_gemm_fission);
  EXPECT_FALSE(active.codegen.rocblas_strided_batched_int8);
  EXPECT_EQ(active.codegen.raw_buffer_flavor,
            AmdgpuRawBufferFlavor::kGfx9LegacyGlcSlc);

  EXPECT_TRUE(active.policy.enable_bounded_s8_roundtrip_fold);
  EXPECT_TRUE(active.policy.enable_scaled_reduction_epilogue_fold);
  EXPECT_TRUE(active.policy.enable_group_norm_epilogue_fold);
  EXPECT_TRUE(active.policy.enable_l2_direct_depthwise_3x3);
  EXPECT_TRUE(active.policy.enable_triton_row_quant_rewriter);
  EXPECT_EQ(active.policy.min_cta_per_core, expected.policy.min_cta_per_core);
  EXPECT_EQ(active.policy.max_group_norm_size,
            expected.policy.max_group_norm_size);
  EXPECT_EQ(active.policy.max_batched_s32_fission_bytes,
            expected.policy.max_batched_s32_fission_bytes);
}

TEST(RocmOptimizationProfileTest, OtherTargetsReceiveDisabledProfile) {
  const stream_executor::GpuComputeCapability targets[] = {
      stream_executor::GpuComputeCapability{
          stream_executor::RocmComputeCapability{"gfx938"}},
      stream_executor::GpuComputeCapability{
          stream_executor::RocmComputeCapability{"gfx90a"}},
      stream_executor::GpuComputeCapability{
          stream_executor::RocmComputeCapability{"gfx942"}},
      stream_executor::GpuComputeCapability{
          stream_executor::CudaComputeCapability::Ampere()},
  };
  for (const stream_executor::GpuComputeCapability& target : targets) {
    const RocmOptimizationProfile& profile = GetRocmOptimizationProfile(target);
    EXPECT_FALSE(profile.codegen.triton_verified_mof);
    EXPECT_FALSE(profile.codegen.bounded_f32_to_s8_arith);
    EXPECT_FALSE(profile.codegen.bounded_f16_bf16_to_s8_arith);
    EXPECT_FALSE(profile.codegen.strict_int8_gemm_carry_epilogue);
    EXPECT_FALSE(profile.codegen.rocblas_int8_gemm_fission);
    EXPECT_FALSE(profile.codegen.rocblas_strided_batched_int8);
    EXPECT_EQ(profile.codegen.raw_buffer_flavor, AmdgpuRawBufferFlavor::kNone);
    EXPECT_EQ(profile.codegen.wide_fp32_dequant_waves_per_eu, nullptr);

    EXPECT_FALSE(profile.policy.enable_bounded_s8_roundtrip_fold);
    EXPECT_FALSE(profile.policy.enable_scaled_reduction_epilogue_fold);
    EXPECT_FALSE(profile.policy.enable_group_norm_epilogue_fold);
    EXPECT_FALSE(profile.policy.enable_l2_direct_depthwise_3x3);
    EXPECT_FALSE(profile.policy.enable_triton_row_quant_rewriter);
  }
}

TEST(RocmOptimizationProfileTest, BowenProfilePreservesCrossPassInvariants) {
  const RocmOptimizationProfile profile = MakeBowen768VgprProfile();
  if (profile.policy.enable_triton_row_quant_rewriter) {
    EXPECT_TRUE(profile.codegen.triton_verified_mof);
    EXPECT_TRUE(profile.codegen.bounded_f32_to_s8_arith);
    EXPECT_TRUE(profile.codegen.bounded_f16_bf16_to_s8_arith);
  }
  EXPECT_GT(profile.policy.min_cta_per_core, 0);
  EXPECT_GT(profile.policy.max_group_norm_size, 0);
  EXPECT_GT(profile.policy.max_batched_s32_fission_bytes, 0);
}

}  // namespace
}  // namespace xla::gpu
