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

#include <memory>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_matchers.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/autotuner/codegen_backend.h"
#include "xla/backends/gpu/autotuner/fission_backend.h"
#include "xla/backends/gpu/autotuner/rocblas.h"
#include "xla/backends/gpu/transforms/gemm_rewriter.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_pipeline.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/service/compiler.h"
#include "xla/service/gpu/alias_info.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/device_description.pb.h"
#include "xla/xla.pb.h"

namespace xla::gpu {
namespace {

using RocblasFissionCpuTest = HloHardwareIndependentTestBase;

TEST_F(RocblasFissionCpuTest, ConcurrentLtOnlyAdmitsNonBatchedInt8Gemm) {
  auto parsed = ParseAndReturnVerifiedModule(R"(
HloModule gemms
unbatched {
  a = s8[16,32]{1,0} parameter(0)
  b = s8[24,32]{1,0} parameter(1)
  ROOT dot = s32[16,24]{1,0} dot(a, b),
    lhs_contracting_dims={1}, rhs_contracting_dims={1}
}
batched {
  a = s8[2,16,32]{2,1,0} parameter(0)
  b = s8[2,24,32]{2,1,0} parameter(1)
  ROOT dot = s32[2,16,24]{2,1,0} dot(a,b),
    lhs_batch_dims={0}, rhs_batch_dims={0},
    lhs_contracting_dims={2}, rhs_contracting_dims={2}
}
carry {
  a = s8[16,32]{1,0} parameter(0)
  b = s8[24,32]{1,0} parameter(1)
  c = f32[16,24]{1,0} parameter(2)
  dot = s32[16,24]{1,0} dot(a,b),
    lhs_contracting_dims={1}, rhs_contracting_dims={1}
  d = f32[16,24]{1,0} convert(dot)
  ROOT sum = f32[16,24]{1,0} add(c,d)
}
ENTRY entry {
  a = s8[16,32]{1,0} parameter(0)
  b = s8[24,32]{1,0} parameter(1)
  c = f32[16,24]{1,0} parameter(2)
  aa = s8[2,16,32]{2,1,0} parameter(3)
  bb = s8[2,24,32]{2,1,0} parameter(4)
  f = s32[16,24]{1,0} fusion(a,b), kind=kCustom, calls=unbatched
  g = s32[2,16,24]{2,1,0} fusion(aa,bb), kind=kCustom, calls=batched
  h = f32[16,24]{1,0} fusion(a,b,c), kind=kCustom, calls=carry
  ROOT outputs = (s32[16,24]{1,0}, s32[2,16,24]{2,1,0}, f32[16,24]{1,0}) tuple(f,g,h)
}
)");
  ASSERT_THAT(parsed.status(), absl_testing::IsOk());
  const auto* result = (*parsed)->entry_computation()->root_instruction();
  DebugOptions options = GetDebugOptionsForTest();
  options.set_xla_gpu_enable_cublaslt(true);
  auto target_or = Compiler::GpuTargetConfig::FromProto(
      stream_executor::GpuTargetConfigProto());
  ASSERT_THAT(target_or.status(), absl_testing::IsOk());
  auto& target = *target_or;
  target.device_description.set_rocm_compute_capability("gfx936");
  auto create_backend = [&] {
    return std::make_unique<FissionBackend>(
        &options, /*compiler=*/nullptr, &target,
        std::make_unique<RocblasBackend>(/*stream_executor=*/nullptr, &options,
                                         /*compiler=*/nullptr, &target),
        /*rewriter_pipeline=*/nullptr, /*alias_info=*/nullptr,
        /*mlir_context=*/nullptr);
  };

  auto backend = create_backend();
  EXPECT_TRUE(backend->IsSupported(*result->operand(0)));
  EXPECT_FALSE(backend->IsSupported(*result->operand(1)));
  EXPECT_FALSE(backend->IsSupported(*result->operand(2)));
  target.device_description.set_rocm_compute_capability("gfx938");
  EXPECT_FALSE(create_backend()->IsSupported(*result->operand(0)));
  options.set_xla_gpu_enable_cublaslt(false);
  EXPECT_TRUE(create_backend()->IsSupported(*result->operand(1)));
}

TEST_F(RocblasFissionCpuTest, NormalizesMaterializedOperandTranspose) {
  auto parsed = ParseAndReturnVerifiedModule(R"(
HloModule gemm_with_transpose
computation {
  a = s8[64,128]{1,0} parameter(0)
  b = s8[96,128]{0,1} parameter(1)
  bt = s8[128,96]{0,1} transpose(b), dimensions={1,0}
  ROOT dot = s32[64,96]{1,0} dot(a,bt),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
}
ENTRY entry {
  a = s8[64,128]{1,0} parameter(0)
  b = s8[96,128]{0,1} parameter(1)
  ROOT f = s32[64,96]{1,0} fusion(a,b), kind=kCustom, calls=computation
}
)");
  ASSERT_THAT(parsed.status(), absl_testing::IsOk());
  auto target_or = Compiler::GpuTargetConfig::FromProto(
      stream_executor::GpuTargetConfigProto());
  ASSERT_THAT(target_or.status(), absl_testing::IsOk());
  auto& target = *target_or;
  auto& device = target.device_description;
  device.set_rocm_compute_capability("gfx936");
  device.set_threads_per_warp(64);
  device.set_threads_per_block_limit(1024);
  device.set_block_dim_limit_x(2147483647);
  device.set_threads_per_core_limit(2048);
  device.set_memory_bandwidth(1300000000000);
  device.set_clock_rate_ghz(1.8);
  device.set_core_count(80);
  device.set_shared_memory_per_block(65536);

  DebugOptions options = GetDebugOptionsForTest();
  auto pipeline = std::make_unique<HloPassPipeline>("rocblas_fission");
  GemmRewriterOptions rewrite{GemmRewriterOptions::DType::kNonFp8Only};
  rewrite.enable_cublaslt = false;
  pipeline->AddPass<GemmRewriter>(device.gpu_compute_capability(),
                                  device.runtime_version(), rewrite);
  GpuAliasInfo alias_info(device);
  mlir::MLIRContext context;
  RegisterSymbolicExprStorage(&context);
  FissionBackend backend(
      &options, /*compiler=*/nullptr, &target,
      std::make_unique<RocblasBackend>(/*stream_executor=*/nullptr, &options,
                                       /*compiler=*/nullptr, &target),
      std::move(pipeline), &alias_info, &context);
  BackendConfig config;
  config.mutable_gemm()->set_algorithm(-1);
  HloInstruction* fusion = (*parsed)->entry_computation()->root_instruction();
  ASSERT_THAT(backend.ApplyConfig(*fusion, config), absl_testing::IsOk());
  EXPECT_THAT((*parsed)->ToString(),
              ::testing::HasSubstr("s8[96,128]{1,0} transpose"));
}

}  // namespace
}  // namespace xla::gpu
