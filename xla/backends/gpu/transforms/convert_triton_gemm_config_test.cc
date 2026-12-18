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

#include "xla/backends/gpu/transforms/convert_triton_gemm_config.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/log.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/pattern_matcher_gmock.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/gpu_device_info_for_tests.h"
#include "xla/service/pattern_matcher.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla.pb.h"

using ::absl_testing::IsOkAndHolds;

namespace xla::gpu {
namespace {

class ConvertTritonGemmConfigTest : public HloHardwareIndependentTestBase,
                                    public ::testing::WithParamInterface<bool> {
 protected:
  ConvertTritonGemmConfigTest() { RegisterSymbolicExprStorage(&mlir_context_); }
  const se::DeviceDescription device_description_{
      TestGpuDeviceInfo::RTXA6000DeviceInfo(
          se::GpuComputeCapability{se::CudaComputeCapability::Ampere()})};
  mlir::MLIRContext mlir_context_;

  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options =
        HloHardwareIndependentTestBase::GetDebugOptionsForTest();
    debug_options.set_xla_gpu_experimental_enable_tiling_propagation(
        GetParam());
    return debug_options;
  }

  std::unique_ptr<VerifiedHloModule> RunConvertTritonGemmConfig(
      absl::string_view hlo, const bool expect_change = true) {
    std::unique_ptr<VerifiedHloModule> module =
        ParseAndReturnVerifiedModule(hlo).value();
    EXPECT_THAT(ConvertTritonGemmConfig(device_description_, &mlir_context_)
                    .Run(module.get()),
                IsOkAndHolds(expect_change));
    EXPECT_OK(verifier().Run(module.get()).status());
    return module;
  }
};

TEST_P(ConvertTritonGemmConfigTest, PreservesGroupedTileScheduling) {
  const char* hlo = R"(
dot {
  lhs = f32[513,128] parameter(0)
  rhs = f32[128,385] parameter(1)
  ROOT dot = f32[513,385] dot(lhs, rhs),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
}
ENTRY entry {
  lhs = f32[513,128] parameter(0)
  rhs = f32[128,385] parameter(1)
  ROOT fusion = f32[513,385] fusion(lhs, rhs), kind=kCustom, calls=dot,
    backend_config={"fusion_backend_config":{"kind":"__triton_gemm",
      "triton_gemm_config":{"block_m":"64","block_n":"64","block_k":"32",
        "num_stages":"1","num_warps":"4","num_ctas":"1","group_size":"4"}}}
})";
  auto module = RunConvertTritonGemmConfig(hlo);
  ASSERT_OK_AND_ASSIGN(auto config, module->entry_computation()
                                        ->root_instruction()
                                        ->backend_config<GpuBackendConfig>());
  EXPECT_EQ(
      config.fusion_backend_config().block_level_fusion_config().group_size(),
      4);
}

TEST_P(ConvertTritonGemmConfigTest,
       FoldsRepeatedRowsOnlyAfterTritonSelection) {
  for (const char* arch : {"gfx936", "gfx938", "gfx90a", "cuda"}) {
    for (const char* type : {"f32", "f16", "bf16"}) {
      for (int repeats : {2, 3, 4, 16, 64}) {
        for (int producer_kind : {0, 1, 2, 3}) {
          std::string text = R"(
HloModule selected
wrapped {
  x = $D[65,129]{1,0} parameter(0)
  ROOT b = $D[65,$G,129]{2,1,0} broadcast(x), dimensions={0,2}
}
rows {
  x = $D[65,129]{1,0} parameter(0)
  b = $D[65,$G,129]{2,1,0} broadcast(x), dimensions={0,2}
  ROOT r = $D[$M,129]{1,0} bitcast(b)
}
gemm {
  x = $D[$M,129]{1,0} parameter(0)
  w = $D[129,97]{1,0} parameter(1)
  ROOT d = $D[$M,97]{1,0} dot(x,w), lhs_contracting_dims={1}, rhs_contracting_dims={0}, operand_precision={default,default}
}
ENTRY main {
  $INPUT
  w = $D[129,97]{1,0} parameter(1)
  ROOT result = $D[$M,97]{1,0} fusion(r,w), kind=kCustom, calls=gemm,
    backend_config={"fusion_backend_config":{"kind":"__triton_gemm",
      "triton_gemm_config":{"block_m":"32","block_n":"32","block_k":"32",
      "num_stages":"1","num_warps":"4","num_ctas":"1","group_size":"4"}}}
}
)";
          const std::string input =
              producer_kind == 0
                  ? "x = $D[65,129]{1,0} parameter(0)\n"
                    "b = $D[65,$G,129]{2,1,0} broadcast(x), dimensions={0,2}\n"
                    "r = $D[$M,129]{1,0} bitcast(b)"
              : producer_kind == 1
                  ? "x = $D[65,129]{1,0} parameter(0)\n"
                    "r = $D[$M,129]{1,0} fusion(x), kind=kLoop, calls=rows"
              : producer_kind == 3
                  ? "x = $D[65,129]{1,0} parameter(0)\n"
                    "b = $D[65,$G,129]{2,1,0} fusion(x), kind=kLoop, calls=wrapped\n"
                    "r = $D[$M,129]{1,0} bitcast(b)"
                  : "r = $D[$M,129]{1,0} parameter(0)";
          for (const auto& [key, value] :
               std::vector<std::pair<std::string, std::string>>{
                   {"$INPUT", input}, {"$D", type},
                   {"$M", std::to_string(65 * repeats)},
                   {"$G", std::to_string(repeats)}}) {
            size_t position = 0;
            while ((position = text.find(key, position)) != std::string::npos) {
              text.replace(position, key.size(), value);
              position += value.size();
            }
          }
          ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(text));
          const se::GpuComputeCapability capability =
              std::string(arch) == "cuda"
                  ? se::GpuComputeCapability{se::CudaComputeCapability::Ampere()}
                  : se::GpuComputeCapability{se::RocmComputeCapability{arch}};
          const bool should_fold =
              (std::string(arch) == "gfx936" || std::string(arch) == "gfx938") &&
              std::string(type) == "f32" && repeats != 3 && repeats <= 32 &&
              producer_kind != 2;
          HloInstruction* selected =
              module->entry_computation()->root_instruction();
          EXPECT_THAT(FuseRegularRowsInSelectedTritonGemm(selected, capability),
                      IsOkAndHolds(should_fold));
          EXPECT_THAT(FuseRegularRowsInSelectedTritonGemm(selected, capability),
                      IsOkAndHolds(false));
          EXPECT_OK(verifier().Run(module.get()).status());
          const auto device = TestGpuDeviceInfo::RTXA6000DeviceInfo(capability);
          auto changed = ConvertTritonGemmConfig(device, &mlir_context_)
                             .Run(module.get());
          ASSERT_TRUE(changed.ok());
          EXPECT_TRUE(*changed);
          ASSERT_TRUE(verifier().Run(module.get()).ok());
          const HloInstruction* result =
              module->entry_computation()->root_instruction();
          bool folded = false;
          for (const HloInstruction* instruction :
               result->fused_instructions_computation()->instructions()) {
            folded |= instruction->opcode() == HloOpcode::kBroadcast;
            if (instruction->opcode() == HloOpcode::kDot) {
              EXPECT_EQ(instruction->precision_config().operand_precision(0),
                        PrecisionConfig::DEFAULT);
              EXPECT_EQ(instruction->precision_config().operand_precision(1),
                        PrecisionConfig::DEFAULT);
            }
          }
          const bool expected =
              (std::string(arch) == "gfx936" || std::string(arch) == "gfx938") &&
              std::string(type) == "f32" && repeats != 3 && repeats <= 32 &&
              producer_kind != 2;
          EXPECT_EQ(folded, expected);
          ASSERT_OK_AND_ASSIGN(auto backend,
                               result->backend_config<GpuBackendConfig>());
          const auto& block =
              backend.fusion_backend_config().block_level_fusion_config();
          EXPECT_EQ(block.group_size(), 4);
          EXPECT_EQ(block.num_warps(), 4);
          EXPECT_EQ(block.num_stages(), 1);
          EXPECT_EQ(block.output_tiles(0).sizes(0), 32);
          EXPECT_EQ(block.output_tiles(0).sizes(1), 32);
        }
      }
    }
  }

}

TEST_P(ConvertTritonGemmConfigTest, BasicDot) {
  absl::string_view hlo = R"(
dot {
  lhs = f32[8192,512] parameter(0)
  rhs = f32[512,512] parameter(1)
  ROOT  dot = f32[8192,512] dot(lhs, rhs),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

ENTRY entry {
  p0 = f32[8192,512] parameter(0)
  p1 = f32[512,512] parameter(1)
  ROOT fusion = f32[8192,512] fusion(p0, p1),
    kind=kCustom, calls=dot, backend_config={
      "fusion_backend_config": {
        "kind":"__triton_gemm",  "triton_gemm_config": {
          "block_m":"64", "block_n":"256", "block_k":"32",
          "num_stages":"5", "num_warps":"4", "num_ctas":"3"
        }
      }
    }
})";

  std::unique_ptr<VerifiedHloModule> module = RunConvertTritonGemmConfig(hlo);
  EXPECT_TRUE(*RunFileCheck(module->ToString(), R"(
    CHECK: ROOT {{.*}} = f32[8192,512]{1,0} dot(
    CHECK-SAME: backend_config={"sizes":["32"]}
    CHECK: ENTRY
    CHECK: ROOT{{.*}}fusion(
    CHECK-SAME: kind=kCustom
    CHECK-SAME: "block_level_fusion_config"
    CHECK-SAME: "num_ctas":3
    CHECK-SAME: "num_stages":5
    CHECK-SAME: "num_warps":"4"
    CHECK-SAME: "output_tiles":[{"sizes":["64","256"]}]
    CHECK-SAME: "kind":"__triton_nested_gemm_fusion"
)"));
  const HloInstruction* fusion = nullptr;
  ASSERT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(match::Fusion(&fusion)));
  // The old GEMM config should have been deleted.
  EXPECT_FALSE(fusion->backend_config<GpuBackendConfig>()
                   ->fusion_backend_config()
                   .has_triton_gemm_config());
}

TEST_P(ConvertTritonGemmConfigTest, ScaledDot) {
  absl::string_view hlo = R"(
scaled_dot {
  lhs = bf16[4,4] parameter(0)
  rhs = bf16[4,4] parameter(1)
  lhs_scale = bf16[1,1] parameter(2)
  rhs_scale = bf16[1,1] parameter(3)
  ROOT dot = bf16[4,4] scaled-dot(lhs, rhs, lhs_scale, rhs_scale),
      lhs_contracting_dims={1}, rhs_contracting_dims={1}
}

ENTRY entry {
  p0 = bf16[4,4] parameter(0)
  p1 = bf16[4,4] parameter(1)
  p2 = bf16[1,1] parameter(2)
  p3 = bf16[1,1] parameter(3)
  ROOT fusion = bf16[4,4] fusion(p0, p1, p2, p3),
    kind=kCustom, calls=scaled_dot, backend_config={
      "fusion_backend_config": {
        "kind":"__triton_gemm",
        "triton_gemm_config": {
          "block_m":"16", "block_n":"32", "block_k":"64",
          "num_stages":"1", "num_warps":"4", "num_ctas":"1"
        }
      }
    }
})";

  std::unique_ptr<VerifiedHloModule> module =
      ParseAndReturnVerifiedModule(hlo).value();
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_experimental_scaled_dot_with_triton(true);
  EXPECT_THAT(ConvertTritonGemmConfig(device_description_, &mlir_context_)
                  .Run(module.get()),
              IsOkAndHolds(true));
  EXPECT_OK(verifier().Run(module.get()).status());
  EXPECT_TRUE(*RunFileCheck(module->ToString(), R"(
    CHECK: ROOT {{.*}} = bf16[4,4]{1,0} scaled-dot({{.*}}backend_config={"sizes":["64"]}
    CHECK: ENTRY
    CHECK: ROOT{{.*}}fusion(
    CHECK-SAME: "output_tiles":[{"sizes":["16","32"]}]
    CHECK-SAME: "kind":"__triton_nested_gemm_fusion"
)"));
}

TEST_P(ConvertTritonGemmConfigTest, WavesPerEuPassthrough) {
  absl::string_view hlo = R"(
dot {
  lhs = f32[8192,512] parameter(0)
  rhs = f32[512,512] parameter(1)
  ROOT  dot = f32[8192,512] dot(lhs, rhs),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

ENTRY entry {
  p0 = f32[8192,512] parameter(0)
  p1 = f32[512,512] parameter(1)
  ROOT fusion = f32[8192,512] fusion(p0, p1),
    kind=kCustom, calls=dot, backend_config={
      "fusion_backend_config": {
        "kind":"__triton_gemm",  "triton_gemm_config": {
          "block_m":"64", "block_n":"256", "block_k":"32",
          "num_stages":"5", "num_warps":"4", "num_ctas":"1",
          "waves_per_eu":"4"
        }
      }
    }
})";

  std::unique_ptr<VerifiedHloModule> module = RunConvertTritonGemmConfig(hlo);
  EXPECT_TRUE(*RunFileCheck(module->ToString(), R"(
    CHECK: ROOT{{.*}}fusion(
    CHECK-SAME: "block_level_fusion_config"
    CHECK-SAME: "waves_per_eu":4
)"));
  const HloInstruction* fusion = nullptr;
  ASSERT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(match::Fusion(&fusion)));
  EXPECT_FALSE(fusion->backend_config<GpuBackendConfig>()
                   ->fusion_backend_config()
                   .has_triton_gemm_config());
}

TEST_P(ConvertTritonGemmConfigTest, TransposeDot) {
  absl::string_view hlo = R"(
dot {
  lhs = f32[8192,512] parameter(0)
  rhs = f32[512,512] parameter(1)
  dot = f32[8192,512] dot(lhs, rhs),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
  ROOT transpose = f32[512,8192] transpose(dot), dimensions={1,0}
}

ENTRY entry {
  p0 = f32[8192,512] parameter(0)
  p1 = f32[512,512] parameter(1)
  ROOT fusion = f32[512,8192] fusion(p0, p1),
    kind=kCustom, calls=dot, backend_config={
      "fusion_backend_config": {
        "kind":"__triton_gemm",  "triton_gemm_config": {
          "block_m":"64", "block_n":"256", "block_k":"32",
          "num_stages":"5", "num_warps":"4", "num_ctas":"3"
        }
      }
    }
})";

  std::unique_ptr<VerifiedHloModule> module = RunConvertTritonGemmConfig(hlo);
  EXPECT_TRUE(*RunFileCheck(module->ToString(), R"(
    CHECK: "output_tiles":[{"sizes":["256","64"]}]
)"));
}

TEST_P(ConvertTritonGemmConfigTest, BatchGemm) {
  absl::string_view hlo = R"(
dot {
  lhs = f32[2,8192,512] parameter(0)
  rhs = f32[2,512,512] parameter(1)
  ROOT dot = f32[2,8192,512] dot(lhs, rhs),
    lhs_batch_dims={0}, rhs_batch_dims={0},
    lhs_contracting_dims={2}, rhs_contracting_dims={1}
}

ENTRY entry {
  p0 = f32[2,8192,512] parameter(0)
  p1 = f32[2,512,512] parameter(1)
  ROOT fusion = f32[2,8192,512] fusion(p0, p1),
    kind=kCustom, calls=dot, backend_config={
      "fusion_backend_config": {
        "kind":"__triton_gemm", "triton_gemm_config": {
          "block_m":"64", "block_n":"256", "block_k":"32",
          "num_stages":"5", "num_warps":"4", "num_ctas":"3"
        }
      }
    }
})";

  std::unique_ptr<VerifiedHloModule> module = RunConvertTritonGemmConfig(hlo);
  EXPECT_TRUE(*RunFileCheck(module->ToString(), R"(
    CHECK: "output_tiles":[{"sizes":["1","64","256"]}]
)"));
}

INSTANTIATE_TEST_SUITE_P(ConvertTritonGemmConfigTestSuite,
                         ConvertTritonGemmConfigTest, ::testing::Bool());

}  // namespace
}  // namespace xla::gpu
