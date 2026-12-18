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
#include "xla/backends/gpu/codegen/triton/fusion.h"

#include <algorithm>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/codegen/emitters/mlir_kernel_emitter.h"
#include "xla/backends/gpu/codegen/fusion_emitter.h"
#include "xla/backends/gpu/codegen/fusions.h"
#include "xla/backends/gpu/codegen/kernel_compiler.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/runtime/object_pool.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/gpu_device_info_for_tests.h"
#include "xla/service/gpu/hlo_fusion_analysis.h"
#include "xla/service/gpu/kernel_reuse_cache.h"
#include "xla/service/gpu/target_constants.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/tsl/platform/statusor.h"

namespace xla {
namespace gpu {
namespace {

using ::testing::ElementsAre;

class TritonFusionTest : public HloHardwareIndependentTestBase {};

TEST_F(TritonFusionTest,
       TritonFusionWithBlockLevelFusionConfig_LaunchConfigIsCorrect) {
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
triton_computation {
  param_0 = f32[125,127] parameter(0)
  ROOT abs = f32[125,127] abs(param_0)
}

ENTRY entry_computation {
  param_0 = f32[125,127] parameter(0)
  ROOT fusion.1 = f32[125,127] fusion(param_0), kind=kCustom,
    calls=triton_computation,
    backend_config={"fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{"output_tiles":[{"sizes":["4","127"]}],
                                   "num_warps":"4"}}}
})"));

  stream_executor::DeviceDescription device_info =
      TestGpuDeviceInfo::RTXA6000DeviceInfo();

  auto* root = module->entry_computation()->root_instruction();
  HloFusionAnalysis analysis = HloFusionAnalysis::Create(*root, device_info);

  std::unique_ptr<FusionInterface> emitter =
      GetFusionEmitter(PreBufferAssignmentFusionInfo{analysis});
  auto triton_fusion = dynamic_cast<TritonFusion*>(emitter.get());
  ASSERT_NE(triton_fusion, nullptr);
  std::optional<TritonFusion::LaunchConfig> launch_config =
      TritonFusion::GetLaunchConfig(&analysis);
  ASSERT_NE(launch_config, std::nullopt);
  EXPECT_EQ(launch_config->launch_dimensions.num_blocks(),
            /*ceil(125 / 4)=*/32);
  EXPECT_EQ(launch_config->launch_dimensions.num_threads_per_block(),
            /*32 * num_warps=*/128);
  EXPECT_EQ(launch_config->block_level_parameters.output_tile_sizes.size(), 1);
  EXPECT_THAT(launch_config->block_level_parameters.output_tile_sizes[0],
              ElementsAre(4, 127));
}

TEST_F(TritonFusionTest,
       TritonFusionWithoutBlockLevelFusionConfig_LaunchConfigIsNullopt) {
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
triton_computation {
  param_0 = f32[125,127] parameter(0)
  ROOT abs = f32[125,127] abs(param_0)
}

ENTRY entry_computation {
  param_0 = f32[125,127] parameter(0)
  ROOT fusion = f32[125,127] fusion(param_0), kind=kCustom,
    calls=triton_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
})"));

  stream_executor::DeviceDescription device_info =
      TestGpuDeviceInfo::RTXA6000DeviceInfo();

  auto* root = module->entry_computation()->root_instruction();
  HloFusionAnalysis analysis = HloFusionAnalysis::Create(*root, device_info);

  ObjectPool<std::unique_ptr<mlir::MLIRContext>> mlir_context_pool(
      []() { return CreateMlirContext(); });
  TF_ASSERT_OK_AND_ASSIGN(BorrowedMlirContext borrowed_context,
                          mlir_context_pool.GetOrCreate());

  std::unique_ptr<FusionInterface> emitter =
      GetFusionEmitter(PreBufferAssignmentFusionInfo{analysis});
  auto triton_fusion_emitter = dynamic_cast<TritonFusion*>(emitter.get());
  ASSERT_NE(triton_fusion_emitter, nullptr);
  EXPECT_EQ(TritonFusion::GetLaunchConfig(&analysis), std::nullopt);

  // Ensure that the emitter fails gracefully when the launch config is not set.
  llvm::LLVMContext llvm_ctx;
  llvm::Triple triple(nvptx::TargetTriple());
  std::string data_layout = nvptx::DataLayout();
  EXPECT_THAT(triton_fusion_emitter
                  ->GenerateTritonKernelAndWrapper(
                      *::xla::Cast<HloFusionInstruction>(root), "random_name",
                      device_info, triple, data_layout,
                      std::move(borrowed_context), nullptr)
                  .Await(),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(
    TritonFusionTest,
    TritonFusionWithBlockLevelFusionConfig_LaunchConfigOverrideWorksCorrectly) {
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
triton_computation {
  param_0 = f32[125,127] parameter(0)
  ROOT abs = f32[125,127] abs(param_0)
}

ENTRY entry_computation {
  param_0 = f32[125,127] parameter(0)
  ROOT fusion.1 = f32[125,127] fusion(param_0), kind=kCustom,
    calls=triton_computation,
    backend_config={"fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{"output_tiles":[{"sizes":["4","127"]}],
                                   "num_warps":"4"}}}
})"));

  stream_executor::DeviceDescription device_info =
      TestGpuDeviceInfo::RTXA6000DeviceInfo();

  auto* root = module->entry_computation()->root_instruction();
  HloFusionAnalysis analysis = HloFusionAnalysis::Create(*root, device_info);

  std::unique_ptr<FusionInterface> emitter =
      GetFusionEmitter(PreBufferAssignmentFusionInfo{analysis});
  auto triton_fusion = dynamic_cast<TritonFusion*>(emitter.get());

  ASSERT_NE(triton_fusion, nullptr);
  std::optional<TritonFusion::LaunchConfig> launch_config =
      TritonFusion::GetLaunchConfig(&analysis, se::ThreadDim(32, 2, 1));
  ASSERT_NE(launch_config, std::nullopt);
  EXPECT_EQ(launch_config->launch_dimensions.num_blocks(),
            /*ceil(125 / 4)=*/32);
  EXPECT_EQ(launch_config->launch_dimensions.num_threads_per_block(),
            /*32 * 2 * 1=*/64);
}

TEST_F(TritonFusionTest, KernelReuseCacheDistinguishesBlockConfigAndMarkers) {
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
    ENTRY main {
      x = f16[8192,4096] parameter(0)
      ROOT q = s8[8192,4096] convert(x)
    })"));
  FusionBackendConfig baseline;
  baseline.set_kind("__triton");
  auto* block = baseline.mutable_block_level_fusion_config();
  block->set_num_warps(4);
  block->set_num_ctas(1);
  block->set_num_stages(1);
  auto* q_tile = block->add_output_tiles();
  q_tile->add_sizes(2);
  q_tile->add_sizes(4096);
  block->add_output_tiles()->add_sizes(2);

  std::vector<FusionBackendConfig> configs(9, baseline);
  configs[1]
      .mutable_block_level_fusion_config()
      ->mutable_output_tiles(0)
      ->set_sizes(1, 2048);
  configs[2]
      .mutable_block_level_fusion_config()
      ->mutable_output_tiles(1)
      ->set_sizes(0, 4);
  configs[3].mutable_block_level_fusion_config()->set_waves_per_eu(4);
  configs[4].mutable_block_level_fusion_config()->set_num_warps(2);
  configs[5].mutable_block_level_fusion_config()->set_num_ctas(2);
  configs[6].mutable_block_level_fusion_config()->set_num_stages(2);
  configs[7].set_allow_gfx936_triton_mof(true);
  configs[8].set_lower_bounded_f16_to_s8(true);
  configs.push_back(baseline);
  configs.back().set_preserve_int8_gemm_accumulate_rounding(true);
  configs.push_back(baseline);
  configs.back().mutable_block_level_fusion_config()->set_group_size(2);
  configs.push_back(baseline);
  configs.back().set_is_wide_bf16_packed_dequantization(true);
  configs.push_back(baseline);
  configs.back().set_fp32_rms_quantization_scale_operand(0);
  configs.push_back(baseline);
  configs.back().set_fp32_rms_quantization_scale_operand(1);

  for (bool reversed : {false, true}) {
    if (reversed) {
      std::reverse(configs.begin(), configs.end());
    }
    KernelReuseCache cache;
    for (int i = 0; i < configs.size(); ++i) {
      SCOPED_TRACE(i);
      const auto discriminator =
          TritonFusion::KernelCacheDiscriminator(configs[i]);
      const auto name = std::to_string(i);
      for (bool cached : {false, true}) {
        auto [future, hit] =
            cache.GetWithStatus(module->entry_computation(), {}, discriminator,
                                [&]() -> xla::Future<KernelReuseCache::Entry> {
                                  return KernelReuseCache::Entry{name};
                                });
        EXPECT_EQ(hit, cached);
        TF_ASSERT_OK_AND_ASSIGN(const KernelReuseCache::Entry* result,
                                future.Await());
        EXPECT_EQ(result->kernel_name, name);
      }
    }
    CompilationCacheProto persisted;
    ASSERT_TRUE(persisted.ParseFromString(cache.Export().SerializeAsString()));
    KernelReuseCache restored;
    ASSERT_TRUE(restored.Load(persisted).ok());
    for (int i = 0; i < configs.size(); ++i) {
      auto [future, hit] = restored.GetWithStatus(
          module->entry_computation(), {},
          TritonFusion::KernelCacheDiscriminator(configs[i]),
          []() -> xla::Future<KernelReuseCache::Entry> {
            return absl::InternalError("Expected a persisted cache hit");
          });
      ASSERT_TRUE(hit);
      TF_ASSERT_OK_AND_ASSIGN(const KernelReuseCache::Entry* result,
                              future.Await());
      EXPECT_EQ(result->kernel_name, std::to_string(i));
    }
  }
  auto equivalent = baseline;
  equivalent.mutable_block_level_fusion_config()->set_num_tiles_per_pid(1);
  EXPECT_EQ(TritonFusion::KernelCacheDiscriminator(baseline),
            TritonFusion::KernelCacheDiscriminator(equivalent));
}

}  // namespace
}  // namespace gpu
}  // namespace xla
