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
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "xla/backends/autotuner/backends.pb.h"
#include "xla/backends/autotuner/codegen_backend.h"
#include "xla/backends/autotuner/mock_codegen_backend.h"
#include "xla/backends/gpu/autotuner/legacy_cache.h"
#include "xla/backends/gpu/target_config/target_config.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/service/executable.h"
#include "xla/service/gpu/autotuning/config_assigner_pass.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/device_description.pb.h"
#include "xla/stream_executor/platform_id.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla.pb.h"

namespace xla::gpu {
namespace {

TEST(ConfigAssignerPassCpuTest, FilteredExplicitAllowlistDoesNotCallFactory) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto target, GpuTargetConfig::FromProto(se::GpuTargetConfigProto()));
  DebugOptions options;
  options.set_xla_gpu_cublas_fallback(true);
  options.set_xla_gpu_experimental_disable_binary_libraries(true);
  options.add_xla_gpu_experimental_autotune_backends(
      autotuner::ROCBLAS_FISSION);
  auto get_backends = [&] {
    return ConfigAssignerPass::GetEnabledBackends(nullptr, nullptr, &target,
                                                  nullptr, options, nullptr, {},
                                                  nullptr, se::PlatformId{});
  };
  TF_ASSERT_OK_AND_ASSIGN(auto enabled, get_backends());
  EXPECT_TRUE(enabled.empty());

  target.device_description.set_rocm_compute_capability("gfx936");
  options.set_xla_gpu_experimental_disable_binary_libraries(false);
  EXPECT_FALSE(get_backends().ok());
  options.set_xla_gpu_cublas_fallback(false);
  TF_ASSERT_OK_AND_ASSIGN(auto without_fallback, get_backends());
  EXPECT_TRUE(without_fallback.empty());

  options.clear_xla_gpu_experimental_autotune_backends();
  EXPECT_FALSE(get_backends().ok());
}

class BlasFissionConfigAssignerCpuTest : public HloHardwareIndependentTestBase {
 protected:
  void CheckSelection(bool cached, bool allow_fallback, bool use_default) {
    using absl_testing::IsOk;
    using ::testing::_;
    using ::testing::Return;
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
      HloModule module
      computation {
        lhs = s8[16,32] parameter(0)
        rhs = s8[32,16] parameter(1)
        ROOT dot = s32[16,16] dot(lhs, rhs),
            lhs_contracting_dims={1}, rhs_contracting_dims={0}
      }
      ENTRY main {
        lhs = s8[16,32] parameter(0)
        rhs = s8[32,16] parameter(1)
        ROOT fusion = s32[16,16] fusion(lhs, rhs), kind=kCustom,
            calls=computation,
            backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
      }
    )"));
    TF_ASSERT_OK_AND_ASSIGN(
        auto target, GpuTargetConfig::FromProto(se::GpuTargetConfigProto()));
    target.device_description.set_rocm_compute_capability("gfx936");
    DebugOptions options;
    options.set_xla_gpu_cublas_fallback(allow_fallback);
    options.set_xla_gpu_autotune_level(0);
    options.set_xla_gpu_deterministic_ops(true);

    LegacyCache cache("", options.xla_gpu_experimental_autotune_cache_mode(),
                      target.device_description);
    cache.ClearCache();
    if (cached) {
      LegacyCache::Config config;
      config.codegen_backend = autotuner::ROCBLAS_FISSION;
      auto* root = module->entry_computation()->root_instruction();
      ASSERT_THAT(cache.Insert(root, config), IsOk());
      ASSERT_TRUE(cache.Lookup(root).has_value());
    }

    auto rocblas = std::make_unique<testing::NiceMock<MockCodegenBackend>>();
    ON_CALL(*rocblas, name()).WillByDefault(Return("rocblas_fission"));
    ON_CALL(*rocblas, backend())
        .WillByDefault(Return(autotuner::ROCBLAS_FISSION));
    EXPECT_CALL(*rocblas, GetSupportedConfigs).Times(0);
    EXPECT_CALL(*rocblas, GetDefaultConfig).Times(0);
    if (allow_fallback) {
      EXPECT_CALL(*rocblas, ApplyConfig(_, _))
          .WillOnce(Return(absl::OkStatus()));
    } else {
      EXPECT_CALL(*rocblas, ApplyConfig(_, _)).Times(0);
    }

    auto triton = std::make_unique<testing::NiceMock<MockCodegenBackend>>();
    ON_CALL(*triton, name()).WillByDefault(Return("triton"));
    ON_CALL(*triton, backend()).WillByDefault(Return(autotuner::TRITON));
    if (!allow_fallback) {
      std::vector<std::unique_ptr<BackendConfig>> configs;
      configs.push_back(std::make_unique<BackendConfig>());
      EXPECT_CALL(*triton, GetSupportedConfigs)
          .WillOnce(Return(std::move(configs)));
      if (use_default) {
        EXPECT_CALL(*triton, Compile(_, _))
            .WillOnce(Return(absl::InternalError("compile failed")));
        EXPECT_CALL(*triton, GetDefaultConfig)
            .WillOnce(Return(std::make_unique<BackendConfig>()));
      } else {
        EXPECT_CALL(*triton, Compile(_, _))
            .WillOnce(Return(std::unique_ptr<Executable>()));
        EXPECT_CALL(*triton, GetDefaultConfig).Times(0);
      }
      EXPECT_CALL(*triton, ApplyConfig(_, _))
          .WillOnce(Return(absl::OkStatus()));
    } else {
      EXPECT_CALL(*triton, GetSupportedConfigs).Times(0);
      EXPECT_CALL(*triton, ApplyConfig(_, _)).Times(0);
    }

    std::vector<std::unique_ptr<CodegenBackend>> backends;
    backends.push_back(std::move(rocblas));
    backends.push_back(std::move(triton));
    TF_ASSERT_OK_AND_ASSIGN(
        auto pass, ConfigAssignerPass::Create(
                       [&backends] { return std::move(backends); }, options,
                       target.device_description.gpu_compute_capability(),
                       nullptr, nullptr, &target, nullptr, nullptr, {}));
    EXPECT_THAT(pass->Run(module.get(), {}), absl_testing::IsOkAndHolds(true));
    cache.ClearCache();
  }
};

TEST_F(BlasFissionConfigAssignerCpuTest, RespectsFallbackOnCacheHit) {
  CheckSelection(/*cached=*/true, /*allow_fallback=*/true,
                 /*use_default=*/false);
  CheckSelection(/*cached=*/true, /*allow_fallback=*/false,
                 /*use_default=*/false);
}

TEST_F(BlasFissionConfigAssignerCpuTest, ExcludesBackendWithoutAutotuning) {
  CheckSelection(/*cached=*/false, /*allow_fallback=*/false,
                 /*use_default=*/false);
  CheckSelection(/*cached=*/false, /*allow_fallback=*/false,
                 /*use_default=*/true);
}

}  // namespace
}  // namespace xla::gpu
