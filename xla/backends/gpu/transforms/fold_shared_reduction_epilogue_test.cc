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

#include "xla/backends/gpu/transforms/fold_shared_reduction_epilogue.h"

#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tsl/platform/status_matchers.h"

namespace xla::gpu {
namespace {

using absl_testing::IsOk;
using absl_testing::IsOkAndHolds;

constexpr absl::string_view kSharedScale = R"(
HloModule shared_scale
max_scalar {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT m = f32[] maximum(a, b)
}
reduce_body {
  x = f32[8,128]{1,0} parameter(0)
  init = f32[] constant(-inf)
  max = f32[8]{0} reduce(x, init), dimensions={1}, to_apply=max_scalar
  ROOT rounded = bf16[8]{0} convert(max)
}
scale_body {
  max = bf16[8]{0} parameter(0)
  view = bf16[8,1]{1,0} bitcast(max)
  promoted = f32[8,1]{1,0} convert(view)
  factor = f32[] constant(0.0078125)
  factors = f32[8,1]{1,0} broadcast(factor), dimensions={}
  result = f32[8,1]{1,0} multiply(promoted, factors)
  ROOT rounded = bf16[8,1]{1,0} convert(result)
}
quantized_body {
  max = bf16[8]{0} parameter(0)
  view = bf16[8,1]{1,0} bitcast(max)
  promoted = f32[8,1]{1,0} convert(view)
  q_factor = f32[] constant(0.0078125)
  factors = f32[8,1]{1,0} broadcast(q_factor), dimensions={}
  result = f32[8,1]{1,0} multiply(promoted, factors)
  rounded = bf16[8,1]{1,0} convert(result)
  ROOT q = s8[8,1]{1,0} convert(rounded)
}
ENTRY main {
  x = f32[8,128]{1,0} parameter(0)
  row_max = bf16[8]{0} fusion(x), kind=kInput, calls=reduce_body
  q = s8[8,1]{1,0} fusion(row_max), kind=kLoop, calls=quantized_body
  scale = bf16[8,1]{1,0} fusion(row_max), kind=kLoop, calls=scale_body
  ROOT result = (s8[8,1]{1,0}, bf16[8,1]{1,0}) tuple(q, scale)
}
)";

constexpr absl::string_view kGroupNorm = R"(
HloModule group_norm
sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT result = f32[] add(a, b)
}
sum_image {
  x = bf16[8,256,32,32]{3,2,1,0} parameter(0)
  split = bf16[8,32,8,32,32]{4,3,2,1,0} bitcast(x)
  f32_split = f32[8,32,8,32,32]{4,3,2,1,0} convert(split)
  flat = f32[8,32,8192]{2,1,0} bitcast(f32_split)
  init = f32[] constant(0)
  ROOT stats = f32[8,32]{1,0} reduce(flat, init), dimensions={2}, to_apply=sum
}
mean_body {
  s = f32[8,32]{1,0} parameter(0)
  c = f32[] constant(0.0001220703125)
  coeff = f32[8,32]{1,0} broadcast(c), dimensions={}
  ROOT mean = f32[8,32]{1,0} multiply(s, coeff)
}
sum_squared_delta {
  x = bf16[8,256,32,32]{3,2,1,0} parameter(0)
  mean = f32[8,32]{1,0} parameter(1)
  mean_image = f32[8,32,8,32,32]{4,3,2,1,0} broadcast(mean), dimensions={0,1}
  split = bf16[8,32,8,32,32]{4,3,2,1,0} bitcast(x)
  f32_split = f32[8,32,8,32,32]{4,3,2,1,0} convert(split)
  delta = f32[8,32,8,32,32]{4,3,2,1,0} subtract(f32_split, mean_image)
  squared = f32[8,32,8,32,32]{4,3,2,1,0} multiply(delta, delta)
  flat = f32[8,32,8192]{2,1,0} bitcast(squared)
  init = f32[] constant(0)
  ROOT stats = f32[8,32]{1,0} reduce(flat, init), dimensions={2}, to_apply=sum
}
inverse_body {
  s = f32[8,32]{1,0} parameter(0)
  c = f32[] constant(0.0001220703125)
  coeff = f32[8,32]{1,0} broadcast(c), dimensions={}
  eps = f32[] constant(1e-5)
  eps_rows = f32[8,32]{1,0} broadcast(eps), dimensions={}
  variance = f32[8,32]{1,0} multiply(s, coeff)
  stabilized = f32[8,32]{1,0} add(variance, eps_rows)
  ROOT inv = f32[8,32]{1,0} rsqrt(stabilized)
}
output_body {
  x = bf16[8,256,32,32]{3,2,1,0} parameter(0)
  mean = f32[8,32]{1,0} parameter(1)
  inv = f32[8,32]{1,0} parameter(2)
  gamma = f32[256]{0} parameter(3)
  bias = f32[256]{0} parameter(4)
  split = bf16[8,32,8,32,32]{4,3,2,1,0} bitcast(x)
  f32_split = f32[8,32,8,32,32]{4,3,2,1,0} convert(split)
  means = f32[8,32,8,32,32]{4,3,2,1,0} broadcast(mean), dimensions={0,1}
  invs = f32[8,32,8,32,32]{4,3,2,1,0} broadcast(inv), dimensions={0,1}
  centered = f32[8,32,8,32,32]{4,3,2,1,0} subtract(f32_split, means)
  normalized = f32[8,32,8,32,32]{4,3,2,1,0} multiply(centered, invs)
  flat = f32[8,256,32,32]{3,2,1,0} bitcast(normalized)
  gammas = f32[8,256,32,32]{3,2,1,0} broadcast(gamma), dimensions={1}
  biases = f32[8,256,32,32]{3,2,1,0} broadcast(bias), dimensions={1}
  scaled = f32[8,256,32,32]{3,2,1,0} multiply(flat, gammas)
  shifted = f32[8,256,32,32]{3,2,1,0} add(scaled, biases)
  ROOT result = bf16[8,256,32,32]{3,2,1,0} convert(shifted)
}
ENTRY main {
  x = bf16[8,256,32,32]{3,2,1,0} parameter(0)
  gamma = f32[256]{0} parameter(1)
  bias = f32[256]{0} parameter(2)
  total = f32[8,32]{1,0} fusion(x), kind=kInput, calls=sum_image
  mean = f32[8,32]{1,0} fusion(total), kind=kLoop, calls=mean_body
  variance = f32[8,32]{1,0} fusion(x, mean), kind=kInput, calls=sum_squared_delta
  inv = f32[8,32]{1,0} fusion(variance), kind=kLoop, calls=inverse_body
  ROOT result = bf16[8,256,32,32]{3,2,1,0} fusion(x, mean, inv, gamma, bias), kind=kLoop, calls=output_body
}
)";

class FoldSharedReductionEpilogueTest : public HloHardwareIndependentTestBase {
 protected:
  static stream_executor::DeviceDescription Gfx936() {
    stream_executor::DeviceDescription device;
    device.set_gpu_compute_capability(
        stream_executor::GpuComputeCapability(
            stream_executor::RocmComputeCapability{"gfx936"}));
    device.set_threads_per_warp(64);
    return device;
  }
};

TEST_F(FoldSharedReductionEpilogueTest, ReusesScaleFromReduction) {
  auto parsed = ParseAndReturnVerifiedModule(kSharedScale);
  ASSERT_THAT(parsed.status(), IsOk());
  auto module = std::move(parsed).value();
  EXPECT_THAT(FoldSharedReductionEpilogue(Gfx936()).Run(module.get()),
              IsOkAndHolds(true));
  EXPECT_THAT(verifier().Run(module.get()).status(), IsOk());

  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* scale = root->operand(1);
  EXPECT_TRUE(scale->IsInputFusion());
  EXPECT_EQ(root->operand(0)->operand(0)->opcode(), HloOpcode::kBitcast);
  EXPECT_EQ(root->operand(0)->operand(0)->operand(0), scale);
  EXPECT_EQ(scale->operand(0),
            module->entry_computation()->parameter_instruction(0));
  EXPECT_THAT(FoldSharedReductionEpilogue(Gfx936()).Run(module.get()),
              IsOkAndHolds(false));
}

TEST_F(FoldSharedReductionEpilogueTest, RejectsDifferentScale) {
  std::string hlo(kSharedScale);
  constexpr absl::string_view original = "q_factor = f32[] constant(0.0078125)";
  hlo.replace(hlo.find(original), original.size(),
              "q_factor = f32[] constant(0.015625)");
  auto parsed = ParseAndReturnVerifiedModule(hlo);
  ASSERT_THAT(parsed.status(), IsOk());
  auto module = std::move(parsed).value();
  EXPECT_THAT(FoldSharedReductionEpilogue(Gfx936()).Run(module.get()),
              IsOkAndHolds(false));
}

TEST_F(FoldSharedReductionEpilogueTest, PreservesSeparateReductionOutput) {
  std::string hlo(kSharedScale);
  constexpr absl::string_view original =
      "ROOT result = (s8[8,1]{1,0}, bf16[8,1]{1,0}) tuple(q, scale)";
  hlo.replace(hlo.find(original), original.size(),
              "ROOT result = (s8[8,1]{1,0}, bf16[8,1]{1,0}, bf16[8]{0}) "
              "tuple(q, scale, row_max)");
  auto parsed = ParseAndReturnVerifiedModule(hlo);
  ASSERT_THAT(parsed.status(), IsOk());
  auto module = std::move(parsed).value();
  EXPECT_THAT(FoldSharedReductionEpilogue(Gfx936()).Run(module.get()),
              IsOkAndHolds(false));
}

TEST_F(FoldSharedReductionEpilogueTest, FoldsGroupNormStatisticsIntoReaders) {
  auto parsed = ParseAndReturnVerifiedModule(kGroupNorm);
  ASSERT_THAT(parsed.status(), IsOk());
  auto module = std::move(parsed).value();
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* variance = root->operand(2)->operand(0);
  const HloInstruction* total = root->operand(1)->operand(0);

  FoldSharedReductionEpilogue pass(Gfx936());
  EXPECT_THAT(pass.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(verifier().Run(module.get()).status(), IsOk());
  EXPECT_EQ(module->entry_computation()->instruction_count(), 6);
  EXPECT_TRUE(root->IsLoopFusion());
  EXPECT_TRUE(variance->IsInputFusion());
  EXPECT_EQ(variance->fused_expression_root()->opcode(), HloOpcode::kReduce);
  EXPECT_TRUE(total->IsInputFusion());
  EXPECT_EQ(total->fused_expression_root()->opcode(), HloOpcode::kReduce);
  EXPECT_THAT(pass.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(FoldSharedReductionEpilogueTest, KeepsGroupNormMeanWithExtraReader) {
  std::string hlo(kGroupNorm);
  constexpr absl::string_view root = "  ROOT result = bf16[8,256,32,32]";
  hlo.replace(hlo.rfind(root), root.size(), "  result = bf16[8,256,32,32]");
  hlo.insert(hlo.rfind('}'),
             "  ROOT outputs = (bf16[8,256,32,32]{3,2,1,0}, f32[8,32]{1,0}) "
             "tuple(result, mean)\n");
  auto parsed = ParseAndReturnVerifiedModule(hlo);
  ASSERT_THAT(parsed.status(), IsOk());
  EXPECT_THAT(FoldSharedReductionEpilogue(Gfx936()).Run(parsed->get()),
              IsOkAndHolds(false));
}

TEST_F(FoldSharedReductionEpilogueTest,
       FoldsGroupNormWithCustomPositiveEpsilonAndRejectsNonPositive) {
  auto make_device = [](const char* arch) {
    stream_executor::DeviceDescription device;
    device.set_gpu_compute_capability(stream_executor::GpuComputeCapability(
        stream_executor::RocmComputeCapability{arch}));
    device.set_threads_per_warp(64);
    return device;
  };

  std::string custom_eps(kGroupNorm);
  constexpr absl::string_view kOldEps = "eps = f32[] constant(1e-5)";
  custom_eps.replace(custom_eps.find(kOldEps), kOldEps.size(),
                     "eps = f32[] constant(1e-6)");
  {
    auto parsed = ParseAndReturnVerifiedModule(custom_eps);
    ASSERT_THAT(parsed.status(), IsOk());
    auto module = std::move(parsed).value();
    EXPECT_THAT(FoldSharedReductionEpilogue(Gfx936()).Run(module.get()),
                IsOkAndHolds(true));
    EXPECT_THAT(verifier().Run(module.get()).status(), IsOk());
    const HloInstruction* root = module->entry_computation()->root_instruction();
    bool saw_1e6 = false;
    for (const HloInstruction* inst : root->fused_instructions()) {
      if (inst->opcode() == HloOpcode::kConstant &&
          inst->shape().element_type() == F32 &&
          inst->literal().GetFirstElement<float>() == 1e-6f) {
        saw_1e6 = true;
      }
    }
    EXPECT_TRUE(saw_1e6);
  }

  {
    auto parsed = ParseAndReturnVerifiedModule(custom_eps);
    ASSERT_THAT(parsed.status(), IsOk());
    EXPECT_THAT(FoldSharedReductionEpilogue(make_device("gfx938"))
                    .Run(parsed->get()),
                IsOkAndHolds(false));
  }

  for (absl::string_view bad_eps :
       {"eps = f32[] constant(0)", "eps = f32[] constant(-1e-5)"}) {
    std::string hlo(kGroupNorm);
    hlo.replace(hlo.find(kOldEps), kOldEps.size(), bad_eps);
    auto parsed = ParseAndReturnVerifiedModule(hlo);
    ASSERT_THAT(parsed.status(), IsOk());
    EXPECT_THAT(FoldSharedReductionEpilogue(Gfx936()).Run(parsed->get()),
                IsOkAndHolds(false));
  }
}

TEST_F(FoldSharedReductionEpilogueTest,
       FoldsGeneralizedGroupNormShapesAndDtypes) {
  {
    const std::string f16_gn = absl::StrReplaceAll(
        kGroupNorm,
        {{"bf16", "f16"},
         {"[8,256,32,32]", "[4,128,32,32]"},
         {"[8,32,8,32,32]", "[4,32,4,32,32]"},
         {"[8,32,8192]", "[4,32,4096]"},
         {"[8,32]", "[4,32]"},
         {"[256]", "[128]"},
         {"0.0001220703125", "0.000244140625"}});
    auto parsed = ParseAndReturnVerifiedModule(f16_gn);
    ASSERT_THAT(parsed.status(), IsOk());
    auto module = std::move(parsed).value();
    EXPECT_THAT(FoldSharedReductionEpilogue(Gfx936()).Run(module.get()),
                IsOkAndHolds(true));
    EXPECT_THAT(verifier().Run(module.get()).status(), IsOk());
    EXPECT_EQ(module->entry_computation()->instruction_count(), 6);
    EXPECT_THAT(FoldSharedReductionEpilogue(Gfx936()).Run(module.get()),
                IsOkAndHolds(false));
  }

  {
    constexpr absl::string_view kF32GroupNorm = R"(
HloModule f32_group_norm
sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT result = f32[] add(b, a)
}
sum_image {
  x = f32[2,512,32,32]{3,2,1,0} parameter(0)
  split = f32[2,32,16,32,32]{4,3,2,1,0} bitcast(x)
  flat = f32[2,32,16384]{2,1,0} bitcast(split)
  init = f32[] constant(0)
  ROOT stats = f32[2,32]{1,0} reduce(flat, init), dimensions={2}, to_apply=sum
}
mean_body {
  s = f32[2,32]{1,0} parameter(0)
  c = f32[] constant(6.103515625e-05)
  coeff = f32[2,32]{1,0} broadcast(c), dimensions={}
  ROOT mean = f32[2,32]{1,0} multiply(s, coeff)
}
sum_squared_delta {
  x = f32[2,512,32,32]{3,2,1,0} parameter(0)
  mean = f32[2,32]{1,0} parameter(1)
  split = f32[2,32,16,32,32]{4,3,2,1,0} bitcast(x)
  means = f32[2,32,16,32,32]{4,3,2,1,0} broadcast(mean), dimensions={0,1}
  delta = f32[2,32,16,32,32]{4,3,2,1,0} subtract(split, means)
  squared = f32[2,32,16,32,32]{4,3,2,1,0} multiply(delta, delta)
  flat = f32[2,32,16384]{2,1,0} bitcast(squared)
  init = f32[] constant(0)
  ROOT stats = f32[2,32]{1,0} reduce(flat, init), dimensions={2}, to_apply=sum
}
inverse_body {
  s = f32[2,32]{1,0} parameter(0)
  c = f32[] constant(6.103515625e-05)
  coeff = f32[2,32]{1,0} broadcast(c), dimensions={}
  eps = f32[] constant(1e-5)
  eps_rows = f32[2,32]{1,0} broadcast(eps), dimensions={}
  variance = f32[2,32]{1,0} multiply(s, coeff)
  stabilized = f32[2,32]{1,0} add(variance, eps_rows)
  ROOT inv = f32[2,32]{1,0} rsqrt(stabilized)
}
output_body {
  x = f32[2,512,32,32]{3,2,1,0} parameter(0)
  mean = f32[2,32]{1,0} parameter(1)
  inv = f32[2,32]{1,0} parameter(2)
  split = f32[2,32,16,32,32]{4,3,2,1,0} bitcast(x)
  means = f32[2,32,16,32,32]{4,3,2,1,0} broadcast(mean), dimensions={0,1}
  invs = f32[2,32,16,32,32]{4,3,2,1,0} broadcast(inv), dimensions={0,1}
  centered = f32[2,32,16,32,32]{4,3,2,1,0} subtract(split, means)
  normalized = f32[2,32,16,32,32]{4,3,2,1,0} multiply(centered, invs)
  ROOT result = f32[2,512,32,32]{3,2,1,0} bitcast(normalized)
}
ENTRY main {
  x = f32[2,512,32,32]{3,2,1,0} parameter(0)
  total = f32[2,32]{1,0} fusion(x), kind=kInput, calls=sum_image
  mean = f32[2,32]{1,0} fusion(total), kind=kLoop, calls=mean_body
  variance = f32[2,32]{1,0} fusion(x, mean), kind=kInput, calls=sum_squared_delta
  inv = f32[2,32]{1,0} fusion(variance), kind=kLoop, calls=inverse_body
  ROOT result = f32[2,512,32,32]{3,2,1,0} fusion(x, mean, inv), kind=kLoop, calls=output_body
}
)";
    auto parsed = ParseAndReturnVerifiedModule(kF32GroupNorm);
    ASSERT_THAT(parsed.status(), IsOk());
    auto module = std::move(parsed).value();
    EXPECT_THAT(FoldSharedReductionEpilogue(Gfx936()).Run(module.get()),
                IsOkAndHolds(true));
    EXPECT_THAT(verifier().Run(module.get()).status(), IsOk());
    EXPECT_EQ(module->entry_computation()->instruction_count(), 4);
    EXPECT_THAT(FoldSharedReductionEpilogue(Gfx936()).Run(module.get()),
                IsOkAndHolds(false));
  }

  {
    const std::string huge_gn = absl::StrReplaceAll(
        kGroupNorm,
        {{"[8,256,32,32]", "[2,256,128,128]"},
         {"[8,32,8,32,32]", "[2,32,8,128,128]"},
         {"[8,32,8192]", "[2,32,131072]"},
         {"[8,32]", "[2,32]"},
         {"0.0001220703125", "7.62939453125e-06"}});
    auto parsed = ParseAndReturnVerifiedModule(huge_gn);
    ASSERT_THAT(parsed.status(), IsOk());
    EXPECT_THAT(FoldSharedReductionEpilogue(Gfx936()).Run(parsed->get()),
                IsOkAndHolds(false));
  }
}

}  // namespace
}  // namespace xla::gpu
