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

#include <gtest/gtest.h>
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/transforms/gemm_fusion.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tsl/platform/statusor.h"

namespace xla::gpu {
namespace {

using GemmFusionScaledInt8Test = HloHardwareIndependentTestBase;

TEST_F(GemmFusionScaledInt8Test, MatchesOnlyGfx936WhileCarry) {
  constexpr absl::string_view hlo = R"(
HloModule scaled_accumulator

cond {
  p = (f32[16,24]{1,0}, s8[16,32]{1,0}, s8[24,32]{1,0}, f32[16]{0}, f32[24]{0}) parameter(0)
  ROOT repeat = pred[] constant(false)
}
body {
  p = (f32[16,24]{1,0}, s8[16,32]{1,0}, s8[24,32]{1,0}, f32[16]{0}, f32[24]{0}) parameter(0)
  acc = f32[16,24]{1,0} get-tuple-element(p), index=0
  a = s8[16,32]{1,0} get-tuple-element(p), index=1
  b = s8[24,32]{1,0} get-tuple-element(p), index=2
  sx = f32[16]{0} get-tuple-element(p), index=3
  sw = f32[24]{0} get-tuple-element(p), index=4
  dot = s32[16,24]{1,0} dot(a,b), lhs_contracting_dims={1}, rhs_contracting_dims={1}
  values = f32[16,24]{1,0} convert(dot)
  row = f32[16,24]{1,0} broadcast(sx), dimensions={0}
  col = f32[16,24]{1,0} broadcast(sw), dimensions={1}
  scales = f32[16,24]{1,0} multiply(row,col)
  scaled = f32[16,24]{1,0} multiply(values,scales)
  next = f32[16,24]{1,0} add(acc,scaled)
  ROOT out = (f32[16,24]{1,0}, s8[16,32]{1,0}, s8[24,32]{1,0}, f32[16]{0}, f32[24]{0}) tuple(next,a,b,sx,sw)
}
ENTRY main {
  param = (f32[16,24]{1,0}, s8[16,32]{1,0}, s8[24,32]{1,0}, f32[16]{0}, f32[24]{0}) parameter(0)
  ROOT w = (f32[16,24]{1,0}, s8[16,32]{1,0}, s8[24,32]{1,0}, f32[16]{0}, f32[24]{0}) while(param), condition=cond, body=body
}
)";
  auto check = [&](const char* architecture, bool expected) {
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
    GemmFusion pass(
        se::GpuComputeCapability{se::RocmComputeCapability{architecture}});
    ASSERT_THAT(pass.Run(module.get()), absl_testing::IsOk());
    const auto* body =
        module->entry_computation()->root_instruction()->while_body();
    const auto* accumulator = body->root_instruction()->operand(0);
    if (!expected) {
      EXPECT_EQ(accumulator->opcode(), HloOpcode::kAdd);
      return;
    }
    ASSERT_TRUE(accumulator->IsCustomFusion());
    TF_ASSERT_OK_AND_ASSIGN(auto backend,
                            accumulator->backend_config<GpuBackendConfig>());
    EXPECT_TRUE(backend.fusion_backend_config()
                    .preserve_int8_gemm_accumulate_rounding());
    ASSERT_EQ(accumulator->operand_count(), 5);
    const auto* add = accumulator->fused_expression_root();
    ASSERT_EQ(add->opcode(), HloOpcode::kAdd);
    EXPECT_EQ(add->operand(0)->opcode(), HloOpcode::kParameter);
    EXPECT_EQ(accumulator->operand(add->operand(0)->parameter_number())
                  ->tuple_index(),
              0);
    const auto* scaled = add->operand(1);
    ASSERT_EQ(scaled->opcode(), HloOpcode::kMultiply);
    ASSERT_EQ(scaled->operand(0)->opcode(), HloOpcode::kConvert);
    EXPECT_EQ(scaled->operand(0)->operand(0)->opcode(), HloOpcode::kDot);
    EXPECT_EQ(scaled->operand(1)->opcode(), HloOpcode::kMultiply);
  };
  check("gfx936", true);
  check("gfx938", false);
}

TEST_F(GemmFusionScaledInt8Test, MatchesLeftAssociativeWhileCarryOnGfx936) {
  constexpr absl::string_view hlo = R"(
HloModule scaled_int8_left_assoc
cond {
  p = (f32[16,24]{1,0}, s8[16,32]{1,0}, s8[24,32]{1,0}, f32[16]{0}, f32[24]{0}) parameter(0)
  ROOT c = pred[] constant(false)
}
body {
  p = (f32[16,24]{1,0}, s8[16,32]{1,0}, s8[24,32]{1,0}, f32[16]{0}, f32[24]{0}) parameter(0)
  acc = f32[16,24]{1,0} get-tuple-element(p), index=0
  a = s8[16,32]{1,0} get-tuple-element(p), index=1
  b = s8[24,32]{1,0} get-tuple-element(p), index=2
  sx = f32[16]{0} get-tuple-element(p), index=3
  sw = f32[24]{0} get-tuple-element(p), index=4
  dot = s32[16,24]{1,0} dot(a,b), lhs_contracting_dims={1}, rhs_contracting_dims={1}
  values = f32[16,24]{1,0} convert(dot)
  row = f32[16,24]{1,0} broadcast(sx), dimensions={0}
  col = f32[16,24]{1,0} broadcast(sw), dimensions={1}
  row_scaled = f32[16,24]{1,0} multiply(values, row)
  scaled = f32[16,24]{1,0} multiply(row_scaled, col)
  next = f32[16,24]{1,0} add(acc, scaled)
  ROOT out = (f32[16,24]{1,0}, s8[16,32]{1,0}, s8[24,32]{1,0}, f32[16]{0}, f32[24]{0}) tuple(next,a,b,sx,sw)
}
ENTRY main {
  param = (f32[16,24]{1,0}, s8[16,32]{1,0}, s8[24,32]{1,0}, f32[16]{0}, f32[24]{0}) parameter(0)
  ROOT w = (f32[16,24]{1,0}, s8[16,32]{1,0}, s8[24,32]{1,0}, f32[16]{0}, f32[24]{0}) while(param), condition=cond, body=body
}
)";
  auto check = [&](const char* architecture, bool expected) {
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
    GemmFusion pass(
        se::GpuComputeCapability{se::RocmComputeCapability{architecture}});
    ASSERT_THAT(pass.Run(module.get()), absl_testing::IsOk());
    const auto* body =
        module->entry_computation()->root_instruction()->while_body();
    const auto* accumulator = body->root_instruction()->operand(0);
    if (!expected) {
      if (accumulator->IsCustomFusion()) {
        TF_ASSERT_OK_AND_ASSIGN(
            auto backend, accumulator->backend_config<GpuBackendConfig>());
        EXPECT_FALSE(backend.fusion_backend_config()
                         .preserve_int8_gemm_accumulate_rounding());
      } else {
        EXPECT_EQ(accumulator->opcode(), HloOpcode::kAdd);
      }
      return;
    }
    ASSERT_TRUE(accumulator->IsCustomFusion());
    TF_ASSERT_OK_AND_ASSIGN(auto backend,
                            accumulator->backend_config<GpuBackendConfig>());
    EXPECT_TRUE(backend.fusion_backend_config()
                    .preserve_int8_gemm_accumulate_rounding());
    ASSERT_EQ(accumulator->operand_count(), 5);
    const auto* add = accumulator->fused_expression_root();
    ASSERT_EQ(add->opcode(), HloOpcode::kAdd);
    const auto* scaled = add->operand(1);
    ASSERT_EQ(scaled->opcode(), HloOpcode::kMultiply);
    const auto* inner = scaled->operand(0);
    ASSERT_EQ(inner->opcode(), HloOpcode::kMultiply);
    ASSERT_EQ(inner->operand(0)->opcode(), HloOpcode::kConvert);
    EXPECT_EQ(inner->operand(0)->operand(0)->opcode(), HloOpcode::kDot);
    EXPECT_EQ(inner->operand(1)->opcode(), HloOpcode::kBroadcast);
    EXPECT_EQ(scaled->operand(1)->opcode(), HloOpcode::kBroadcast);
  };
  check("gfx936", true);
  check("gfx938", false);
}

TEST_F(GemmFusionScaledInt8Test, NoWhileCallerAndNoParameter) {
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
    ENTRY main {
      a = s8[16,32]{1,0} constant({...})
      b = s8[24,32]{1,0} constant({...})
      sx = f32[16]{0} constant({...})
      sw = f32[24]{0} constant({...})
      zero = f32[] constant(0)
      z = f32[16,24]{1,0} broadcast(zero), dimensions={}
      pair = (f32[16,24]{1,0}) tuple(z)
      acc = f32[16,24]{1,0} get-tuple-element(pair), index=0
      dot = s32[16,24]{1,0} dot(a,b), lhs_contracting_dims={1}, rhs_contracting_dims={1}
      values = f32[16,24]{1,0} convert(dot)
      row = f32[16,24]{1,0} broadcast(sx), dimensions={0}
      col = f32[16,24]{1,0} broadcast(sw), dimensions={1}
      scales = f32[16,24]{1,0} multiply(row,col)
      scaled = f32[16,24]{1,0} multiply(values,scales)
      next = f32[16,24]{1,0} add(acc,scaled)
      ROOT out = (f32[16,24]{1,0}) tuple(next)
    }
  )"));
  GemmFusion pass(
      se::GpuComputeCapability{se::RocmComputeCapability{"gfx936"}});
  ASSERT_THAT(pass.Run(module.get()), absl_testing::IsOk());
  for (const HloInstruction* instruction :
       module->entry_computation()->instructions()) {
    if (!instruction->IsCustomFusion()) {
      continue;
    }
    TF_ASSERT_OK_AND_ASSIGN(auto backend,
                            instruction->backend_config<GpuBackendConfig>());
    EXPECT_FALSE(backend.fusion_backend_config()
                     .preserve_int8_gemm_accumulate_rounding());
  }
}

}  // namespace
}  // namespace xla::gpu
