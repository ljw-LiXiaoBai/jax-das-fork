// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Modified by Hygon Information Technology Co., Ltd., 2026.

/* Copyright 2023 The OpenXLA Authors.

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
#include "xla/backends/gpu/transforms/softmax_rewriter_triton.h"

#include <memory>
#include <string>
#include <variant>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/codegen/triton/support.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/pattern_matcher_gmock.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/service/gpu/alias_info.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/gpu_device_info_for_tests.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/service/instruction_fusion.h"
#include "xla/service/pattern_matcher.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tsl/platform/errors.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

namespace m = ::xla::match;

using ::absl_testing::IsOkAndHolds;
using ::testing::HasSubstr;

bool HasBlockLevelFusionConfig(const HloInstruction* fusion) {
  return HloPredicateIsOp<HloOpcode::kFusion>(fusion) &&
         fusion->has_backend_config() &&
         fusion->backend_config<GpuBackendConfig>().ok() &&
         fusion->backend_config<GpuBackendConfig>()
             ->fusion_backend_config()
             .has_block_level_fusion_config();
}

class SoftmaxRewriterTritonTest
    : public HloHardwareIndependentTestBase,
      // The parameter controls whether experimental tiling is enabled.
      public ::testing::WithParamInterface<bool> {
 protected:
  SoftmaxRewriterTritonTest() { RegisterSymbolicExprStorage(&mlir_context_); }
  se::DeviceDescription device_info_{TestGpuDeviceInfo::RTXA6000DeviceInfo()};
  mlir::MLIRContext mlir_context_;
  GpuAliasInfo alias_info_{device_info_};
  SoftmaxRewriterTriton fusion_rewriter_{
      device_info_,
      HloCostAnalysis::DefaultShapeSize,
      &alias_info_,
      &mlir_context_,
      /*only_fuse_if_profitable=*/false,
      /*use_experimental_tiling=*/GetParam()};

  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options =
        HloHardwareIndependentTestBase::GetDebugOptionsForTest();
    debug_options.set_xla_gpu_experimental_enable_tiling_propagation(
        GetParam());
    return debug_options;
  }
};

TEST_P(SoftmaxRewriterTritonTest, CanFuseSingleNormalizationF32) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
add_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT add = f32[] add(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
})";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
  VLOG(2) << module->ToString();

  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_P(SoftmaxRewriterTritonTest,
       CanFuseSingleNormalizationWithNonF32DataType) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f16[] parameter(0)
  arg_1 = f16[] parameter(1)
  ROOT maximum = f16[] maximum(arg_0, arg_1)
}
add_computation {
  arg_0 = f16[] parameter(0)
  arg_1 = f16[] parameter(1)
  ROOT add = f16[] add(arg_0, arg_1)
}
ENTRY main {
  param_0 = f16[127,125]{1,0} parameter(0)
  constant_neg_inf = f16[] constant(-inf)
  reduce = f16[127]{0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f16[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f16[127,125]{1,0} subtract(param_0, broadcast)
})";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_P(SoftmaxRewriterTritonTest, CanFuseSingleNormalizationDiamond) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_P(SoftmaxRewriterTritonTest,
       DoesNotFuseDiamondInvolvingUnsupportedTritonInstruction) {
  const std::string hlo_string = R"(
HloModule softmax
add_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT add = f32[] add(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  constant_zero = f32[] constant(0)
  reduce = f32[127]{0} reduce(param_0, constant_zero), dimensions={1}, to_apply=add_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT complex = c64[127,125]{1,0} complex(param_0, broadcast)
})";

  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  const HloInstruction* complex =
      module->entry_computation()->root_instruction();
  EXPECT_FALSE(IsTritonSupportedInstruction(
      *complex, device_info_.gpu_compute_capability()));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_P(SoftmaxRewriterTritonTest,
       DoesNotFuseInstructionsUnsupportedByTritonIntoDiamonds) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
  ROOT complex = c64[127,125]{1,0} complex(subtract, subtract)
})";

  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  const HloInstruction* complex =
      module->entry_computation()->root_instruction();
  EXPECT_FALSE(IsTritonSupportedInstruction(
      *complex, device_info_.gpu_compute_capability()));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Complex(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig),
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig))));
}

TEST_P(SoftmaxRewriterTritonTest, CanNotFuseSoftmaxDiamondWithWrongLayout) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[127,125]{0,1} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_P(SoftmaxRewriterTritonTest,
       CanNotFuseSoftmaxDiamondWithWrongReduceDimension) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[125]{0} reduce(param_0, constant_neg_inf), dimensions={0}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={1}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_P(SoftmaxRewriterTritonTest,
       CanNotFuseSoftmaxDiamondWithWrongBroadcastDimension) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[125,125]{1,0} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[125]{0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[125,125]{1,0} broadcast(reduce), dimensions={1}
  ROOT subtract = f32[125,125]{1,0} subtract(param_0, broadcast)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_P(SoftmaxRewriterTritonTest,
       CanNotFuseSoftmaxDiamondWithExtraBroadcastUsage) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
  ROOT multiply = f32[127,125]{1,0} multiply(broadcast, subtract)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_P(SoftmaxRewriterTritonTest, DoesNotFuseReductionOnNonMinorAxis) {
  const std::string hlo_string = R"(
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[8,16,16]{2,1,0} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[8,16]{1,0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[8,16,16]{2,1,0} broadcast(reduce), dimensions={0,1}
  ROOT subtract = f32[8,16,16]{2,1,0} subtract(param_0, broadcast)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_P(SoftmaxRewriterTritonTest, DoesNotFuseReductionOnMultipleReductionAxes) {
  const std::string hlo_string = R"(
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[8,16,16]{2,1,0} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[8]{0} reduce(param_0, constant_neg_inf), dimensions={2,1}, to_apply=max_computation
  broadcast = f32[8,16,16]{2,1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[8,16,16]{2,1,0} subtract(param_0, broadcast)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_P(SoftmaxRewriterTritonTest, CanFuseDiamondWithUnaryElementwisePrefix) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  abs = f32[127,125]{1,0} abs(param_0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(abs, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_P(SoftmaxRewriterTritonTest,
       CanFuseDiamondWithMultipleBroadcastDimensions) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[1,3,125,125]{3,2,1,0} parameter(0)
  bitcast = f32[3,125,125]{2,1,0} bitcast(f32[1,3,125,125]{3,2,1,0} param_0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[3,125]{1,0} reduce(f32[3,125,125]{2,1,0} bitcast, f32[] constant_neg_inf), dimensions={2}, to_apply=max_computation
  broadcast = f32[1,3,125,125]{3,2,1,0} broadcast(f32[3,125]{1,0} reduce), dimensions={1,2}
  ROOT subtract = f32[1,3,125,125]{3,2,1,0} subtract(f32[1,3,125,125]{3,2,1,0} param_0, f32[1,3,125,125]{3,2,1,0} broadcast)
})";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_P(SoftmaxRewriterTritonTest,
       CanNotFuseSoftmaxDiamondWithParameterReducerIdentity) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}

ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  identity = f32[] parameter(1)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(param_0, identity), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_P(SoftmaxRewriterTritonTest,
       CanNotFuseSoftmaxDiamondWithTritonIncompatibleReducer) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  if_0 = pred[] is-finite(arg_0)
  c = f32[] convert(if_0)
  ROOT maximum = f32[] maximum(c, arg_1)
}

ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_P(SoftmaxRewriterTritonTest,
       CanFuseSoftmaxDiamondWithLastDimensionBitcastAfterReduce) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}

ENTRY main {
  param_0 = f32[3,127,125]{2,1,0} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[3,127]{1,0} reduce(param_0, constant_neg_inf), dimensions={2}, to_apply=max_computation
  bitcasted_reduce = f32[381]{0} bitcast(reduce)
  broadcast = f32[381,125]{1,0} broadcast(bitcasted_reduce), dimensions={0}
  bitcasted_broadcast = f32[3,127,125]{2,1,0} bitcast(broadcast)
  ROOT subtract = f32[3,127,125]{2,1,0} subtract(param_0, bitcasted_broadcast)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK_AND_ASSIGN(bool fused, fusion_rewriter_.Run(module.get()));
  EXPECT_TRUE(fused);
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_P(SoftmaxRewriterTritonTest,
       CanNotFuseSoftmaxDiamondWithTransposeBitcast) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}

ENTRY main {
  param_0 = f32[1,127,125]{2,1,0} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  bitcasted_param_0 = f32[127,1,125]{2,0,1} bitcast(param_0)
  reduce = f32[127,1]{0,1} reduce(bitcasted_param_0, constant_neg_inf), dimensions={2}, to_apply=max_computation
  broadcast = f32[127,1,125]{2,0,1} broadcast(reduce), dimensions={0,1}
  bitcasted_broadcast = f32[1,127,125]{2,1,0} bitcast(broadcast)
  ROOT subtract = f32[1,127,125]{2,1,0} subtract(param_0, bitcasted_broadcast)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_P(SoftmaxRewriterTritonTest,
       CanNotFuseSoftmaxDiamondWithNonFusibleBitcastBetweenReduceAndProducer) {
  const std::string hlo_string = R"(
HloModule softmax

max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}

ENTRY main {
  param_0 = f32[1,127,5,25]{3,2,1,0} parameter(0)
  bitcast_0 = f32[127,125] bitcast(param_0)
  bitcast_1 = f32[127,125] bitcast(param_0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(bitcast_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(bitcast_1, broadcast)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_P(SoftmaxRewriterTritonTest, CanFuseSoftmaxDiamondWithBitcastsOnEachUse) {
  const std::string hlo_string = R"(
HloModule softmax

max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}

ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  bitcast_0 = f32[127,125]{1,0} bitcast(param_0)
  bitcast_1 = f32[127,125]{1,0} bitcast(param_0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(bitcast_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(bitcast_1, broadcast)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_P(SoftmaxRewriterTritonTest, RewriterBailsOutOnPreAmpereCudaGpu) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = bf16[127,125]{1,0} parameter(0)
  param_0_f32 = f32[127,125]{1,0} convert(param_0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(param_0_f32, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0_f32, broadcast)
})";

  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  EXPECT_THAT(
      SoftmaxRewriterTriton(
          TestGpuDeviceInfo::RTXA6000DeviceInfo(
              se::CudaComputeCapability{se::CudaComputeCapability::kVolta, 0}),
          HloCostAnalysis::DefaultShapeSize, &alias_info_, &mlir_context_,
          /*only_fuse_if_profitable=*/false,
  GetParam())
          .Run(module.get()),
      absl_testing::StatusIs(
          tsl::error::FAILED_PRECONDITION,
          ::testing::HasSubstr("Triton support is only enabled for Ampere GPUs "
                               "(compute capability 8.0) and up, but got")));
}

TEST_P(SoftmaxRewriterTritonTest, RewriterSucceedsOnNonCudaGpu) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = bf16[127,125]{1,0} parameter(0)
  param_0_f32 = f32[127,125]{1,0} convert(param_0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(param_0_f32, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0_f32, broadcast)
})";

  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  EXPECT_TRUE(SoftmaxRewriterTriton(TestGpuDeviceInfo::AMDMI210DeviceInfo(),
                                    HloCostAnalysis::DefaultShapeSize,
                                    &alias_info_, &mlir_context_,
                                    /*only_fuse_if_profitable=*/false,
                            GetParam())
                  .Run(module.get())
                  .ok());
}

TEST_P(
    SoftmaxRewriterTritonTest,
    CanFuseIntermediateBinaryElementwiseWithinDiamondWhenBothOperandsAreTheSame) {  // NOLINT(whitespace/line_length)
  const std::string hlo_string = R"(
HloModule fusible_diamond
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  multiply =  f32[127]{0} multiply(reduce, reduce)
  broadcast = f32[127,125]{1,0} broadcast(multiply), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_P(
    SoftmaxRewriterTritonTest,
    DoesNotFuseIntermediateBinaryElementwiseWithBothSplatOperandsIntoDiamond) {
  const std::string hlo_string = R"(
HloModule nonfusible_splat
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  constant_0 = f32[] constant(0.333333343)
  splat_0 = f32[127,125]{1,0} broadcast(constant_0), dimensions={}
  constant_1 = f32[] constant(0.66666)
  splat_1 = f32[127,125]{1,0} broadcast(constant_1), dimensions={}
  param_0 = f32[127,125]{1,0} parameter(0)
  multiply_splats = f32[127,125]{1,0} multiply(splat_0, splat_1)
  multiply_splat_param = f32[127,125]{1,0} multiply(multiply_splats, param_0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(multiply_splat_param, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_P(
    SoftmaxRewriterTritonTest,
    DoesNotFuseIntermediateBinaryElementwiseWithSameSplatOperandsIntoDiamond) {
  const std::string hlo_string = R"(
HloModule nonfusible_splat_diamond
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  constant_0 = f32[] constant(0.333333343)
  splat = f32[127,125]{1,0} broadcast(constant_0), dimensions={}
  param_0 = f32[127,125]{1,0} parameter(0)
  multiply = f32[127,125]{1,0} multiply(splat, splat)
  add = f32[127,125]{1,0} add(param_0, multiply)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(add, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  SoftmaxRewriterTriton fusion_rewriter(
      device_info_, HloCostAnalysis::DefaultShapeSize, &alias_info_,
      &mlir_context_, /*only_fuse_if_profitable=*/false,
      /*use_experimental_tiling=*/GetParam());
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_P(SoftmaxRewriterTritonTest, CanFuseRMSNormDiamond) {
  const std::string hlo_string = R"(
HloModule rms_norm
add_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT add.1 = f32[] add(arg_0, arg_1)
}
ENTRY main.30 {
  param_0 = f32[10,10,10,128]{3,2,1,0} parameter(0)
  multiply_param = f32[10,10,10,128]{3,2,1,0} multiply(param_0, param_0)
  constant_0 = f32[] constant(0)
  reduce = f32[10,10,10]{2,1,0} reduce(multiply_param, constant_0), dimensions={3}, to_apply=add_computation
  constant_1 = f32[] constant(0.333333343)
  splat = f32[10,10,10]{2,1,0} broadcast(constant_1), dimensions={}
  multiply_splat = f32[10,10,10]{2,1,0} multiply(reduce, splat)
  epsilon = f32[] constant(1e-06)
  splat_epsilon = f32[10,10,10]{2,1,0} broadcast(epsilon), dimensions={}
  add = f32[10,10,10]{2,1,0} add(multiply_splat, splat_epsilon)
  rsqrt = f32[10,10,10]{2,1,0} rsqrt(add)
  broadcast = f32[10,10,10,128]{3,2,1,0} broadcast(rsqrt), dimensions={0,1,2}
  ROOT multiply = f32[10,10,10,128]{3,2,1,0} multiply(param_0, broadcast)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_P(
    SoftmaxRewriterTritonTest,
    CanFuseBinaryElementwiseWhereTheFirstOperandIsASplatConstantWithinDiamond) {
  const std::string hlo_string = R"(
HloModule fusible_diamond
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  constant = f32[] constant(0.333333343)
  broadcast_splat = f32[127]{0} broadcast(constant), dimensions={}
  multiply = f32[127]{0} multiply(broadcast_splat, reduce)
  broadcast = f32[127,125]{1,0} broadcast(multiply), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_P(SoftmaxRewriterTritonTest,
       CanFuseBinaryElementwiseOperationWhereOneOperandIsASharedSplatProducer) {
  const std::string hlo_string = R"(
HloModule nonfusible_diamond
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT max = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  constant_2 = f32[] constant(0.333333343)
  broadcast_splat = f32[127,125]{1,0} broadcast(constant_2), dimensions={}
  param_1 = f32[127,125]{1,0} parameter(1)
  multiply_splat = f32[127,125]{1,0} multiply(broadcast_splat, param_1)
  multiply = f32[127,125]{1,0} multiply(param_0, broadcast_splat)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(multiply, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
})";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
  VLOG(2) << module->ToString();
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_P(
    SoftmaxRewriterTritonTest,
    DoesNotFuseBinaryElementwiseOperationWhereFirstOperandIsASplatAndSecondOperandIsASharedSplatProducer) {  // NOLINT(whitespace/line_length)
  const std::string hlo_string = R"(
HloModule nonfusible_diamond
add_computation {
  arg_0.1 = f32[] parameter(0)
  arg_1.1 = f32[] parameter(1)
  ROOT add = f32[] add(arg_0.1, arg_1.1)
}
ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  constant_2 = f32[] constant(0.333333343)
  broadcast_splat_shared = f32[127,125]{1,0} broadcast(constant_2), dimensions={}
  param_1 = f32[127,125]{1,0} parameter(1)
  multiply_splat_shared = f32[127,125]{1,0} multiply(broadcast_splat_shared, param_1)
  constant_3 = f32[] constant(0.5)
  broadcast_splat = f32[127,125]{1,0} broadcast(constant_3), dimensions={}
  multiply_splat = f32[127,125]{1,0} multiply(broadcast_splat, broadcast_splat_shared)
  multiply = f32[127,125]{1,0} multiply(param_0, multiply_splat)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(multiply, constant_neg_inf), dimensions={1}, to_apply=add_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
})";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_P(SoftmaxRewriterTritonTest, FusionDecisionIsCapturedExplicitly) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  identity_f8 = f8e5m2[] parameter(1)
  identity = f32[] convert(identity_f8)
  reduce = f32[127]{0} reduce(param_0, identity), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  SoftmaxRewriterTriton softmax_rewriter_triton(
      device_info_, HloCostAnalysis::DefaultShapeSize, &alias_info_,
      &mlir_context_, /*only_fuse_if_profitable=*/false,
      /*use_experimental_tiling=*/GetParam());
  int unmatched = 0, matched = 0;
  for (HloInstruction* instruction :
       module->entry_computation()->MakeInstructionPostOrder()) {
    DiamondMatchingDecision decision =
        softmax_rewriter_triton.MatchesTritonCompatibleClosedReductionDiamond(
            instruction);
    if (std::holds_alternative<FusionDecision>(decision)) {
      std::string actual_decision =
          std::get<FusionDecision>(decision).Explain();
      EXPECT_THAT(
          actual_decision,
          AnyOf(
              HasSubstr("Root is not elementwise binary"),
              HasSubstr("identity is not a constant or a supported convert")));
      unmatched++;
    } else {
      matched++;
    }
  }
  EXPECT_EQ(unmatched, 6);
  EXPECT_EQ(matched, 0);
}

TEST_P(
    SoftmaxRewriterTritonTest,
    FusesBinaryElementwiseIfIntermediateDiamondOpWithBroadcastAlongReductionDimAsParameter) {  // NOLINT(whitespace/line_length)
  const std::string hlo_string = R"(
HloModule h1

add_computation {
  y = f32[] parameter(1)
  x = f32[] parameter(0)
  ROOT add = f32[] add(x, y)
}

ENTRY main {
  p0 = f32[32]{0} parameter(0)
  p1 = f32[32,16]{1,0} parameter(1)
  c = f32[] constant(0)

  r0 = f32[32]{0} reduce(p1, c), dimensions={1}, to_apply=add_computation
  b0 = f32[32,16]{1,0} broadcast(r0), dimensions={0}
  b1 = f32[32,16]{1,0} broadcast(p0), dimensions={0}
  add0 = f32[32,16]{1,0} add(b1, p1)
  ROOT add1 = f32[32,16]{1,0} add(add0, b0)
})";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
}

TEST_P(
    SoftmaxRewriterTritonTest,
    FusesBinaryElementwiseIfIntermediateDiamondOpWithBroadcastAlongBatchDimAsParameter) {  // NOLINT(whitespace/line_length)
  const std::string hlo_string = R"(
HloModule h1

add_computation {
  y = f32[] parameter(1)
  x = f32[] parameter(0)
  ROOT add = f32[] add(x, y)
}

ENTRY main {
  p0 = f32[16]{0} parameter(0)
  p1 = f32[32,16]{1,0} parameter(1)
  c = f32[] constant(0)

  r0 = f32[32]{0} reduce(p1, c), dimensions={1}, to_apply=add_computation
  b0 = f32[32,16]{1,0} broadcast(r0), dimensions={0}
  b1 = f32[32,16]{1,0} broadcast(p0), dimensions={1}
  add0 = f32[32,16]{1,0} add(b1, p1)
  ROOT add1 = f32[32,16]{1,0} add(add0, b0)
})";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
}

TEST_P(
    SoftmaxRewriterTritonTest,
    FusesBinaryElementwiseIfIntermediateDiamondOpWithMultiDimTensorBroadcastAlongBatchDimAsParameter) {  // NOLINT(whitespace/line_length)
  const std::string hlo_string = R"(
HloModule h1

add_computation {
  y = f32[] parameter(1)
  x = f32[] parameter(0)
  ROOT add = f32[] add(x, y)
}

ENTRY main {
  p0 = f32[32,16]{1,0} parameter(0)
  p1 = f32[64,32,16]{2,1,0} parameter(1)
  c = f32[] constant(0)

  r0 = f32[64,32]{1,0} reduce(p1, c), dimensions={2}, to_apply=add_computation
  b0 = f32[64,32,16]{2,1,0} broadcast(r0), dimensions={0,1}
  b1 = f32[64,32,16]{2,1,0} broadcast(p0), dimensions={1,2}
  add0 = f32[64,32,16]{2,1,0} add(b1, p1)
  ROOT add1 = f32[64,32,16]{2,1,0} add(add0, b0)
})";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
}

TEST_P(
    SoftmaxRewriterTritonTest,
    FusesBinaryElementwiseIfIntermediateDiamondOpWithZeroDimTensorBroadcastAsParameter) {  // NOLINT(whitespace/line_length)
  const std::string hlo_string = R"(
HloModule h1

add_computation {
  y = f32[] parameter(1)
  x = f32[] parameter(0)
  ROOT add = f32[] add(x, y)
}

ENTRY main {
  parameter_0 = f32[] parameter(0)
  parameter_1 = f32[64,32,16]{2,1,0} parameter(1)
  c = f32[] constant(0)

  reduce_0 = f32[64,32]{1,0} reduce(parameter_1, c), dimensions={2}, to_apply=add_computation
  broadcast_0 = f32[64,32,16]{2,1,0} broadcast(reduce_0), dimensions={0,1}
  broadcast_1 = f32[64,32,16]{2,1,0} broadcast(parameter_0), dimensions={}
  add_0 = f32[64,32,16]{2,1,0} add(broadcast_1, parameter_1)
  ROOT add1 = f32[64,32,16]{2,1,0} add(add_0, broadcast_0)
})";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
}

TEST_P(
    SoftmaxRewriterTritonTest,
    FusesBinaryElementwiseIfIntermediateDiamondOpIsBroadcastOf1DParameterAlongNonReductionDimensions) {  // NOLINT(whitespace/line_length)
  const std::string hlo_string = R"(
HloModule h1

add_computation {
  y = f32[] parameter(1)
  x = f32[] parameter(0)
  ROOT add = f32[] add(x, y)
}

ENTRY main {
  parameter_0 = f32[16] parameter(0)
  parameter_1 = f32[64,32,16]{2,1,0} parameter(1)
  c = f32[] constant(0)

  reduce_0 = f32[64,32]{1,0} reduce(parameter_1, c), dimensions={2}, to_apply=add_computation
  broadcast_0 = f32[64,32,16]{2,1,0} broadcast(reduce_0), dimensions={0,1}
  broadcast_1 = f32[64,32,16]{2,1,0} broadcast(parameter_0), dimensions={2}
  add_0 = f32[64,32,16]{2,1,0} add(broadcast_1, parameter_1)
  ROOT add1 = f32[64,32,16]{2,1,0} add(add_0, broadcast_0)
})";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
}

TEST_P(SoftmaxRewriterTritonTest,
       FusesBinaryElementwiseIfIntermediateDiamondOpIsBroadcastOfParameter) {
  const std::string hlo_string = R"(
HloModule h1

add_computation {
  y = f32[] parameter(1)
  x = f32[] parameter(0)
  ROOT add = f32[] add(x, y)
}

ENTRY main {
  parameter_0 = f32[64] parameter(0)
  parameter_1 = f32[64,32,16]{2,1,0} parameter(1)
  c = f32[] constant(0)

  reduce_0 = f32[64,32]{1,0} reduce(parameter_1, c), dimensions={2}, to_apply=add_computation
  broadcast_0 = f32[64,32,16]{2,1,0} broadcast(reduce_0), dimensions={0,1}
  broadcast_1 = f32[64,32,16]{2,1,0} broadcast(parameter_0), dimensions={0}
  add_0 = f32[64,32,16]{2,1,0} add(broadcast_1, parameter_1)
  ROOT add1 = f32[64,32,16]{2,1,0} add(add_0, broadcast_0)
})";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
}

TEST_P(
    SoftmaxRewriterTritonTest,
    FusesBinaryElementwiseIfIntermediateDiamondOpWithMultipleDimensionsAsParameter) {  // NOLINT(whitespace/line_length)
  const std::string hlo_string = R"(
HloModule h1

add_computation {
  y = f32[] parameter(1)
  x = f32[] parameter(0)
  ROOT add = f32[] add(x, y)
}

ENTRY main {
  p0 = f32[32,16]{1,0} parameter(0)
  p1 = f32[128,64,32,16]{3,2,1,0} parameter(1)
  c = f32[] constant(0)

  r0 = f32[128,64,32]{2,1,0} reduce(p1, c), dimensions={3}, to_apply=add_computation
  b0 = f32[128,64,32,16]{3,2,1,0} broadcast(r0), dimensions={0,1,2}
  b1 = f32[128,64,32,16]{3,2,1,0} broadcast(p0), dimensions={2,3}
  add0 = f32[128,64,32,16]{3,2,1,0} add(b1, p1)
  ROOT add1 = f32[128,64,32,16]{3,2,1,0} add(add0, b0)
})";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
}

// Triton has a requirement that any tile in the program should not have more
// than 1048576 elements.
TEST_P(SoftmaxRewriterTritonTest, DoesNotFuseIfResultingFusionCannotBeTiled) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[8,2097152] parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[8]{0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[8,2097152] broadcast(reduce), dimensions={0}
  ROOT subtract = f32[8,2097152] subtract(param_0, broadcast)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_P(SoftmaxRewriterTritonTest, DoesNotFuseNormalizationWithVeryLongRows) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[8,262144] parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[8]{0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[8,262144] broadcast(reduce), dimensions={0}
  ROOT subtract = f32[8,262144] subtract(param_0, broadcast)
})";

  {
    // Verify that SoftmaxRewriterTriton without Cost Model will not fuse the
    // normalization diamond, because the row size is too large to fit in
    // registers.
    SoftmaxRewriterTriton fusion_rewriter_without_cost_model{
        device_info_,
        HloCostAnalysis::DefaultShapeSize,
        &alias_info_,
        &mlir_context_,
        /*only_fuse_if_profitable=*/false,
GetParam()};

    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
    EXPECT_THAT(fusion_rewriter_without_cost_model.Run(module.get()),
                IsOkAndHolds(false));
  }

  {
    // SoftmaxRewriterTriton with Cost Model will discard the normalization
    // diamond, because row size is too large.
    SoftmaxRewriterTriton fusion_rewriter_with_cost_model{
        device_info_,
        HloCostAnalysis::DefaultShapeSize,
        &alias_info_,
        &mlir_context_,
        /*only_fuse_if_profitable=*/true,
GetParam()};

    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
    EXPECT_THAT(fusion_rewriter_with_cost_model.Run(module.get()),
                IsOkAndHolds(false));
  }
}

TEST_P(SoftmaxRewriterTritonTest, DoesNotCrashOnScalarBroadcast) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  param_1 = f32[] parameter(1)
  broadcast_from_scalar = f32[127] broadcast(param_1), dimensions={}
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  add = f32[127]{0} add(broadcast_from_scalar, reduce)
  broadcast = f32[127,125]{1,0} broadcast(add), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
})";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Fusion(m::Parameter(), m::Parameter())
                             .WithPredicate(HasBlockLevelFusionConfig)));
}

class NormRewriterTritonTest : public HloHardwareIndependentTestBase {
 protected:
  NormRewriterTritonTest() { RegisterSymbolicExprStorage(&mlir_context_); }
  se::DeviceDescription device_info_{TestGpuDeviceInfo::RTXA6000DeviceInfo()};
  mlir::MLIRContext mlir_context_;
  GpuAliasInfo alias_info_{device_info_};
  SoftmaxRewriterTriton norm_rewriter_{
      device_info_,
      HloCostAnalysis::DefaultShapeSize,
      &alias_info_,
      &mlir_context_,
      /*only_fuse_if_profitable=*/false,
      /*use_experimental_tiling=*/false,
      /*enable_norm_rewriter=*/true,
      /*enable_softmax_rewriter=*/false};
};

TEST_F(NormRewriterTritonTest, FusesLayerNormDiamond) {
  const std::string hlo_string = R"(
HloModule layer_norm
add_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT add = f32[] add(arg_0, arg_1)
}
ENTRY main {
  x = bf16[8,512]{1,0} parameter(0)
  gamma = bf16[512]{0} parameter(1)
  beta = bf16[512]{0} parameter(2)
  xf = f32[8,512]{1,0} convert(x)
  zero = f32[] constant(0)
  r0 = f32[] constant(0.001953125)
  r0b = f32[8]{0} broadcast(r0), dimensions={}
  mean_sum = f32[8]{0} reduce(xf, zero), dimensions={1}, to_apply=add_computation
  mean = f32[8]{0} multiply(mean_sum, r0b)
  mean_bf = bf16[8]{0} convert(mean)
  mean_bc_bf = bf16[8,512]{1,0} broadcast(mean_bf), dimensions={0}
  centred_bf = bf16[8,512]{1,0} subtract(x, mean_bc_bf)
  centred = f32[8,512]{1,0} convert(centred_bf)
  mean_bc = f32[8,512]{1,0} broadcast(mean), dimensions={0}
  dev = f32[8,512]{1,0} subtract(xf, mean_bc)
  sq = f32[8,512]{1,0} multiply(dev, dev)
  var_sum = f32[8]{0} reduce(sq, zero), dimensions={1}, to_apply=add_computation
  var = f32[8]{0} multiply(var_sum, r0b)
  eps = f32[] constant(1e-5)
  eps_b = f32[8]{0} broadcast(eps), dimensions={}
  var_eps = f32[8]{0} add(var, eps_b)
  rstd = f32[8]{0} rsqrt(var_eps)
  rstd_bf = bf16[8]{0} convert(rstd)
  rstd_bc_bf = bf16[8,512]{1,0} broadcast(rstd_bf), dimensions={0}
  rstd_bc = f32[8,512]{1,0} convert(rstd_bc_bf)
  normed = f32[8,512]{1,0} multiply(centred, rstd_bc)
  gamma_f = f32[512]{0} convert(gamma)
  gamma_bc = f32[8,512]{1,0} broadcast(gamma_f), dimensions={1}
  scaled = f32[8,512]{1,0} multiply(normed, gamma_bc)
  beta_f = f32[512]{0} convert(beta)
  beta_bc = f32[8,512]{1,0} broadcast(beta_f), dimensions={1}
  shifted = f32[8,512]{1,0} add(scaled, beta_bc)
  ROOT out = bf16[8,512]{1,0} convert(shifted)
})";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(norm_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Convert(
          m::Fusion(m::Parameter(), m::Parameter(), m::Parameter())
              .WithPredicate(HasBlockLevelFusionConfig))));
}

TEST_F(NormRewriterTritonTest, FusesLayerNormDiamondWithDegenerateDim) {
  const std::string hlo_string = R"(
HloModule layer_norm_degen
add_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT add = f32[] add(arg_0, arg_1)
}
ENTRY main {
  x = bf16[1,8,512]{2,1,0} parameter(0)
  gamma = bf16[512]{0} parameter(1)
  beta = bf16[512]{0} parameter(2)
  xf = f32[1,8,512]{2,1,0} convert(x)
  xf2d = f32[8,512]{1,0} bitcast(xf)
  zero = f32[] constant(0)
  r0 = f32[] constant(0.001953125)
  r0b = f32[8]{0} broadcast(r0), dimensions={}
  mean_sum = f32[8]{0} reduce(xf2d, zero), dimensions={1}, to_apply=add_computation
  mean = f32[8]{0} multiply(mean_sum, r0b)
  mean_bf = bf16[8]{0} convert(mean)
  mean_bf_2d = bf16[1,8]{1,0} bitcast(mean_bf)
  mean_bc_bf = bf16[1,8,512]{2,1,0} broadcast(mean_bf_2d), dimensions={0,1}
  centred_bf = bf16[1,8,512]{2,1,0} subtract(x, mean_bc_bf)
  centred = f32[1,8,512]{2,1,0} convert(centred_bf)
  mean_2d = f32[1,8]{1,0} bitcast(mean)
  mean_bc = f32[1,8,512]{2,1,0} broadcast(mean_2d), dimensions={0,1}
  dev = f32[1,8,512]{2,1,0} subtract(xf, mean_bc)
  sq = f32[1,8,512]{2,1,0} multiply(dev, dev)
  sq2d = f32[8,512]{1,0} bitcast(sq)
  var_sum = f32[8]{0} reduce(sq2d, zero), dimensions={1}, to_apply=add_computation
  var = f32[8]{0} multiply(var_sum, r0b)
  eps = f32[] constant(1e-5)
  eps_b = f32[8]{0} broadcast(eps), dimensions={}
  var_eps = f32[8]{0} add(var, eps_b)
  rstd = f32[8]{0} rsqrt(var_eps)
  rstd_bf = bf16[8]{0} convert(rstd)
  rstd_bf_2d = bf16[1,8]{1,0} bitcast(rstd_bf)
  rstd_bc_bf = bf16[1,8,512]{2,1,0} broadcast(rstd_bf_2d), dimensions={0,1}
  rstd_bc = f32[1,8,512]{2,1,0} convert(rstd_bc_bf)
  normed = f32[1,8,512]{2,1,0} multiply(centred, rstd_bc)
  gamma_f = f32[512]{0} convert(gamma)
  gamma_bc = f32[1,8,512]{2,1,0} broadcast(gamma_f), dimensions={2}
  scaled = f32[1,8,512]{2,1,0} multiply(normed, gamma_bc)
  beta_f = f32[512]{0} convert(beta)
  beta_bc = f32[1,8,512]{2,1,0} broadcast(beta_f), dimensions={2}
  shifted = f32[1,8,512]{2,1,0} add(scaled, beta_bc)
  ROOT out = bf16[1,8,512]{2,1,0} convert(shifted)
})";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(norm_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Convert(
          m::Fusion(m::Parameter(), m::Parameter(), m::Parameter())
              .WithPredicate(HasBlockLevelFusionConfig))));
}

TEST_F(NormRewriterTritonTest, DoesNotFuseRmsNorm) {
  const std::string hlo_string = R"(
HloModule rms_norm
add_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT add = f32[] add(arg_0, arg_1)
}
ENTRY main {
  x = bf16[8,512]{1,0} parameter(0)
  gamma = bf16[512]{0} parameter(1)
  xf = f32[8,512]{1,0} convert(x)
  zero = f32[] constant(0)
  r0 = f32[] constant(0.001953125)
  r0b = f32[8]{0} broadcast(r0), dimensions={}
  sq = f32[8,512]{1,0} multiply(xf, xf)
  var_sum = f32[8]{0} reduce(sq, zero), dimensions={1}, to_apply=add_computation
  var = f32[8]{0} multiply(var_sum, r0b)
  eps = f32[] constant(1e-6)
  eps_b = f32[8]{0} broadcast(eps), dimensions={}
  var_eps = f32[8]{0} add(var, eps_b)
  rstd = f32[8]{0} rsqrt(var_eps)
  rstd_bc = f32[8,512]{1,0} broadcast(rstd), dimensions={0}
  normed = f32[8,512]{1,0} multiply(xf, rstd_bc)
  gamma_f = f32[512]{0} convert(gamma)
  gamma_bc = f32[8,512]{1,0} broadcast(gamma_f), dimensions={1}
  scaled = f32[8,512]{1,0} multiply(normed, gamma_bc)
  ROOT out = bf16[8,512]{1,0} convert(scaled)
})";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(norm_rewriter_.Run(module.get()), IsOkAndHolds(false));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
}

TEST_P(SoftmaxRewriterTritonTest, PreservesDivisionByBroadcastExpSum) {
  const std::string hlo_string = R"(
HloModule exp_normalization
add_comp {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT s = f32[] add(a, b)
}
ENTRY main {
  p = f32[64,128]{1,0} parameter(0)
  exp = f32[64,128]{1,0} exponential(p)
  zero = f32[] constant(0)
  rsum = f32[64]{0} reduce(exp, zero), dimensions={1}, to_apply=add_comp
  bsum = f32[64,128]{1,0} broadcast(rsum), dimensions={0}
  ROOT div = f32[64,128]{1,0} divide(exp, bsum)
})";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
  HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kFusion);
  const HloInstruction* quotient = root->fused_expression_root();
  EXPECT_THAT(quotient,
              GmockMatch(m::Divide(m::Op(), m::Broadcast(m::Reduce()))));
}

TEST_F(NormRewriterTritonTest, RewritesHalfSwapRopeConcatAfterNormFusion) {
  const std::string hlo_string = R"(
HloModule rmsnorm_rope
add_comp {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT s = f32[] add(a, b)
}
ENTRY main {
  q = f32[32,128]{1,0} parameter(0)
  sq = f32[32,128]{1,0} multiply(q, q)
  zero = f32[] constant(0)
  rsum = f32[32]{0} reduce(sq, zero), dimensions={1}, to_apply=add_comp
  inv_n = f32[] constant(0.0078125)
  inv_nb = f32[32]{0} broadcast(inv_n), dimensions={}
  mean = f32[32]{0} multiply(rsum, inv_nb)
  eps = f32[] constant(1e-6)
  epsb = f32[32]{0} broadcast(eps), dimensions={}
  var = f32[32]{0} add(mean, epsb)
  rstd = f32[32]{0} rsqrt(var)
  rstdb = f32[32,128]{1,0} broadcast(rstd), dimensions={0}
  norm = f32[32,128]{1,0} multiply(q, rstdb)
  s_hi = f32[32,64]{1,0} slice(norm), slice={[0:32], [64:128]}
  neg_hi = f32[32,64]{1,0} negate(s_hi)
  s_lo = f32[32,64]{1,0} slice(norm), slice={[0:32], [0:64]}
  ROOT rot = f32[32,128]{1,0} concatenate(neg_hi, s_lo), dimensions={1}
})";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(norm_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
  bool has_reverse = false;
  bool has_concat = false;
  for (const HloInstruction* instr : module->entry_computation()->instructions()) {
    if (instr->opcode() == HloOpcode::kReverse) has_reverse = true;
    if (instr->opcode() == HloOpcode::kConcatenate) has_concat = true;
  }
  EXPECT_TRUE(has_reverse);
  EXPECT_FALSE(has_concat);
}

TEST_F(NormRewriterTritonTest, KeepsPartialHalfSwapSlicesAfterNormFusion) {
  const char* hlo = R"(
HloModule partial_half_swap
add_comp {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT s = f32[] add(a, b)
}
ENTRY main {
  q = f32[32,128]{1,0} parameter(0)
  sq = f32[32,128]{1,0} multiply(q, q)
  zero = f32[] constant(0)
  rsum = f32[32]{0} reduce(sq, zero), dimensions={1}, to_apply=add_comp
  inv_n = f32[] constant(0.0078125)
  inv_nb = f32[32]{0} broadcast(inv_n), dimensions={}
  mean = f32[32]{0} multiply(rsum, inv_nb)
  eps = f32[] constant(1e-6)
  epsb = f32[32]{0} broadcast(eps), dimensions={}
  var = f32[32]{0} add(mean, epsb)
  rstd = f32[32]{0} rsqrt(var)
  rstdb = f32[32,128]{1,0} broadcast(rstd), dimensions={0}
  norm = f32[32,128]{1,0} multiply(q, rstdb)
  mid = f32[32,32]{1,0} slice(norm), slice={[0:32], [32:64]}
  neg_mid = f32[32,32]{1,0} negate(mid)
  lo = f32[32,32]{1,0} slice(norm), slice={[0:32], [0:32]}
  ROOT rot = f32[32,64]{1,0} concatenate(neg_mid, lo), dimensions={1}
})";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  EXPECT_THAT(norm_rewriter_.Run(module.get()), IsOkAndHolds(false));
  ASSERT_OK(verifier().Run(module.get()).status());
  EXPECT_EQ(module->entry_computation()->root_instruction()->opcode(),
            HloOpcode::kConcatenate);
}

TEST_F(NormRewriterTritonTest, RewritesPerHeadRopeConcatAfterNormFusion) {
  const std::string hlo_string = R"(
HloModule perhead_rope
add_comp {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT s = f32[] add(a, b)
}
ENTRY main {
  q = f32[32,128]{1,0} parameter(0)
  c = f32[32,64]{1,0} parameter(1)
  s = f32[32,64]{1,0} parameter(2)
  sq = f32[32,128]{1,0} multiply(q, q)
  zero = f32[] constant(0)
  rsum = f32[32]{0} reduce(sq, zero), dimensions={1}, to_apply=add_comp
  inv_n = f32[] constant(0.0078125)
  inv_nb = f32[32]{0} broadcast(inv_n), dimensions={}
  mean = f32[32]{0} multiply(rsum, inv_nb)
  eps = f32[] constant(1e-6)
  epsb = f32[32]{0} broadcast(eps), dimensions={}
  var = f32[32]{0} add(mean, epsb)
  rstd = f32[32]{0} rsqrt(var)
  rstdb = f32[32,128]{1,0} broadcast(rstd), dimensions={0}
  norm = f32[32,128]{1,0} multiply(q, rstdb)
  x1 = f32[32,64]{1,0} slice(norm), slice={[0:32], [0:64]}
  x2 = f32[32,64]{1,0} slice(norm), slice={[0:32], [64:128]}
  p0 = f32[32,64]{1,0} subtract(multiply(x1, c), multiply(x2, s))
  p1 = f32[32,64]{1,0} add(multiply(x2, c), multiply(x1, s))
  ROOT out = f32[32,128]{1,0} concatenate(p0, p1), dimensions={1}
})";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(norm_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
  bool has_reverse = false;
  bool has_concat = false;
  for (const HloInstruction* instr : module->entry_computation()->instructions()) {
    if (instr->opcode() == HloOpcode::kReverse) has_reverse = true;
    if (instr->opcode() == HloOpcode::kConcatenate) has_concat = true;
  }
  EXPECT_TRUE(has_reverse);
  EXPECT_FALSE(has_concat);
}

TEST_F(NormRewriterTritonTest, PreservesRopeHalfSwapRounding) {
  const char* hlo = R"(
HloModule half_swap_rounding
add_comp {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT s = f32[] add(a, b)
}
ENTRY main {
  input = f32[8,4,2]{2,1,0} parameter(0)
  zero = f32[] constant(0)
  x = f32[8,4]{1,0} reduce(input, zero), dimensions={2}, to_apply=add_comp
  rounded = bf16[8,4]{1,0} convert(x)
  wide = f32[8,4]{1,0} convert(rounded)
  lo = f32[8,2]{1,0} slice(x), slice={[0:8], [0:2]}
  hi = f32[8,2]{1,0} slice(x), slice={[0:8], [2:4]}
  pre_rounded_hi = f32[8,2]{1,0} slice(wide), slice={[0:8], [2:4]}
  pre_rounded = f32[8,4]{1,0} concatenate(pre_rounded_hi, lo), dimensions={1}
  hi_bf16 = bf16[8,2]{1,0} convert(hi)
  hi_f32 = f32[8,2]{1,0} convert(hi_bf16)
  post_rounded = f32[8,4]{1,0} concatenate(hi_f32, lo), dimensions={1}
  lo_bf16 = bf16[8,2]{1,0} slice(rounded), slice={[0:8], [0:2]}
  high_bf16 = bf16[8,2]{1,0} slice(rounded), slice={[0:8], [2:4]}
  high_f32 = f32[8,2]{1,0} convert(high_bf16)
  neg = f32[8,2]{1,0} negate(high_f32)
  neg_bf16 = bf16[8,2]{1,0} convert(neg)
  normalized_negate = bf16[8,4]{1,0} concatenate(neg_bf16, lo_bf16), dimensions={1}
  ROOT out = (f32[8,4]{1,0}, f32[8,4]{1,0}, bf16[8,4]{1,0}) tuple(pre_rounded, post_rounded, normalized_negate)
})";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  EXPECT_THAT(norm_rewriter_.Run(module.get()), IsOkAndHolds(true));
  ASSERT_OK(verifier().Run(module.get()).status());
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kConcatenate);
  EXPECT_EQ(root->operand(1)->opcode(), HloOpcode::kConcatenate);
  EXPECT_THAT(root->operand(2),
              GmockMatch(m::Reshape(m::Select(
                  m::Broadcast(m::Constant()),
                  m::Convert(m::Negate(m::Convert(m::Reverse()))),
                  m::Reverse()))));
}

TEST_F(NormRewriterTritonTest, PreservesPerHeadRopeRounding) {
  const char* hlo = R"(
HloModule perhead_rounding
add_comp {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT s = f32[] add(a, b)
}
ENTRY main {
  input = f32[8,4,2]{2,1,0} parameter(0)
  c = f32[8,2]{1,0} parameter(1)
  s = f32[8,2]{1,0} parameter(2)
  zero = f32[] constant(0)
  x = f32[8,4]{1,0} reduce(input, zero), dimensions={2}, to_apply=add_comp
  x1 = f32[8,2]{1,0} slice(x), slice={[0:8], [0:2]}
  x2 = f32[8,2]{1,0} slice(x), slice={[0:8], [2:4]}
  c_bf16 = bf16[8,2]{1,0} convert(c)
  c_f32 = f32[8,2]{1,0} convert(c_bf16)
  p0 = f32[8,2]{1,0} subtract(multiply(x1, c), multiply(x2, s))
  p1 = f32[8,2]{1,0} add(multiply(x2, c), multiply(x1, s))
  p1_diff_c = f32[8,2]{1,0} add(multiply(x2, c_f32), multiply(x1, s))
  p0_bf16 = bf16[8,2]{1,0} convert(p0)
  p1_bf16 = bf16[8,2]{1,0} convert(p1)
  p0_rounded = f32[8,2]{1,0} convert(p0_bf16)
  p1_rounded = f32[8,2]{1,0} convert(p1_bf16)
  mixed_c = f32[8,4]{1,0} concatenate(p0, p1_diff_c), dimensions={1}
  mixed_result = f32[8,4]{1,0} concatenate(p0, p1_rounded), dimensions={1}
  same_result = f32[8,4]{1,0} concatenate(p0_rounded, p1_rounded), dimensions={1}
  ROOT out = (f32[8,4]{1,0}, f32[8,4]{1,0}, f32[8,4]{1,0}) tuple(mixed_c, mixed_result, same_result)
})";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  EXPECT_THAT(norm_rewriter_.Run(module.get()), IsOkAndHolds(true));
  ASSERT_OK(verifier().Run(module.get()).status());
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kConcatenate);
  EXPECT_EQ(root->operand(1)->opcode(), HloOpcode::kConcatenate);
  EXPECT_THAT(root->operand(2),
              GmockMatch(m::Convert(m::Convert(m::Reshape(m::Add())))));
  EXPECT_EQ(root->operand(2)->operand(0)->shape().element_type(), BF16);
}

INSTANTIATE_TEST_SUITE_P(SoftmaxRewriterTritonTestSuite,
                         SoftmaxRewriterTritonTest, ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                           return info.param ? "ExperimentalTiling"
                                             : "SymbolicTiling";
                         });

}  // anonymous namespace
}  // namespace gpu
}  // namespace xla
