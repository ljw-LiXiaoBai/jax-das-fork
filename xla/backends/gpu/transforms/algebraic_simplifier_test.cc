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

#include "xla/backends/gpu/transforms/algebraic_simplifier.h"

#include <cstdint>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/evaluator/hlo_evaluator.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/pattern_matcher_gmock.h"
#include "xla/hlo/transforms/simplifiers/algebraic_simplifier.h"
#include "xla/hlo/transforms/simplifiers/float_normalization.h"
#include "xla/hlo/transforms/simplifiers/simplify_fp_conversions.h"
#include "xla/literal_util.h"
#include "xla/service/float_support.h"
#include "xla/service/hlo_verifier.h"
#include "xla/service/pattern_matcher.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tsl/platform/status_matchers.h"
#include "xla/tsl/platform/statusor.h"

namespace xla::gpu {
namespace {

namespace m = ::xla::match;

class GpuAlgebraicSimplifierTest : public HloHardwareIndependentTestBase {
 public:
  se::CudaComputeCapability Ampere() {
    return se::CudaComputeCapability::Ampere();
  }
  se::CudaComputeCapability Hopper() {
    return se::CudaComputeCapability::Hopper();
  }
};

TEST_F(GpuAlgebraicSimplifierTest, DirectDepthwiseAfterLayoutAssignment) {
  constexpr absl::string_view hlo = R"(
HloModule depthwise
ENTRY main {
  image = TYPE[BATCH,64,56,56]{3,2,1,0} parameter(0)
  filter = TYPE[64,1,3,3]{3,2,1,0} parameter(1)
  conv = (TYPE[BATCH,64,OUT,OUT]{3,2,1,0}, u8[0]{0}) custom-call(image, filter),
    window={size=3x3 WINDOW}, dim_labels=bf01_oi01->bf01, feature_group_count=64,
    custom_call_target="__cudnn$convForward",
    backend_config={"cudnn_conv_backend_config":{"conv_result_scale":1}}
  ROOT result = TYPE[BATCH,64,OUT,OUT]{3,2,1,0} get-tuple-element(conv), index=0
})";
  struct {
    const char* gfx;
    absl::string_view type, batch, width, window;
    bool layout_sensitive, force_nchw, direct;
  } cases[] = {
      {"gfx936", "bf16", "16", "56", "pad=1_1x1_1", true, false, true},
      {"gfx936", "f16", "16", "56", "pad=1_1x1_1", true, false, true},
      {"gfx936", "f32", "16", "56", "pad=1_1x1_1", true, false, false},
      {"gfx936", "f16", "8", "56", "pad=1_1x1_1", true, false, false},
      {"gfx936", "f16", "16", "28", "stride=2x2 pad=1_1x1_1", true, false,
       false},
      {"gfx936", "f16", "16", "56", "pad=1_1x1_1", false, false, false},
      {"gfx936", "f16", "16", "56", "pad=1_1x1_1", true, true, false},
      {"gfx938", "f16", "16", "56", "pad=1_1x1_1", true, false, false},
  };
  for (const auto& test : cases) {
    SCOPED_TRACE(test.type);
    SCOPED_TRACE(test.batch);
    SCOPED_TRACE(test.window);
    SCOPED_TRACE(test.gfx);
    SCOPED_TRACE(test.layout_sensitive);
    SCOPED_TRACE(test.force_nchw);
    auto parsed = ParseAndReturnVerifiedModule(
        absl::StrReplaceAll(hlo, {{"TYPE", test.type},
                                  {"BATCH", test.batch},
                                  {"OUT", test.width},
                                  {"WINDOW", test.window}}));
    ASSERT_THAT(parsed.status(), absl_testing::IsOk());
    auto module = std::move(parsed).value();
    module->mutable_config()
        .mutable_debug_options()
        .set_xla_gpu_force_conv_nchw(test.force_nchw);
    AlgebraicSimplifierOptions options;
    options.set_is_layout_sensitive(test.layout_sensitive);
    auto capability =
        se::GpuComputeCapability{se::RocmComputeCapability{test.gfx}};
    ASSERT_THAT(
        GpuAlgebraicSimplifier(options, capability).Run(module.get()).status(),
        absl_testing::IsOk());
    EXPECT_THAT(verifier().Run(module.get()).status(), absl_testing::IsOk());
    const HloInstruction* result =
        module->entry_computation()->root_instruction();
    if (!test.direct) {
      EXPECT_THAT(result, GmockMatch(m::GetTupleElement(m::CustomCall(), 0)));
      continue;
    }
    ASSERT_TRUE(result->IsLoopFusion());
    EXPECT_EQ(result->fused_expression_root()->opcode(), HloOpcode::kConvert);
    int products = 0;
    for (const HloInstruction* op :
         result->fused_instructions_computation()->instructions()) {
      EXPECT_TRUE(op->shape().has_layout()) << op->ToString();
      products += op->opcode() == HloOpcode::kMultiply;
    }
    EXPECT_EQ(products, 9);
    for (const HloInstruction* op :
         module->entry_computation()->instructions()) {
      EXPECT_NE(op->opcode(), HloOpcode::kCustomCall);
    }
  }
}

constexpr absl::string_view kBoundedS8RoundTrip = R"(
HloModule bounded_round_trip
ENTRY main {
  x = f32[64]{0} parameter(0)
  rounded = f32[64]{0} round-nearest-even(x)
  lo = f32[] constant(-127)
  hi = f32[] constant(127)
  lower = f32[64]{0} broadcast(lo), dimensions={}
  upper = f32[64]{0} broadcast(hi), dimensions={}
  clamped = f32[64]{0} clamp(lower, rounded, upper)
  q = s8[64]{0} convert(clamped)
  ROOT deq = f32[64]{0} convert(q)
})";

TEST_F(GpuAlgebraicSimplifierTest, FoldsBoundedS8RoundTripOnGfx936) {
  auto parsed = ParseAndReturnVerifiedModule(kBoundedS8RoundTrip);
  ASSERT_THAT(parsed.status(), absl_testing::IsOk());
  auto module = std::move(parsed).value();
  AlgebraicSimplifierOptions options;
  options.set_is_layout_sensitive(true);
  const se::GpuComputeCapability gfx936(se::RocmComputeCapability{"gfx936"});
  EXPECT_THAT(GpuAlgebraicSimplifier(options, gfx936).Run(module.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(verifier().Run(module.get()).status(), absl_testing::IsOk());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Select(m::Compare(m::Abs(m::Clamp()), m::Broadcast()),
                           m::Clamp(), m::Broadcast())));
}

TEST_F(GpuAlgebraicSimplifierTest,
       FoldsGeneralizedBoundedS8RoundTripOnGfx936) {
  AlgebraicSimplifierOptions options;
  options.set_is_layout_sensitive(true);
  const se::GpuComputeCapability gfx936(se::RocmComputeCapability{"gfx936"});
  const se::GpuComputeCapability gfx938(se::RocmComputeCapability{"gfx938"});

  {
    const std::string asym = absl::StrReplaceAll(
        kBoundedS8RoundTrip, {{"constant(-127)", "constant(-128)"}});
    TF_ASSERT_OK_AND_ASSIGN(auto m936, ParseAndReturnVerifiedModule(asym));
    EXPECT_THAT(GpuAlgebraicSimplifier(options, gfx936).Run(m936.get()),
                absl_testing::IsOkAndHolds(true));
    EXPECT_THAT(verifier().Run(m936.get()).status(), absl_testing::IsOk());
    EXPECT_THAT(
        m936->entry_computation()->root_instruction(),
        GmockMatch(m::Select(m::Compare(m::Abs(m::Clamp()), m::Broadcast()),
                             m::Clamp(), m::Broadcast())));

    TF_ASSERT_OK_AND_ASSIGN(auto m938, ParseAndReturnVerifiedModule(asym));
    EXPECT_THAT(GpuAlgebraicSimplifier(options, gfx938).Run(m938.get()),
                absl_testing::IsOkAndHolds(false));
  }

  {
    constexpr absl::string_view kMaxMin = R"(
HloModule bounded_max_min
ENTRY main {
  x = f32[64]{0} parameter(0)
  rounded = f32[64]{0} round-nearest-even(x)
  lo = f32[] constant(-128)
  hi = f32[] constant(127)
  lower = f32[64]{0} broadcast(lo), dimensions={}
  upper = f32[64]{0} broadcast(hi), dimensions={}
  hi_clamped = f32[64]{0} minimum(rounded, upper)
  clamped = f32[64]{0} maximum(lower, hi_clamped)
  q = s8[64]{0} convert(clamped)
  ROOT deq = f32[64]{0} convert(q)
})";
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kMaxMin));
    EXPECT_THAT(GpuAlgebraicSimplifier(options, gfx936).Run(module.get()),
                absl_testing::IsOkAndHolds(true));
    EXPECT_THAT(verifier().Run(module.get()).status(), absl_testing::IsOk());
    EXPECT_THAT(
        module->entry_computation()->root_instruction(),
        GmockMatch(m::Select(m::Compare(m::Abs(m::Clamp()), m::Broadcast()),
                             m::Clamp(), m::Broadcast())));
  }

  {
    const std::string bad = absl::StrReplaceAll(
        kBoundedS8RoundTrip, {{"constant(-127)", "constant(-129)"}});
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(bad));
    EXPECT_THAT(GpuAlgebraicSimplifier(options, gfx936).Run(module.get()),
                absl_testing::IsOkAndHolds(false));
  }
}

TEST_F(GpuAlgebraicSimplifierTest,
       KeepsAsymmetricBoundsOutOfBf16GridAndF16ReciprocalHoist) {
  AlgebraicSimplifierOptions options;
  options.set_is_layout_sensitive(true);
  const se::GpuComputeCapability gfx936(se::RocmComputeCapability{"gfx936"});

  {
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule bf16_asym
ENTRY main {
  x = bf16[8192,2048]{1,0} parameter(0)
  scale = bf16[8192]{0} parameter(1)
  values = f32[8192,2048]{1,0} convert(x)
  scale_f32 = f32[8192]{0} convert(scale)
  scale_rows = f32[8192,2048]{1,0} broadcast(scale_f32), dimensions={0}
  quotient = f32[8192,2048]{1,0} divide(values, scale_rows)
  rounded = f32[8192,2048]{1,0} round-nearest-even(quotient)
  lo = bf16[] constant(-128)
  hi = bf16[] constant(127)
  lo_f32 = f32[] convert(lo)
  hi_f32 = f32[] convert(hi)
  lower = f32[8192,2048]{1,0} broadcast(lo_f32), dimensions={}
  upper = f32[8192,2048]{1,0} broadcast(hi_f32), dimensions={}
  clamp = f32[8192,2048]{1,0} clamp(lower, rounded, upper)
  narrowed = bf16[8192,2048]{1,0} convert(clamp)
  q = s8[8192,2048]{1,0} convert(narrowed)
  ROOT deq = f32[8192,2048]{1,0} convert(q)
})"));
    ASSERT_THAT(GpuAlgebraicSimplifier(options, gfx936).Run(module.get()),
                absl_testing::IsOkAndHolds(true));
    EXPECT_THAT(verifier().Run(module.get()).status(), absl_testing::IsOk());
    EXPECT_THAT(
        module->entry_computation()->root_instruction(),
        GmockMatch(m::Select(
            m::Compare(),
            m::Clamp(m::Op(), m::RoundNearestEven(m::Divide()), m::Op()),
            m::Broadcast())));
  }

  {
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule f16_asym
ENTRY main {
  values = f16[8192,8192]{1,0} parameter(0)
  scale = f16[8192]{0} parameter(1)
  row_scale = f16[8192,8192]{1,0} broadcast(scale), dimensions={0}
  quotient = f16[8192,8192]{1,0} divide(values, row_scale)
  rounded = f16[8192,8192]{1,0} round-nearest-even(quotient)
  lo = f16[] constant(-128)
  hi = f16[] constant(127)
  min = f16[8192,8192]{1,0} broadcast(lo), dimensions={}
  max = f16[8192,8192]{1,0} broadcast(hi), dimensions={}
  clamped = f16[8192,8192]{1,0} clamp(min, rounded, max)
  quantized = s8[8192,8192]{1,0} convert(clamped)
  restored = f16[8192,8192]{1,0} convert(quantized)
  ROOT result = f16[8192,8192]{1,0} multiply(restored, row_scale)
})"));
    ASSERT_THAT(GpuAlgebraicSimplifier(options, gfx936).Run(module.get()),
                absl_testing::IsOkAndHolds(true));
    EXPECT_THAT(verifier().Run(module.get()).status(), absl_testing::IsOk());
    EXPECT_THAT(
        module->entry_computation()->root_instruction(),
        GmockMatch(m::Multiply(
            m::Select(
                m::Compare(),
                m::Clamp(m::Op(), m::RoundNearestEven(m::Divide()), m::Op()),
                m::Broadcast()),
            m::Broadcast(m::Parameter(1)))));
  }
}

TEST_F(GpuAlgebraicSimplifierTest, PreservesLiveS8OutputOfRoundTrip) {
  std::string hlo(kBoundedS8RoundTrip);
  hlo.replace(hlo.find("ROOT deq"), 8, "deq");
  hlo.insert(hlo.rfind('}'),
             "  ROOT result = (f32[64]{0}, s8[64]{0}) tuple(deq, q)\n");
  auto parsed = ParseAndReturnVerifiedModule(hlo);
  ASSERT_THAT(parsed.status(), absl_testing::IsOk());
  auto module = std::move(parsed).value();
  AlgebraicSimplifierOptions options;
  options.set_is_layout_sensitive(true);
  const se::GpuComputeCapability gfx936(se::RocmComputeCapability{"gfx936"});
  ASSERT_THAT(
      GpuAlgebraicSimplifier(options, gfx936).Run(module.get()).status(),
      absl_testing::IsOk());
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Tuple(m::Convert(m::Convert()), m::Convert())));
}

TEST_F(GpuAlgebraicSimplifierTest, HoistsBf16ScaleBeforeBoundedRoundTrip) {
  auto parsed = ParseAndReturnVerifiedModule(R"(
HloModule bf16_round_trip
ENTRY main {
  x = bf16[8192,2048]{1,0} parameter(0)
  scale = bf16[8192]{0} parameter(1)
  values = f32[8192,2048]{1,0} convert(x)
  scale_f32 = f32[8192]{0} convert(scale)
  scale_rows = f32[8192,2048]{1,0} broadcast(scale_f32), dimensions={0}
  quotient = f32[8192,2048]{1,0} divide(values, scale_rows)
  rounded = f32[8192,2048]{1,0} round-nearest-even(quotient)
  lo = bf16[] constant(-127)
  hi = bf16[] constant(127)
  lo_f32 = f32[] convert(lo)
  hi_f32 = f32[] convert(hi)
  lower = f32[8192,2048]{1,0} broadcast(lo_f32), dimensions={}
  upper = f32[8192,2048]{1,0} broadcast(hi_f32), dimensions={}
  clamp = f32[8192,2048]{1,0} clamp(lower, rounded, upper)
  narrowed = bf16[8192,2048]{1,0} convert(clamp)
  q = s8[8192,2048]{1,0} convert(narrowed)
  ROOT deq = f32[8192,2048]{1,0} convert(q)
})");
  ASSERT_THAT(parsed.status(), absl_testing::IsOk());
  auto module = std::move(parsed).value();
  AlgebraicSimplifierOptions options;
  options.set_is_layout_sensitive(true);
  const se::GpuComputeCapability gfx936(se::RocmComputeCapability{"gfx936"});
  ASSERT_THAT(GpuAlgebraicSimplifier(options, gfx936).Run(module.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(verifier().Run(module.get()).status(), absl_testing::IsOk());

  HloInstruction* reciprocal = nullptr;
  auto scaled_values = m::Multiply(
      m::Multiply(m::Convert(m::Parameter(0)), m::Broadcast()), m::Broadcast());
  auto approximate_quotient = m::Multiply(
      scaled_values, m::Broadcast(m::Divide(&reciprocal, m::Op(), m::Op())));
  auto snapped = m::Multiply(
      m::RoundNearestEven(m::Multiply(approximate_quotient, m::Broadcast())),
      m::Broadcast());
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Select(
                  m::Compare(), m::Clamp(m::Op(), m::RoundNearestEven(snapped),
                                         m::Op()),
                  m::Broadcast())));
  ASSERT_NE(reciprocal, nullptr);
  EXPECT_THAT(reciprocal->shape().dimensions(), ::testing::ElementsAre(8192));
}

TEST_F(GpuAlgebraicSimplifierTest,
       F16RoundTripAndReciprocalUseSeparateCutoffs) {
  constexpr absl::string_view hlo = R"(
HloModule f16_dequantization
ENTRY main {
  values = f16[ROWS,COLS]{1,0} parameter(0)
  scale = f16[ROWS]{0} parameter(1)
  row_scale = f16[ROWS,COLS]{1,0} broadcast(scale), dimensions={0}
  quotient = f16[ROWS,COLS]{1,0} divide(values, row_scale)
  rounded = f16[ROWS,COLS]{1,0} round-nearest-even(quotient)
  lo = f16[] constant(-127)
  hi = f16[] constant(127)
  min = f16[ROWS,COLS]{1,0} broadcast(lo), dimensions={}
  max = f16[ROWS,COLS]{1,0} broadcast(hi), dimensions={}
  clamped = f16[ROWS,COLS]{1,0} clamp(min, rounded, max)
  quantized = s8[ROWS,COLS]{1,0} convert(clamped)
  restored = f16[ROWS,COLS]{1,0} convert(quantized)
  ROOT result = f16[ROWS,COLS]{1,0} multiply(restored, row_scale)
})";
  enum class Expected { kOriginal, kFolded, kHoisted };
  struct {
    absl::string_view rows;
    absl::string_view cols;
    bool ftz;
    Expected result;
  } cases[] = {
      {"8192", "8192", false, Expected::kHoisted},
      {"4096", "8192", false, Expected::kFolded},
      {"4096", "4096", false, Expected::kFolded},
      {"4096", "2048", false, Expected::kOriginal},
      {"2048", "2048", false, Expected::kOriginal},
      {"8192", "8192", true, Expected::kOriginal},
  };
  AlgebraicSimplifierOptions options;
  options.set_is_layout_sensitive(true);
  const se::GpuComputeCapability gfx936(se::RocmComputeCapability{"gfx936"});
  for (const auto& test : cases) {
    SCOPED_TRACE(test.rows);
    SCOPED_TRACE(test.cols);
    SCOPED_TRACE(test.ftz);
    auto parsed = ParseAndReturnVerifiedModule(
        absl::StrReplaceAll(hlo, {{"ROWS", test.rows}, {"COLS", test.cols}}));
    ASSERT_THAT(parsed.status(), absl_testing::IsOk());
    auto module = std::move(parsed).value();
    module->mutable_config().mutable_debug_options().set_xla_gpu_ftz(test.ftz);
    ASSERT_THAT(
        GpuAlgebraicSimplifier(options, gfx936).Run(module.get()).status(),
        absl_testing::IsOk());
    EXPECT_THAT(verifier().Run(module.get()).status(), absl_testing::IsOk());
    HloInstruction* root = module->entry_computation()->root_instruction();
    if (test.result == Expected::kOriginal) {
      EXPECT_THAT(root, GmockMatch(m::Multiply(m::Convert(m::Convert()),
                                               m::Broadcast())));
      continue;
    }
    if (test.result == Expected::kFolded) {
      EXPECT_THAT(
          root,
          GmockMatch(m::Multiply(
              m::Select(
                  m::Compare(m::Abs(), m::Broadcast()),
                  m::Clamp(m::Op(), m::RoundNearestEven(m::Divide()), m::Op()),
                  m::Broadcast()),
              m::Broadcast(m::Parameter(1)))));
      continue;
    }
    HloInstruction* reciprocal = nullptr;
    auto quotient = m::Convert(m::Multiply(
        m::Convert(m::Parameter(0)),
        m::Broadcast(m::Divide(&reciprocal, m::Broadcast(),
                               m::Convert(m::Parameter(1))))));
    auto quantized = m::Clamp(m::Op(), m::RoundNearestEven(quotient), m::Op());
    EXPECT_THAT(root, GmockMatch(m::Multiply(
                          m::Select(m::Compare(m::Abs(), m::Broadcast()),
                                    quantized, m::Broadcast()),
                          m::Broadcast(m::Parameter(1)))));
    ASSERT_NE(reciprocal, nullptr);
    EXPECT_EQ(reciprocal->shape().element_type(), F32);
    EXPECT_THAT(reciprocal->shape().dimensions(), ::testing::ElementsAre(8192));
  }
}

TEST_F(GpuAlgebraicSimplifierTest, SinkBroadcastOperandsOfChainedAdds) {
  const std::string& hlo_string = R"(
    HloModule m
    test {
      in = bf16[1,3,3,1] parameter(0)
      filter = bf16[2,2,1,1] constant({{{{1.1}}, {{2.1}}},
                                      {{{3.1}}, {{4.1}}}})
      conv = bf16[1,2,2,1] convolution(in, filter),
               window={size=2x2}, dim_labels=b01f_01io->b01f
      const0 = bf16[2] constant({0, 0.25})
      bcast0 = bf16[1,2,2,1] broadcast(const0), dimensions={1}
      add0 = bf16[1,2,2,1] add(conv, bcast0)
      const1 = bf16[2] constant({1, 1.25})
      bcast1 = bf16[1,2,2,1] broadcast(const1), dimensions={1}
      ROOT add1 = bf16[1,2,2,1] add(add0, bcast1)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifierOptions options;
  options.set_enable_sink_broadcast(true);
  ASSERT_TRUE(
      GpuAlgebraicSimplifier(options, se::CudaComputeCapability::Ampere())
          .Run(module.get())
          .value());
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::AddAnyOrder(
                  m::Broadcast(m::Add(m::Constant(), m::Constant())),
                  m::Convolution(m::Op(), m::Op()))));
}

TEST_F(GpuAlgebraicSimplifierTest,
       DoNotSinkBroadcastOperandsOfChainedAddsWhenDisabled) {
  const std::string& hlo_string = R"(
    HloModule m
    test {
      in = bf16[1,3,3,1] parameter(0)
      filter = bf16[2,2,1,1] constant({{{{1.1}}, {{2.1}}},
                                      {{{3.1}}, {{4.1}}}})
      conv = bf16[1,2,2,1] convolution(in, filter),
               window={size=2x2}, dim_labels=b01f_01io->b01f
      const0 = bf16[2] constant({0, 0.25})
      bcast0 = bf16[1,2,2,1] broadcast(const0), dimensions={1}
      add0 = bf16[1,2,2,1] add(conv, bcast0)
      const1 = bf16[2] constant({1, 1.25})
      bcast1 = bf16[1,2,2,1] broadcast(const1), dimensions={1}
      ROOT add1 = bf16[1,2,2,1] add(add0, bcast1)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifierOptions options;
  options.set_enable_sink_broadcast(false);
  EXPECT_FALSE(
      GpuAlgebraicSimplifier(options, se::CudaComputeCapability::Ampere())
          .Run(module.get())
          .value());
}

TEST_F(GpuAlgebraicSimplifierTest,
       DoNotSinkBroadcastOperandsOfChainedAddsWithoutConvolution) {
  const std::string& hlo_string = R"(
    HloModule m
    test {
      p = bf16[4, 4] parameter(0)
      const0 = bf16[4] constant({0, 0.25, 0.5, 0.75})
      bcast0 = bf16[4,4] broadcast(const0), dimensions={0}
      add0 = bf16[4,4] add(p, bcast0)
      const1 = bf16[4] constant({1, 1.25, 1.5, 1.75})
      bcast1 = bf16[4,4] broadcast(const1), dimensions={0}
      ROOT add1 = bf16[4,4] add(add0, bcast1)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifierOptions options;
  options.set_enable_sink_broadcast(true);
  EXPECT_FALSE(
      GpuAlgebraicSimplifier(options, se::CudaComputeCapability::Ampere())
          .Run(module.get())
          .value());
}

TEST_F(
    GpuAlgebraicSimplifierTest,
    DoNotSinkBroadcastOperandsOfChainedAddsWithMismatchedBroadcastDimensions) {
  const std::string& hlo_string = R"(
    HloModule m
    test {
      in = bf16[1,3,3,1] parameter(0)
      filter = bf16[2,2,1,1] constant({{{{1.1}}, {{2.1}}},
                                      {{{3.1}}, {{4.1}}}})
      conv = bf16[1,2,2,1] convolution(in, filter),
               window={size=2x2}, dim_labels=b01f_01io->b01f
      const0 = bf16[2] constant({0, 0.25})
      bcast0 = bf16[1,2,2,1] broadcast(const0), dimensions={1}
      add0 = bf16[1,2,2,1] add(conv, bcast0)
      const1 = bf16[2] constant({1, 1.25})
      bcast1 = bf16[1,2,2,1] broadcast(const1), dimensions={2}
      ROOT add1 = bf16[1,2,2,1] add(add0, bcast1)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifierOptions options;
  options.set_enable_sink_broadcast(true);
  EXPECT_FALSE(
      GpuAlgebraicSimplifier(options, se::CudaComputeCapability::Ampere())
          .Run(module.get())
          .value());
}

TEST_F(GpuAlgebraicSimplifierTest,
       DotToMultiplyRewriteWith_BF16_BF16_F32_Algorithm) {
  constexpr char kModuleStr[] = R"(
    HloModule test
    ENTRY dot {
      a = f32[128,128] parameter(0)
      b = f32[128,128] parameter(1)
      ROOT dot = f32[128] dot(a, b),
        lhs_batch_dims={0},
        lhs_contracting_dims={1},
        rhs_batch_dims={0},
        rhs_contracting_dims={1},
        algorithm=dot_bf16_bf16_f32
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options;
  ASSERT_TRUE(GpuAlgebraicSimplifier(options, Ampere()).Run(m.get()).value());
}

TEST_F(GpuAlgebraicSimplifierTest,
       DotToMultiplyRewriteWith_BF16_BF16_F32_X3_Algorithm) {
  constexpr char kModuleStr[] = R"(
    HloModule test
    ENTRY dot {
      a = f32[128,128] parameter(0)
      b = f32[128,128] parameter(1)
      ROOT dot = f32[128] dot(a, b),
        lhs_batch_dims={0},
        lhs_contracting_dims={1},
        rhs_batch_dims={0},
        rhs_contracting_dims={1},
        algorithm=dot_bf16_bf16_f32_x3
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options;
  ASSERT_TRUE(GpuAlgebraicSimplifier(options, Ampere()).Run(m.get()).value());
}

TEST_F(GpuAlgebraicSimplifierTest,
       DotToMultiplyRewriteWith_BF16_BF16_F32_X6_Algorithm) {
  constexpr char kModuleStr[] = R"(
    HloModule test
    ENTRY dot {
      a = f32[128,128] parameter(0)
      b = f32[128,128] parameter(1)
      ROOT dot = f32[128] dot(a, b),
        lhs_batch_dims={0},
        lhs_contracting_dims={1},
        rhs_batch_dims={0},
        rhs_contracting_dims={1},
        algorithm=dot_bf16_bf16_f32_x6
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options;
  ASSERT_TRUE(GpuAlgebraicSimplifier(options, Ampere()).Run(m.get()).value());
}

TEST_F(
    GpuAlgebraicSimplifierTest,
    DotToMultiplyRewriteForZeroContractingDimWith_BF16_BF16_F32_X6_Algorithm) {
  constexpr char kModuleStr[] = R"(
    HloModule test
    ENTRY dot {
    a = f32[] parameter(0)
    b = f32[] parameter(1)
    ROOT dot = f32[] dot(a, b),
      algorithm=dot_bf16_bf16_f32_x6
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options;
  ASSERT_TRUE(GpuAlgebraicSimplifier(options, Ampere()).Run(m.get()).value());
  constexpr absl::string_view kPattern = R"(
    CHECK-COUNT-6: %[[partial_result:.*]] = bf16[] multiply
  )";
  TF_ASSERT_OK_AND_ASSIGN(bool matched, RunFileCheck(m->ToString(), kPattern));
  EXPECT_TRUE(matched);
}

absl::StatusOr<std::unique_ptr<HloModule>> RegularScatterModule(
    int64_t groups, const std::string& dtype = "f32",
    const std::string& indices_kind = "regular",
    const std::string& reducer = "add") {
  const std::string m = std::to_string(3 * groups);
  std::string indices = " i = s32[" + m +
                        ",1] iota(), iota_dimension=0\n"
                        " divisor = s32[] constant(" +
                        std::to_string(groups) +
                        ")\n"
                        " divisor_b = s32[" +
                        m +
                        ",1] broadcast(divisor), dimensions={}\n"
                        " idx = s32[" +
                        m + ",1] divide(i,divisor_b)\n";
  if (indices_kind == "parameter")
    indices = " idx = s32[" + m + ",1] parameter(2)\n";
  if (indices_kind == "irregular")
    indices = " idx = s32[" + m + ",1] iota(), iota_dimension=0\n";
  const std::string hlo =
      "HloModule scatter_groups\ncombine {\n a = " + dtype +
      "[] parameter(0)\n b = " + dtype +
      "[] parameter(1)\n ROOT out = " + dtype + "[] " + reducer +
      "(a,b)\n}\nENTRY main {\n init = " + dtype +
      "[3,5] parameter(0)\n updates = " + dtype + "[" + m +
      ",1,5] parameter(1)\n" + indices + " ROOT result = " + dtype +
      "[3,5] scatter(init,idx,updates), update_window_dims={1,2}, "
      "inserted_window_dims={}, scatter_dims_to_operand_dims={0}, "
      "index_vector_dim=1, to_apply=combine\n}\n";
  ABSL_ASSIGN_OR_RETURN(auto module, ParseAndReturnUnverifiedModule(hlo));
  ABSL_RETURN_IF_ERROR(HloVerifier(false, false).Run(module.get()).status());
  return module;
}

TEST(GpuRegularScatterTest, PreservesInitialOperandAndAllUpdates) {
  for (int64_t group : {2, 3, 4, 8, 16}) {
    auto module = RegularScatterModule(group);
    ASSERT_TRUE(module.ok()) << module.status();
    auto init = LiteralUtil::CreateFull<float>({3, 5}, 0.5f);
    auto updates = LiteralUtil::CreateFull<float>({3 * group, 1, 5}, 0.25f);
    HloEvaluator evaluator;
    auto before = evaluator.Evaluate(**module, {&init, &updates});
    ASSERT_TRUE(before.ok()) << before.status();
    AlgebraicSimplifierOptions options;
    auto changed =
        GpuAlgebraicSimplifier(
            options,
            se::GpuComputeCapability(se::RocmComputeCapability("gfx936")))
            .Run(module->get());
    ASSERT_TRUE(changed.ok()) << changed.status();
    EXPECT_TRUE(*changed);
    EXPECT_EQ((*module)->entry_computation()->root_instruction()->opcode(),
              HloOpcode::kAdd);
    ASSERT_TRUE(HloVerifier(false, false).Run(module->get()).ok());
    HloEvaluator after_evaluator;
    auto after = after_evaluator.Evaluate(**module, {&init, &updates});
    ASSERT_TRUE(after.ok()) << after.status();
    EXPECT_EQ(before->ToProto().SerializeAsString(),
              after->ToProto().SerializeAsString());
    auto again =
        GpuAlgebraicSimplifier(
            options,
            se::GpuComputeCapability(se::RocmComputeCapability("gfx936")))
            .Run(module->get());
    ASSERT_TRUE(again.ok()) << again.status();
    ASSERT_TRUE(HloVerifier(false, false).Run(module->get()).ok());
  }
}

TEST(GpuRegularScatterTest, PreservesOrderedRoundingForAllSupportedTypes) {
  for (const auto& [type, name] :
       std::vector<std::pair<PrimitiveType, std::string>>{
           {F16, "f16"}, {BF16, "bf16"}, {F32, "f32"}}) {
    for (int64_t group : {2, 3, 4, 8, 16}) {
      for (int pattern = 0; pattern < 3; ++pattern) {
        auto module = RegularScatterModule(group, name);
        ASSERT_TRUE(module.ok()) << module.status();
        auto init_f32 = LiteralUtil::CreateFull<float>({3, 5}, 0.5f);
        auto updates_f32 =
            LiteralUtil::CreateFull<float>({3 * group, 1, 5}, 0.0f);
        const float large = type == F32 ? 1.0e8f : 2048.0f;
        const float values[] = {large, 1.0f,  -large, 1.0f,
                                0.25f, -0.0f, 0.0001f};
        for (int64_t i = 0; i < updates_f32.element_count(); ++i) {
          updates_f32.data<float>()[i] =
              pattern == 0 ? values[(i / 5 + i % 5) % 7] : -0.0f;
        }
        if (pattern != 0) {
          for (int64_t i = 0; i < init_f32.element_count(); ++i) {
            init_f32.data<float>()[i] =
                pattern == 2 && i % 2 == 0 ? -0.0f : 0.0f;
          }
        }
        auto init = init_f32.Convert(type);
        auto updates = updates_f32.Convert(type);
        ASSERT_TRUE(init.ok());
        ASSERT_TRUE(updates.ok());
        HloEvaluator before_evaluator;
        auto before = before_evaluator.Evaluate(**module, {&*init, &*updates});
        ASSERT_TRUE(before.ok()) << before.status();
        if (pattern != 0) {
          auto* comp = (*module)->entry_computation();
          auto* constant = comp->AddInstruction(
              HloInstruction::CreateConstant(init->Clone()));
          ASSERT_TRUE(comp->parameter_instruction(0)
                          ->ReplaceAllUsesWith(constant)
                          .ok());
        }
        GpuAlgebraicSimplifier pass(
            AlgebraicSimplifierOptions{},
            se::GpuComputeCapability{se::RocmComputeCapability{"gfx936"}});
        auto changed = pass.Run(module->get());
        ASSERT_TRUE(changed.ok()) << changed.status();
        EXPECT_TRUE(*changed);
        ASSERT_TRUE(pass.Run(module->get()).ok());
        ASSERT_TRUE(HloVerifier(false, false).Run(module->get()).ok());
        if (type == BF16) {
          FloatSupport support(BF16);
          ASSERT_TRUE(FloatNormalization(&support).Run(module->get()).ok());
          ASSERT_TRUE(SimplifyFPConversions().Run(module->get()).ok());
          ASSERT_TRUE(HloVerifier(false, false).Run(module->get()).ok());
        }
        HloEvaluator after_evaluator;
        auto after = after_evaluator.Evaluate(**module, {&*init, &*updates});
        ASSERT_TRUE(after.ok()) << after.status();
        EXPECT_EQ(before->ToProto().SerializeAsString(),
                  after->ToProto().SerializeAsString())
            << name << " group=" << group << " pattern=" << pattern;
      }
    }
  }
}

TEST(GpuRegularScatterTest, RetainsFallbackForUnprovenInputs) {
  for (int variant = 0; variant < 9; ++variant) {
    const int64_t group = variant == 0 ? 17 : 4;
    auto module = RegularScatterModule(group,
                                       variant == 1   ? "f64"
                                       : variant == 2 ? "s32"
                                                      : "f32",
                                       variant == 3   ? "parameter"
                                       : variant == 4 ? "irregular"
                                                      : "regular",
                                       variant == 5 ? "multiply" : "add");
    ASSERT_TRUE(module.ok()) << module.status();
    AlgebraicSimplifierOptions options;
    options.set_is_layout_sensitive(variant == 8);
    auto changed =
        GpuAlgebraicSimplifier(
            options,
            variant == 6
                ? se::GpuComputeCapability(se::CudaComputeCapability::Ampere())
                : se::GpuComputeCapability(se::RocmComputeCapability(
                      variant == 7 ? "gfx942" : "gfx936")))
            .Run(module->get());
    ASSERT_TRUE(changed.ok()) << changed.status();
    EXPECT_EQ((*module)->entry_computation()->root_instruction()->opcode(),
              HloOpcode::kScatter)
        << variant;
    ASSERT_TRUE(HloVerifier(false, false).Run(module->get()).ok());
  }
}

TEST(GpuRegularScatterTest, PreservesZeroSignsWithNegativeZeroUpdates) {
  for (int pattern = 0; pattern < 3; ++pattern) {
    auto module = RegularScatterModule(4);
    ASSERT_TRUE(module.ok()) << module.status();
    auto* comp = (*module)->entry_computation();
    auto* initial = comp->parameter_instruction(0);
    auto init = LiteralUtil::CreateFull<float>({3, 5}, 0.0f);
    for (int64_t i = 0; i < 15; ++i) {
      if (pattern == 1 || (pattern == 2 && i % 2 == 0)) {
        init.data<float>()[i] = -0.0f;
      }
    }
    auto* zero =
        comp->AddInstruction(HloInstruction::CreateConstant(init.Clone()));
    ASSERT_TRUE(initial->ReplaceAllUsesWith(zero).ok());
    AlgebraicSimplifierOptions options;
    GpuAlgebraicSimplifier pass(
        options, se::GpuComputeCapability(se::RocmComputeCapability("gfx936")));
    ASSERT_TRUE(pass.Run(module->get()).ok());
    ASSERT_TRUE(pass.Run(module->get()).ok());
    ASSERT_TRUE(HloVerifier(false, false).Run(module->get()).ok());
    auto updates = LiteralUtil::CreateFull<float>({12, 1, 5}, -0.0f);
    HloEvaluator evaluator;
    auto result = evaluator.Evaluate(**module, {&init, &updates});
    ASSERT_TRUE(result.ok()) << result.status();
    EXPECT_EQ(result->ToProto().SerializeAsString(),
              init.ToProto().SerializeAsString());
  }
}

TEST(GpuRegularGatherRegression, RegularGatherPreservesBitsAndChecksPattern) {
  auto ParseTestHlo = [](std::string text,
                         const HloModuleConfig& config = HloModuleConfig{}) {
    std::istringstream lines(text);
    std::string line, normalized;
    while (std::getline(lines, line)) {
      auto equal = line.find('=');
      if (equal != std::string::npos) line.replace(equal, 1, " = ");
      normalized += line + "\n";
    }
    return ParseAndReturnUnverifiedModule(normalized, config);
  };
  int count = 0;
  for (int repeats : {2, 4, 8, 16, 32}) {
    for (bool collapsed : {false, true}) {
      for (bool rank3 : {false, true}) {
        const std::string n = std::to_string(3 * repeats);
        const std::string tail = rank3 ? "2,5" : "5";
        const std::string offsets =
            collapsed ? (rank3 ? "1,2" : "1") : (rank3 ? "1,2,3" : "1,2");
        std::string hlo =
            "HloModule regular\nENTRY main {\n x=f32[3," + tail +
            "] parameter(0)\n i=s32[" + n +
            ",1] iota(), iota_dimension=0\n c=s32[] constant(" +
            std::to_string(repeats) + ")\n b=s32[" + n +
            ",1] broadcast(c), dimensions={}\n idx=s32[" + n +
            ",1] divide(i,b)\n ROOT g=f32[" + n + "," +
            (collapsed ? "" : "1,") + tail + "] gather(x,idx), offset_dims={" +
            offsets + "}, collapsed_slice_dims={" + (collapsed ? "0" : "") +
            "}, start_index_map={0}, index_vector_dim=1, slice_sizes={1," +
            tail + "}\n}";
        auto module = ParseTestHlo(hlo);
        ASSERT_TRUE(module.ok());
        ASSERT_TRUE(HloVerifier(false, false).Run(module->get()).ok());
        auto input = rank3 ? LiteralUtil::CreateFull<float>({3, 2, 5}, 0)
                           : LiteralUtil::CreateFull<float>({3, 5}, 0);
        const uint32_t bits[] = {0,          0x80000000, 0x7f800000,
                                 0xff800000, 0x7fc01234, 1,
                                 0x3f800000, 0xbf800000};
        for (int64_t i = 0; i < input.element_count(); ++i)
          std::memcpy(&input.data<float>()[i], &bits[i % 8], 4);
        HloEvaluator eval;
        auto before = eval.Evaluate(**module, {&input});
        ASSERT_TRUE(before.ok());
        gpu::GpuAlgebraicSimplifier pass(
            AlgebraicSimplifierOptions{},
            se::GpuComputeCapability{se::RocmComputeCapability{"gfx936"}});
        auto changed = pass.Run(module->get());
        ASSERT_TRUE(changed.ok() && *changed);
        ASSERT_TRUE(
            (*module)->entry_computation()->root_instruction()->opcode() !=
            HloOpcode::kGather);
        ASSERT_TRUE(HloVerifier(false, false).Run(module->get()).ok());
        HloEvaluator eval_after;
        auto after = eval_after.Evaluate(**module, {&input});
        ASSERT_TRUE(after.ok());
        ASSERT_TRUE(before->ToProto().SerializeAsString() ==
                    after->ToProto().SerializeAsString());
        ++count;
      }
    }
  }
  for (int variant = 0; variant < 6; ++variant) {
    std::string idx = variant == 0 ? "idx=s32[12,1] parameter(1)"
                      : variant == 1
                          ? "idx=s32[12,1] iota(), iota_dimension=0"
                          : "i=s32[12,1] iota(), iota_dimension=0\n c=s32[] "
                            "constant(4)\n b=s32[12,1] broadcast(c), "
                            "dimensions={}\n idx=s32[12,1] divide(i,b)";
    const std::string dtype = variant == 2 ? "f16" : "f32";
    auto module = ParseTestHlo(
        "HloModule fallback\nENTRY main {\n x=" + dtype +
        "[3,5] parameter(0)\n" + idx + "\n ROOT g=" + dtype +
        "[12,1,5] gather(x,idx), offset_dims={1,2}, collapsed_slice_dims={}, "
        "start_index_map={0}, index_vector_dim=1, slice_sizes={1,5}\n}");
    ASSERT_TRUE(module.ok());
    AlgebraicSimplifierOptions options;
    options.set_is_layout_sensitive(variant == 3);
    se::GpuComputeCapability cc =
        variant == 4
            ? se::GpuComputeCapability{se::CudaComputeCapability::Ampere()}
            : se::GpuComputeCapability{se::RocmComputeCapability{
                  variant == 5 ? "gfx90a" : "gfx936"}};
    auto changed = gpu::GpuAlgebraicSimplifier(options, cc).Run(module->get());
    ASSERT_TRUE(changed.ok());
    ASSERT_TRUE((*module)->entry_computation()->root_instruction()->opcode() ==
                HloOpcode::kGather);
    ASSERT_TRUE(HloVerifier(false, false).Run(module->get()).ok());
    ++count;
  }
  for (int repeats : {3, 17}) {
    const std::string n = std::to_string(3 * repeats);
    auto module = ParseTestHlo(
        "HloModule non_power_of_two\nENTRY main {\n x=f32[3,5] parameter(0)\n "
        "i=s32[" +
        n + ",1] iota(), iota_dimension=0\n c=s32[] constant(" +
        std::to_string(repeats) + ")\n b=s32[" + n +
        ",1] broadcast(c), dimensions={}\n idx=s32[" + n +
        ",1] divide(i,b)\n ROOT g=f32[" + n +
        ",1,5] gather(x,idx), offset_dims={1,2}, collapsed_slice_dims={}, "
        "start_index_map={0}, index_vector_dim=1, slice_sizes={1,5}\n}");
    ASSERT_TRUE(module.ok());
    auto changed =
        gpu::GpuAlgebraicSimplifier(
            AlgebraicSimplifierOptions{},
            se::GpuComputeCapability{se::RocmComputeCapability{"gfx936"}})
            .Run(module->get());
    ASSERT_TRUE(changed.ok());
    ASSERT_TRUE((*module)->entry_computation()->root_instruction()->opcode() ==
                HloOpcode::kGather);
    ASSERT_TRUE(HloVerifier(false, false).Run(module->get()).ok());
    ++count;
  }
  EXPECT_EQ(count, 28);
}

absl::Status CheckInverse() {
  const std::string hlo = R"(
HloModule invert
less {
 a = s32[] parameter(0)
 b = s32[] parameter(1)
 u = s32[] parameter(2)
 v = s32[] parameter(3)
 ROOT cmp = pred[] compare(a,b), direction=LT
}
sum {
 a = s32[] parameter(0)
 b = s32[] parameter(1)
 ROOT res = s32[] add(a,b)
}
put {
 a = f32[] parameter(0)
 ROOT b = f32[] parameter(1)
}
ENTRY main {
 ids = s32[8] parameter(0)
 x = f32[4,3,2] parameter(1)
 w = f32[4,2,128] parameter(2)
 i = s32[8] iota(), iota_dimension=0
 sorted = (s32[8],s32[8]) sort(ids,i), dimensions={0}, is_stable=true, to_apply=less
 perm = s32[8] get-tuple-element(sorted), index=1
 zero = s32[] constant(0)
 one = s32[] constant(1)
 missing = s32[] constant(8)
 init = s32[4] broadcast(zero), dimensions={}
 indices = s32[8,1] reshape(ids)
 ones = s32[8,1] broadcast(one), dimensions={}
 hist = s32[4] scatter(init,indices,ones), update_window_dims={1}, inserted_window_dims={}, scatter_dims_to_operand_dims={0}, index_vector_dim=1, to_apply=sum
 scan = s32[4] reduce-window(hist,zero), window={size=4 pad=3_0}, to_apply=sum
 start = s32[4] subtract(scan,hist)
 base = s32[4,3] broadcast(start), dimensions={0}
 limit = s32[4,3] broadcast(hist), dimensions={0}
 slot = s32[4,3] iota(), iota_dimension=1
 pos = s32[4,3] add(base,slot)
 addr = s32[12,1] reshape(pos)
 rows = s32[12,1] gather(perm,addr), offset_dims={1}, collapsed_slice_dims={}, start_index_map={0}, index_vector_dim=1, slice_sizes={1}
 order = s32[4,3] reshape(rows)
 valid = pred[4,3] compare(slot,limit), direction=LT
 pad = s32[4,3] broadcast(missing), dimensions={}
 masked = s32[4,3] select(valid,order,pad)
 idx = s32[12,1] reshape(masked)
 dot = f32[4,3,128] dot(x,w), lhs_batch_dims={0}, rhs_batch_dims={0}, lhs_contracting_dims={2}, rhs_contracting_dims={1}
 data = f32[12,1,128] reshape(dot)
 fill = f32[] constant(-7)
 dst = f32[8,128] broadcast(fill), dimensions={}
 s = f32[8,128] scatter(dst,idx,data), update_window_dims={1,2}, inserted_window_dims={}, scatter_dims_to_operand_dims={0}, index_vector_dim=1, to_apply=put
 view = f32[4,2,128] reshape(s)
 slot0 = f32[4,1,128] slice(view), slice={[0:4],[0:1],[0:128]}
 slot1 = f32[4,1,128] slice(view), slice={[0:4],[1:2],[0:128]}
 gate = f32[4,1,128] parameter(3)
 a = f32[4,1,128] multiply(slot0,gate)
 b = f32[4,1,128] multiply(slot1,gate)
 ROOT out = f32[4,1,128] add(a,b)
}
)";
  for (int mode = 0; mode < 12; ++mode) {
    std::string text = hlo;
    if (mode == 1)
      text = absl::StrReplaceAll(text, {{"constant(8)", "constant(0)"}});
    if (mode == 2)
      text = absl::StrReplaceAll(text, {{"compare(slot,limit), direction=LT",
                                         "compare(slot,limit), direction=LE"}});
    if (mode == 3) text = absl::StrReplaceAll(text, {{"index=1", "index=0"}});
    if (mode == 4)
      text = absl::StrReplaceAll(
          text, {{"subtract(scan,hist)", "subtract(hist,scan)"}});
    if (mode == 5)
      text = absl::StrReplaceAll(text, {{"size=4 pad=3_0", "size=4 pad=2_1"}});
    if (mode == 6)
      text =
          absl::StrReplaceAll(text, {{"broadcast(one)", "broadcast(missing)"}});
    if (mode == 7)
      text = absl::StrReplaceAll(
          text, {{"ROOT b = f32[] parameter(1)",
                  "b = f32[] parameter(1)\n ROOT z = f32[] add(a,b)"}});
    if (mode == 8)
      text =
          absl::StrReplaceAll(text, {{"iota_dimension=1", "iota_dimension=0"}});
    if (mode == 10)
      text = absl::StrReplaceAll(text,
                                 {{"multiply(slot0,gate)", "add(slot0,gate)"}});
    if (mode == 11) text = absl::StrReplaceAll(text, {{"[1:2]", "[0:1]"}});
    ABSL_ASSIGN_OR_RETURN(auto module, ParseAndReturnUnverifiedModule(text));
    ABSL_RETURN_IF_ERROR(HloVerifier(false, false).Run(module.get()).status());
    auto original = module->Clone();
    for (int i = 0; i < 4; i++) {
      ABSL_RETURN_IF_ERROR(
          GpuAlgebraicSimplifier(
              AlgebraicSimplifierOptions{},
              se::GpuComputeCapability{
                  se::RocmComputeCapability{mode == 9 ? "gfx938" : "gfx936"}})
              .Run(module.get())
              .status());
    }
    ABSL_RETURN_IF_ERROR(HloVerifier(false, false).Run(module.get()).status());
    bool inverted = false;
    for (auto* op : module->entry_computation()->instructions()) {
      if (op->opcode() == HloOpcode::kScatter &&
          op->shape().element_type() == S32 && op->shape().dimensions(0) == 8)
        inverted = true;
    }
    if (inverted != (mode == 0))
      return absl::InternalError("unexpected inverse decision " +
                                 std::to_string(mode));
    if (!inverted) continue;
    Literal x(ShapeUtil::MakeShape(F32, {4, 3, 2}));
    Literal w(ShapeUtil::MakeShape(F32, {4, 2, 128}));
    for (int g = 0; g < 4; g++) {
      for (int i = 0; i < 3; i++)
        for (int j = 0; j < 2; j++)
          x.Set<float>({g, i, j}, float(10 * g + 2 * i + j));
      for (int i = 0; i < 2; i++)
        for (int j = 0; j < 128; j++)
          w.Set<float>({g, i, j}, float(g + i - j % 7));
    }
    for (auto ids :
         std::vector<std::vector<int32_t>>{{3, 0, 2, 0, 1, 3, 2, 1},
                                           {2, 2, 2, 2, 2, 0, 0, 3},
                                           {0, 1, 2, 3, 0, 1, 2, 3},
                                           {1, 1, 1, 1, 1, 1, 1, 1}}) {
      Literal input = LiteralUtil::CreateR1<int32_t>(ids);
      Literal scales(ShapeUtil::MakeShape(F32, {4, 1, 128}));
      for (int i = 0; i < 4; i++)
        for (int j = 0; j < 128; j++)
          scales.Set<float>({i, 0, j}, float(i + 1));
      std::vector<const Literal*> args{&input, &x, &w, &scales};
      ABSL_ASSIGN_OR_RETURN(Literal a,
                            HloEvaluator().Evaluate(*original, args));
      ABSL_ASSIGN_OR_RETURN(Literal b, HloEvaluator().Evaluate(*module, args));
      if (a.size_bytes() != b.size_bytes() ||
          std::memcmp(a.untyped_data(), b.untyped_data(), a.size_bytes()) != 0)
        return absl::InternalError("row inversion changed scatter output");
    }
  }
  return absl::OkStatus();
}

TEST(GpuInverseScatterTest, PreservesMissingRowsAndRejectsUnprovenIndices) {
  const auto status = CheckInverse();
  EXPECT_TRUE(status.ok()) << status;
}

}  // namespace
}  // namespace xla::gpu
