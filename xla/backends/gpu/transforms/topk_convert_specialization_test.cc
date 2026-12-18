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

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "absl/status/statusor.h"
#include "gtest/gtest.h"
#include "xla/backends/gpu/transforms/topk_specializer.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/service/hlo_verifier.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {
absl::StatusOr<std::unique_ptr<HloModule>> Rewrite(
    const std::string& dtype, int64_t n, int64_t k,
    const std::string& arch = "gfx936", int rank = 2, bool dynamic = false,
    bool reused = false) {
  const std::string prefix = rank == 1 ? "" : rank == 2 ? "3," : "2,3,";
  const std::string input =
      "[" + prefix + (dynamic ? "<=" : "") + std::to_string(n) + "]";
  const std::string output = "[" + prefix + std::to_string(k) + "]";
  const std::string tuple = "(f32" + output + ", s32" + output + ")";
  const std::string hlo =
      "HloModule test\ncompare {\n"
      " a = f32[] parameter(0)\n b = f32[] parameter(1)\n"
      " i = s32[] parameter(2)\n j = s32[] parameter(3)\n"
      " ROOT greater = pred[] compare(a,b), direction=GT, type=TOTALORDER\n"
      "}\nENTRY main {\n x = " +
      dtype + input +
      " parameter(0)\n"
      " converted = f32" +
      input + " convert(x)\n " + (reused ? "" : "ROOT ") + "t = " + tuple +
      " custom-call(converted), custom_call_target=\"TopK\", "
      "to_apply=compare\n" +
      (reused ? " ROOT result = (" + tuple + ", f32" + input +
                    ") tuple(t, converted)\n"
              : "") +
      "}\n";
  absl::StatusOr<std::unique_ptr<HloModule>> module =
      ParseAndReturnUnverifiedModule(hlo);
  if (!module.ok()) return module.status();
  se::DeviceDescription device;
  device.set_rocm_compute_capability(arch);
  absl::StatusOr<bool> rewritten =
      TopkSpecializer(device.gpu_compute_capability()).Run(module->get());
  if (!rewritten.ok()) return rewritten.status();
  absl::StatusOr<bool> verified = HloVerifier(false, false).Run(module->get());
  if (!verified.ok()) return verified.status();
  return std::move(*module);
}

const HloInstruction* FindTopK(const HloModule& module) {
  for (const HloInstruction* instruction :
       module.entry_computation()->instructions()) {
    if (instruction->opcode() == HloOpcode::kCustomCall &&
        (instruction->custom_call_target() == "TopK" ||
         instruction->custom_call_target() == "__gpu$TopK")) {
      return instruction;
    }
  }
  return nullptr;
}

TEST(TopkConvertPolicy, CoversBothLowPrecisionTypesAndSmallK) {
  for (const std::string dtype : {"f16", "bf16"}) {
    for (int64_t k : {1, 2, 3, 4, 7, 8, 12, 15, 16}) {
      for (int64_t n : {1024, 1025, 32768, 65537}) {
        SCOPED_TRACE(dtype + "/" + std::to_string(n) + "/" + std::to_string(k));
        auto module = Rewrite(dtype, n, k, "gfx936:sramecc+:xnack-");
        ASSERT_TRUE(module.ok()) << module.status();
        const HloInstruction* call = FindTopK(**module);
        ASSERT_NE(call, nullptr);
        EXPECT_EQ(call->custom_call_target(), "__gpu$TopK");
        EXPECT_EQ(call->operand(0)->shape().element_type(),
                  dtype == "f16" ? F16 : BF16);
        EXPECT_EQ((*module)
                      ->entry_computation()
                      ->root_instruction()
                      ->shape()
                      .tuple_shapes(0)
                      .element_type(),
                  F32);
        EXPECT_EQ((*module)
                      ->entry_computation()
                      ->root_instruction()
                      ->shape()
                      .tuple_shapes(1)
                      .element_type(),
                  S32);
      }
    }
  }
}

TEST(TopkConvertPolicy, SupportsVectorAndMatrixInputs) {
  for (int rank : {1, 2}) {
    auto module = Rewrite("f16", 8192, 8, "gfx936", rank);
    ASSERT_TRUE(module.ok()) << module.status();
    ASSERT_NE(FindTopK(**module), nullptr);
    EXPECT_EQ(FindTopK(**module)->operand(0)->shape().element_type(), F16);
  }
}

TEST(TopkConvertPolicy, PreservesUnmeasuredArchitectures) {
  for (const std::string arch : {"gfx938", "gfx90a", "gfx942"}) {
    auto module = Rewrite("bf16", 32768, 8, arch);
    ASSERT_TRUE(module.ok()) << module.status();
    ASSERT_NE(FindTopK(**module), nullptr);
    EXPECT_EQ(FindTopK(**module)->operand(0)->shape().element_type(), F32);
  }
}

TEST(TopkConvertPolicy, PreservesUnsupportedDimensionsAndK) {
  for (const auto [n, k] :
       {std::pair<int64_t, int64_t>{1023, 8}, {4096, 17}, {1024, 0}}) {
    auto module = Rewrite("bf16", n, k);
    ASSERT_TRUE(module.ok()) << module.status();
    ASSERT_NE(FindTopK(**module), nullptr);
    EXPECT_EQ(FindTopK(**module)->operand(0)->shape().element_type(), F32);
  }
  auto module = Rewrite("bf16", 4096, 8, "gfx936", 3);
  ASSERT_TRUE(module.ok()) << module.status();
  ASSERT_NE(FindTopK(**module), nullptr);
  EXPECT_EQ(FindTopK(**module)->operand(0)->shape().element_type(), F32);
}

TEST(TopkConvertPolicy, PreservesDynamicDimensionsAndOtherConversions) {
  auto dynamic = Rewrite("bf16", 4096, 8, "gfx936", 2, true);
  ASSERT_TRUE(dynamic.ok()) << dynamic.status();
  ASSERT_NE(FindTopK(**dynamic), nullptr);
  EXPECT_EQ(FindTopK(**dynamic)->operand(0)->shape().element_type(), F32);
  for (const std::string dtype : {"f32", "f64", "s32"}) {
    auto module = Rewrite(dtype, 4096, 8);
    ASSERT_TRUE(module.ok()) << module.status();
    ASSERT_NE(FindTopK(**module), nullptr);
    EXPECT_EQ(FindTopK(**module)->operand(0)->shape().element_type(), F32);
  }
}

TEST(TopkConvertPolicy, KeepsTheConversionForOtherConsumers) {
  auto module = Rewrite("bf16", 4096, 8, "gfx936", 2, false, true);
  ASSERT_TRUE(module.ok()) << module.status();
  const HloInstruction* root =
      (*module)->entry_computation()->root_instruction();
  EXPECT_EQ(root->operand(1)->opcode(), HloOpcode::kConvert);
  EXPECT_EQ(root->operand(1)->shape().element_type(), F32);
  ASSERT_NE(FindTopK(**module), nullptr);
  EXPECT_EQ(FindTopK(**module)->operand(0)->shape().element_type(), BF16);
}
}  // namespace
}  // namespace xla::gpu
