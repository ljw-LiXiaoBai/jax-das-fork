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
#include <vector>

#include "absl/base/casts.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "gtest/gtest.h"
#include "xla/backends/gpu/transforms/sort_rewriter.h"
#include "xla/hlo/evaluator/hlo_evaluator.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/literal_util.h"
#include "xla/service/hlo_verifier.h"
#include "xla/service/topk_rewriter.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tsl/platform/status_matchers.h"
#include "xla/types.h"

namespace xla::gpu {
namespace {

absl::StatusOr<std::unique_ptr<HloModule>> RewritePrefix(
    const std::string& dtype, int64_t n, int64_t k, int64_t batch = 3,
    bool pairs = false, bool descending = true,
    const std::string& arch = "gfx936", bool full_user = false,
    bool offset_slice = false, bool stable = true, bool key_second = false,
    bool ordinal = false, bool run_pass = true) {
  std::string lead = batch == 0 ? "" : std::to_string(batch) + ",";
  std::string input = "[" + lead + std::to_string(n) + "]";
  std::string output = "[" + lead + std::to_string(k) + "]";
  std::string full_shape =
      pairs ? "(" + dtype + input + ", s32" + input + ")" : dtype + input;
  std::string result_shape =
      pairs ? "(" + dtype + output + ", s32" + output + ")" : dtype + output;
  std::string range = batch == 0 ? "" : "[0:" + std::to_string(batch) + "],";
  range += "[" + std::string(offset_slice ? "1:" : "0:") +
           std::to_string(k + (offset_slice ? 1 : 0)) + "]";
  std::string hlo =
      "HloModule prefix\ncompare {\n a = " + dtype +
      "[] parameter(0)\n b = " + dtype + "[] parameter(1)\n" +
      (pairs ? " i = s32[] parameter(2)\n j = s32[] parameter(3)\n" : "") +
      " ROOT c = pred[] compare(" + (key_second ? "i,j" : "a,b") +
      "), direction=" + (descending ? "GT" : "LT") +
      ", order=TOTAL\n}\nENTRY main {\n x = " + dtype + input +
      " parameter(0)\n" +
      (pairs ? " y = s32" + input +
                   (ordinal ? " iota(), iota_dimension=" +
                                  std::string(batch == 0 ? "0\n" : "1\n")
                            : " parameter(1)\n")
             : "") +
      " s = " + full_shape + " sort(x" + (pairs ? ",y" : "") +
      "), dimensions={" + (batch == 0 ? "0" : "1") +
      "}, is_stable=" + (stable ? "true" : "false") + ", to_apply=compare\n";
  if (pairs) {
    hlo += " v = " + dtype + input + " get-tuple-element(s), index=0\n";
    hlo += " i = s32" + input + " get-tuple-element(s), index=1\n";
    hlo += " sv = " + dtype + output + " slice(v), slice={" + range + "}\n";
    hlo += " si = s32" + output + " slice(i), slice={" + range + "}\n";
    hlo += std::string(full_user ? "" : " ROOT ") +
           " result = " + result_shape + " tuple(sv,si)\n";
  } else {
    hlo += std::string(full_user ? "" : " ROOT ") + " result = " + dtype +
           output + " slice(s), slice={" + range + "}\n";
  }
  if (full_user)
    hlo += " ROOT all = (" + result_shape + ", " + full_shape +
           ") tuple(result,s)\n";
  hlo += "}\n";
  ABSL_ASSIGN_OR_RETURN(auto module, ParseAndReturnUnverifiedModule(hlo));
  ABSL_RETURN_IF_ERROR(HloVerifier(false, false).Run(module.get()).status());
  se::DeviceDescription device;
  device.set_rocm_compute_capability(arch);
  if (run_pass)
    ABSL_RETURN_IF_ERROR(SortRewriter(device).Run(module.get()).status());
  ABSL_RETURN_IF_ERROR(HloVerifier(false, false).Run(module.get()).status());
  return module;
}

bool HasSortWidth(const HloModule& module, int64_t width) {
  for (const HloInstruction* inst :
       module.entry_computation()->instructions()) {
    if (inst->opcode() != HloOpcode::kSort &&
        !(inst->opcode() == HloOpcode::kCustomCall &&
          inst->custom_call_target().find("cub") != std::string::npos))
      continue;
    if (inst->operand(0)->shape().dimensions().back() == width) return true;
  }
  return false;
}

TEST(SortPrefixPolicy, CoversIntegerDirectionsRanksAndTails) {
  for (const std::string dtype : {"s32", "u32"}) {
    for (bool descending : {false, true}) {
      for (int64_t batch : {0, 7}) {
        for (int64_t n : {8192, 8193, 50257}) {
          auto module = RewritePrefix(dtype, n, 50, batch, false, descending);
          ASSERT_TRUE(module.ok()) << module.status();
          EXPECT_FALSE(HasSortWidth(**module, n));
          EXPECT_TRUE(HasSortWidth(**module, 1024));
        }
      }
    }
  }
}

TEST(SortPrefixPolicy, CoversFloatingAndIntegerPairs) {
  for (const std::string dtype : {"f16", "f32", "s32", "u32"}) {
    for (int64_t k : {17, 32, 50, 64}) {
      auto module = RewritePrefix(dtype, 50257, k, 16, true);
      ASSERT_TRUE(module.ok()) << module.status();
      EXPECT_FALSE(HasSortWidth(**module, 50257));
      EXPECT_TRUE(HasSortWidth(**module, dtype == "f32" ? 4096 : 1024));
    }
  }
}

TEST(SortPrefixPolicy, PreservesOutOfRangeInputs) {
  for (const auto& dims : std::vector<std::vector<int64_t>>{{8191, 50, 3},
                                                            {8192, 16, 3},
                                                            {8192, 65, 3},
                                                            {8192, 50, 65},
                                                            {262145, 50, 3},
                                                            {131072, 50, 64}}) {
    auto module = RewritePrefix("s32", dims[0], dims[1], dims[2]);
    ASSERT_TRUE(module.ok()) << module.status();
    EXPECT_TRUE(HasSortWidth(**module, dims[0]));
  }
}

TEST(SortPrefixPolicy, PreservesOtherArchitectures) {
  for (const std::string arch : {"gfx938", "gfx942", "gfx90a"}) {
    auto module = RewritePrefix("s32", 50257, 50, 3, false, true, arch);
    ASSERT_TRUE(module.ok()) << module.status();
    EXPECT_TRUE(HasSortWidth(**module, 50257));
  }
}

TEST(SortPrefixPolicy, RejectsFullOutputAndNonPrefixConsumers) {
  for (bool pairs : {false, true}) {
    auto full = RewritePrefix("s32", 50257, 50, 3, pairs, true, "gfx936", true);
    ASSERT_TRUE(full.ok()) << full.status();
    EXPECT_TRUE(HasSortWidth(**full, 50257));
    auto offset =
        RewritePrefix("s32", 50257, 50, 3, pairs, true, "gfx936", false, true);
    ASSERT_TRUE(offset.ok()) << offset.status();
    EXPECT_TRUE(HasSortWidth(**offset, 50257));
  }
}

TEST(SortPrefixPolicy, RejectsUnstablePayloadAndForcedMode) {
  auto unstable = RewritePrefix("s32", 50257, 50, 3, true, true, "gfx936",
                                false, false, false);
  ASSERT_TRUE(unstable.ok()) << unstable.status();
  EXPECT_TRUE(HasSortWidth(**unstable, 50257));
  SortRewriter::SetSortModeForTestingOnly(SortRewriter::Mode::kAlways);
  auto forced = RewritePrefix("s32", 50257, 50);
  SortRewriter::SetSortModeForTestingOnly(SortRewriter::Mode::kAuto);
  ASSERT_TRUE(forced.ok()) << forced.status();
  EXPECT_TRUE(HasSortWidth(**forced, 50257));
}

TEST(SortPrefixPolicy, PreservesSmallFloatingComparisonSorts) {
  for (int64_t batch : {0, 1, 2}) {
    for (bool pairs : {false, true}) {
      auto module = RewritePrefix("f32", 8192, 50, batch, pairs);
      ASSERT_TRUE(module.ok()) << module.status();
      EXPECT_TRUE(HasSortWidth(**module, 8192));
    }
  }
}

TEST(SortPrefixPolicy, RepeatedPassDoesNotSplitAgain) {
  auto module = RewritePrefix("s32", 50257, 50);
  ASSERT_TRUE(module.ok()) << module.status();
  se::DeviceDescription device;
  device.set_rocm_compute_capability("gfx936");
  auto changed = SortRewriter(device).Run(module->get());
  ASSERT_TRUE(changed.ok()) << changed.status();
  EXPECT_FALSE(*changed);
}

TEST(SortPrefixPolicy, UsesComparatorKeyInsteadOfFirstOperand) {
  auto module = RewritePrefix("f32", 50257, 37, 3, true, true, "gfx936", false,
                              false, true, true);
  ASSERT_TRUE(module.ok()) << module.status();
  EXPECT_FALSE(HasSortWidth(**module, 50257));
  EXPECT_TRUE(HasSortWidth(**module, 1024));
}

TEST(SortPrefixPolicy, PacksHalfOrdinalsWithoutChangingValueBitsOrStableTies) {
  for (bool descending : {false, true}) {
    auto module = RewritePrefix("f16", 8193, 64, 0, true, descending, "gfx936",
                                false, false, true, false, true, false);
    ASSERT_TRUE(module.ok()) << module.status();
    const std::vector<uint16_t> patterns = {
        0,      0x8000, 1,      0x8001, 0x3ff,  0x83ff, 0x3c00, 0xbc00,
        0x7c00, 0xfc00, 0x7c01, 0xfc01, 0x7e01, 0xfe01, 0x7fff, 0xffff};
    std::vector<half> values(8193);
    for (int64_t i = 0; i < values.size(); ++i)
      values[i] = absl::bit_cast<half>(patterns[i % patterns.size()]);
    Literal input = LiteralUtil::CreateR1<half>(values);
    HloEvaluator evaluator;
    auto before = evaluator.Evaluate(**module, {&input});
    ASSERT_TRUE(before.ok()) << before.status();
    se::DeviceDescription device;
    device.set_rocm_compute_capability("gfx936");
    auto changed = SortRewriter(device).Run(module->get());
    ASSERT_TRUE(changed.ok()) << changed.status();
    EXPECT_TRUE(*changed);
    ASSERT_TRUE(HloVerifier(false, false).Run(module->get()).ok());
    HloEvaluator after_evaluator;
    auto after = after_evaluator.Evaluate(**module, {&input});
    ASSERT_TRUE(after.ok()) << after.status();
    EXPECT_EQ(before->ToProto().SerializeAsString(),
              after->ToProto().SerializeAsString());
    for (const HloInstruction* inst :
         (*module)->entry_computation()->instructions()) {
      if (inst->opcode() == HloOpcode::kSort)
        EXPECT_EQ(inst->operand(0)->shape().element_type(), S32);
    }
  }
}

TEST(SortPrefixPolicy, KeepsSingleRowFloatRadixSort) {
  auto module = RewritePrefix("f32", 65537, 50, 1, true);
  ASSERT_TRUE(module.ok()) << module.status();
  EXPECT_TRUE(HasSortWidth(**module, 65537));
}

TEST(SortPrefixPolicy, UsesComparisonSortForShortIntegerPrefixesOnly) {
  for (const std::string dtype : {"s32", "u32"}) {
    auto module = RewritePrefix(dtype, 2500, 50, 16, true);
    ASSERT_TRUE(module.ok()) << module.status();
    for (const HloInstruction* inst :
         (*module)->entry_computation()->instructions()) {
      EXPECT_NE(inst->opcode(), HloOpcode::kCustomCall);
    }
    auto full = RewritePrefix(dtype, 2500, 50, 16, true, true, "gfx936", true);
    ASSERT_TRUE(full.ok()) << full.status();
    bool has_custom_call = false;
    for (const HloInstruction* inst :
         (*full)->entry_computation()->instructions()) {
      has_custom_call |= inst->opcode() == HloOpcode::kCustomCall;
    }
    EXPECT_TRUE(has_custom_call);
  }
}

TEST(SortPrefixPolicy, PreservesIntegerEndpointTiesAcrossTail) {
  for (const std::string dtype : {"s32", "u32"}) {
    for (bool descending : {false, true}) {
      auto module =
          RewritePrefix(dtype, 8193, 50, 0, true, descending, "gfx936", false,
                        false, true, false, true, false);
      ASSERT_TRUE(module.ok()) << module.status();
      Literal input =
          dtype == "s32"
              ? LiteralUtil::CreateR1<int32_t>(std::vector<int32_t>(
                    8193, descending ? INT32_MIN : INT32_MAX))
              : LiteralUtil::CreateR1<uint32_t>(
                    std::vector<uint32_t>(8193, descending ? 0 : UINT32_MAX));
      HloEvaluator before_evaluator;
      auto before = before_evaluator.Evaluate(**module, {&input});
      ASSERT_TRUE(before.ok()) << before.status();
      se::DeviceDescription device;
      device.set_rocm_compute_capability("gfx936");
      auto changed = SortRewriter(device).Run(module->get());
      ASSERT_TRUE(changed.ok()) << changed.status();
      EXPECT_TRUE(*changed);
      ASSERT_TRUE(HloVerifier(false, false).Run(module->get()).ok());
      HloEvaluator after_evaluator;
      auto after = after_evaluator.Evaluate(**module, {&input});
      ASSERT_TRUE(after.ok()) << after.status();
      EXPECT_EQ(before->ToProto().SerializeAsString(),
                after->ToProto().SerializeAsString());
    }
  }
}

bool HasShortTopK(const HloModule& module) {
  for (const HloInstruction* op : module.entry_computation()->instructions()) {
    if (op->opcode() == HloOpcode::kCustomCall &&
        op->custom_call_target() == "__gpu$TopK")
      return true;
  }
  return false;
}

TEST(SortPrefixPolicy, ShortRowsCoverIntegerKeysAndOrdinalPairs) {
  for (const std::string dtype : {"s32", "u32"}) {
    for (int64_t n : {16, 33, 64, 127, 256, 512}) {
      for (int64_t k : {1, 3, 4, 7, 16}) {
        for (bool pairs : {false, true}) {
          auto module = RewritePrefix(dtype, n, k, 7, pairs, true, "gfx936",
                                      false, false, true, false, true);
          ASSERT_TRUE(module.ok()) << module.status();
          EXPECT_TRUE(HasShortTopK(**module)) << dtype << ": " << n << "," << k;
          se::DeviceDescription device;
          device.set_rocm_compute_capability("gfx936");
          auto again = SortRewriter(device).Run(module->get());
          ASSERT_TRUE(again.ok()) << again.status();
          EXPECT_FALSE(*again);
        }
      }
    }
  }
}

TEST(SortPrefixPolicy, ShortRowsPreserveUnsupportedSorts) {
  for (const auto& dims :
       std::vector<std::vector<int64_t>>{{15, 4}, {513, 4}, {64, 17}}) {
    auto module = RewritePrefix("s32", dims[0], dims[1]);
    ASSERT_TRUE(module.ok()) << module.status();
    EXPECT_FALSE(HasShortTopK(**module));
  }
  for (const std::string arch : {"gfx90a", "gfx942", "gfx938"}) {
    auto module = RewritePrefix("s32", 64, 4, 7, false, true, arch);
    ASSERT_TRUE(module.ok()) << module.status();
    EXPECT_FALSE(HasShortTopK(**module));
  }
  for (int variant = 0; variant < 5; ++variant) {
    auto module =
        RewritePrefix("s32", 64, 4, 7, variant >= 3, variant != 0, "gfx936",
                      variant == 1, variant == 2, variant != 4, false, false);
    ASSERT_TRUE(module.ok()) << module.status();
    EXPECT_FALSE(HasShortTopK(**module)) << variant;
  }
}

TEST(SortPrefixPolicy, ShortF16KeepsNativeValues) {
  auto module = RewritePrefix("f16", 64, 4, 8192, true, true, "gfx936", false,
                              false, true, false, true);
  ASSERT_TRUE(module.ok()) << module.status();
  EXPECT_TRUE(HasShortTopK(**module));
  for (const HloInstruction* op :
       (*module)->entry_computation()->instructions()) {
    if (op->opcode() == HloOpcode::kCustomCall &&
        op->custom_call_target() == "__gpu$TopK") {
      EXPECT_EQ(op->operand(0)->shape().element_type(), F16);
    }
  }
  auto unsupported = RewritePrefix("f16", 64, 4, 8192, false);
  ASSERT_TRUE(unsupported.ok()) << unsupported.status();
  EXPECT_FALSE(HasShortTopK(**unsupported));
}

TEST(SortPrefixPolicy, ShortF32RequiresExistingRadixEligibility) {
  for (int64_t batch : {3, 8192}) {
    auto module = RewritePrefix("f32", 64, 4, batch, true, true, "gfx936",
                                false, false, true, false, true);
    ASSERT_TRUE(module.ok()) << module.status();
    EXPECT_EQ(HasShortTopK(**module), batch == 8192);
  }
}

TEST(SortPrefixPolicy, ShortRowsRejectNonStrictComparator) {
  auto original = RewritePrefix("s32", 64, 4, 7, false, true, "gfx936", false,
                                false, true, false, false, false);
  ASSERT_TRUE(original.ok()) << original.status();
  std::string hlo = (*original)->ToString();
  auto pos = hlo.find("direction=GT");
  ASSERT_NE(pos, std::string::npos);
  hlo.replace(pos, 12, "direction=GE");
  auto module = ParseAndReturnUnverifiedModule(hlo);
  ASSERT_TRUE(module.ok()) << module.status();
  se::DeviceDescription device;
  device.set_rocm_compute_capability("gfx936");
  ASSERT_TRUE(SortRewriter(device).Run(module->get()).ok());
  EXPECT_FALSE(HasShortTopK(**module));
}

absl::StatusOr<std::unique_ptr<HloModule>> PackedBf16Module(int64_t n,
                                                            int64_t k,
                                                            int64_t batch = 3) {
  std::string prefix = batch == 0 ? "" : std::to_string(batch) + ",";
  std::string input = "[" + prefix + std::to_string(n) + "]";
  std::string output = "[" + prefix + std::to_string(k) + "]";
  ABSL_ASSIGN_OR_RETURN(
      auto module,
      ParseAndReturnUnverifiedModule(
          "HloModule packed\nENTRY main {\n x = bf16" + input +
          " parameter(0)\n ROOT selected = (bf16" + output + ", s32" + output +
          ") topk(x), k=" + std::to_string(k) + ", largest=true\n}\n"));
  ABSL_RETURN_IF_ERROR(TopkDecomposer().Run(module.get()).status());
  return module;
}

bool HasNativeBf16Topk(const HloModule& module) {
  for (const HloInstruction* op : module.entry_computation()->instructions()) {
    if (op->opcode() == HloOpcode::kCustomCall &&
        op->custom_call_target() == "__gpu$TopK" &&
        op->operand(0)->shape().element_type() == BF16)
      return true;
  }
  return false;
}

TEST(SortPrefixPolicy, RecoversPackedBf16ValuesAndIndices) {
  se::DeviceDescription device;
  device.set_rocm_compute_capability("gfx936");
  for (int64_t batch : {0, 3, 16}) {
    for (int64_t n : {16, 64, 128, 512}) {
      for (int64_t k : {1, 4, 16}) {
        auto module = PackedBf16Module(n, k, batch);
        ASSERT_OK(module.status());
        ASSERT_OK(SortRewriter(device).Run(module->get()).status());
        ASSERT_OK(HloVerifier(false, false).Run(module->get()).status());
        EXPECT_TRUE(HasNativeBf16Topk(**module));
        auto second = SortRewriter(device).Run(module->get());
        ASSERT_OK(second.status());
        EXPECT_FALSE(*second);
      }
    }
  }
}

TEST(SortPrefixPolicy, PackedBf16KeepsEncodedKeyConsumers) {
  auto module = PackedBf16Module(64, 4);
  ASSERT_OK(module.status());
  HloComputation* comp = (*module)->entry_computation();
  HloInstruction* slice = nullptr;
  for (HloInstruction* op : comp->instructions()) {
    if (op->opcode() == HloOpcode::kSlice) slice = op;
  }
  ASSERT_NE(slice, nullptr);
  HloInstruction* consumer =
      comp->AddInstruction(HloInstruction::CreateCustomCall(
          ShapeUtil::MakeShape(S32, {}), {slice}, "consume_packed_keys"));
  Cast<HloCustomCallInstruction>(consumer)->set_custom_call_has_side_effect(
      true);
  se::DeviceDescription device;
  device.set_rocm_compute_capability("gfx936");
  ASSERT_OK(SortRewriter(device).Run(module->get()).status());
  EXPECT_FALSE(HasNativeBf16Topk(**module));
  EXPECT_TRUE(HasShortTopK(**module));
  EXPECT_OK(HloVerifier(false, false).Run(module->get()).status());
}

TEST(SortPrefixPolicy, PackedBf16RejectsDifferentEncoding) {
  for (int variant = 0; variant < 2; ++variant) {
    auto module = PackedBf16Module(64, 4);
    ASSERT_OK(module.status());
    HloComputation* comp = (*module)->entry_computation();
    HloInstruction* target = nullptr;
    for (HloInstruction* op : comp->instructions()) {
      if (op->opcode() == HloOpcode::kIota && variant == 0) target = op;
      if (op->opcode() == HloOpcode::kConstant && variant == 1 &&
          op->literal().Get<int32_t>({}) == -65536)
        target = op;
    }
    ASSERT_NE(target, nullptr);
    HloInstruction* scalar = comp->AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<int32_t>(0)));
    HloInstruction* replacement =
        variant == 0 ? comp->AddInstruction(HloInstruction::CreateBroadcast(
                           target->shape(), scalar, {}))
                     : scalar;
    ASSERT_OK(comp->ReplaceInstruction(target, replacement));
    se::DeviceDescription device;
    device.set_rocm_compute_capability("gfx936");
    ASSERT_OK(SortRewriter(device).Run(module->get()).status());
    EXPECT_FALSE(HasNativeBf16Topk(**module));
    EXPECT_OK(HloVerifier(false, false).Run(module->get()).status());
  }
}

TEST(SortPrefixPolicy, PackedBf16RetainsArchitectureAndShapeGates) {
  for (const std::string arch : {"gfx936", "gfx938", "gfx942"}) {
    for (int64_t n : {15, 64, 513}) {
      auto module = PackedBf16Module(n, 4);
      ASSERT_OK(module.status());
      se::DeviceDescription device;
      device.set_rocm_compute_capability(arch);
      ASSERT_OK(SortRewriter(device).Run(module->get()).status());
      EXPECT_EQ(HasNativeBf16Topk(**module), arch == "gfx936" && n == 64);
    }
  }
}

TEST(SortPrefixPolicy, PackedBf16RetainsPackingControlDependencies) {
  auto module = PackedBf16Module(64, 4);
  ASSERT_OK(module.status());
  HloComputation* comp = (*module)->entry_computation();
  HloInstruction* bitcast = nullptr;
  for (HloInstruction* op : comp->instructions()) {
    if (op->opcode() == HloOpcode::kBitcastConvert &&
        op->operand(0)->opcode() == HloOpcode::kConvert)
      bitcast = op;
  }
  ASSERT_NE(bitcast, nullptr);
  HloInstruction* barrier = comp->AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<int32_t>(0)));
  ASSERT_OK(barrier->AddControlDependencyTo(bitcast));
  se::DeviceDescription device;
  device.set_rocm_compute_capability("gfx936");
  ASSERT_OK(SortRewriter(device).Run(module->get()).status());
  EXPECT_FALSE(HasNativeBf16Topk(**module));
  EXPECT_EQ(bitcast->control_predecessors().size(), 1);
  EXPECT_OK(HloVerifier(false, false).Run(module->get()).status());
}

}  // namespace
}  // namespace xla::gpu
