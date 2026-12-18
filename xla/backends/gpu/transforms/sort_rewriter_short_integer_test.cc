// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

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

#include <cstdint>
#include <memory>
#include <string>
#include "gtest/gtest.h"
#include "absl/status/statusor.h"
#include "xla/backends/gpu/transforms/sort_rewriter.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/stream_executor/device_description.h"

namespace xla::gpu {
namespace {
absl::StatusOr<bool> RunSort(const std::string& key_type, int64_t width,
                           const std::string& arch, bool key_second = false,
                           bool always = false) {
  const std::string dims = "[1024," + std::to_string(width) + "]";
  const std::string comp = key_second
      ? " a = s32[] parameter(0)\n b = s32[] parameter(1)\n c = " + key_type +
        "[] parameter(2)\n d = " + key_type +
        "[] parameter(3)\n ROOT lt = pred[] compare(c,d), direction=LT\n"
      : " a = " + key_type + "[] parameter(0)\n b = " + key_type +
        "[] parameter(1)\n ROOT lt = pred[] compare(a,b), direction=LT\n";
  const std::string entry = key_second
      ? " x = s32" + dims + " parameter(0)\n y = " + key_type + dims +
        " parameter(1)\n ROOT sort = (s32" + dims + ", " + key_type + dims +
        ") sort(x,y), dimensions={1}, is_stable=true, to_apply=compare\n"
      : " x = " + key_type + dims + " parameter(0)\n ROOT sort = " +
        key_type + dims +
        " sort(x), dimensions={1}, is_stable=true, to_apply=compare\n";
  auto parsed = ParseAndReturnUnverifiedModule(
      "HloModule policy\ncompare {\n" + comp + "}\nENTRY main {\n" + entry + "}\n");
  if (!parsed.ok()) return parsed.status();
  stream_executor::DeviceDescription device;
  device.set_rocm_compute_capability(arch);
  SortRewriter::Mode before = SortRewriter::SortMode();
  SortRewriter::SetSortModeForTestingOnly(
      always ? SortRewriter::Mode::kAlways : SortRewriter::Mode::kAuto);
  auto result = SortRewriter(device, /*is_deviceless=*/true,
                            /*is_early_exit_with_layouts=*/true).Run(parsed->get());
  SortRewriter::SetSortModeForTestingOnly(before);
  return result;
}
TEST(ShortIntegerSortPolicy, CoversWidthsAndSignedness) {
  for (const std::string type : {"s32", "u32"}) {
    for (int64_t width : {1, 32, 33, 64, 127, 128, 256, 512, 1023, 1024}) {
      SCOPED_TRACE(type + "/" + std::to_string(width));
      auto result = RunSort(type, width, "gfx936:sramecc+:xnack-");
      ASSERT_TRUE(result.ok()) << result.status();
      EXPECT_FALSE(*result);
    }
  }
}
TEST(ShortIntegerSortPolicy, LeavesLongSegmentsUnchanged) {
  for (int64_t width : {1025, 4096, 32768}) {
    auto result = RunSort("s32", width, "gfx936");
    ASSERT_TRUE(result.ok()) << result.status();
    EXPECT_TRUE(*result);
  }
}
TEST(ShortIntegerSortPolicy, LeavesOtherKeyTypesUnchanged) {
  for (const std::string type : {"s64", "u64", "f32", "f64"}) {
    auto result = RunSort(type, 64, "gfx936");
    ASSERT_TRUE(result.ok()) << result.status();
    EXPECT_TRUE(*result) << type;
  }
}
TEST(ShortIntegerSortPolicy, LeavesUnmeasuredArchitecturesUnchanged) {
  for (const std::string arch : {"gfx938", "gfx90a", "gfx942"}) {
    auto result = RunSort("s32", 64, arch);
    ASSERT_TRUE(result.ok()) << result.status();
    EXPECT_TRUE(*result) << arch;
  }
}
TEST(ShortIntegerSortPolicy, RespectsForcedRewriteMode) {
  auto result = RunSort("s32", 64, "gfx936", false, true);
  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_TRUE(*result);
}
TEST(ShortIntegerSortPolicy, UsesComparatorKeyInsteadOfFirstOperand) {
  auto floating_key = RunSort("f32", 64, "gfx936", true);
  ASSERT_TRUE(floating_key.ok()) << floating_key.status();
  EXPECT_TRUE(*floating_key);
  auto integer_key = RunSort("u32", 64, "gfx936", true);
  ASSERT_TRUE(integer_key.ok()) << integer_key.status();
  EXPECT_FALSE(*integer_key);
}
}  // namespace
}  // namespace xla::gpu
