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

#include "xla/backends/gpu/runtime/topk.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/random/random.h"
#include "absl/strings/ascii.h"
#include "absl/strings/substitute.h"
#include "xla/service/platform_util.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/gpu/kernel_serialization_check.h"
#include "xla/stream_executor/kernel.h"
#include "xla/stream_executor/kernel_args.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/status_matchers.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/platform/test.h"
#include "xla/types.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu::kernel::topk {

using ::testing::Combine;
using ::testing::Values;

template <typename T>
std::vector<T> RandomVecRange(int num_elements, T start, T end) {
  std::vector<T> local;
  local.reserve(num_elements);
  thread_local absl::BitGen gen;
  for (int i = 0; i < num_elements; ++i) {
    local.push_back(absl::Uniform<T>(gen, start, end));
  }
  return local;
}

template <typename T>
std::vector<T> RandomVec(int num_elements) {
  return RandomVecRange(num_elements, static_cast<T>(0),
                        static_cast<T>(num_elements));
}

template <typename T>
std::vector<T> RandomVecNegative(int num_elements) {
  return RandomVecRange(num_elements, -static_cast<T>(num_elements),
                        static_cast<T>(0));
}

PrimitiveType Get(float) { return PrimitiveType::F32; }

PrimitiveType Get(bfloat16) { return PrimitiveType::BF16; }

// Params:
//  - n_kb: number of elements in kilobytes.
//  - k: number of elements to return.
//  - batch_size
//  - offset
using TopKKernelTest = ::testing::TestWithParam<std::tuple<int, int, int, int>>;

// In this test we only check that the TopK logic works with float. For the full
// dtype coverage suite, please add them to topk_test.cc, where we can use XLA
// utilities to simplify the test logic.
TEST_P(TopKKernelTest, TopKFloat) {
  using T = float;

  auto name =
      absl::AsciiStrToUpper(PlatformUtil::CanonicalPlatformName("gpu").value());
  // TODO(intel-tf): Remove this check once specialization for SYCL/oneAPI
  // backend is added.
  if (name == "SYCL") {
    GTEST_SKIP() << "No specialization exists for SYCL/oneAPI backend.";
  }
  se::Platform* platform = se::PlatformManager::PlatformWithName(name).value();
  se::StreamExecutor* executor = platform->ExecutorForDevice(0).value();

  auto stream = executor->CreateStream().value();

  const auto [n_kb, k, batch_size, offset] = GetParam();
  const size_t n = n_kb * 1024 + offset;

  se::DeviceAddress<T> input_buffer =
      executor->AllocateArray<T>(n * batch_size, 0);
  se::DeviceAddress<T> output_values =
      executor->AllocateArray<T>(k * batch_size, 0);
  se::DeviceAddress<uint32_t> output_indices =
      executor->AllocateArray<uint32_t>(k * batch_size, 0);

  auto source = RandomVec<T>(n * batch_size);
  TF_ASSERT_OK(
      stream->Memcpy(&input_buffer, source.data(), n * batch_size * sizeof(T)));
  TF_ASSERT_OK(stream->MemZero(&output_values, k * batch_size * sizeof(T)));
  TF_ASSERT_OK(
      stream->MemZero(&output_indices, k * batch_size * sizeof(uint32_t)));

  TF_ASSERT_OK_AND_ASSIGN(auto desc, platform->DescriptionForDevice(0));
  auto custom_kernel =
      GetTopKKernel("topk", PrimitiveType::F32, n, k, batch_size,
                    platform->Name(), desc->threads_per_warp());

  TF_ASSERT_OK_AND_ASSIGN(auto kernel,
                          executor->LoadKernel(custom_kernel->kernel_spec()));

  // Launch topk kernel with device memory arguments.
  stream_executor::KernelArgsDeviceAddressArray arr(
      std::vector<se::DeviceAddressBase>(
          {input_buffer, output_values, output_indices}),
      custom_kernel->shared_memory_bytes());
  TF_ASSERT_OK(kernel->Launch(custom_kernel->thread_dims(),
                              custom_kernel->block_dims(), stream.get(), arr));

  std::vector<T> got(k);
  ASSERT_TRUE(stream->BlockHostUntilDone().ok());
  for (int i = 0; i < batch_size; i++) {
    TF_ASSERT_OK(stream->Memcpy(got.data(), output_values.GetSlice(k * i, k),
                                k * sizeof(T)));
    std::vector<T> slice(source.data() + n * i, source.data() + n * (i + 1));
    std::sort(slice.begin(), slice.end(), std::greater<T>());
    slice.resize(k);
    EXPECT_THAT(got, ::testing::ElementsAreArray(slice))
        << " k=" << k << ", batch_size=" << batch_size << " i=" << i;
  }
}

TEST_P(TopKKernelTest, TopKPackedNegative) {
  using T = float;

  auto name =
      absl::AsciiStrToUpper(PlatformUtil::CanonicalPlatformName("gpu").value());
  // TODO(intel-tf): Remove this check once specialization for SYCL/oneAPI
  // backend is added.
  if (name == "SYCL") {
    GTEST_SKIP() << "No specialization exists for SYCL/oneAPI backend.";
  }
  se::Platform* platform = se::PlatformManager::PlatformWithName(name).value();
  se::StreamExecutor* executor = platform->ExecutorForDevice(0).value();

  auto stream = executor->CreateStream().value();

  const auto [n_kb, k, batch_size, offset] = GetParam();
  const size_t n = n_kb * 1024 + offset;

  se::DeviceAddress<T> input_buffer =
      executor->AllocateArray<T>(n * batch_size, 0);
  se::DeviceAddress<T> output_values =
      executor->AllocateArray<T>(k * batch_size, 0);
  se::DeviceAddress<uint32_t> output_indices =
      executor->AllocateArray<uint32_t>(k * batch_size, 0);

  auto source = RandomVecNegative<T>(n * batch_size);
  TF_ASSERT_OK(
      stream->Memcpy(&input_buffer, source.data(), n * batch_size * sizeof(T)));
  TF_ASSERT_OK(stream->MemZero(&output_values, k * batch_size * sizeof(T)));
  TF_ASSERT_OK(
      stream->MemZero(&output_indices, k * batch_size * sizeof(uint32_t)));

  TF_ASSERT_OK_AND_ASSIGN(auto desc, platform->DescriptionForDevice(0));
  auto custom_kernel =
      GetTopKKernel("topk", PrimitiveType::F32, n, k, batch_size,
                    platform->Name(), desc->threads_per_warp());

  TF_ASSERT_OK_AND_ASSIGN(auto kernel,
                          executor->LoadKernel(custom_kernel->kernel_spec()));

  // Launch topk kernel with device memory arguments.
  stream_executor::KernelArgsDeviceAddressArray arr(
      std::vector<se::DeviceAddressBase>(
          {input_buffer, output_values, output_indices}),
      custom_kernel->shared_memory_bytes());
  TF_ASSERT_OK(kernel->Launch(custom_kernel->thread_dims(),
                              custom_kernel->block_dims(), stream.get(), arr));

  std::vector<T> got(k);
  ASSERT_TRUE(stream->BlockHostUntilDone().ok());
  for (int i = 0; i < batch_size; i++) {
    TF_ASSERT_OK(stream->Memcpy(got.data(), output_values.GetSlice(k * i, k),
                                k * sizeof(T)));
    std::vector<T> slice(source.data() + n * i, source.data() + n * (i + 1));
    std::sort(slice.begin(), slice.end(), std::greater<T>());
    slice.resize(k);
    EXPECT_THAT(got, ::testing::ElementsAreArray(slice))
        << " k=" << k << ", batch_size=" << batch_size << " i=" << i;
  }
}

TEST_P(TopKKernelTest, EnsureSerializable) {
  auto name =
      absl::AsciiStrToUpper(PlatformUtil::CanonicalPlatformName("gpu").value());
  // TODO(intel-tf): Remove this check once specialization for SYCL/oneAPI
  // backend is added.
  if (name == "SYCL") {
    GTEST_SKIP() << "No specialization exists for SYCL/oneAPI backend.";
  }
  se::Platform* platform = se::PlatformManager::PlatformWithName(name).value();

  const auto [n_kb, k, batch_size, offset] = GetParam();
  const size_t n = n_kb * 1024 + offset;

  TF_ASSERT_OK_AND_ASSIGN(auto desc, platform->DescriptionForDevice(0));
  auto custom_kernel =
      GetTopKKernel("topk", PrimitiveType::F32, n, k, batch_size,
                    platform->Name(), desc->threads_per_warp());

  stream_executor::gpu::VerifyKernelIsSerializable(custom_kernel->kernel_spec(),
                                                   platform->id());
}

namespace {

TEST(TopKPackedHalfTest, MatchesFloatIndicesAndPreservesInputBits) {
  auto name_or = PlatformUtil::CanonicalPlatformName("gpu");
  ABSL_ASSERT_OK(name_or.status());
  std::string name = std::move(name_or).value();
  name = absl::AsciiStrToUpper(name);
  if (name != "ROCM") GTEST_SKIP() << "F16 TopK is registered on ROCm.";
  auto platform_or = se::PlatformManager::PlatformWithName(name);
  ABSL_ASSERT_OK(platform_or.status());
  se::Platform* platform = std::move(platform_or).value();
  auto desc_or = platform->DescriptionForDevice(0);
  ABSL_ASSERT_OK(desc_or.status());
  auto desc = std::move(desc_or).value();
  if (desc->rocm_compute_capability().gfx_version() != "gfx936") {
    GTEST_SKIP() << "F32 fallback candidates are enabled on gfx936.";
  }
  auto executor_or = platform->ExecutorForDevice(0);
  ABSL_ASSERT_OK(executor_or.status());
  se::StreamExecutor* executor = std::move(executor_or).value();
  auto stream_or = executor->CreateStream();
  ABSL_ASSERT_OK(stream_or.status());
  auto stream = std::move(stream_or).value();
  for (int n : {1024, 1025, 2048, 4096, 8192, 8193, 65536}) {
    for (int k : {1, 3, 8, 16}) {
      SCOPED_TRACE(absl::Substitute("n=$0 k=$1", n, k));
      constexpr int kBatch = 4;
      std::vector<half> input(n * kBatch);
      for (int row = 0; row < kBatch; ++row) {
        for (int col = 0; col < n; ++col) {
          uint16_t bits = static_cast<uint16_t>(col * 37);
          if (row == 1) bits = 0x7c01u + col % 1023;       // All NaN payloads.
          if (row == 2) bits = col % 2 ? 0x7c00 : 0xfc00;  // Infinities.
          if (row == 3) bits = col % 2 ? 0x0000 : 0x8000;  // Signed zeros.
          std::memcpy(&input[row * n + col], &bits, sizeof(bits));
        }
      }
      std::vector<float> reference_input(input.begin(), input.end());
      std::vector<half> values(k * kBatch);
      std::vector<float> reference_values(k * kBatch);
      std::vector<uint32_t> indices(k * kBatch), reference_indices(k * kBatch);
      auto run = [&](const auto& source, auto& output, auto& result_indices,
                     PrimitiveType type) {
        using T = typename std::decay_t<decltype(source)>::value_type;
        auto device_input = executor->AllocateArray<T>(n * kBatch, 0);
        auto device_output = executor->AllocateArray<T>(k * kBatch, 0);
        auto device_indices = executor->AllocateArray<uint32_t>(k * kBatch, 0);
        ABSL_ASSERT_OK(stream->Memcpy(&device_input, source.data(),
                                      source.size() * sizeof(T)));
        auto custom_kernel_or = GetTopKKernel("topk", type, n, k, kBatch, name,
                                              desc->threads_per_warp());
        ABSL_ASSERT_OK(custom_kernel_or.status());
        auto custom_kernel = std::move(custom_kernel_or).value();
        se::gpu::VerifyKernelIsSerializable(custom_kernel.kernel_spec(),
                                            platform->id());
        auto kernel_or = executor->LoadKernel(custom_kernel.kernel_spec());
        ABSL_ASSERT_OK(kernel_or.status());
        auto kernel = std::move(kernel_or).value();
        se::KernelArgsDeviceAddressArray args(
            std::vector<se::DeviceAddressBase>(
                {device_input, device_output, device_indices}),
            custom_kernel.shared_memory_bytes());
        ABSL_ASSERT_OK(kernel->Launch(custom_kernel.thread_dims(),
                                      custom_kernel.block_dims(), stream.get(),
                                      args));
        ABSL_ASSERT_OK(stream->Memcpy(output.data(), device_output,
                                      output.size() * sizeof(T)));
        ABSL_ASSERT_OK(
            stream->Memcpy(result_indices.data(), device_indices,
                           result_indices.size() * sizeof(uint32_t)));
        ABSL_ASSERT_OK(stream->BlockHostUntilDone());
        executor->Deallocate(&device_input);
        executor->Deallocate(&device_output);
        executor->Deallocate(&device_indices);
      };
      run(reference_input, reference_values, reference_indices, F32);
      run(input, values, indices, F16);
      ASSERT_FALSE(HasFatalFailure());
      EXPECT_EQ(indices, reference_indices);
      for (int i = 0; i < k * kBatch; ++i) {
        ASSERT_LT(indices[i], n);
        uint16_t actual, expected;
        std::memcpy(&actual, &values[i], sizeof(actual));
        std::memcpy(&expected, &input[(i / k) * n + indices[i]],
                    sizeof(expected));
        EXPECT_EQ(actual, expected) << "output=" << i;
      }
    }
  }
}

}  // namespace
INSTANTIATE_TEST_SUITE_P(TopKTests, TopKKernelTest,
                         Combine(
                             /*n_kb=*/Values(1, 8, 12, 64, 128),
                             /*k=*/Values(1, 2, 8, 16, 7, 12),
                             /*batch_size=*/Values(1, 16, 64, 128),
                             /*offset=*/Values(0, 7, 4)),
                         [](const auto &info) {
                           return absl::Substitute(
                               "n$0KiB_k$1_batch_size$2_offset$3",
                               std::get<0>(info.param), std::get<1>(info.param),
                               std::get<2>(info.param),
                               std::get<3>(info.param));
                         });

} // namespace xla::gpu::kernel::topk
