// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Modified by Hygon Information Technology Co., Ltd., 2026.

/* Copyright 2025 The OpenXLA Authors.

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

#ifndef XLA_STREAM_EXECUTOR_GPU_TOPK_KERNEL_H_
#define XLA_STREAM_EXECUTOR_GPU_TOPK_KERNEL_H_

#include <cstddef>
#include <cstdint>

#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/kernel.h"
#include "xla/types.h"
namespace stream_executor::gpu {

// We perform 2 32-way reductions, which means the largest number of threads per
// block we support is 1024.
static constexpr size_t kTopKMaxThreadsPerBlock = 1024;

// Defines a trait for the TopK kernel that can be used to register
// and look up the kernel in the GPU kernel registry.
template <size_t K, typename KT, typename VT>
struct TopKKernel {
  using KernelType =
      stream_executor::TypedKernel<stream_executor::DeviceAddress<KT>, size_t,
                                   stream_executor::DeviceAddress<KT>,
                                   stream_executor::DeviceAddress<uint32_t>,
                                   size_t>;
};

// A separate short-row entry point keeps its register allocation independent of the general TopK implementation.
template <size_t K, typename KT>
struct ShortTopKKernel {
  using KernelType = typename TopKKernel<K, KT, uint32_t>::KernelType;
};

// A separate entry keeps packed FP16 candidates from changing the register allocation of the general TopK kernel.
template <size_t K>
struct PackedHalfTopKKernel {
  using KernelType = typename TopKKernel<K, xla::half, uint32_t>::KernelType;
};

}  // namespace stream_executor::gpu

#endif  // XLA_STREAM_EXECUTOR_GPU_TOPK_KERNEL_H_
