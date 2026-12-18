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

#ifndef XLA_STREAM_EXECUTOR_ROCM_TOPK_KERNEL_ROCM_COMMON_CU_H_
#define XLA_STREAM_EXECUTOR_ROCM_TOPK_KERNEL_ROCM_COMMON_CU_H_

// This file contains bespoke and optimized implementation for TopK shapes. When
// adding support for new shapes/dtypes, you also need to modify the rewriter
// on topk_specializer.cc for these changes to be picked up.

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "xla/types.h"
#include "xla/stream_executor/gpu/gpu_kernel_registry.h"
#include "xla/stream_executor/gpu/topk_kernel.h"
#include "xla/stream_executor/kernel_symbol_registry.h"
#include "xla/stream_executor/rocm/rocm_platform_id.h"
#include "xla/tsl/lib/math/math_util.h"

// https://rocm.docs.amd.com/en/latest/about/release-notes.html#amdgpu-wavefront-size-compiler-macro-deprecation
#if defined(__GFX9__)
#define WAVEFRONT_SIZE 64
#else
#define WAVEFRONT_SIZE 32
#endif

namespace stream_executor::rocm {

enum class ShflType { kSync, kUp, kDown, kXor };

template <ShflType Type, class NT>
__device__ __forceinline__ NT GpuShuffle(NT val, uint32_t idx,
                                         uint32_t allmsk = 0xffffffffu) {
  constexpr uint32_t SZ =
      tsl::MathUtil::CeilOfRatio(sizeof(NT), sizeof(uint32_t));
  union S {
    NT v;
    uint32_t d[SZ];
  };
  S in{val}, res{};

#pragma unroll
  for (uint32_t i = 0; i < SZ; i++) {
    if constexpr (Type == ShflType::kSync)
      res.d[i] = __shfl(in.d[i], idx);
    else if constexpr (Type == ShflType::kUp)
      res.d[i] = __shfl_up(in.d[i], idx);
    else if constexpr (Type == ShflType::kDown)
      res.d[i] = __shfl_down(in.d[i], idx);
    else if constexpr (Type == ShflType::kXor)
      res.d[i] = __shfl_xor(in.d[i], idx);
  }
  return res.v;
}

// Default implementation for KV holder. Useful for testing while adding support
// for a new type, but generally bitpacking those values is more efficient. See
// implementations below.
template <typename T, typename V>
struct Descending {
  struct KVT {
    T key;
    V idx;
  };

  __device__ __forceinline__ static bool cmp(const KVT& lhs, const KVT& rhs) {
    return lhs.key == rhs.key ? lhs.idx < rhs.idx : lhs.key > rhs.key;
  }
};

// TopK implements a faster TopK for K < 16.
//
// To compute the final largest K elements, we shard the data threads and each
// of them computes the top k elements for the data in its slice. When all lanes
// in a warp are done with their TopK, we merge all the lane-local topks into
// lane 0 using warp-local reductions. The lane-local topk is computed at
// PerWarpTopK() and the warp reduction is computed in Reduce(). The warp-local
// results are stored in shared memory.
//
// Once all warps are done, we load all previously produced results into a
// single warp and repeat the reduction described above. This is implemented in
// MergeTopKs() and we reuse the Reduce() implementation described above. On
// MergeTopKs we also write the final results to the user-provided buffer.
//
// === Detailed Design
//
// The high level goals of this implementations are:
//  - Low latency for small N (i.e. kilobytes).
//  - High throughput for large N and/or large batch.
//
// Non-goals:
//  - K > 32. Register pressure will be too high.
//  - Sharding over multiple SMs. As explained later, we can use TopK's
//    structure to get this "for free".
//
// The core observation of this implementation is that reading/writing to main
// memory is the bottleneck in usual the Sort/TopK implementations and that for
// K<16 a linear scan with in-register data is faster than using a heap with
// shared memory, especially when K is a power of two.
//
// The heap for K=7 looks like:
//
//             a0
//        a1        a2
//      a3  a4    a5  a6
//
// When performing a push/pop, in the worst case scenario we need to compare it
// with the root, both of its children, and one of the two subtrees. This means
// that using a heap for K=7 only save us 2/7 comparison. Additionally, if the
// tree were unbalanced(e.g. K=8), we would not be able to unroll this
// computation.
//
// If we're using linear insertion, the worst case results in the full K
// comparisons comparisons, but with care all of those values can be kept in
// registers, replacing somewhat load/store instructions with movs. This
// performance are more than enough to surpass the heap.
//
// We split the data evenly over T (<=1024) threads, and use the algorithm above
// to maintain a sorted list of K elements in registers and perform linear
// insertions on every new element. Once a warp is done with their local slice,
// we reduce the slice-local data using shfl and the insertion described above,
// by adding the other lane's TopK results to the local lane. Once the warp is
// done, lane 0 writes its results to shared memory. This step has complexity:
//    theta(k * slice_size + k^2 * log2(k))
//
// On a second pass, we use a single warp to consume the results of the previous
// step and merge them into a final topk, using an analogous algorithm to what
// has been previously described. Complexity of this stage is:
//    theta(k^2 * log2(k)).
//
// This algorithm only uses a single block per batch dimension, but for large N,
// we can split the input into B batches of size N/B, calculate each of their
// topks and then compute a final topk, fixing the indices in the process.
//
// Future improvements:
//  - Use optimal sort/merge networks to reduce the complexity the algorithm and
//    allow better scaling past K=16. This is fairly tricky to implement
//    efficiently, so it was let out of v1.
//

template <size_t K, typename KT, typename VT,
          template <class, class> class Traits = Descending>
struct TopK {
  using Trait = Traits<KT, VT>;
  using KVT = typename Trait::KVT;

  __device__ TopK(void* buffer, int num_outputs)
      : buffer_(reinterpret_cast<KVT*>(buffer)), num_outputs_(num_outputs) {}

  __device__ __forceinline__ uint32_t Idx(uint32_t i) {
    return blockDim.x * i + threadIdx.x;
  }

  // Compute a per-warp topk of a slice of data.
  __device__ void PerWarpTopK(KT* key, int n) {
    KVT tmp[K];
    // TODO(doak): Use bitonic sort.
#pragma unroll
    for (int i = 0; i < K; i++) {
      tmp[i] = {key[Idx(i)], VT(Idx(i))};
    }
#pragma unroll
    for (int i = 0; i < K; i++) {
#pragma unroll
      for (int j = i + 1; j < K; j++) {
        KVT ti = tmp[i];
        KVT tj = tmp[j];
        bool res = Trait::cmp(ti, tj);
        tmp[i] = res ? ti : tj;
        tmp[j] = res ? tj : ti;
      }
    }
    constexpr uint32_t WarpSize = WAVEFRONT_SIZE;

    for (int idx = K; idx < n; idx++) {
      KVT kv{key[Idx(idx)], VT(Idx(idx))};
      Push(tmp, kv);
    }
    Reduce(tmp, WarpSize);

    if (threadIdx.x % WarpSize != 0) return;
    int warp_id = threadIdx.x / WarpSize;
#pragma unroll
    for (int i = 0; i < K; i++) {
      buffer_[i * WarpSize + warp_id] = tmp[i];
    }
  }

  // Merge the per-warp topks into a single topk. The final data is written to
  // `keys` and `idxs`
  __device__ void MergeTopKs(KT* keys, uint32_t* idxs) {
    constexpr uint32_t WarpSize = WAVEFRONT_SIZE;
    KVT tmp[K];
    // We only use one warp for this step.
    if (threadIdx.x >= WarpSize) return;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < K; i++) {
      tmp[i] = buffer_[i * WarpSize + threadIdx.x];
    }
    Reduce(tmp, blockDim.x / WarpSize);
    if (threadIdx.x != 0) return;
    for (int i = 0; i < num_outputs_; ++i) {
      keys[i] = tmp[i].key;
      idxs[i] = tmp[i].idx;
    }
  }

  // Merge `tmp` (a reverse-sorted array) from (0, `num_lanes`) lanes. The
  // resulting array is stored in the tmp array of lane 0. For all other lanes,
  // `tmp` is unspecified after this function is called.
  __device__ __forceinline__ void Reduce(KVT tmp[K], int num_lanes) {
    constexpr uint32_t WarpSize = WAVEFRONT_SIZE;
    int lane_id = threadIdx.x % WarpSize;
    for (int offset = num_lanes / 2; offset > 0; offset /= 2) {
#pragma unroll
      for (int i = 0; i < K; i++) {
        KVT kv = GpuShuffle<ShflType::kDown>(tmp[i], offset);
        if (lane_id >= offset) continue;
        Push(tmp, kv);
      }
    }
  }

  // Given a K-array of previously reverse-sorted KVTs, add kv to it and
  // remove the smallest element of the resulting array. Preserves the sorted
  // order of `tmp`.
  // We are careful to write this code in a way that nvcc/ptxas will use
  // predication rather than branching. If we don't get this right, then we
  // can greatly expands the code size of the generated PTX and SASS by
  // tens of thousands of instructions. This increased the size of the
  // compressed JAX wheel by 25MiB, so be very careful to check the generated
  // code size when changing this function.
  static __device__ __forceinline__ void Push(KVT tmp[K], const KVT& kv) {
    bool p = Trait::cmp(tmp[K - 1], kv);
    tmp[K - 1] = p ? tmp[K - 1] : kv;
#pragma unroll
    for (int i = static_cast<int>(K) - 2; i >= 0; --i) {
      // Note: even though we could exit early as soon as the first time we
      // see a value greater than kv, we don't do this because it makes nvcc
      // generate terrible code.
      bool p = Trait::cmp(tmp[i], kv);
      auto t = tmp[i];
      tmp[i] = p ? tmp[i] : tmp[i + 1];
      tmp[i + 1] = p ? tmp[i + 1] : t;
    }
  }

  KVT* buffer_;
  int num_outputs_;
};

// This shared memory buffer needs to be declared outside of the templated
// Run(), as otherwise it would generate name conflicts from the multiple
// instantiations of Run() from the multiple monomorphizations of Run().
extern __device__ __shared__ int shmem[];

#if defined(__gfx936__)
enum class SmallTopKResult { kComputed, kNonFinite };

// Retain each thread's K candidates, then select one block winner at a time.
template <size_t K, typename T>
__device__ SmallTopKResult SelectFiniteTopK(T* data, int n, T* values,
                                            uint32_t* indices, int k,
                                            uint64_t* scratch) {
  constexpr int kWaveSize = 64;
  uint64_t best[K] = {};
  int non_finite = 0;
  for (uint32_t i = threadIdx.x; i < static_cast<uint32_t>(n);
       i += blockDim.x) {
    float value = static_cast<float>(data[i]);
    // Match the configured floating-point treatment of zero and denormals.
    uint32_t bits = __float_as_uint(value == 0.0f ? 0.0f : value);
    non_finite |= (bits & 0x7f800000u) == 0x7f800000u;
    uint32_t ordered = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    uint64_t item = (static_cast<uint64_t>(ordered) << 32) |
                    (0xffffffffu - static_cast<uint32_t>(i));
#pragma unroll
    for (int j = 0; j < K; ++j) {
      uint64_t previous = best[j];
      best[j] = previous > item ? previous : item;
      item = previous < item ? previous : item;
    }
  }
  if (__syncthreads_or(non_finite)) return SmallTopKResult::kNonFinite;

  int waves = blockDim.x / kWaveSize;
  uint64_t* winner = scratch + waves;
  for (int output = 0; output < k; ++output) {
    uint64_t value = best[0];
#pragma unroll
    for (int offset = kWaveSize / 2; offset > 0; offset /= 2) {
      uint64_t other = GpuShuffle<ShflType::kDown>(value, offset);
      value = value > other ? value : other;
    }
    if (threadIdx.x % kWaveSize == 0) {
      scratch[threadIdx.x / kWaveSize] = value;
    }
    __syncthreads();
    if (threadIdx.x < kWaveSize) {
      value = threadIdx.x < waves ? scratch[threadIdx.x] : 0;
#pragma unroll
      for (int offset = kWaveSize / 2; offset > 0; offset /= 2) {
        uint64_t other = GpuShuffle<ShflType::kDown>(value, offset);
        value = value > other ? value : other;
      }
      if (threadIdx.x == 0) {
        *winner = value;
        uint32_t index = 0xffffffffu - static_cast<uint32_t>(value);
        indices[output] = index;
        values[output] = data[index];
      }
    }
    __syncthreads();
    bool selected = best[0] == *winner;
#pragma unroll
    for (int j = 0; j < K - 1; ++j) {
      best[j] = selected ? best[j + 1] : best[j];
    }
    best[K - 1] = selected ? 0 : best[K - 1];
    __syncthreads();
  }
  return SmallTopKResult::kComputed;
}
#endif

// A wave or subgroup selects a short row; row groups are independent.
template <size_t K, int ItemsPerLane, int RowWidth = 64, typename T>
__device__ __forceinline__ void SelectShortRow(T* data, int n, T* output,
                                               uint32_t* output_indices,
                                               int k) {
  const uint32_t lane = threadIdx.x;
  const uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
  T* input = data + static_cast<size_t>(row) * n;
  uint64_t items[ItemsPerLane];
#pragma unroll
  for (int j = 0; j < ItemsPerLane; ++j) {
    uint32_t index = lane + RowWidth * j;
    uint64_t item = 0;
    if (index < n) {
      uint32_t ordered;
      if constexpr (std::is_same_v<T, int32_t>) {
        ordered = static_cast<uint32_t>(input[index]) ^ 0x80000000u;
      } else if constexpr (std::is_same_v<T, uint32_t>) {
        ordered = input[index];
      } else if constexpr (std::is_same_v<T, xla::half> ||
                           std::is_same_v<T, xla::bfloat16>) {
        // Native F16 total-order sorting distinguishes signed zeros and keeps all NaN/subnormal payload bits.
        uint16_t bits = reinterpret_cast<const uint16_t*>(input)[index];
        ordered = (bits & 0x8000u) ? static_cast<uint16_t>(~bits)
                                   : static_cast<uint16_t>(bits ^ 0x8000u);
      } else {
        float value = static_cast<float>(input[index]);
        uint32_t bits = __float_as_uint(value);
        // Radix ordering preserves subnormal bit patterns.
        if ((bits & 0x7fffffffu) == 0) bits = 0;
        ordered = (bits & 0x80000000u) ? ~bits : bits ^ 0x80000000u;
      }
      item = (static_cast<uint64_t>(ordered) << 32) | (0xffffffffu - index);
    }
    items[j] = item;
  }
#pragma unroll
  for (int out = 0; out < K; ++out) {
    if (out >= k) break;
    uint64_t winner = 0;
#pragma unroll
    for (int j = 0; j < ItemsPerLane; ++j) {
      winner = winner > items[j] ? winner : items[j];
    }
#pragma unroll
    for (int offset = RowWidth / 2; offset > 0; offset /= 2) {
      uint64_t other = GpuShuffle<ShflType::kXor>(winner, offset);
      winner = winner > other ? winner : other;
    }
    if (lane == 0) {
      uint32_t index = 0xffffffffu - static_cast<uint32_t>(winner);
      if constexpr (std::is_same_v<T, xla::bfloat16>) {
        uint16_t bits = reinterpret_cast<const uint16_t*>(input)[index];
        // Match the BF16 -> F32 -> BF16 decode: quiet signaling NaNs while retaining their sign and payload.
        if ((bits & 0x7fffu) > 0x7f80u) bits |= 0x0040u;
        reinterpret_cast<uint16_t*>(
            output)[static_cast<size_t>(row) * k + out] = bits;
      } else {
        output[static_cast<size_t>(row) * k + out] = input[index];
      }
      output_indices[static_cast<size_t>(row) * k + out] = index;
    }
#pragma unroll
    for (int j = 0; j < ItemsPerLane; ++j) {
      items[j] = items[j] == winner ? 0 : items[j];
    }
  }
}

// For 16-bit total-order keys, a 9-bit ordinal and the value fit in U32.
template <size_t K, int ItemsPerLane, typename T>
__device__ __forceinline__ void SelectCompactShortRow(T* data, int n, T* output,
                                                      uint32_t* output_indices,
                                                      int k) {
  constexpr int kWidth = 16;
  const uint32_t lane = threadIdx.x;
  const uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
  const uint16_t* input =
      reinterpret_cast<const uint16_t*>(data) + static_cast<size_t>(row) * n;
  uint32_t items[ItemsPerLane];
#pragma unroll
  for (int j = 0; j < ItemsPerLane; ++j) {
    uint32_t index = lane + kWidth * j;
    uint32_t key = 0;
    if (index < n) {
      uint16_t bits = input[index];
      uint32_t ordered = (bits & 0x8000u)
                             ? static_cast<uint16_t>(~bits)
                             : static_cast<uint16_t>(bits ^ 0x8000u);
      key = (ordered << 9) | (511u - index);
    }
    items[j] = key;
  }
#pragma unroll
  for (int out = 0; out < K; ++out) {
    if (out >= k) break;
    uint32_t winner = 0;
#pragma unroll
    for (int j = 0; j < ItemsPerLane; ++j) {
      winner = winner > items[j] ? winner : items[j];
    }
#pragma unroll
    for (int offset = kWidth / 2; offset > 0; offset /= 2) {
      uint32_t other = __shfl_xor(winner, offset, kWidth);
      winner = winner > other ? winner : other;
    }
    if (lane == 0) {
      uint32_t index = 511u - (winner & 511u);
      uint16_t bits = input[index];
      if constexpr (std::is_same_v<T, xla::bfloat16>) {
        if ((bits & 0x7fffu) > 0x7f80u) bits |= 0x0040u;
      }
      reinterpret_cast<uint16_t*>(output)[static_cast<size_t>(row) * k + out] =
          bits;
      output_indices[static_cast<size_t>(row) * k + out] = index;
    }
#pragma unroll
    for (int j = 0; j < ItemsPerLane; ++j) {
      items[j] = items[j] == winner ? 0 : items[j];
    }
  }
}

#define SHORT_KERNEL_TRAIT(K_VAL, TYPE) \
  stream_executor::gpu::ShortTopKKernel<K_VAL, TYPE>

template <size_t K, typename KT>
__launch_bounds__(256) __global__
    void RunShort(KT* data, int n, KT* result, uint32_t* result_idxs, int k) {
  if constexpr (std::is_same_v<KT, float>) {
    if (n <= 128) {
      if (n <= 64)
        SelectShortRow<K, 4, 16>(data, n, result, result_idxs, k);
      else
        SelectShortRow<K, 8, 16>(data, n, result, result_idxs, k);
      return;
    }
  }
  if constexpr (std::is_same_v<KT, xla::half> ||
                std::is_same_v<KT, xla::bfloat16>) {
    if (n <= 128) {
      if (n <= 64)
        SelectCompactShortRow<K, 4>(data, n, result, result_idxs, k);
      else
        SelectCompactShortRow<K, 8>(data, n, result, result_idxs, k);
      return;
    }
  }
  if (n <= 64)
    SelectShortRow<K, 1>(data, n, result, result_idxs, k);
  else if (n <= 128)
    SelectShortRow<K, 2>(data, n, result, result_idxs, k);
  else if (n <= 256)
    SelectShortRow<K, 4>(data, n, result, result_idxs, k);
  else
    SelectShortRow<K, 8>(data, n, result, result_idxs, k);
}

#define REGISTER_SHORT_TOPK_KERNEL(K_VAL, TYPE)                               \
  GPU_KERNEL_REGISTRY_REGISTER_KERNEL_STATICALLY(                             \
      ShortTopKKernelRocm_K##K_VAL##_##TYPE, SHORT_KERNEL_TRAIT(K_VAL, TYPE), \
      stream_executor::rocm::kROCmPlatformId, ([](size_t arity) {             \
        return stream_executor::KernelLoaderSpec::                            \
            CreateSerializableInProcessSymbolSpec(                            \
                "short_topk_k" #K_VAL "_" #TYPE,                              \
                absl::bit_cast<void*>(&RunShort<K_VAL, TYPE>),                \
                "short_topk_k" #K_VAL "_" #TYPE, arity);                      \
      }));                                                                    \
  KERNEL_SYMBOL_REGISTRY_REGISTER_SYMBOL_STATICALLY(                          \
      short_topk_k##K_VAL##_##TYPE, stream_executor::rocm::kROCmPlatformId,   \
      (&RunShort<K_VAL, TYPE>));

template <size_t K, typename KT, typename VT>
__launch_bounds__(stream_executor::gpu::kTopKMaxThreadsPerBlock, 1) __global__
    void Run(KT* data, int n, KT* result, uint32_t* result_idxs, int k) {
  TopK<K, KT, VT> obj(shmem, k);

  const uint32_t bidx = blockIdx.x;
  auto in = data + n * bidx;
  auto vals_out = result + k * bidx;
  auto idxs_out = result_idxs + k * bidx;
  int slice_size = n / blockDim.x;
  if (threadIdx.x < n % blockDim.x) {
    slice_size++;
  }

#if defined(__gfx936__)
  if constexpr (std::is_same_v<KT, float> || std::is_same_v<KT, xla::half> ||
                std::is_same_v<KT, xla::bfloat16>) {
    if (blockDim.x >= 64 && blockDim.x % 64 == 0 &&
        SelectFiniteTopK<K>(in, n, vals_out, idxs_out, k,
                            reinterpret_cast<uint64_t*>(shmem)) ==
            SmallTopKResult::kComputed) {
      return;
    }
  }
#endif
  obj.PerWarpTopK(in, slice_size);
  obj.MergeTopKs(vals_out, idxs_out);
}

#define KERNEL_TRAIT(K_VAL, TYPE, VT) \
  stream_executor::gpu::TopKKernel<K_VAL, TYPE, VT>
#define REGISTER_TOPK_KERNEL(K_VAL, TYPE, VT)                                 \
  GPU_KERNEL_REGISTRY_REGISTER_KERNEL_STATICALLY(                             \
      TopKKernelRocm_K##K_VAL##_##TYPE##_##VT, KERNEL_TRAIT(K_VAL, TYPE, VT), \
      stream_executor::rocm::kROCmPlatformId, ([](size_t arity) {             \
        return stream_executor::KernelLoaderSpec::                            \
            CreateSerializableInProcessSymbolSpec(                            \
                /*persistent_kernel_name=*/"topk_k" #K_VAL "_" #TYPE "_" #VT, \
                absl::bit_cast<void*>(&Run<K_VAL, TYPE, VT>),                 \
                "topk_k" #K_VAL "_" #TYPE "_" #VT, arity);                    \
      }));                                                                    \
  KERNEL_SYMBOL_REGISTRY_REGISTER_SYMBOL_STATICALLY(                          \
      topk_k##K_VAL##_##TYPE##_##VT, stream_executor::rocm::kROCmPlatformId,  \
      (&Run<K_VAL, TYPE, VT>));


// A 16-bit value, 14-bit ordinal and two flags fit in one register.
template <typename, typename>
struct PackedHalfDescending {
  struct KVT {
    uint32_t item;
  };
  static __device__ __forceinline__ bool cmp(KVT lhs, KVT rhs) {
    return ((lhs.item | rhs.item) & 1u) == 0 && lhs.item > rhs.item;
  }
};

__device__ __forceinline__ void StorePackedHalf(uint32_t item,
                                                xla::half* output,
                                                uint32_t* index) {
  uint32_t ordered = item >> 16;
  uint16_t bits = ordered & 0x8000u ? ordered ^ 0x8000u : ~ordered;
  if (item & 2u) bits |= 0x8000u;
  *reinterpret_cast<uint16_t*>(output) = bits;
  *index = 16383u - ((item >> 2) & 0x3fffu);
}

template <size_t K, bool Final>
__device__ __forceinline__ void SelectPackedHalfWave(
    typename PackedHalfDescending<uint32_t, uint32_t>::KVT (&tmp)[K], int lanes,
    typename PackedHalfDescending<uint32_t, uint32_t>::KVT* buffer,
    xla::half* values, uint32_t* indices, int k) {
  int lane = threadIdx.x % 64;
  uint32_t best[K];
#pragma unroll
  for (int i = 0; i < K; ++i) best[i] = lane < lanes ? tmp[i].item : 0;
  for (int out = 0; out < (Final ? k : K); ++out) {
    uint32_t winner = best[0];
    for (int offset = lanes / 2; offset > 0; offset /= 2) {
      uint32_t other = GpuShuffle<ShflType::kXor>(winner, offset);
      winner = winner > other ? winner : other;
    }
    if (lane == 0) {
      if constexpr (Final)
        StorePackedHalf(winner, values + out, indices + out);
      else
        buffer[out * 64] = {winner};
    }
    bool selected = best[0] == winner;
#pragma unroll
    for (int i = 0; i < K - 1; ++i) {
      best[i] = selected ? best[i + 1] : best[i];
    }
    best[K - 1] = selected ? 0 : best[K - 1];
  }
}

// Requires n == K * blockDim.x, n <= 16384 and a whole number of waves.
template <size_t K>
__launch_bounds__(1024, 1) __global__
    void RunPackedHalf(xla::half* data, int n, xla::half* result,
                       uint32_t* result_idxs, int k) {
  auto in = data + static_cast<size_t>(n) * blockIdx.x;
  auto out = result + static_cast<size_t>(k) * blockIdx.x;
  auto idx = result_idxs + static_cast<size_t>(k) * blockIdx.x;
#if defined(__gfx936__)
  using Selector = TopK<K, uint32_t, uint32_t, PackedHalfDescending>;
  using KVT = typename Selector::KVT;
  Selector selector(shmem, k);
  KVT tmp[K];
  int has_nan = 0;
#pragma unroll
  for (int i = 0; i < K; ++i) {
    uint32_t index = blockDim.x * i + threadIdx.x;
    uint32_t bits = reinterpret_cast<const uint16_t*>(in)[index];
    bool zero = (bits & 0x7fffu) == 0;
    uint32_t zero_sign = zero ? bits >> 15 : 0;
    uint32_t normal = zero ? 0 : bits;
    uint32_t ordered =
        normal & 0x8000u ? (~normal & 0xffffu) : normal ^ 0x8000u;
    uint32_t nan = (bits & 0x7fffu) > 0x7c00u;
    has_nan |= nan;
    tmp[i] = {(ordered << 16) | ((16383u - index) << 2) | (zero_sign << 1) |
              nan};
  }
#pragma unroll
  for (int i = 0; i < K; ++i) {
#pragma unroll
    for (int j = i + 1; j < K; ++j) {
      KVT a = tmp[i], b = tmp[j];
      bool first = Selector::Trait::cmp(a, b);
      tmp[i] = first ? a : b;
      tmp[j] = first ? b : a;
    }
  }
  constexpr int kWaveSize = 64;
  int lane = threadIdx.x % kWaveSize;
  int wave = threadIdx.x / kWaveSize;
  int waves = blockDim.x / kWaveSize;
  int wave_nan = __any(has_nan);
  if (wave_nan) {
    selector.Reduce(tmp, kWaveSize);
    if (lane == 0) {
#pragma unroll
      for (int i = 0; i < K; ++i) {
        selector.buffer_[i * kWaveSize + wave] = tmp[i];
      }
    }
  } else {
    SelectPackedHalfWave<K, false>(tmp, kWaveSize, selector.buffer_ + wave, out,
                                   idx, k);
  }
  int* flags = reinterpret_cast<int*>(selector.buffer_ + (K - 1) * 64 + 32);
  if (lane == 0) flags[wave] = wave_nan;
  __syncthreads();
  if (threadIdx.x >= kWaveSize) return;
  int row_nan = __any(lane < waves ? flags[lane] : 0);
#pragma unroll
  for (int i = 0; i < K; ++i) {
    tmp[i] = lane < waves ? selector.buffer_[i * kWaveSize + lane] : KVT{0};
  }
  if (row_nan) {
    // NaN comparisons are unordered; retain the original merge tree.
    selector.Reduce(tmp, waves);
    if (lane == 0) {
#pragma unroll
      for (int i = 0; i < K; ++i) {
        if (i < k) StorePackedHalf(tmp[i].item, out + i, idx + i);
      }
    }
  } else {
    SelectPackedHalfWave<K, true>(tmp, waves, nullptr, out, idx, k);
  }

#else
  TopK<K, xla::half, uint16_t> selector(shmem, k);
  selector.PerWarpTopK(in, n / blockDim.x);
  selector.MergeTopKs(out, idx);
#endif
}

#define REGISTER_PACKED_HALF_TOPK_KERNEL(K_VAL)                          \
  GPU_KERNEL_REGISTRY_REGISTER_KERNEL_STATICALLY(                        \
      PackedHalfTopKKernelRocm_K##K_VAL,                                 \
      stream_executor::gpu::PackedHalfTopKKernel<K_VAL>,                 \
      stream_executor::rocm::kROCmPlatformId, ([](size_t arity) {        \
        return stream_executor::KernelLoaderSpec::                       \
            CreateSerializableInProcessSymbolSpec(                       \
                "packed_half_topk_k" #K_VAL,                             \
                absl::bit_cast<void*>(&RunPackedHalf<K_VAL>),            \
                "packed_half_topk_k" #K_VAL, arity);                     \
      }));                                                               \
  KERNEL_SYMBOL_REGISTRY_REGISTER_SYMBOL_STATICALLY(                     \
      packed_half_topk_k##K_VAL, stream_executor::rocm::kROCmPlatformId, \
      (&RunPackedHalf<K_VAL>));
}  // namespace stream_executor::rocm

#endif  // XLA_STREAM_EXECUTOR_ROCM_TOPK_KERNEL_ROCM_COMMON_CU_H_
