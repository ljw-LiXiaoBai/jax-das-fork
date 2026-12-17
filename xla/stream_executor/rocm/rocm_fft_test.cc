// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// Tests ROCMFft's out-of-place transforms against a host reference DFT.
//
// Every case runs both states of XLA_ROCM_FFT_COPY_INPUT (off, then on) and
// checks, for both states:
//   * the input buffer is left untouched -- this is what allows
//     ROCMFft to skip the defensive input copy inherited from upstream XLA
//     (see ShouldCopyFftInput() in rocm_fft.cc), while C2R and Z2D always get
//     the copy, at every rank, because DTK hipFFT writes to the input;
//   * the output matches the reference DFT.
// For the real<->complex directions the two states are additionally told apart
// by the scratch bytes each execution asks for, so a broken switch cannot
// silently turn this into a one-legged test, except C2R/Z2D where both states
// copy exactly once.
// Directions covered: R2C and C2R, D2Z and Z2D, C2C forward and inverse. Only
// F32 and F64 exist: XLA's FFT requires F32/F64 for RFFT and C64/C128 for
// FFT/IFFT, so there is no half or bfloat16 path.
// Every direction also runs at ranks 2 and 3 with the same lengths, batches
// and precisions as the rank-1 cases.

#include "xla/stream_executor/rocm/rocm_fft.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_address_allocator.h"
#include "xla/stream_executor/fft.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/rocm/rocm_executor.h"
#include "xla/stream_executor/rocm/rocm_platform_id.h"
#include "xla/stream_executor/scratch_allocator.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/stream_executor_address_allocator.h"

namespace stream_executor {
namespace gpu {
namespace {

constexpr char kCopyInputEnvVar[] = "XLA_ROCM_FFT_COPY_INPUT";

constexpr double kPi = 3.14159265358979323846;

// Deterministic pseudo random values in [-1, 1).
double NextValue(uint64_t* state) {
  *state = *state * 6364136223846793005ULL + 1442695040888963407ULL;
  return static_cast<double>(*state >> 11) / static_cast<double>(1ULL << 52) -
         1.0;
}

// Unnormalized DFT of `x`, evaluated at frequency `k`:
//   forward: sum_j x[j] * exp(-2*pi*i*j*k/n)
//   backward: sum_j x[j] * exp(+2*pi*i*j*k/n)
std::complex<double> DftElement(absl::Span<const std::complex<double>> x, int k,
                                bool forward) {
  const int n = static_cast<int>(x.size());
  const double angle = 2.0 * kPi * static_cast<double>(k) / n;
  const std::complex<double> step(std::cos(angle),
                                  forward ? -std::sin(angle) : std::sin(angle));
  std::complex<double> twiddle = 1.0;
  std::complex<double> sum = 0.0;
  for (int j = 0; j < n; ++j) {
    sum += x[j] * twiddle;
    twiddle *= step;
  }
  return sum;
}

std::vector<std::complex<double>> ToComplex(absl::Span<const double> x) {
  std::vector<std::complex<double>> out(x.size());
  for (size_t i = 0; i < x.size(); ++i) {
    out[i] = x[i];
  }
  return out;
}

// Element count of one batch element with extents `dims`.
int ProductOf(absl::Span<const int> dims) {
  int count = 1;
  for (int d : dims) {
    count *= d;
  }
  return count;
}

// Element count of an R2C or C2R buffer: only the innermost extent is halved.
int HalfComplexCount(absl::Span<const int> dims) {
  int count = dims.back() / 2 + 1;
  for (size_t i = 0; i + 1 < dims.size(); ++i) {
    count *= dims[i];
  }
  return count;
}

// Applies the unnormalized 1D DFT to every line along one axis of a row-major
// tensor with extents `dims`.
void DftAlongAxis(std::vector<std::complex<double>>* data,
                  absl::Span<const int> dims, int axis, bool forward) {
  const int line = dims[axis];
  const int64_t outer = ProductOf(dims.subspan(0, axis));
  const int64_t stride = ProductOf(dims.subspan(axis + 1));
  std::vector<std::complex<double>> line_in(line);
  std::vector<std::complex<double>> line_out(line);
  for (int64_t o = 0; o < outer; ++o) {
    for (int64_t s = 0; s < stride; ++s) {
      for (int j = 0; j < line; ++j) {
        line_in[j] = (*data)[(o * line + j) * stride + s];
      }
      for (int k = 0; k < line; ++k) {
        line_out[k] = DftElement(line_in, k, forward);
      }
      for (int k = 0; k < line; ++k) {
        (*data)[(o * line + k) * stride + s] = line_out[k];
      }
    }
  }
}

// Unnormalized DFT along every axis; the backward direction matches the
// unscaled inverse that hipFFT produces.
std::vector<std::complex<double>> MultiDimDft(
    absl::Span<const std::complex<double>> x, absl::Span<const int> dims,
    bool forward) {
  std::vector<std::complex<double>> out(x.begin(), x.end());
  for (int axis = static_cast<int>(dims.size()) - 1; axis >= 0; --axis) {
    DftAlongAxis(&out, dims, axis, forward);
  }
  return out;
}

template <typename T>
double Magnitude(const T& value) {
  return std::abs(std::complex<double>(value));
}

// Compares the transform output against the host reference.
template <typename OutT>
void ExpectOutputMatches(absl::Span<const OutT> actual,
                         absl::Span<const OutT> expected, double rtol,
                         const std::string& context) {
  ASSERT_EQ(actual.size(), expected.size()) << context;
  double scale = 1.0;
  for (const OutT& value : expected) {
    scale = std::max(scale, Magnitude(value));
  }
  const double tolerance = rtol * scale;
  ASSERT_TRUE(std::isfinite(tolerance))
      << context << ": the reference output is not finite";
  int mismatch_count = 0;
  for (size_t i = 0; i < actual.size(); ++i) {
    const double error = Magnitude(actual[i] - expected[i]);
    // `error > tolerance` is false for NaN, so a NaN element would pass; any
    // non-finite error has to be a mismatch.
    if (!std::isfinite(error) || error > tolerance) {
      if (mismatch_count < 5) {
        if (std::isfinite(error)) {
          ADD_FAILURE() << context << ": element " << i << " expected "
                        << expected[i] << ", got " << actual[i] << " (error "
                        << error << " > tolerance " << tolerance << ")";
        } else {
          ADD_FAILURE() << context << ": element " << i << " expected "
                        << expected[i] << ", got " << actual[i]
                        << " (non-finite error)";
        }
      }
      ++mismatch_count;
    }
  }
  EXPECT_EQ(mismatch_count, 0)
      << context << ": " << mismatch_count << " of " << actual.size()
      << " output elements are outside the tolerance " << tolerance;
}

// Transform length of one batch element in the input buffer, as hipFFT sees it.
int InputExtent(fft::Type type, int n) {
  if (type == fft::Type::kC2R || type == fft::Type::kZ2D) {
    return n / 2 + 1;
  }
  return n;
}

// Transform length of one batch element in the output buffer.
int OutputExtent(fft::Type type, int n) {
  if (type == fft::Type::kR2C || type == fft::Type::kD2Z) {
    return n / 2 + 1;
  }
  return n;
}

// Only the real<->complex entry point (ROCMFft::DoFftInternal) can copy the
// input; C2C goes through DoFftWithDirectionInternal and never does.
bool HasInputCopy(fft::Type type) {
  return type == fft::Type::kR2C || type == fft::Type::kC2R ||
         type == fft::Type::kD2Z || type == fft::Type::kZ2D;
}

// Names a transform together with its precision, which hipFFT encodes in the
// type itself: R2C/C2R/C2C are f32, D2Z/Z2D/Z2Z are f64.
const char* FftTypeName(fft::Type type) {
  switch (type) {
    case fft::Type::kR2C:
      return "R2C f32";
    case fft::Type::kC2R:
      return "C2R f32";
    case fft::Type::kD2Z:
      return "D2Z f64";
    case fft::Type::kZ2D:
      return "Z2D f64";
    case fft::Type::kC2CForward:
      return "C2C forward f32";
    case fft::Type::kC2CInverse:
      return "C2C inverse f32";
    case fft::Type::kZ2ZForward:
      return "Z2Z forward f64";
    case fft::Type::kZ2ZInverse:
      return "Z2Z inverse f64";
    default:
      return "unknown";
  }
}

std::string Describe(fft::Type type, int n, int batch) {
  return absl::StrCat(FftTypeName(type), " n=", n, " batch=", batch);
}

// Names a multi-dimensional case, e.g. "R2C f32 dims=1000x16 batch=3".
std::string Describe(fft::Type type, absl::Span<const int> dims, int batch) {
  std::string extents;
  for (size_t i = 0; i < dims.size(); ++i) {
    if (i > 0) {
      absl::StrAppend(&extents, "x");
    }
    absl::StrAppend(&extents, dims[i]);
  }
  return absl::StrCat(FftTypeName(type), " dims=", extents, " batch=", batch);
}

// Dispatches to the fft::FftSupport overload matching the element types.
bool RunFft(fft::FftSupport* fft, Stream* stream, fft::Plan* plan,
            const DeviceAddress<float>& input,
            DeviceAddress<std::complex<float>>* output) {
  return fft->DoFft(stream, plan, input, output);
}
bool RunFft(fft::FftSupport* fft, Stream* stream, fft::Plan* plan,
            const DeviceAddress<double>& input,
            DeviceAddress<std::complex<double>>* output) {
  return fft->DoFft(stream, plan, input, output);
}
bool RunFft(fft::FftSupport* fft, Stream* stream, fft::Plan* plan,
            const DeviceAddress<std::complex<float>>& input,
            DeviceAddress<float>* output) {
  return fft->DoFft(stream, plan, input, output);
}
bool RunFft(fft::FftSupport* fft, Stream* stream, fft::Plan* plan,
            const DeviceAddress<std::complex<double>>& input,
            DeviceAddress<double>* output) {
  return fft->DoFft(stream, plan, input, output);
}
bool RunFft(fft::FftSupport* fft, Stream* stream, fft::Plan* plan,
            const DeviceAddress<std::complex<float>>& input,
            DeviceAddress<std::complex<float>>* output) {
  return fft->DoFft(stream, plan, input, output);
}
bool RunFft(fft::FftSupport* fft, Stream* stream, fft::Plan* plan,
            const DeviceAddress<std::complex<double>>& input,
            DeviceAddress<std::complex<double>>* output) {
  return fft->DoFft(stream, plan, input, output);
}

// Scratch allocator that records how much memory the FFT asked for, so the test
// can tell whether the defensive input copy happened.
class CountingScratchAllocator : public ScratchAllocator {
 public:
  CountingScratchAllocator(int device_ordinal,
                           DeviceAddressAllocator* allocator)
      : inner_(device_ordinal, allocator) {}

  int64_t GetMemoryLimitInBytes() override {
    return inner_.GetMemoryLimitInBytes();
  }

  absl::StatusOr<DeviceAddress<uint8_t>> AllocateBytes(
      int64_t byte_size) override {
    requested_bytes_ += byte_size;
    return inner_.AllocateBytes(byte_size);
  }

  int64_t requested_bytes() const { return requested_bytes_; }

  // Drops what was counted so far, so a single execution can be measured on
  // its own instead of accumulating the plan's work area requests.
  void Reset() { requested_bytes_ = 0; }

 private:
  OwningScratchAllocator<2> inner_;
  int64_t requested_bytes_ = 0;
};

// Runs the plan once and verifies the input buffer and the output.
template <typename InT, typename OutT>
void ExecuteAndCheck(Stream* stream, fft::FftSupport* fft, fft::Plan* plan,
                     const DeviceAddress<InT>& input_device,
                     DeviceAddress<OutT>& output_device,
                     absl::Span<const InT> input_host,
                     absl::Span<const OutT> expected_host, double rtol,
                     const std::string& context) {
  ASSERT_TRUE(RunFft(fft, stream, plan, input_device, &output_device))
      << context;
  ASSERT_OK(stream->BlockHostUntilDone()) << context;

  // 1) The transform must not have written to its input buffer.
  std::vector<InT> input_back(input_host.size());
  ASSERT_OK(stream->Memcpy(input_back.data(), input_device,
                           input_host.size() * sizeof(InT)))
      << context;
  ASSERT_OK(stream->BlockHostUntilDone()) << context;
  EXPECT_EQ(std::memcmp(input_back.data(), input_host.data(),
                        input_host.size() * sizeof(InT)),
            0)
      << context << ": the out-of-place transform modified its input buffer";

  // 2) The results must match the reference DFT.
  std::vector<OutT> output_host(expected_host.size());
  ASSERT_OK(stream->Memcpy(output_host.data(), output_device,
                           expected_host.size() * sizeof(OutT)))
      << context;
  ASSERT_OK(stream->BlockHostUntilDone()) << context;
  ExpectOutputMatches<OutT>(output_host, expected_host, rtol, context);
}

// Runs one out-of-place transform with the input copy disabled and then with it
// enabled, checking the input buffer and the output in both states.
template <typename InT, typename OutT>
void RunOutOfPlaceFftDims(StreamExecutor* executor, Stream* stream,
                          fft::FftSupport* fft,
                          StreamExecutorAddressAllocator* memory_allocator,
                          fft::Type type, absl::Span<const int> dims,
                          int batch, absl::Span<const InT> input_host,
                          absl::Span<const OutT> expected_host, double rtol,
                          const std::string& context) {
  const int rank = static_cast<int>(dims.size());
  ASSERT_GE(rank, 1);
  ASSERT_LE(rank, 3);
  // Only the innermost extent changes for real<->complex transforms; the
  // others pass through, exactly as fft_thunk.cc builds the plan.
  uint64_t elem_count[3];
  uint64_t input_embed[3];
  uint64_t output_embed[3];
  uint64_t input_distance = 1;
  uint64_t output_distance = 1;
  for (int i = 0; i < rank; ++i) {
    elem_count[i] = static_cast<uint64_t>(dims[i]);
    input_embed[i] = static_cast<uint64_t>(
        i + 1 == rank ? InputExtent(type, dims[i]) : dims[i]);
    output_embed[i] = static_cast<uint64_t>(
        i + 1 == rank ? OutputExtent(type, dims[i]) : dims[i]);
    input_distance *= input_embed[i];
    output_distance *= output_embed[i];
  }
  ASSERT_EQ(input_host.size(), static_cast<uint64_t>(batch) * input_distance)
      << context;
  ASSERT_EQ(expected_host.size(),
            static_cast<uint64_t>(batch) * output_distance)
      << context;

  DeviceAddress<InT> input_device =
      executor->AllocateArray<InT>(input_host.size(), /*memory_space=*/0);
  DeviceAddress<OutT> output_device =
      executor->AllocateArray<OutT>(expected_host.size(), /*memory_space=*/0);
  ASSERT_NE(input_device.opaque(), nullptr) << context;
  ASSERT_NE(output_device.opaque(), nullptr) << context;
  ASSERT_OK(stream->Memcpy(&input_device, input_host.data(),
                           input_host.size() * sizeof(InT)))
      << context;

  // The same plan the GPU thunk builds (xla/backends/gpu/runtime/fft_thunk.cc):
  // explicit embeds and distances, out-of-place, with the work area coming
  // from a scratch allocator.
  const int64_t device_ordinal = executor->device_ordinal();
  CountingScratchAllocator scratch_without_copy(device_ordinal,
                                                memory_allocator);
  std::unique_ptr<fft::Plan> plan = fft->CreateBatchedPlanWithScratchAllocator(
      stream, rank, elem_count, input_embed, /*input_stride=*/1,
      /*input_distance=*/input_distance, output_embed, /*output_stride=*/1,
      /*output_distance=*/output_distance, type, /*in_place_fft=*/false, batch,
      &scratch_without_copy);
  ASSERT_NE(plan, nullptr) << context;

  // Default state: hipFFT gets the input pointer directly. The plan's work area
  // was requested when the plan was created, so reset the counter to measure
  // what this one execution asks for.
  unsetenv(kCopyInputEnvVar);
  scratch_without_copy.Reset();
  ExecuteAndCheck(stream, fft, plan.get(), input_device, output_device,
                  input_host, expected_host, rtol,
                  absl::StrCat(context, " copy_input=0"));
  const int64_t bytes_without_copy = scratch_without_copy.requested_bytes();

  // Escape hatch: ROCMFft copies the input before handing it to hipFFT.
  setenv(kCopyInputEnvVar, "1", /*overwrite=*/1);
  CountingScratchAllocator scratch_with_copy(device_ordinal, memory_allocator);
  fft->UpdatePlanWithScratchAllocator(stream, plan.get(), &scratch_with_copy);
  // Same as above: UpdatePlanWithScratchAllocator re-requests the work area.
  scratch_with_copy.Reset();
  ExecuteAndCheck(stream, fft, plan.get(), input_device, output_device,
                  input_host, expected_host, rtol,
                  absl::StrCat(context, " copy_input=1"));
  unsetenv(kCopyInputEnvVar);
  const int64_t bytes_with_copy = scratch_with_copy.requested_bytes();

  std::cout << "covered: " << context << " [copy_input=0,1]" << std::endl;

  // bytes_* above count only what one execution requested beyond the work area,
  // which can be the input copy and nothing else. Out-of-place transforms copy
  // at most once, so each state has to request exactly the input size when it
  // copies and nothing at all when it does not.
  const int64_t input_bytes =
      static_cast<int64_t>(input_host.size() * sizeof(InT));
  if (type == fft::Type::kC2R || type == fft::Type::kZ2D) {
    // DTK hipFFT writes to the out-of-place input here, so every execution
    // copies once, no matter how the env switch is set.
    EXPECT_EQ(bytes_without_copy, input_bytes)
        << context << ": " << kCopyInputEnvVar
        << "=0 still has to run C2R/Z2D on a copied input";
    EXPECT_EQ(bytes_with_copy, input_bytes)
        << context << ": " << kCopyInputEnvVar
        << "=1 must copy a C2R/Z2D input exactly once, not skip or double it";
  } else if (HasInputCopy(type)) {
    EXPECT_EQ(bytes_without_copy, 0)
        << context << ": the input was copied although " << kCopyInputEnvVar
        << " is unset";
    EXPECT_EQ(bytes_with_copy, input_bytes)
        << context << ": the input copy was not performed exactly once for "
        << kCopyInputEnvVar << "=1";
  } else {
    EXPECT_EQ(bytes_without_copy, 0)
        << context << ": complex to complex transforms never copy the input";
    EXPECT_EQ(bytes_with_copy, 0)
        << context << ": " << kCopyInputEnvVar
        << " must not affect complex to complex transforms";
  }

  executor->Deallocate(&input_device);
  executor->Deallocate(&output_device);
}

// Rank-1 convenience wrapper for the existing 1D cases.
template <typename InT, typename OutT>
void RunOutOfPlaceFft(StreamExecutor* executor, Stream* stream,
                      fft::FftSupport* fft,
                      StreamExecutorAddressAllocator* memory_allocator,
                      fft::Type type, int n, int batch,
                      absl::Span<const InT> input_host,
                      absl::Span<const OutT> expected_host, double rtol,
                      const std::string& context) {
  const int dims[1] = {n};
  RunOutOfPlaceFftDims(executor, stream, fft, memory_allocator, type,
                       absl::MakeConstSpan(dims, 1), batch, input_host,
                       expected_host, rtol, context);
}

class RocmFftOutOfPlaceTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_OK_AND_ASSIGN(Platform * platform, PlatformManager::PlatformWithId(
                                                  rocm::kROCmPlatformId));
    executor_.emplace(platform, /*device_ordinal=*/0);
    ASSERT_OK(executor_->Init());
    ASSERT_OK_AND_ASSIGN(stream_, executor_->CreateStream(std::nullopt));
    fft_ = executor_->AsFft();
    ASSERT_NE(fft_, nullptr) << "ROCm FFT support is not registered";
    memory_allocator_ =
        std::make_unique<StreamExecutorAddressAllocator>(&executor_.value());
  }

  // Deterministic real signal of `n` values per batch element.
  std::vector<double> MakeSignal(int n, int batch, uint64_t seed) {
    std::vector<double> signal(static_cast<size_t>(n) * batch);
    uint64_t state = seed + static_cast<uint64_t>(n) * 1000 + batch;
    for (double& value : signal) {
      value = NextValue(&state);
    }
    return signal;
  }

  // Expected forward spectrum of one batch row, `m = n / 2 + 1` bins.
  std::vector<std::complex<double>> HalfSpectrum(absl::Span<const double> row,
                                                 int m) {
    const std::vector<std::complex<double>> complex_row = ToComplex(row);
    std::vector<std::complex<double>> spectrum(m);
    for (int k = 0; k < m; ++k) {
      spectrum[k] = DftElement(complex_row, k, /*forward=*/true);
    }
    return spectrum;
  }

  // Deterministic real tensor of `batch` elements with extents `dims`.
  std::vector<double> MakeSignal(absl::Span<const int> dims, int batch,
                                 uint64_t seed) {
    const int elems = ProductOf(dims);
    std::vector<double> signal(static_cast<size_t>(elems) * batch);
    uint64_t state = seed + static_cast<uint64_t>(elems) * 1000 + batch;
    for (double& value : signal) {
      value = NextValue(&state);
    }
    return signal;
  }

  // Expected forward spectrum of one element; only the innermost axis is
  // truncated, as R2C outputs are.
  std::vector<std::complex<double>> HalfSpectrum(
      absl::Span<const double> element, absl::Span<const int> dims) {
    const std::vector<std::complex<double>> full =
        MultiDimDft(ToComplex(element), dims, /*forward=*/true);
    const int n_last = dims.back();
    const int m = n_last / 2 + 1;
    const int leading = ProductOf(dims.subspan(0, dims.size() - 1));
    std::vector<std::complex<double>> half(static_cast<size_t>(leading) * m);
    for (int l = 0; l < leading; ++l) {
      for (int k = 0; k < m; ++k) {
        half[l * m + k] = full[l * n_last + k];
      }
    }
    return half;
  }

  std::optional<RocmExecutor> executor_;
  std::unique_ptr<Stream> stream_;
  fft::FftSupport* fft_ = nullptr;
  std::unique_ptr<StreamExecutorAddressAllocator> memory_allocator_;
};

TEST_F(RocmFftOutOfPlaceTest, RejectsMissingOrFailedInputCopyAllocation) {
  struct Scratch : CountingScratchAllocator {
    using CountingScratchAllocator::CountingScratchAllocator;
    absl::StatusOr<DeviceAddress<uint8_t>> AllocateBytes(int64_t bytes) override {
      if (fail) return absl::ResourceExhaustedError("No space for input copy");
      return CountingScratchAllocator::AllocateBytes(bytes);
    }
    bool fail = false;
  } scratch(executor_->device_ordinal(), memory_allocator_.get());

  uint64_t n = 16;
  auto input = executor_->AllocateArray<std::complex<float>>(n / 2 + 1, 0);
  auto output = executor_->AllocateArray<float>(n, 0);
  ASSERT_FALSE(input.is_null());
  ASSERT_FALSE(output.is_null());
  for (bool use_allocator : {false, true}) {
    auto plan = fft_->CreateBatchedPlanWithScratchAllocator(
        stream_.get(), 1, &n, nullptr, 1, n / 2 + 1, nullptr, 1, n,
        fft::Type::kC2R, false, 1, use_allocator ? &scratch : nullptr);
    ASSERT_NE(plan, nullptr);
    scratch.fail = true;
    EXPECT_FALSE(fft_->DoFft(stream_.get(), plan.get(), input, &output));
    scratch.fail = false;
  }
  executor_->Deallocate(&input);
  executor_->Deallocate(&output);
}

TEST_F(RocmFftOutOfPlaceTest, RealToComplexFloat) {
  for (int n : {16, 128, 1000}) {
    for (int batch : {1, 3}) {
      const int m = n / 2 + 1;
      const std::vector<double> signal = MakeSignal(n, batch, /*seed=*/42);
      const std::vector<float> input_host(signal.begin(), signal.end());
      std::vector<std::complex<float>> expected(static_cast<size_t>(m) * batch);
      for (int b = 0; b < batch; ++b) {
        const std::vector<std::complex<double>> spectrum = HalfSpectrum(
            absl::MakeConstSpan(signal).subspan(static_cast<size_t>(b) * n, n),
            m);
        for (int k = 0; k < m; ++k) {
          expected[b * m + k] = spectrum[k];
        }
      }
      RunOutOfPlaceFft<float, std::complex<float>>(
          &executor_.value(), stream_.get(), fft_, memory_allocator_.get(),
          fft::Type::kR2C, n, batch, input_host, expected, /*rtol=*/1e-4,
          Describe(fft::Type::kR2C, n, batch));
    }
  }
}

TEST_F(RocmFftOutOfPlaceTest, RealToComplexFloat2d) {
  const std::vector<std::vector<int>> kDims = {
      {16, 16}, {128, 128}, {1000, 16}, {16, 1000}};
  for (const std::vector<int>& dims : kDims) {
    for (int batch : {1, 3}) {
      const int elems = ProductOf(dims);
      const int out_elems = HalfComplexCount(dims);
      const std::vector<double> signal = MakeSignal(dims, batch, /*seed=*/42);
      const std::vector<float> input_host(signal.begin(), signal.end());
      std::vector<std::complex<float>> expected(
          static_cast<size_t>(out_elems) * batch);
      for (int b = 0; b < batch; ++b) {
        const std::vector<std::complex<double>> spectrum = HalfSpectrum(
            absl::MakeConstSpan(signal).subspan(static_cast<size_t>(b) * elems,
                                                elems),
            dims);
        for (int k = 0; k < out_elems; ++k) {
          expected[b * out_elems + k] = spectrum[k];
        }
      }
      RunOutOfPlaceFftDims<float, std::complex<float>>(
          &executor_.value(), stream_.get(), fft_, memory_allocator_.get(),
          fft::Type::kR2C, dims, batch, input_host, expected, /*rtol=*/1e-4,
          Describe(fft::Type::kR2C, dims, batch));
    }
  }
}

TEST_F(RocmFftOutOfPlaceTest, RealToComplexFloat3d) {
  const std::vector<std::vector<int>> kDims = {
      {16, 16, 16}, {128, 128, 16}, {1000, 16, 16}, {16, 16, 1000}};
  for (const std::vector<int>& dims : kDims) {
    for (int batch : {1, 3}) {
      const int elems = ProductOf(dims);
      const int out_elems = HalfComplexCount(dims);
      const std::vector<double> signal = MakeSignal(dims, batch, /*seed=*/42);
      const std::vector<float> input_host(signal.begin(), signal.end());
      std::vector<std::complex<float>> expected(
          static_cast<size_t>(out_elems) * batch);
      for (int b = 0; b < batch; ++b) {
        const std::vector<std::complex<double>> spectrum = HalfSpectrum(
            absl::MakeConstSpan(signal).subspan(static_cast<size_t>(b) * elems,
                                                elems),
            dims);
        for (int k = 0; k < out_elems; ++k) {
          expected[b * out_elems + k] = spectrum[k];
        }
      }
      RunOutOfPlaceFftDims<float, std::complex<float>>(
          &executor_.value(), stream_.get(), fft_, memory_allocator_.get(),
          fft::Type::kR2C, dims, batch, input_host, expected, /*rtol=*/1e-4,
          Describe(fft::Type::kR2C, dims, batch));
    }
  }
}

TEST_F(RocmFftOutOfPlaceTest, ComplexToRealFloat) {
  for (int n : {16, 128, 1000}) {
    for (int batch : {1, 3}) {
      const int m = n / 2 + 1;
      const std::vector<double> signal = MakeSignal(n, batch, /*seed=*/17);
      // Feed the exact spectrum of a real signal, so the Hermitian input makes
      // the result real; the expected output is n times that signal, because
      // hipFFT does not normalize.
      std::vector<std::complex<float>> input_host(static_cast<size_t>(m) *
                                                  batch);
      std::vector<float> expected(static_cast<size_t>(n) * batch);
      for (int b = 0; b < batch; ++b) {
        const std::vector<std::complex<double>> spectrum = HalfSpectrum(
            absl::MakeConstSpan(signal).subspan(static_cast<size_t>(b) * n, n),
            m);
        for (int k = 0; k < m; ++k) {
          input_host[b * m + k] = spectrum[k];
        }
        for (int j = 0; j < n; ++j) {
          expected[b * n + j] = n * signal[b * n + j];
        }
      }
      RunOutOfPlaceFft<std::complex<float>, float>(
          &executor_.value(), stream_.get(), fft_, memory_allocator_.get(),
          fft::Type::kC2R, n, batch, input_host, expected, /*rtol=*/1e-4,
          Describe(fft::Type::kC2R, n, batch));
    }
  }
}

TEST_F(RocmFftOutOfPlaceTest, ComplexToRealFloat2d) {
  const std::vector<std::vector<int>> kDims = {
      {16, 16}, {128, 128}, {1000, 16}, {16, 1000}};
  for (const std::vector<int>& dims : kDims) {
    for (int batch : {1, 3}) {
      const int elems = ProductOf(dims);
      const int in_elems = HalfComplexCount(dims);
      const std::vector<double> signal = MakeSignal(dims, batch, /*seed=*/17);
      // Feed the exact spectrum of a real signal; the inverse is unnormalized,
      // so the expected output is the extent product times that signal.
      std::vector<std::complex<float>> input_host(
          static_cast<size_t>(in_elems) * batch);
      std::vector<float> expected(static_cast<size_t>(elems) * batch);
      for (int b = 0; b < batch; ++b) {
        const std::vector<std::complex<double>> spectrum = HalfSpectrum(
            absl::MakeConstSpan(signal).subspan(static_cast<size_t>(b) * elems,
                                                elems),
            dims);
        for (int k = 0; k < in_elems; ++k) {
          input_host[b * in_elems + k] = spectrum[k];
        }
        for (int j = 0; j < elems; ++j) {
          expected[b * elems + j] = elems * signal[b * elems + j];
        }
      }
      RunOutOfPlaceFftDims<std::complex<float>, float>(
          &executor_.value(), stream_.get(), fft_, memory_allocator_.get(),
          fft::Type::kC2R, dims, batch, input_host, expected, /*rtol=*/1e-4,
          Describe(fft::Type::kC2R, dims, batch));
    }
  }
}

TEST_F(RocmFftOutOfPlaceTest, ComplexToRealFloat3d) {
  const std::vector<std::vector<int>> kDims = {
      {16, 16, 16}, {128, 128, 16}, {1000, 16, 16}, {16, 16, 1000}};
  for (const std::vector<int>& dims : kDims) {
    for (int batch : {1, 3}) {
      const int elems = ProductOf(dims);
      const int in_elems = HalfComplexCount(dims);
      const std::vector<double> signal = MakeSignal(dims, batch, /*seed=*/17);
      // Feed the exact spectrum of a real signal; the inverse is unnormalized,
      // so the expected output is the extent product times that signal.
      std::vector<std::complex<float>> input_host(
          static_cast<size_t>(in_elems) * batch);
      std::vector<float> expected(static_cast<size_t>(elems) * batch);
      for (int b = 0; b < batch; ++b) {
        const std::vector<std::complex<double>> spectrum = HalfSpectrum(
            absl::MakeConstSpan(signal).subspan(static_cast<size_t>(b) * elems,
                                                elems),
            dims);
        for (int k = 0; k < in_elems; ++k) {
          input_host[b * in_elems + k] = spectrum[k];
        }
        for (int j = 0; j < elems; ++j) {
          expected[b * elems + j] = elems * signal[b * elems + j];
        }
      }
      RunOutOfPlaceFftDims<std::complex<float>, float>(
          &executor_.value(), stream_.get(), fft_, memory_allocator_.get(),
          fft::Type::kC2R, dims, batch, input_host, expected, /*rtol=*/1e-4,
          Describe(fft::Type::kC2R, dims, batch));
    }
  }
}

TEST_F(RocmFftOutOfPlaceTest, RealToComplexDouble) {
  for (int n : {16, 128, 1000}) {
    for (int batch : {1, 3}) {
      const int m = n / 2 + 1;
      const std::vector<double> signal = MakeSignal(n, batch, /*seed=*/99);
      std::vector<std::complex<double>> expected(static_cast<size_t>(m) *
                                                 batch);
      for (int b = 0; b < batch; ++b) {
        const std::vector<std::complex<double>> spectrum = HalfSpectrum(
            absl::MakeConstSpan(signal).subspan(static_cast<size_t>(b) * n, n),
            m);
        for (int k = 0; k < m; ++k) {
          expected[b * m + k] = spectrum[k];
        }
      }
      RunOutOfPlaceFft<double, std::complex<double>>(
          &executor_.value(), stream_.get(), fft_, memory_allocator_.get(),
          fft::Type::kD2Z, n, batch, signal, expected, /*rtol=*/1e-11,
          Describe(fft::Type::kD2Z, n, batch));
    }
  }
}

TEST_F(RocmFftOutOfPlaceTest, RealToComplexDouble2d) {
  const std::vector<std::vector<int>> kDims = {
      {16, 16}, {128, 128}, {1000, 16}, {16, 1000}};
  for (const std::vector<int>& dims : kDims) {
    for (int batch : {1, 3}) {
      const int elems = ProductOf(dims);
      const int out_elems = HalfComplexCount(dims);
      const std::vector<double> signal = MakeSignal(dims, batch, /*seed=*/99);
      std::vector<std::complex<double>> expected(
          static_cast<size_t>(out_elems) * batch);
      for (int b = 0; b < batch; ++b) {
        const std::vector<std::complex<double>> spectrum = HalfSpectrum(
            absl::MakeConstSpan(signal).subspan(static_cast<size_t>(b) * elems,
                                                elems),
            dims);
        for (int k = 0; k < out_elems; ++k) {
          expected[b * out_elems + k] = spectrum[k];
        }
      }
      RunOutOfPlaceFftDims<double, std::complex<double>>(
          &executor_.value(), stream_.get(), fft_, memory_allocator_.get(),
          fft::Type::kD2Z, dims, batch, signal, expected, /*rtol=*/1e-11,
          Describe(fft::Type::kD2Z, dims, batch));
    }
  }
}

TEST_F(RocmFftOutOfPlaceTest, RealToComplexDouble3d) {
  const std::vector<std::vector<int>> kDims = {
      {16, 16, 16}, {128, 128, 16}, {1000, 16, 16}, {16, 16, 1000}};
  for (const std::vector<int>& dims : kDims) {
    for (int batch : {1, 3}) {
      const int elems = ProductOf(dims);
      const int out_elems = HalfComplexCount(dims);
      const std::vector<double> signal = MakeSignal(dims, batch, /*seed=*/99);
      std::vector<std::complex<double>> expected(
          static_cast<size_t>(out_elems) * batch);
      for (int b = 0; b < batch; ++b) {
        const std::vector<std::complex<double>> spectrum = HalfSpectrum(
            absl::MakeConstSpan(signal).subspan(static_cast<size_t>(b) * elems,
                                                elems),
            dims);
        for (int k = 0; k < out_elems; ++k) {
          expected[b * out_elems + k] = spectrum[k];
        }
      }
      RunOutOfPlaceFftDims<double, std::complex<double>>(
          &executor_.value(), stream_.get(), fft_, memory_allocator_.get(),
          fft::Type::kD2Z, dims, batch, signal, expected, /*rtol=*/1e-11,
          Describe(fft::Type::kD2Z, dims, batch));
    }
  }
}

TEST_F(RocmFftOutOfPlaceTest, ComplexToRealDouble) {
  for (int n : {16, 128, 1000}) {
    for (int batch : {1, 3}) {
      const int m = n / 2 + 1;
      const std::vector<double> signal = MakeSignal(n, batch, /*seed=*/123);
      std::vector<std::complex<double>> input_host(static_cast<size_t>(m) *
                                                   batch);
      std::vector<double> expected(static_cast<size_t>(n) * batch);
      for (int b = 0; b < batch; ++b) {
        const std::vector<std::complex<double>> spectrum = HalfSpectrum(
            absl::MakeConstSpan(signal).subspan(static_cast<size_t>(b) * n, n),
            m);
        for (int k = 0; k < m; ++k) {
          input_host[b * m + k] = spectrum[k];
        }
        for (int j = 0; j < n; ++j) {
          expected[b * n + j] = n * signal[b * n + j];
        }
      }
      RunOutOfPlaceFft<std::complex<double>, double>(
          &executor_.value(), stream_.get(), fft_, memory_allocator_.get(),
          fft::Type::kZ2D, n, batch, input_host, expected, /*rtol=*/1e-11,
          Describe(fft::Type::kZ2D, n, batch));
    }
  }
}

TEST_F(RocmFftOutOfPlaceTest, ComplexToRealDouble2d) {
  const std::vector<std::vector<int>> kDims = {
      {16, 16}, {128, 128}, {1000, 16}, {16, 1000}};
  for (const std::vector<int>& dims : kDims) {
    for (int batch : {1, 3}) {
      const int elems = ProductOf(dims);
      const int in_elems = HalfComplexCount(dims);
      const std::vector<double> signal = MakeSignal(dims, batch, /*seed=*/123);
      // Feed the exact spectrum of a real signal; the inverse is unnormalized,
      // so the expected output is the extent product times that signal.
      std::vector<std::complex<double>> input_host(
          static_cast<size_t>(in_elems) * batch);
      std::vector<double> expected(static_cast<size_t>(elems) * batch);
      for (int b = 0; b < batch; ++b) {
        const std::vector<std::complex<double>> spectrum = HalfSpectrum(
            absl::MakeConstSpan(signal).subspan(static_cast<size_t>(b) * elems,
                                                elems),
            dims);
        for (int k = 0; k < in_elems; ++k) {
          input_host[b * in_elems + k] = spectrum[k];
        }
        for (int j = 0; j < elems; ++j) {
          expected[b * elems + j] = elems * signal[b * elems + j];
        }
      }
      RunOutOfPlaceFftDims<std::complex<double>, double>(
          &executor_.value(), stream_.get(), fft_, memory_allocator_.get(),
          fft::Type::kZ2D, dims, batch, input_host, expected, /*rtol=*/1e-11,
          Describe(fft::Type::kZ2D, dims, batch));
    }
  }
}

TEST_F(RocmFftOutOfPlaceTest, ComplexToRealDouble3d) {
  const std::vector<std::vector<int>> kDims = {
      {16, 16, 16}, {128, 128, 16}, {1000, 16, 16}, {16, 16, 1000}};
  for (const std::vector<int>& dims : kDims) {
    for (int batch : {1, 3}) {
      const int elems = ProductOf(dims);
      const int in_elems = HalfComplexCount(dims);
      const std::vector<double> signal = MakeSignal(dims, batch, /*seed=*/123);
      // Feed the exact spectrum of a real signal; the inverse is unnormalized,
      // so the expected output is the extent product times that signal.
      std::vector<std::complex<double>> input_host(
          static_cast<size_t>(in_elems) * batch);
      std::vector<double> expected(static_cast<size_t>(elems) * batch);
      for (int b = 0; b < batch; ++b) {
        const std::vector<std::complex<double>> spectrum = HalfSpectrum(
            absl::MakeConstSpan(signal).subspan(static_cast<size_t>(b) * elems,
                                                elems),
            dims);
        for (int k = 0; k < in_elems; ++k) {
          input_host[b * in_elems + k] = spectrum[k];
        }
        for (int j = 0; j < elems; ++j) {
          expected[b * elems + j] = elems * signal[b * elems + j];
        }
      }
      RunOutOfPlaceFftDims<std::complex<double>, double>(
          &executor_.value(), stream_.get(), fft_, memory_allocator_.get(),
          fft::Type::kZ2D, dims, batch, input_host, expected, /*rtol=*/1e-11,
          Describe(fft::Type::kZ2D, dims, batch));
    }
  }
}

TEST_F(RocmFftOutOfPlaceTest, ComplexToComplexFloat) {
  constexpr int kBatch = 2;
  for (int n : {16, 17, 128, 1000}) {
    for (fft::Type type : {fft::Type::kC2CForward, fft::Type::kC2CInverse}) {
      const bool forward = type == fft::Type::kC2CForward;
      std::vector<std::complex<double>> spectrum(static_cast<size_t>(n) *
                                                 kBatch);
      uint64_t state = 7 + n;
      for (std::complex<double>& value : spectrum) {
        value = std::complex<double>(NextValue(&state), NextValue(&state));
      }
      std::vector<std::complex<float>> input_host(spectrum.begin(),
                                                  spectrum.end());
      std::vector<std::complex<float>> expected(input_host.size());
      for (int b = 0; b < kBatch; ++b) {
        const auto row = absl::MakeConstSpan(spectrum).subspan(
            static_cast<size_t>(b) * n, n);
        for (int k = 0; k < n; ++k) {
          expected[b * n + k] = DftElement(row, k, forward);
        }
      }
      RunOutOfPlaceFft<std::complex<float>, std::complex<float>>(
          &executor_.value(), stream_.get(), fft_, memory_allocator_.get(),
          type, n, kBatch, input_host, expected, /*rtol=*/1e-4,
          Describe(type, n, kBatch));
    }
  }
}

TEST_F(RocmFftOutOfPlaceTest, ComplexToComplexFloat2d) {
  constexpr int kBatch = 2;
  const std::vector<std::vector<int>> kDims = {
      {16, 16}, {17, 17}, {128, 128}, {1000, 16}};
  for (const std::vector<int>& dims : kDims) {
    for (fft::Type type : {fft::Type::kC2CForward, fft::Type::kC2CInverse}) {
      const bool forward = type == fft::Type::kC2CForward;
      const int elems = ProductOf(dims);
      std::vector<std::complex<double>> spectrum(
          static_cast<size_t>(elems) * kBatch);
      uint64_t state = 7 + elems;
      for (std::complex<double>& value : spectrum) {
        value = std::complex<double>(NextValue(&state), NextValue(&state));
      }
      std::vector<std::complex<float>> input_host(spectrum.begin(),
                                                  spectrum.end());
      std::vector<std::complex<float>> expected(input_host.size());
      for (int b = 0; b < kBatch; ++b) {
        const std::vector<std::complex<double>> out = MultiDimDft(
            absl::MakeConstSpan(spectrum).subspan(
                static_cast<size_t>(b) * elems, elems),
            dims, forward);
        for (int k = 0; k < elems; ++k) {
          expected[b * elems + k] = out[k];
        }
      }
      RunOutOfPlaceFftDims<std::complex<float>, std::complex<float>>(
          &executor_.value(), stream_.get(), fft_, memory_allocator_.get(),
          type, dims, kBatch, input_host, expected, /*rtol=*/1e-4,
          Describe(type, dims, kBatch));
    }
  }
}

TEST_F(RocmFftOutOfPlaceTest, ComplexToComplexFloat3d) {
  constexpr int kBatch = 2;
  const std::vector<std::vector<int>> kDims = {
      {16, 16, 16}, {16, 16, 17}, {128, 128, 16}, {1000, 16, 16}};
  for (const std::vector<int>& dims : kDims) {
    for (fft::Type type : {fft::Type::kC2CForward, fft::Type::kC2CInverse}) {
      const bool forward = type == fft::Type::kC2CForward;
      const int elems = ProductOf(dims);
      std::vector<std::complex<double>> spectrum(
          static_cast<size_t>(elems) * kBatch);
      uint64_t state = 7 + elems;
      for (std::complex<double>& value : spectrum) {
        value = std::complex<double>(NextValue(&state), NextValue(&state));
      }
      std::vector<std::complex<float>> input_host(spectrum.begin(),
                                                  spectrum.end());
      std::vector<std::complex<float>> expected(input_host.size());
      for (int b = 0; b < kBatch; ++b) {
        const std::vector<std::complex<double>> out = MultiDimDft(
            absl::MakeConstSpan(spectrum).subspan(
                static_cast<size_t>(b) * elems, elems),
            dims, forward);
        for (int k = 0; k < elems; ++k) {
          expected[b * elems + k] = out[k];
        }
      }
      RunOutOfPlaceFftDims<std::complex<float>, std::complex<float>>(
          &executor_.value(), stream_.get(), fft_, memory_allocator_.get(),
          type, dims, kBatch, input_host, expected, /*rtol=*/1e-4,
          Describe(type, dims, kBatch));
    }
  }
}

TEST_F(RocmFftOutOfPlaceTest, ComplexToComplexDouble) {
  constexpr int kBatch = 2;
  for (int n : {16, 17, 128, 1000}) {
    for (fft::Type type : {fft::Type::kZ2ZForward, fft::Type::kZ2ZInverse}) {
      const bool forward = type == fft::Type::kZ2ZForward;
      std::vector<std::complex<double>> spectrum(static_cast<size_t>(n) *
                                                 kBatch);
      uint64_t state = 23 + n;
      for (std::complex<double>& value : spectrum) {
        value = std::complex<double>(NextValue(&state), NextValue(&state));
      }
      std::vector<std::complex<double>> expected(spectrum.size());
      for (int b = 0; b < kBatch; ++b) {
        const auto row = absl::MakeConstSpan(spectrum).subspan(
            static_cast<size_t>(b) * n, n);
        for (int k = 0; k < n; ++k) {
          expected[b * n + k] = DftElement(row, k, forward);
        }
      }
      RunOutOfPlaceFft<std::complex<double>, std::complex<double>>(
          &executor_.value(), stream_.get(), fft_, memory_allocator_.get(),
          type, n, kBatch, spectrum, expected, /*rtol=*/1e-11,
          Describe(type, n, kBatch));
    }
  }
}

TEST_F(RocmFftOutOfPlaceTest, ComplexToComplexDouble2d) {
  constexpr int kBatch = 2;
  const std::vector<std::vector<int>> kDims = {
      {16, 16}, {17, 17}, {128, 128}, {1000, 16}};
  for (const std::vector<int>& dims : kDims) {
    for (fft::Type type : {fft::Type::kZ2ZForward, fft::Type::kZ2ZInverse}) {
      const bool forward = type == fft::Type::kZ2ZForward;
      const int elems = ProductOf(dims);
      std::vector<std::complex<double>> spectrum(
          static_cast<size_t>(elems) * kBatch);
      uint64_t state = 23 + elems;
      for (std::complex<double>& value : spectrum) {
        value = std::complex<double>(NextValue(&state), NextValue(&state));
      }
      std::vector<std::complex<double>> expected(spectrum.size());
      for (int b = 0; b < kBatch; ++b) {
        const std::vector<std::complex<double>> out = MultiDimDft(
            absl::MakeConstSpan(spectrum).subspan(
                static_cast<size_t>(b) * elems, elems),
            dims, forward);
        for (int k = 0; k < elems; ++k) {
          expected[b * elems + k] = out[k];
        }
      }
      RunOutOfPlaceFftDims<std::complex<double>, std::complex<double>>(
          &executor_.value(), stream_.get(), fft_, memory_allocator_.get(),
          type, dims, kBatch, spectrum, expected, /*rtol=*/1e-11,
          Describe(type, dims, kBatch));
    }
  }
}

TEST_F(RocmFftOutOfPlaceTest, ComplexToComplexDouble3d) {
  constexpr int kBatch = 2;
  const std::vector<std::vector<int>> kDims = {
      {16, 16, 16}, {16, 16, 17}, {128, 128, 16}, {1000, 16, 16}};
  for (const std::vector<int>& dims : kDims) {
    for (fft::Type type : {fft::Type::kZ2ZForward, fft::Type::kZ2ZInverse}) {
      const bool forward = type == fft::Type::kZ2ZForward;
      const int elems = ProductOf(dims);
      std::vector<std::complex<double>> spectrum(
          static_cast<size_t>(elems) * kBatch);
      uint64_t state = 23 + elems;
      for (std::complex<double>& value : spectrum) {
        value = std::complex<double>(NextValue(&state), NextValue(&state));
      }
      std::vector<std::complex<double>> expected(spectrum.size());
      for (int b = 0; b < kBatch; ++b) {
        const std::vector<std::complex<double>> out = MultiDimDft(
            absl::MakeConstSpan(spectrum).subspan(
                static_cast<size_t>(b) * elems, elems),
            dims, forward);
        for (int k = 0; k < elems; ++k) {
          expected[b * elems + k] = out[k];
        }
      }
      RunOutOfPlaceFftDims<std::complex<double>, std::complex<double>>(
          &executor_.value(), stream_.get(), fft_, memory_allocator_.get(),
          type, dims, kBatch, spectrum, expected, /*rtol=*/1e-11,
          Describe(type, dims, kBatch));
    }
  }
}

}  // namespace
}  // namespace gpu
}  // namespace stream_executor
