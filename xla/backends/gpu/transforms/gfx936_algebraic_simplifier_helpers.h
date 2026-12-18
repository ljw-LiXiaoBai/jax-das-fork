// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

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

#ifndef XLA_BACKENDS_GPU_TRANSFORMS_GFX936_ALGEBRAIC_SIMPLIFIER_HELPERS_H_
#define XLA_BACKENDS_GPU_TRANSFORMS_GFX936_ALGEBRAIC_SIMPLIFIER_HELPERS_H_

#include <memory>

#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/stream_executor/device_description.h"

namespace xla::gpu::gfx936 {

using ReplaceInstruction = absl::FunctionRef<absl::Status(
    HloInstruction*, std::unique_ptr<HloInstruction>)>;

std::unique_ptr<HloInstruction> TryCreateDirectDepthwiseFusion(
    HloInstruction* result, const se::GpuComputeCapability& capability);

absl::StatusOr<bool> TryFoldBoundedS8RoundTrip(
    HloInstruction* convert, const se::GpuComputeCapability& capability,
    ReplaceInstruction replace);

}  // namespace xla::gpu::gfx936

#endif  // XLA_BACKENDS_GPU_TRANSFORMS_GFX936_ALGEBRAIC_SIMPLIFIER_HELPERS_H_
