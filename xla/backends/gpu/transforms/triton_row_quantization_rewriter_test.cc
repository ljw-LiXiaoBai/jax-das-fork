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

#include "xla/backends/gpu/transforms/triton_row_quantization_rewriter.h"

#include <memory>
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/hlo_module_config.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tsl/platform/status_matchers.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;

constexpr absl::string_view kLargeFp16Dequantizer = R"(
HloModule row_dequantizer
row_reciprocal {
  scale = f16[8192,1]{1,0} parameter(0)
  row = f16[8192]{0} bitcast(scale)
  wide = f32[8192]{0} convert(row)
  one = f32[] constant(1)
  ones = f32[8192]{0} broadcast(one), dimensions={}
  ROOT reciprocal = f32[8192]{0} divide(ones, wide)
}
dequantize {
  reciprocal = f32[8192]{0} parameter(0)
  input = f16[8192,8192]{1,0} parameter(1)
  scale = f16[8192,1]{1,0} parameter(2)
  wide = f32[8192,8192]{1,0} convert(input)
  reciprocals = f32[8192,8192]{1,0} broadcast(reciprocal), dimensions={0}
  product = f32[8192,8192]{1,0} multiply(wide, reciprocals)
  quotient = f16[8192,8192]{1,0} convert(product)
  rounded = f16[8192,8192]{1,0} round-nearest-even(quotient)
  lo = f16[] constant(-127)
  hi = f16[] constant(127)
  lows = f16[8192,8192]{1,0} broadcast(lo), dimensions={}
  highs = f16[8192,8192]{1,0} broadcast(hi), dimensions={}
  bound = f16[8192,8192]{1,0} clamp(lows, rounded, highs)
  zero = f16[] constant(0)
  zeros = f16[8192,8192]{1,0} broadcast(zero), dimensions={}
  magnitude = f16[8192,8192]{1,0} abs(bound)
  nonzero = pred[8192,8192]{1,0} compare(magnitude, zeros), direction=GT
  normalized = f16[8192,8192]{1,0} select(nonzero, bound, zeros)
  row = f16[8192]{0} bitcast(scale)
  scales = f16[8192,8192]{1,0} broadcast(row), dimensions={0}
  ROOT result = f16[8192,8192]{1,0} multiply(normalized, scales)
}
ENTRY main {
  input = f16[8192,8192]{1,0} parameter(0)
  scale = f16[8192,1]{1,0} parameter(1)
  reciprocal = f32[8192]{0} fusion(scale), kind=kLoop, calls=row_reciprocal
  ROOT result = f16[8192,8192]{1,0} fusion(reciprocal,input,scale), kind=kLoop, calls=dequantize
}
)";

constexpr absl::string_view kInlineFp16Dequantizer = R"(
HloModule row_round_trip
dequantize {
  input = f16[1536,2048]{1,0} parameter(0)
  scale = f16[1536]{0} parameter(1)
  scales = f16[1536,2048]{1,0} broadcast(scale), dimensions={0}
  quotient = f16[1536,2048]{1,0} divide(input, scales)
  rounded = f16[1536,2048]{1,0} round-nearest-even(quotient)
  lo = f16[] constant(-127)
  hi = f16[] constant(127)
  lows = f16[1536,2048]{1,0} broadcast(lo), dimensions={}
  highs = f16[1536,2048]{1,0} broadcast(hi), dimensions={}
  bounded = f16[1536,2048]{1,0} clamp(lows, rounded, highs)
  quantized = s8[1536,2048]{1,0} convert(bounded)
  dequantized = f16[1536,2048]{1,0} convert(quantized)
  ROOT result = f16[1536,2048]{1,0} multiply(dequantized, scales)
}
ENTRY main {
  input = f16[1536,2048]{1,0} parameter(0)
  scale = f16[1536]{0} parameter(1)
  ROOT result = f16[1536,2048]{1,0} fusion(input,scale), kind=kLoop, calls=dequantize
}
)";

constexpr absl::string_view kBf16RowDequantizer = R"(
HloModule bf16_rows
row_values {
  scale = bf16[1536,1]{1,0} parameter(0)
  row = bf16[1536]{0} bitcast(scale)
  wide = f32[1536]{0} convert(row)
  ones = f32[] constant(1)
  numerators = f32[1536]{0} broadcast(ones), dimensions={}
  inv = f32[1536]{0} divide(numerators, wide)
  bits = u32[1536]{0} bitcast(wide)
  shift = u32[] constant(23)
  shifts = u32[1536]{0} broadcast(shift), dimensions={}
  exponent = u32[1536]{0} shift-right-logical(bits, shifts)
  ROOT precompute = (f32[1536]{0}, u32[1536]{0}) tuple(inv, exponent)
}
dequantize {
  input = bf16[1536,4096]{1,0} parameter(0)
  scale = bf16[1536,1]{1,0} parameter(1)
  inv = f32[1536]{0} parameter(2)
  exponent = u32[1536]{0} parameter(3)
  wide = f32[1536,4096]{1,0} convert(input)
  reciprocals = f32[1536,4096]{1,0} broadcast(inv), dimensions={0}
  factors = f32[1536]{0} convert(exponent)
  factor = f32[1536,4096]{1,0} broadcast(factors), dimensions={0}
  product = f32[1536,4096]{1,0} multiply(wide, reciprocals)
  quotient = f32[1536,4096]{1,0} multiply(product, factor)
  rounded = f32[1536,4096]{1,0} round-nearest-even(quotient)
  lo = f32[] constant(-127)
  hi = f32[] constant(127)
  lows = f32[1536,4096]{1,0} broadcast(lo), dimensions={}
  highs = f32[1536,4096]{1,0} broadcast(hi), dimensions={}
  bound = f32[1536,4096]{1,0} clamp(lows, rounded, highs)
  zero = f32[] constant(0)
  zeros = f32[1536,4096]{1,0} broadcast(zero), dimensions={}
  magnitude = f32[1536,4096]{1,0} abs(bound)
  nonzero = pred[1536,4096]{1,0} compare(magnitude, zeros), direction=GT
  normalized = f32[1536,4096]{1,0} select(nonzero, bound, zeros)
  row = bf16[1536]{0} bitcast(scale)
  row_f32 = f32[1536]{0} convert(row)
  scales = f32[1536,4096]{1,0} broadcast(row_f32), dimensions={0}
  result = f32[1536,4096]{1,0} multiply(normalized, scales)
  ROOT narrow = bf16[1536,4096]{1,0} convert(result)
}
ENTRY main {
  input = bf16[1536,4096]{1,0} parameter(0)
  scale = bf16[1536,1]{1,0} parameter(1)
  precompute = (f32[1536]{0}, u32[1536]{0}) fusion(scale), kind=kLoop, calls=row_values
  inv = f32[1536]{0} get-tuple-element(precompute), index=0
  exponent = u32[1536]{0} get-tuple-element(precompute), index=1
  ROOT result = bf16[1536,4096]{1,0} fusion(input, scale, inv, exponent), kind=kLoop, calls=dequantize
}
)";

constexpr absl::string_view kHoistedBf16Dequantizer = R"(
HloModule hoisted_bf16
dequantize {
  constant.1.2 = bf16[] constant(-127)
  convert.13.1 = f32[] convert(constant.1.2)
  broadcast.1.7 = f32[8192,8192]{1,0} broadcast(convert.13.1), dimensions={}
  input = bf16[8192,8192]{1,0} parameter(3)
  wide_input = f32[8192,8192]{1,0} convert(input)
  param_2.76 = u32[8192]{0} parameter(2)
  bitcast.2.16 = f32[8192]{0} bitcast(param_2.76)
  broadcast.12.15 = f32[8192,8192]{1,0} broadcast(bitcast.2.16), dimensions={0}
  multiply.2.13 = f32[8192,8192]{1,0} multiply(wide_input, broadcast.12.15)
  param_1.90 = f32[8192]{0} parameter(1)
  broadcast.13.13 = f32[8192,8192]{1,0} broadcast(param_1.90), dimensions={0}
  multiply.3.13 = f32[8192,8192]{1,0} multiply(multiply.2.13, broadcast.13.13)
  param_0.86 = f32[8192]{0} parameter(0)
  broadcast.14.11 = f32[8192,8192]{1,0} broadcast(param_0.86), dimensions={0}
  multiply.4.11 = f32[8192,8192]{1,0} multiply(multiply.3.13, broadcast.14.11)
  constant.11.1 = f32[] constant(2048)
  broadcast.15.11 = f32[8192,8192]{1,0} broadcast(constant.11.1), dimensions={}
  multiply.5.11 = f32[8192,8192]{1,0} multiply(multiply.4.11, broadcast.15.11)
  round-nearest-even.10 = f32[8192,8192]{1,0} round-nearest-even(multiply.5.11)
  constant.12.1 = f32[] constant(0.00048828125)
  broadcast.16.9 = f32[8192,8192]{1,0} broadcast(constant.12.1), dimensions={}
  multiply.6.9 = f32[8192,8192]{1,0} multiply(round-nearest-even.10, broadcast.16.9)
  round.2.7 = f32[8192,8192]{1,0} round-nearest-even(multiply.6.9)
  constant.37 = bf16[] constant(127)
  convert.15.1 = f32[] convert(constant.37)
  broadcast.4.7 = f32[8192,8192]{1,0} broadcast(convert.15.1), dimensions={}
  clamp.2.7 = f32[8192,8192]{1,0} clamp(broadcast.1.7, round.2.7, broadcast.4.7)
  abs.4 = f32[8192,8192]{1,0} abs(clamp.2.7)
  constant.13.1 = f32[] constant(0)
  broadcast.17.8 = f32[8192,8192]{1,0} broadcast(constant.13.1), dimensions={}
  compare.1.3 = pred[8192,8192]{1,0} compare(abs.4, broadcast.17.8), direction=GT
  select.1.5 = f32[8192,8192]{1,0} select(compare.1.3, clamp.2.7, broadcast.17.8)
  scale = bf16[8192,1]{1,0} parameter(4)
  bitcast.9 = bf16[8192]{0} bitcast(scale)
  convert.14.3 = f32[8192]{0} convert(bitcast.9)
  broadcast.2.1 = f32[8192,8192]{1,0} broadcast(convert.14.3), dimensions={0}
  mul.7.3 = f32[8192,8192]{1,0} multiply(select.1.5, broadcast.2.1)
  ROOT convert.11.1 = bf16[8192,8192]{1,0} convert(mul.7.3)
}

row_values {
  constant.9.1 = f32[] constant(1)
  broadcast.10.2 = f32[8192]{0} broadcast(constant.9.1), dimensions={}
  param_0.87 = bf16[8192,1]{1,0} parameter(0)
  bitcast.19 = bf16[8192]{0} bitcast(param_0.87)
  convert.14.13 = f32[8192]{0} convert(bitcast.19)
  constant.6.2.clone.1 = u32[] constant(254)
  broadcast.7.4.clone.1 = u32[8192]{0} broadcast(constant.6.2.clone.1), dimensions={}
  constant.7.1.clone.1 = u32[] constant(1)
  broadcast.8.3.clone.1 = u32[8192]{0} broadcast(constant.7.1.clone.1), dimensions={}
  bitcast.1.5.clone.1 = u32[8192]{0} bitcast(convert.14.13)
  constant.4.1.clone.1 = u32[] constant(23)
  broadcast.5.4.clone.1 = u32[8192]{0} broadcast(constant.4.1.clone.1), dimensions={}
  shift-right-logical.6.clone.1 = u32[8192]{0} shift-right-logical(bitcast.1.5.clone.1, broadcast.5.4.clone.1)
  constant.5.2.clone.1 = u32[] constant(255)
  broadcast.6.3.clone.1 = u32[8192]{0} broadcast(constant.5.2.clone.1), dimensions={}
  and.4.clone.1 = u32[8192]{0} and(shift-right-logical.6.clone.1, broadcast.6.3.clone.1)
  constant.8.1.clone.1 = u32[] constant(253)
  broadcast.9.3.clone.1 = u32[8192]{0} broadcast(constant.8.1.clone.1), dimensions={}
  clamp.1.3.clone.1 = u32[8192]{0} clamp(broadcast.8.3.clone.1, and.4.clone.1, broadcast.9.3.clone.1)
  subtract.4.clone.1 = u32[8192]{0} subtract(broadcast.7.4.clone.1, clamp.1.3.clone.1)
  shift-left.2.clone.1 = u32[8192]{0} shift-left(subtract.4.clone.1, broadcast.5.4.clone.1)
  bitcast.2.20 = f32[8192]{0} bitcast(shift-left.2.clone.1)
  multiply.12 = f32[8192]{0} multiply(convert.14.13, bitcast.2.20)
  compare.5.clone.1 = pred[8192]{0} compare(and.4.clone.1, broadcast.7.4.clone.1), direction=GE
  constant.10.1.clone.1 = f32[] constant(0.5)
  broadcast.11.1.clone.1 = f32[8192]{0} broadcast(constant.10.1.clone.1), dimensions={}
  select.3.clone.1 = f32[8192]{0} select(compare.5.clone.1, broadcast.11.1.clone.1, broadcast.10.2)
  multiply.1.3 = f32[8192]{0} multiply(multiply.12, select.3.clone.1)
  divide.2 = f32[8192]{0} divide(broadcast.10.2, multiply.1.3)
  ROOT tuple.1 = (f32[8192]{0}, u32[8192]{0}, f32[8192]{0}) tuple(divide.2, shift-left.2.clone.1, select.3.clone.1)
}

ENTRY main {
  s = bf16[8192,1]{1,0} parameter(1)
  fusion.19 = (f32[8192]{0}, u32[8192]{0}, f32[8192]{0}) fusion(s), kind=kLoop, calls=row_values
  v = bf16[8192,8192]{1,0} parameter(0)
  inv = f32[8192]{0} get-tuple-element(fusion.19), index=0
  factor_bits = u32[8192]{0} get-tuple-element(fusion.19), index=1
  correction = f32[8192]{0} get-tuple-element(fusion.19), index=2
  ROOT fusion.12 = bf16[8192,8192]{1,0} fusion(inv, correction, factor_bits, v, s), kind=kLoop, calls=dequantize
}
)";

constexpr absl::string_view kInverseRotation = R"(
  k = bf16[8192,8,128]{2,1,0} parameter(0)
  c = bf16[8192,1,128]{2,1,0} parameter(1)
  s = bf16[8192,1,128]{2,1,0} parameter(2)
  k_f32 = f32[8192,8,128]{2,1,0} convert(k)
  c2 = bf16[8192,128]{1,0} bitcast(c)
  c_f32 = f32[8192,128]{1,0} convert(c2)
  cs = f32[8192,8,128]{2,1,0} broadcast(c_f32), dimensions={0,2}
  low = bf16[8192,8,64]{2,1,0} slice(k), slice={[0:8192], [0:8], [0:64]}
  high = bf16[8192,8,64]{2,1,0} slice(k), slice={[0:8192], [0:8], [64:128]}
  high_f32 = f32[8192,8,64]{2,1,0} convert(high)
  neg_f32 = f32[8192,8,64]{2,1,0} negate(high_f32)
  neg = bf16[8192,8,64]{2,1,0} convert(neg_f32)
  paired = bf16[8192,8,128]{2,1,0} concatenate(neg, low), dimensions={2}
  paired_f32 = f32[8192,8,128]{2,1,0} convert(paired)
  sin_flat = bf16[8192,128]{1,0} bitcast(s)
  s_f32 = f32[8192,128]{1,0} convert(sin_flat)
  ss = f32[8192,8,128]{2,1,0} broadcast(s_f32), dimensions={0,2}
  kc = f32[8192,8,128]{2,1,0} multiply(k_f32, cs)
  rs = f32[8192,8,128]{2,1,0} multiply(paired_f32, ss)
  rotated = f32[8192,8,128]{2,1,0} subtract(kc, rs)
)";

std::string InverseRotaryQuantizationHlo(bool with_extra_max_reader = false) {
  constexpr absl::string_view hlo = R"(
HloModule rotary_quantization
max_scalar {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT max = f32[] maximum(lhs, rhs)
}
reduction {
  ROTATION
  abs = f32[8192,8,128]{2,1,0} abs(rotated)
  init = f32[] constant(-inf)
  ROOT maximum = f32[8192,8]{1,0} reduce(abs, init), dimensions={2}, to_apply=max_scalar
}
quantization {
  ROTATION
  maximum = f32[8192,8]{1,0} parameter(3)
  factor = f32[] constant(0.00787353515625)
  factors = f32[8192,8]{1,0} broadcast(factor), dimensions={}
  scale = f32[8192,8]{1,0} multiply(maximum, factors)
  scales = f32[8192,8,128]{2,1,0} broadcast(scale), dimensions={0,1}
  quotient = f32[8192,8,128]{2,1,0} divide(rotated, scales)
  rounded = f32[8192,8,128]{2,1,0} round-nearest-even(quotient)
  min = f32[] constant(-127)
  max = f32[] constant(127)
  mins = f32[8192,8,128]{2,1,0} broadcast(min), dimensions={}
  maxs = f32[8192,8,128]{2,1,0} broadcast(max), dimensions={}
  clamped = f32[8192,8,128]{2,1,0} clamp(mins, rounded, maxs)
  narrow = bf16[8192,8,128]{2,1,0} convert(clamped)
  ROOT q = s8[8192,8,128]{2,1,0} convert(narrow)
}
scale_output {
  maximum = f32[8192,8]{1,0} parameter(0)
  factor = f32[] constant(0.00787353515625)
  factors = f32[8192,8]{1,0} broadcast(factor), dimensions={}
  scale = f32[8192,8]{1,0} multiply(maximum, factors)
  ROOT scale_bf16 = bf16[8192,8]{1,0} convert(scale)
}
ENTRY main {
  keys = bf16[8192,8,128]{2,1,0} parameter(0)
  cos = bf16[8192,1,128]{2,1,0} parameter(1)
  sin = bf16[8192,1,128]{2,1,0} parameter(2)
  maximum = f32[8192,8]{1,0} fusion(keys, cos, sin), kind=kInput, calls=reduction
  q = s8[8192,8,128]{2,1,0} fusion(keys, cos, sin, maximum), kind=kInput, calls=quantization
  scale = bf16[8192,8]{1,0} fusion(maximum), kind=kLoop, calls=scale_output
  OUTPUT
}
)";
  constexpr absl::string_view output =
      "ROOT result = (s8[8192,8,128]{2,1,0}, bf16[8192,8]{1,0}) tuple(q, scale)";
  constexpr absl::string_view output_with_max =
      "ROOT result = (s8[8192,8,128]{2,1,0}, bf16[8192,8]{1,0}, "
      "f32[8192,8]{1,0}) tuple(q, scale, maximum)";
  return absl::StrReplaceAll(
      hlo, {{"ROTATION", kInverseRotation},
            {"OUTPUT", with_extra_max_reader ? output_with_max : output}});
}

std::string DirectRotaryQuantizationHlo(absl::string_view type,
                                        bool inline_scale = false) {
  constexpr absl::string_view rotation = R"(
  k = TYPE[8192,8,128]{2,1,0} parameter(KEY)
  c = TYPE[8192,1,128]{2,1,0} parameter(COS)
  s = TYPE[8192,1,128]{2,1,0} parameter(SIN)
  c2 = TYPE[8192,128]{1,0} bitcast(c)
  cs = TYPE[8192,8,128]{2,1,0} broadcast(c2), dimensions={0,2}
  low = TYPE[8192,8,64]{2,1,0} slice(k), slice={[0:8192], [0:8], [0:64]}
  high = TYPE[8192,8,64]{2,1,0} slice(k), slice={[0:8192], [0:8], [64:128]}
  neg = TYPE[8192,8,64]{2,1,0} negate(high)
  paired = TYPE[8192,8,128]{2,1,0} concatenate(neg, low), dimensions={2}
  sin_flat = TYPE[8192,128]{1,0} bitcast(s)
  ss = TYPE[8192,8,128]{2,1,0} broadcast(sin_flat), dimensions={0,2}
  kc = TYPE[8192,8,128]{2,1,0} multiply(k, cs)
  rs = TYPE[8192,8,128]{2,1,0} multiply(paired, ss)
  rotated = TYPE[8192,8,128]{2,1,0} subtract(kc, rs)
)";
  constexpr absl::string_view hlo = R"(
HloModule direct_rotary_quantization
max_scalar {
  lhs = TYPE[] parameter(0)
  rhs = TYPE[] parameter(1)
  ROOT max = TYPE[] maximum(lhs, rhs)
}
reduction {
  ROTATION_REDUCE
  abs = TYPE[8192,8,128]{2,1,0} abs(rotated)
  init = TYPE[] constant(-inf)
  ROOT maximum = TYPE[8192,8]{1,0} reduce(abs, init), dimensions={2}, to_apply=max_scalar
}
quantization {
  ROTATION_QUANT
  QUANT_SCALE
  scales = TYPE[8192,8,128]{2,1,0} broadcast(scale), dimensions={0,1}
  quotient = TYPE[8192,8,128]{2,1,0} divide(rotated, scales)
  rounded = TYPE[8192,8,128]{2,1,0} round-nearest-even(quotient)
  min = TYPE[] constant(-127)
  max = TYPE[] constant(127)
  mins = TYPE[8192,8,128]{2,1,0} broadcast(min), dimensions={}
  maxs = TYPE[8192,8,128]{2,1,0} broadcast(max), dimensions={}
  clamped = TYPE[8192,8,128]{2,1,0} clamp(mins, rounded, maxs)
  ROOT q = s8[8192,8,128]{2,1,0} convert(clamped)
}
scale_output {
  maximum = TYPE[8192,8]{1,0} parameter(0)
  factor = TYPE[] constant(FACTOR)
  factors = TYPE[8192,8]{1,0} broadcast(factor), dimensions={}
  ROOT scale = TYPE[8192,8]{1,0} multiply(maximum, factors)
}
ENTRY main {
  keys = TYPE[8192,8,128]{2,1,0} parameter(0)
  cos = TYPE[8192,1,128]{2,1,0} parameter(1)
  sin = TYPE[8192,1,128]{2,1,0} parameter(2)
  maximum = TYPE[8192,8]{1,0} fusion(sin, keys, cos), kind=kInput, calls=reduction
  scale = TYPE[8192,8]{1,0} fusion(maximum), kind=kLoop, calls=scale_output
  q = s8[8192,8,128]{2,1,0} fusion(SCALE_INPUT, sin, keys, cos), kind=kInput, calls=quantization
  ROOT result = (s8[8192,8,128]{2,1,0}, TYPE[8192,8]{1,0}) tuple(q, scale)
}
)";
  const std::string reduce =
      absl::StrReplaceAll(rotation, {{"KEY", "1"}, {"COS", "2"}, {"SIN", "0"}});
  const std::string quant =
      absl::StrReplaceAll(rotation, {{"KEY", "2"}, {"COS", "3"}, {"SIN", "1"}});
  const absl::string_view quant_scale =
      inline_scale ? R"(max_for_quant = TYPE[8192,8]{1,0} parameter(0)
  inline_factor = TYPE[] constant(FACTOR)
  inline_factors = TYPE[8192,8]{1,0} broadcast(inline_factor), dimensions={}
  scale = TYPE[8192,8]{1,0} multiply(max_for_quant, inline_factors))"
                   : "scale = TYPE[8192,8]{1,0} parameter(0)";
  return absl::StrReplaceAll(
      absl::StrReplaceAll(hlo, {{"ROTATION_REDUCE", reduce},
                                {"ROTATION_QUANT", quant},
                                {"QUANT_SCALE", quant_scale},
                                {"SCALE_INPUT", inline_scale ? "maximum" : "scale"}}),
      {{"TYPE", type},
       {"FACTOR", type == "f16" ? "0.00787353515625" : "0.00787401572"}});
}

constexpr absl::string_view kRmsScale = R"(
HloModule rms_scale
sum_scalar {
  l = f32[] parameter(0)
  r = f32[] parameter(1)
  ROOT sum = f32[] add(l, r)
}
max_scalar {
  l = f32[] parameter(0)
  r = f32[] parameter(1)
  ROOT max = f32[] maximum(l, r)
}
scale_body {
  w = f32[4096]{0} parameter(0)
  x = f32[8192,4096]{1,0} parameter(1)
  squares = f32[8192,4096]{1,0} multiply(x, x)
  zero = f32[] constant(0)
  sum = f32[8192]{0} reduce(squares, zero), dimensions={1}, to_apply=sum_scalar
  fraction = f32[] constant(0.000244140625)
  fraction_rows = f32[8192]{0} broadcast(fraction), dimensions={}
  mean = f32[8192]{0} multiply(sum, fraction_rows)
  epsilon = f32[] constant(1e-6)
  epsilon_rows = f32[8192]{0} broadcast(epsilon), dimensions={}
  stabilized = f32[8192]{0} add(mean, epsilon_rows)
  norm = f32[8192]{0} rsqrt(stabilized)
  norms = f32[8192,4096]{1,0} broadcast(norm), dimensions={0}
  norm_x = f32[8192,4096]{1,0} multiply(x, norms)
  weights = f32[8192,4096]{1,0} broadcast(w), dimensions={1}
  weighted = f32[8192,4096]{1,0} multiply(norm_x, weights)
  abs = f32[8192,4096]{1,0} abs(weighted)
  init = f32[] constant(-inf)
  max = f32[8192]{0} reduce(abs, init), dimensions={1}, to_apply=max_scalar
  factor = f32[] constant(0.00787401572)
  factors = f32[8192]{0} broadcast(factor), dimensions={}
  ROOT scale = f32[8192]{0} multiply(max, factors)
}
quantized {
  x = f32[8192,4096]{1,0} parameter(0)
  scale = f32[8192]{0} parameter(1)
  w = f32[4096]{0} parameter(2)
  squares = f32[8192,4096]{1,0} multiply(x, x)
  zero = f32[] constant(0)
  sum = f32[8192]{0} reduce(squares, zero), dimensions={1}, to_apply=sum_scalar
  fraction = f32[] constant(0.000244140625)
  fraction_rows = f32[8192]{0} broadcast(fraction), dimensions={}
  mean = f32[8192]{0} multiply(sum, fraction_rows)
  epsilon = f32[] constant(1e-6)
  epsilon_rows = f32[8192]{0} broadcast(epsilon), dimensions={}
  stabilized = f32[8192]{0} add(mean, epsilon_rows)
  norm = f32[8192]{0} rsqrt(stabilized)
  norms = f32[8192,4096]{1,0} broadcast(norm), dimensions={0}
  norm_x = f32[8192,4096]{1,0} multiply(x, norms)
  weights = f32[8192,4096]{1,0} broadcast(w), dimensions={1}
  weighted = f32[8192,4096]{1,0} multiply(norm_x, weights)
  scales = f32[8192,4096]{1,0} broadcast(scale), dimensions={0}
  divided = f32[8192,4096]{1,0} divide(weighted, scales)
  rounded = f32[8192,4096]{1,0} round-nearest-even(divided)
  min = f32[] constant(-127)
  max = f32[] constant(127)
  mins = f32[8192,4096]{1,0} broadcast(min), dimensions={}
  maxs = f32[8192,4096]{1,0} broadcast(max), dimensions={}
  clamped = f32[8192,4096]{1,0} clamp(mins, rounded, maxs)
  ROOT result = s8[8192,4096]{1,0} convert(clamped)
}
ENTRY main {
  x = f32[8192,4096]{1,0} parameter(0)
  w = f32[4096]{0} parameter(1)
  scale = f32[8192]{0} fusion(w, x), kind=kCustom, calls=scale_body,
      backend_config={"fusion_backend_config":{"kind":"__triton","block_level_fusion_config":{"num_warps":"8","output_tiles":[{"sizes":["16"]}],"num_ctas":1,"num_stages":1}}}
  q = s8[8192,4096]{1,0} fusion(x, scale, w), kind=kCustom, calls=quantized,
      backend_config={"fusion_backend_config":{"kind":"__triton","block_level_fusion_config":{"num_warps":"8","output_tiles":[{"sizes":["16","4096"]}],"num_ctas":1,"num_stages":1}}}
  ROOT result = (s8[8192,4096]{1,0}, f32[8192]{0}) tuple(q, scale)
}
)";

constexpr absl::string_view kFp32Indexer = R"(
HloModule rotary_indexer

scale_body (param_0.18: f32[4096]) -> f32[4096,1] {
  param_0.18 = f32[4096]{0} parameter(0)
  bitcast.3.1 = f32[4096,1]{1,0} bitcast(param_0.18)
  public_factor = f32[] constant(0.00787401572)
  broadcast.2.1 = f32[4096,1]{1,0} broadcast(public_factor), dimensions={}
  ROOT multiply.1.1 = f32[4096,1]{1,0} multiply(bitcast.3.1, broadcast.2.1)
}

region_0.1 (reduce_max.3: f32[], reduce_max.4: f32[]) -> f32[] {
  reduce_max.3 = f32[] parameter(0)
  reduce_max.4 = f32[] parameter(1)
  ROOT reduce_max.5.0 = f32[] maximum(reduce_max.3, reduce_max.4)
}

absmax_body (param_0.22: f32[4096,1,128], param_1.28: f32[4096,1,128], param_2.17: f32[4096,1,128]) -> f32[4096] {
  param_1.28 = f32[4096,1,128]{2,1,0} parameter(1)
  param_2.17 = f32[4096,1,128]{2,1,0} parameter(2)
  mul.2.3 = f32[4096,1,128]{2,1,0} multiply(param_1.28, param_2.17)
  slice.3.3 = f32[4096,1,64]{2,1,0} slice(param_1.28), slice={[0:4096], [0:1], [64:128]}
  neg.1.3 = f32[4096,1,64]{2,1,0} negate(slice.3.3)
  slice.2.3 = f32[4096,1,64]{2,1,0} slice(param_1.28), slice={[0:4096], [0:1], [0:64]}
  concatenate.1.3 = f32[4096,1,128]{2,1,0} concatenate(neg.1.3, slice.2.3), dimensions={2}
  param_0.22 = f32[4096,1,128]{2,1,0} parameter(0)
  mul.3.3 = f32[4096,1,128]{2,1,0} multiply(concatenate.1.3, param_0.22)
  add.1.3 = f32[4096,1,128]{2,1,0} add(mul.2.3, mul.3.3)
  abs.1.1 = f32[4096,1,128]{2,1,0} abs(add.1.3)
  bitcast.2.1 = f32[4096,128]{1,0} bitcast(abs.1.1)
  constant.7.1 = f32[] constant(-inf)
  ROOT reduce.2 = f32[4096]{0} reduce(bitcast.2.1, constant.7.1), dimensions={1}, to_apply=region_0.1
}

quant_body (param_0.23: f32[4096], param_1.30: f32[4096,1,128], param_2.20: f32[4096,1,128], param_3.16: f32[4096,1,128]) -> s8[4096,1,128] {
  constant.2.1 = f32[] constant(-127)
  max.0.1 = f32[4096,1,128]{2,1,0} broadcast(constant.2.1), dimensions={}
  param_2.20 = f32[4096,1,128]{2,1,0} parameter(2)
  param_3.16 = f32[4096,1,128]{2,1,0} parameter(3)
  mul.2.5 = f32[4096,1,128]{2,1,0} multiply(param_2.20, param_3.16)
  slice.3.5 = f32[4096,1,64]{2,1,0} slice(param_2.20), slice={[0:4096], [0:1], [64:128]}
  neg.1.5 = f32[4096,1,64]{2,1,0} negate(slice.3.5)
  slice.2.5 = f32[4096,1,64]{2,1,0} slice(param_2.20), slice={[0:4096], [0:1], [0:64]}
  concatenate.1.5 = f32[4096,1,128]{2,1,0} concatenate(neg.1.5, slice.2.5), dimensions={2}
  param_1.30 = f32[4096,1,128]{2,1,0} parameter(1)
  mul.3.5 = f32[4096,1,128]{2,1,0} multiply(concatenate.1.5, param_1.30)
  add.1.5 = f32[4096,1,128]{2,1,0} add(mul.2.5, mul.3.5)
  param_0.23 = f32[4096]{0} parameter(0)
  bitcast.3.3 = f32[4096,1]{1,0} bitcast(param_0.23)
  quant_factor = f32[] constant(0.00787401572)
  broadcast.2.3 = f32[4096,1]{1,0} broadcast(quant_factor), dimensions={}
  multiply.1.3 = f32[4096,1]{1,0} multiply(bitcast.3.3, broadcast.2.3)
  bitcast.11 = f32[4096]{0} bitcast(multiply.1.3)
  div.10.7 = f32[4096,1,128]{2,1,0} broadcast(bitcast.11), dimensions={0}
  div.11.5 = f32[4096,1,128]{2,1,0} divide(add.1.5, div.10.7)
  round.0.3 = f32[4096,1,128]{2,1,0} round-nearest-even(div.11.5)
  constant.1.1 = f32[] constant(127)
  min.0.1 = f32[4096,1,128]{2,1,0} broadcast(constant.1.1), dimensions={}
  clamp.2 = f32[4096,1,128]{2,1,0} clamp(max.0.1, round.0.3, min.0.1)
  ROOT convert_element_type.5.1 = s8[4096,1,128]{2,1,0} convert(clamp.2)
}

ENTRY main.4 (k.1: f32[4096,1,128], c.1: f32[4096,1,128], s_.1: f32[4096,1,128]) -> (s8[4096,1,128], f32[4096,1,1]) {
  s_.1 = f32[4096,1,128]{2,1,0} parameter(2)
  k.1 = f32[4096,1,128]{2,1,0} parameter(0)
  c.1 = f32[4096,1,128]{2,1,0} parameter(1)
  absmax = f32[4096]{0} fusion(s_.1, k.1, c.1), kind=kInput, calls=absmax_body
  quant = s8[4096,1,128]{2,1,0} fusion(absmax, s_.1, k.1, c.1), kind=kInput, calls=quant_body
  scale = f32[4096,1]{1,0} fusion(absmax), kind=kLoop, calls=scale_body
  bitcast.1.0 = f32[4096,1,1]{2,1,0} bitcast(scale)
  ROOT tuple.1.0 = (s8[4096,1,128]{2,1,0}, f32[4096,1,1]{2,1,0}) tuple(quant, bitcast.1.0)
}
)";

class TritonRowQuantizationRewriterTest
    : public HloHardwareIndependentTestBase {
 protected:
  static stream_executor::DeviceDescription Gfx936() {
    stream_executor::DeviceDescription device;
    device.set_gpu_compute_capability(stream_executor::GpuComputeCapability(
        stream_executor::RocmComputeCapability{"gfx936"}));
    device.set_threads_per_warp(64);
    device.set_threads_per_block_limit(1024);
    device.set_core_count(80);
    device.set_shared_memory_per_block(65536);
    return device;
  }

  HloModuleConfig Config(bool ftz = false) {
    HloModuleConfig config = GetModuleConfigForTest();
    DebugOptions options = config.debug_options();
    options.set_xla_gpu_unsupported_enable_triton_multi_output_fusion(false);
    options.set_xla_gpu_ftz(ftz);
    options.set_xla_gpu_enable_fast_min_max(false);
    config.set_debug_options(options);
    return config;
  }

  absl::Status RewriteAndVerify(
      HloModule* module, bool expected,
      const stream_executor::DeviceDescription& device = Gfx936()) {
    TritonRowQuantizationRewriter rewriter(device, &context_);
    auto changed = rewriter.Run(module);
    if (!changed.ok()) {
      return changed.status();
    }
    if (*changed != expected) {
      return absl::InternalError(expected ? "Expected a rewrite"
                                          : "Unexpected rewrite");
    }
    return verifier().Run(module).status();
  }

  absl::StatusOr<std::unique_ptr<VerifiedHloModule>> ParseAndRewrite(
      absl::string_view hlo, const HloModuleConfig& config, bool expected,
      const stream_executor::DeviceDescription& device = Gfx936()) {
    ABSL_ASSIGN_OR_RETURN(auto module, ParseAndReturnVerifiedModule(hlo, config));
    ABSL_RETURN_IF_ERROR(RewriteAndVerify(module.get(), expected, device));
    return module;
  }

  mlir::MLIRContext context_;
};

constexpr absl::string_view kRotaryRowCfg = R"(
    backend_config={"fusion_backend_config":{"kind":"__triton","block_level_fusion_config":{"num_warps":"2","output_tiles":[{"sizes":["1","1","128"]}],"num_ctas":1,"num_stages":1}}})";

constexpr absl::string_view kRotaryRowReducers = R"(
HloModule rotary_row
row_sum {
  l = f32[] parameter(0)
  r = f32[] parameter(1)
  ROOT sum = f32[] add(l, r)
}
row_max {
  l = MATH[] parameter(0)
  r = MATH[] parameter(1)
  ROOT max = MATH[] maximum(l, r)
}
)";

constexpr absl::string_view kNormalizeRow = R"(
  xf = f32[4,32,128]{2,1,0} convert(x)
  square = f32[4,32,128]{2,1,0} multiply(xf, xf)
  zero = f32[] constant(0)
  sum = f32[4,32]{1,0} reduce(square, zero), dimensions={2}, to_apply=row_sum
  eps = f32[] constant(0.000001)
  eb = f32[4,32]{1,0} broadcast(eps), dimensions={}
  biased = f32[4,32]{1,0} add(sum, eb)
  inv = f32[4,32]{1,0} rsqrt(biased)
  scales = f32[4,32,128]{2,1,0} broadcast(inv), dimensions={0,1}
  out_f = f32[4,32,128]{2,1,0} multiply(xf, scales)
  norm = TYPE[4,32,128]{2,1,0} convert(out_f)
)";

constexpr absl::string_view kRowQuantTail = R"(
  magnitude = MATH[4,32,128]{2,1,0} abs(values)
  minus_inf = MATH[] constant(-inf)
  maximum = MATH[4,32]{1,0} reduce(magnitude, minus_inf), dimensions={2}, to_apply=row_max
  factor = MATH[] constant(0.00787353515625)
  factors = MATH[4,32]{1,0} broadcast(factor), dimensions={}
  scale = MATH[4,32]{1,0} multiply(maximum, factors)
  scales_q = MATH[4,32,128]{2,1,0} broadcast(scale), dimensions={0,1}
  quotient = MATH[4,32,128]{2,1,0} divide(values, scales_q)
  rounded = MATH[4,32,128]{2,1,0} round-nearest-even(quotient)
  low = MATH[] constant(-127)
  high = MATH[] constant(127)
  lows = MATH[4,32,128]{2,1,0} broadcast(low), dimensions={}
  highs = MATH[4,32,128]{2,1,0} broadcast(high), dimensions={}
  clamped = MATH[4,32,128]{2,1,0} clamp(lows, rounded, highs)
  ROOT output = s8[4,32,128]{2,1,0} convert(clamped)
}
)";

std::string OrdinaryRotaryRowHlo(absl::string_view type, bool separate_swap) {
  std::string hlo(kRotaryRowReducers);
  hlo += R"(
producer {
  x = TYPE[4,32,128]{2,1,0} parameter(0)
)";
  hlo += kNormalizeRow;
  hlo += R"(
  hi = TYPE[4,32,64]{2,1,0} slice(norm), slice={[0:4],[0:32],[64:128]}
  lo = TYPE[4,32,64]{2,1,0} slice(norm), slice={[0:4],[0:32],[0:64]}
)";
  if (separate_swap) {
    hlo += R"(
  neg = TYPE[4,32,64]{2,1,0} negate(hi)
  ROOT swap = TYPE[4,32,128]{2,1,0} concatenate(neg, lo), dimensions={2}
}
quantizer {
  partner = TYPE[4,32,128]{2,1,0} parameter(0)
  x = TYPE[4,32,128]{2,1,0} parameter(1)
)";
    hlo += kNormalizeRow;
    hlo += R"(
  cos = TYPE[128]{0} parameter(2)
  sin = TYPE[128]{0} parameter(3)
  cb = TYPE[4,32,128]{2,1,0} broadcast(cos), dimensions={2}
  sb = TYPE[4,32,128]{2,1,0} broadcast(sin), dimensions={2}
  lhs = TYPE[4,32,128]{2,1,0} multiply(norm, cb)
  rhs = TYPE[4,32,128]{2,1,0} multiply(partner, sb)
  values = TYPE[4,32,128]{2,1,0} add(lhs, rhs)
)";
  } else {
    hlo += R"(
  hi_wide = f32[4,32,64]{2,1,0} convert(hi)
  neg = f32[4,32,64]{2,1,0} negate(hi_wide)
  neg_narrow = TYPE[4,32,64]{2,1,0} convert(neg)
  swap = TYPE[4,32,128]{2,1,0} concatenate(neg_narrow, lo), dimensions={2}
  wide_swap = f32[4,32,128]{2,1,0} convert(swap)
  cos = f32[128]{0} parameter(1)
  sin = f32[128]{0} parameter(2)
  cb = f32[4,32,128]{2,1,0} broadcast(cos), dimensions={2}
  sb = f32[4,32,128]{2,1,0} broadcast(sin), dimensions={2}
  lhs = f32[4,32,128]{2,1,0} multiply(out_f, cb)
  rhs = f32[4,32,128]{2,1,0} multiply(wide_swap, sb)
  rot = f32[4,32,128]{2,1,0} add(lhs, rhs)
  ROOT result = TYPE[4,32,128]{2,1,0} convert(rot)
}
quantizer {
  values_narrow = TYPE[4,32,128]{2,1,0} parameter(0)
  values = f32[4,32,128]{2,1,0} convert(values_narrow)
)";
  }
  hlo += kRowQuantTail;
  hlo += R"(
ENTRY main {
  x = TYPE[4,32,128]{2,1,0} parameter(0)
  c = MATH[128]{0} parameter(1)
  s = MATH[128]{0} parameter(2)
  p = TYPE[4,32,128]{2,1,0} fusion(ARGUMENTS), kind=kCustom, calls=producer,
)";
  hlo += kRotaryRowCfg;
  hlo += R"(
  ROOT quant = s8[4,32,128]{2,1,0} fusion(QUANT_ARGS), kind=kCustom, calls=quantizer,
)";
  hlo += kRotaryRowCfg;
  hlo += "\n}";
  return absl::StrReplaceAll(hlo,
                             {{"TYPE", type},
                              {"MATH", separate_swap ? type : "f32"},
                              {"ARGUMENTS", separate_swap ? "x" : "x,c,s"},
                              {"QUANT_ARGS", separate_swap ? "p,x,c,s" : "p"}});
}

std::string MropeSectionHlo(int segment, int begin, int width, bool widened) {
  std::string section = R"(
  x_segI = TYPE[4,32,W]{2,1,0} slice(x), slice={[0:4],[0:32],[BEGIN:END]}
  lowI = TYPE[4,32,HALF]{2,1,0} slice(x), slice={[0:4],[0:32],[BEGIN:MID]}
  highI = TYPE[4,32,HALF]{2,1,0} slice(x), slice={[0:4],[0:32],[MID:END]}
)";
  if (widened) {
    section += R"(
  high_wideI = f32[4,32,HALF]{2,1,0} convert(highI)
  neg_wideI = f32[4,32,HALF]{2,1,0} negate(high_wideI)
  negI = TYPE[4,32,HALF]{2,1,0} convert(neg_wideI)
  x_mathI = f32[4,32,W]{2,1,0} convert(x_segI)
)";
  } else {
    section += R"(
  negI = TYPE[4,32,HALF]{2,1,0} negate(highI)
)";
  }
  section += R"(
  swapI = TYPE[4,32,W]{2,1,0} concatenate(negI, lowI), dimensions={2}
)";
  if (widened) {
    section += R"(
  swap_mathI = f32[4,32,W]{2,1,0} convert(swapI)
)";
  }
  for (absl::string_view table : {"cos", "sin"}) {
    std::string coeff = R"(
  TAB_axisI = TYPE[1,1,1,128]{3,2,1,0} slice(TAB), slice={[I:NEXT],[0:1],[0:1],[0:128]}
  TAB_viewI = TYPE[1,1,128]{2,1,0} bitcast(TAB_axisI)
  TAB_sliceI = TYPE[1,1,W]{2,1,0} slice(TAB_viewI), slice={[0:1],[0:1],[BEGIN:END]}
  TAB_vecI = TYPE[W]{0} bitcast(TAB_sliceI)
)";
    if (widened) {
      coeff += R"(
  TAB_wideI = f32[W]{0} convert(TAB_vecI)
)";
    }
    coeff += R"(
  TAB_bI = MATH[4,32,W]{2,1,0} broadcast(VECTOR), dimensions={2}
)";
    section += absl::StrReplaceAll(
        coeff, {{"VECTOR", std::string(table) + (widened ? "_wideI" : "_vecI")},
                {"TAB", table}});
  }
  section += R"(
  aI = MATH[4,32,W]{2,1,0} multiply(DIRECT, cos_bI)
  bI = MATH[4,32,W]{2,1,0} multiply(PARTNER, sin_bI)
  SUMI = MATH[4,32,W]{2,1,0} add(aI, bI)
)";
  if (widened) {
    section += R"(
  segmentI = TYPE[4,32,W]{2,1,0} convert(wide_sumI)
)";
  }
  section = absl::StrReplaceAll(section,
                                {{"DIRECT", widened ? "x_mathI" : "x_segI"},
                                 {"PARTNER", widened ? "swap_mathI" : "swapI"},
                                 {"SUMI", widened ? "wide_sumI" : "segmentI"}});
  section =
      absl::StrReplaceAll(section, {{"BEGIN", std::to_string(begin)},
                                    {"END", std::to_string(begin + width)},
                                    {"MID", std::to_string(begin + width / 2)},
                                    {"HALF", std::to_string(width / 2)},
                                    {"NEXT", std::to_string(segment + 1)}});
  return absl::StrReplaceAll(
      section, {{"I", std::to_string(segment)}, {"W", std::to_string(width)}});
}

std::string MropeRowHlo(absl::string_view type, int first_width = 64) {
  const bool widened = type == "bf16";
  std::string hlo(kRotaryRowReducers);
  hlo += R"(
normalize {
  x = TYPE[4,32,128]{2,1,0} parameter(0)
)";
  hlo += absl::StrReplaceAll(kNormalizeRow, {{"  norm = ", "  ROOT norm = "}});
  hlo += R"(
}
rotation {
  x = TYPE[4,32,128]{2,1,0} parameter(0)
  cos = TYPE[3,1,1,128]{3,2,1,0} parameter(1)
  sin = TYPE[3,1,1,128]{3,2,1,0} parameter(2)
)";
  hlo += MropeSectionHlo(0, 0, first_width, widened);
  hlo += MropeSectionHlo(1, first_width, 96 - first_width, widened);
  hlo += MropeSectionHlo(2, 96, 32, widened);
  hlo += R"(
  ROOT rotated = TYPE[4,32,128]{2,1,0} concatenate(segment0, segment1, segment2), dimensions={2}
}
quantizer {
  x = TYPE[4,32,128]{2,1,0} parameter(0)
  values = MATH[4,32,128]{2,1,0} convert(x)
)";
  hlo += kRowQuantTail;
  hlo += R"(
ENTRY main {
  x = TYPE[4,32,128]{2,1,0} parameter(0)
  c = TYPE[3,1,1,128]{3,2,1,0} parameter(1)
  s = TYPE[3,1,1,128]{3,2,1,0} parameter(2)
  n = TYPE[4,32,128]{2,1,0} fusion(x), kind=kCustom, calls=normalize,
)";
  hlo += kRotaryRowCfg;
  hlo += R"(
  r = TYPE[4,32,128]{2,1,0} fusion(n,c,s), kind=kInput, calls=rotation
  ROOT quant = s8[4,32,128]{2,1,0} fusion(r), kind=kCustom, calls=quantizer,
)";
  hlo += kRotaryRowCfg;
  hlo += "\n}";
  return absl::StrReplaceAll(
      hlo, {{"TYPE", type}, {"MATH", widened ? "f32" : type}});
}

TEST_F(TritonRowQuantizationRewriterTest, FusesOrdinaryRotaryRows) {
  for (absl::string_view type : {"f16", "f32", "bf16"}) {
    SCOPED_TRACE(type);
    TF_ASSERT_OK_AND_ASSIGN(
        auto module, ParseAndRewrite(OrdinaryRotaryRowHlo(type, type != "bf16"),
                                     Config(), true));
    const auto* root = module->entry_computation()->root_instruction();
    ASSERT_EQ(root->opcode(), HloOpcode::kBitcast);
    const auto* fusion = root->operand(0);
    EXPECT_EQ(fusion->shape().dimensions(2), 2);
    EXPECT_EQ(fusion->shape().dimensions(3), 64);
    EXPECT_EQ(fusion->operand_count(), 3);
    auto parsed_config = fusion->backend_config<GpuBackendConfig>();
    ASSERT_THAT(parsed_config.status(), IsOk());
    auto& config = *parsed_config;
    EXPECT_EQ(
        config.fusion_backend_config().block_level_fusion_config().num_warps(),
        1);
    EXPECT_THAT(RewriteAndVerify(module.get(), false), IsOk());
  }
}

TEST_F(TritonRowQuantizationRewriterTest, FusesMropeRows) {
  for (absl::string_view type : {"bf16", "f32"}) {
    SCOPED_TRACE(type);
    TF_ASSERT_OK_AND_ASSIGN(auto module,
                            ParseAndRewrite(MropeRowHlo(type), Config(), true));
    const auto* root = module->entry_computation()->root_instruction();
    ASSERT_EQ(root->opcode(), HloOpcode::kBitcast);
    const auto* fusion = root->operand(0);
    EXPECT_EQ(fusion->shape().dimensions(2), 8);
    EXPECT_EQ(fusion->shape().dimensions(3), 16);
    EXPECT_EQ(fusion->operand(0)->operand(0)->IsCustomFusion(), type == "f32");
  }
}

TEST_F(TritonRowQuantizationRewriterTest, KeepsOrdinaryRotaryWithDifferentRms) {
  std::string hlo = OrdinaryRotaryRowHlo("f16", true);
  const size_t epsilon = hlo.find("0.000001", hlo.find("quantizer {"));
  ASSERT_NE(epsilon, std::string::npos);
  hlo.replace(epsilon, 8, "0.000002");
  EXPECT_THAT(ParseAndRewrite(hlo, Config(), false), IsOk());
}

TEST_F(TritonRowQuantizationRewriterTest, KeepsRotaryWithExtraReader) {
  std::string shared_producer = absl::StrReplaceAll(
      OrdinaryRotaryRowHlo("f32", true), {{"ROOT quant", "quant"}});
  shared_producer.insert(
      shared_producer.rfind('}'),
      "  ROOT pair = (s8[4,32,128], f32[4,32,128]) tuple(quant,p)\n");
  std::string shared_quantizer = absl::StrReplaceAll(
      OrdinaryRotaryRowHlo("bf16", false), {{"ROOT quant", "quant"}});
  shared_quantizer.insert(
      shared_quantizer.rfind('}'),
      "  second = s8[4,32,128]{2,1,0} negate(quant)\n"
      "  ROOT pair = (s8[4,32,128], s8[4,32,128]) tuple(quant,second)\n");
  for (const auto& hlo : {shared_producer, shared_quantizer}) {
    EXPECT_THAT(ParseAndRewrite(hlo, Config(), false), IsOk());
  }
}

TEST_F(TritonRowQuantizationRewriterTest, KeepsUnsupportedMropeShapesAndMath) {
  const std::string hlo[] = {
      MropeRowHlo("bf16", 60),
      absl::StrReplaceAll(
          MropeRowHlo("bf16"),
          {{"x_math0 = f32[4,32,64]{2,1,0} convert(x_seg0)",
            "extra_narrow = f16[4,32,64]{2,1,0} convert(x_seg0)\n"
            "  x_math0 = f32[4,32,64]{2,1,0} convert(extra_narrow)"}}),
      MropeRowHlo("f16"),
  };
  for (const auto& ir : hlo) {
    EXPECT_THAT(ParseAndRewrite(ir, Config(), false), IsOk());
  }
}

TEST_F(TritonRowQuantizationRewriterTest, KeepsRotaryRowForFastMathOrOtherGpu) {
  const std::string hlo = MropeRowHlo("bf16");
  auto config = Config();
  auto options = config.debug_options();
  options.set_xla_gpu_enable_fast_min_max(true);
  config.set_debug_options(options);
  EXPECT_THAT(ParseAndRewrite(hlo, config, false), IsOk());
  auto parsed_other = ParseAndReturnVerifiedModule(hlo, Config());
  ASSERT_THAT(parsed_other.status(), IsOk());
  auto& other = *parsed_other;
  auto device = Gfx936();
  device.set_gpu_compute_capability(stream_executor::GpuComputeCapability(
      stream_executor::RocmComputeCapability{"gfx938"}));
  TritonRowQuantizationRewriter other_rewriter(device, &context_);
  EXPECT_THAT(other_rewriter.Run(other.get()), IsOkAndHolds(false));
}

TEST_F(TritonRowQuantizationRewriterTest, PacksFourTileFp16Rows) {
  for (absl::string_view rows : {"8192", "1024"}) {
    SCOPED_TRACE(rows);
    TF_ASSERT_OK_AND_ASSIGN(
        auto parsed,
        ParseAndRewrite(absl::StrReplaceAll(
                            kLargeFp16Dequantizer,
                            {{"[8192", std::string("[") + std::string(rows)}}),
                        Config(), true));
    HloModule* module = parsed.get();
    const auto* main = module->entry_computation()->root_instruction();
    ASSERT_TRUE(main->IsCustomFusion());
    ASSERT_EQ(main->operand_count(), 2);
    ASSERT_EQ(main->operand(1)->opcode(), HloOpcode::kBitcast);
    EXPECT_EQ(main->operand(1)->shape().element_type(), U32);
    EXPECT_EQ(main->operand(1)->shape().dimensions(0),
              main->shape().dimensions(0) / 2);
    EXPECT_EQ(module->entry_computation()->instruction_count(), 4);
    const auto* narrow = main->fused_expression_root()
                             ->operand(0)
                             ->operand(1)
                             ->operand(1)
                             ->operand(0);
    ASSERT_EQ(narrow->opcode(), HloOpcode::kConvert);
    EXPECT_EQ(narrow->shape().element_type(), F16);
    const auto* reciprocal = narrow->operand(0)->operand(1)->operand(0);
    EXPECT_EQ(reciprocal->opcode(), HloOpcode::kDivide);
    EXPECT_EQ(reciprocal->shape().element_type(), F32);
    EXPECT_EQ(reciprocal->shape().dimensions().size(), 1);
    auto config = main->backend_config<GpuBackendConfig>();
    ASSERT_THAT(config.status(), IsOk());
    const auto& launch =
        config->fusion_backend_config().block_level_fusion_config();
    EXPECT_EQ(launch.num_warps(), 4);
    EXPECT_EQ(launch.output_tiles(0).sizes(0), 1);
    EXPECT_EQ(launch.output_tiles(0).sizes(1), 2048);
    EXPECT_THAT(RewriteAndVerify(module, false), IsOk());
  }
}

TEST_F(TritonRowQuantizationRewriterTest, KeepsSeparateReciprocalForWideFp16) {
  for (const auto& hlo : {
           absl::StrReplaceAll(kLargeFp16Dequantizer, {{"[8192", "[8193"}}),
           absl::StrReplaceAll(kLargeFp16Dequantizer, {{",8192]", ",10240]"}}),
           absl::StrReplaceAll(
               kLargeFp16Dequantizer,
               {{"  ROOT result = f16[8192,8192]{1,0} fusion",
                 "  result = f16[8192,8192]{1,0} fusion"},
                {"calls=dequantize\n}",
                 "calls=dequantize\n"
                 "  ROOT output = (f16[8192,8192]{1,0}, f32[8192]{0}) "
                 "tuple(result, reciprocal)\n}"}}),
       }) {
    auto parsed = ParseAndReturnVerifiedModule(hlo, Config());
    ASSERT_THAT(parsed.status(), IsOk());
    HloModule* module = parsed->get();
    const auto* main = module->entry_computation()->root_instruction();
    if (main->opcode() == HloOpcode::kTuple) {
      main = main->operand(0);
    }
    const auto* reciprocal = main->operand(0);
    ASSERT_THAT(RewriteAndVerify(module, true), IsOk());
    EXPECT_TRUE(main->IsCustomFusion());
    EXPECT_EQ(main->operand(0), reciprocal);
    EXPECT_TRUE(reciprocal->IsLoopFusion());
    EXPECT_THAT(RewriteAndVerify(module, false), IsOk());
  }
}

TEST_F(TritonRowQuantizationRewriterTest,
       InlinesFp16DivideAndFoldsS8RoundTrip) {
  for (absl::string_view width : {"1024", "2048"}) {
    auto parsed = ParseAndReturnVerifiedModule(
        absl::StrReplaceAll(
            kInlineFp16Dequantizer,
            {{"2048", width}, {"constant(-127)", "constant(-128)"}}),
        Config());
    ASSERT_THAT(parsed.status(), IsOk());
    TritonRowQuantizationRewriter rewriter(Gfx936(), &context_);
    HloModule* module = parsed->get();
    EXPECT_THAT(rewriter.Run(module), IsOkAndHolds(true));
    ASSERT_THAT(verifier().Run(module).status(), IsOk());
    const auto* fusion = module->entry_computation()->root_instruction();
    EXPECT_TRUE(fusion->IsCustomFusion());
    const auto* expression = fusion->fused_expression_root();
    const auto* select = expression->operand(0);
    ASSERT_EQ(select->opcode(), HloOpcode::kSelect);
    const auto* narrow = select->operand(1)->operand(1)->operand(0);
    ASSERT_EQ(narrow->opcode(), HloOpcode::kConvert);
    EXPECT_EQ(narrow->shape().element_type(), F16);
    const auto* reciprocal = narrow->operand(0)->operand(1)->operand(0);
    EXPECT_EQ(reciprocal->opcode(), HloOpcode::kDivide);
    EXPECT_EQ(reciprocal->shape().dimensions().size(), 1);
    EXPECT_EQ(reciprocal->shape().element_type(), F32);
    EXPECT_THAT(RewriteAndVerify(module, false), IsOk());
  }
}

TEST_F(TritonRowQuantizationRewriterTest, KeepsFp16DequantizationFallbacks) {
  for (const auto& replacements : {
           absl::StrReplaceAll(kInlineFp16Dequantizer, {{"2048", "2304"}}),
           absl::StrReplaceAll(kInlineFp16Dequantizer, {{"2048", "4096"}}),
           absl::StrReplaceAll(kInlineFp16Dequantizer, {{"1536", "32"}}),
           absl::StrReplaceAll(kInlineFp16Dequantizer, {{"{1,0}", "{0,1}"}}),
           absl::StrReplaceAll(kInlineFp16Dequantizer,
                               {{"constant(-127)", "constant(-129)"}}),
       }) {
    EXPECT_THAT(ParseAndRewrite(replacements, Config(), false), IsOk());
  }
}

TEST_F(TritonRowQuantizationRewriterTest, KeepsNarrowFp16DequantizationLoop) {
  EXPECT_THAT(ParseAndRewrite(absl::StrReplaceAll(kLargeFp16Dequantizer,
                                                  {{",8192]", ",4096]"}}),
                              Config(), false),
              IsOk());
}

TEST_F(TritonRowQuantizationRewriterTest, FusesAndPacksBf16RowScale) {
  TF_ASSERT_OK_AND_ASSIGN(auto parsed,
                          ParseAndRewrite(kBf16RowDequantizer, Config(), true));
  HloModule* module = parsed.get();
  const auto* fusion = module->entry_computation()->root_instruction();
  ASSERT_TRUE(fusion->IsCustomFusion());
  ASSERT_EQ(fusion->operand_count(), 2);
  const auto* packed = fusion->operand(1);
  ASSERT_EQ(packed->opcode(), HloOpcode::kBitcast);
  EXPECT_EQ(packed->shape().element_type(), U32);
  EXPECT_EQ(packed->shape().dimensions(0), 768);
  EXPECT_EQ(fusion->fused_expression_root()->opcode(), HloOpcode::kSelect);
  EXPECT_EQ(module->entry_computation()->instruction_count(), 4);
  EXPECT_THAT(RewriteAndVerify(module, false), IsOk());
}

TEST_F(TritonRowQuantizationRewriterTest, KeepsBf16WithExtraReaderOrTileCost) {
  for (const auto& hlo : {
           absl::StrReplaceAll(kBf16RowDequantizer, {{"1536", "1537"}}),
           absl::StrReplaceAll(kBf16RowDequantizer, {{"4096", "6144"}}),
           absl::StrReplaceAll(kBf16RowDequantizer,
                               {{"ROOT result = bf16", "result = bf16"},
                                {"calls=dequantize\n}",
                                 "calls=dequantize\n"
                                 "  ROOT output = (bf16[1536,4096]{1,0}, "
                                 "f32[1536]{0}) tuple(result, inv)\n}"}}),
       }) {
    EXPECT_THAT(ParseAndRewrite(hlo, Config(), false), IsOk());
  }
}

TEST_F(TritonRowQuantizationRewriterTest, RewritesHoistedBf16GridWithBias) {
  for (absl::string_view size : {"8192", "4096"}) {
    SCOPED_TRACE(size);
    TF_ASSERT_OK_AND_ASSIGN(
        auto parsed,
        ParseAndRewrite(
            absl::StrReplaceAll(kHoistedBf16Dequantizer, {{"8192", size}}),
            Config(), true));
    HloModule* module = parsed.get();
    const auto* fusion = module->entry_computation()->root_instruction();
    ASSERT_TRUE(fusion->IsCustomFusion());
    auto backend = fusion->backend_config<GpuBackendConfig>();
    ASSERT_THAT(backend.status(), IsOk());
    EXPECT_EQ(
        backend->fusion_backend_config().is_wide_bf16_packed_dequantization(),
        size == "8192");
    ASSERT_EQ(fusion->operand_count(), 2);
    const auto* packed = fusion->operand(1);
    ASSERT_EQ(packed->opcode(), HloOpcode::kBitcast);
    EXPECT_EQ(packed->shape().element_type(), U32);
    EXPECT_EQ(packed->shape().dimensions(0), fusion->shape().dimensions(0) / 2);
    EXPECT_EQ(module->entry_computation()->instruction_count(), 4);
    const auto* preserve_nan = fusion->fused_expression_root();
    ASSERT_EQ(preserve_nan->opcode(), HloOpcode::kSelect);
    EXPECT_EQ(preserve_nan->operand(0)->comparison_direction(),
              ComparisonDirection::kNe);
    EXPECT_EQ(preserve_nan->operand(1)->opcode(), HloOpcode::kBitcast);
    const auto* normalized = preserve_nan->operand(2)->operand(0)->operand(0);
    ASSERT_EQ(normalized->opcode(), HloOpcode::kSelect);
    const auto* snapped = normalized->operand(1)->operand(1)->operand(0);
    ASSERT_EQ(snapped->opcode(), HloOpcode::kSubtract);
    ASSERT_EQ(snapped->operand(0)->opcode(), HloOpcode::kAdd);
    EXPECT_EQ(snapped->operand(0)->operand(1), snapped->operand(1));
    EXPECT_EQ(
        snapped->operand(1)->operand(0)->literal().GetFirstElement<float>(),
        24576);
    EXPECT_THAT(RewriteAndVerify(module, false), IsOk());
  }
}

TEST_F(TritonRowQuantizationRewriterTest, RejectsUnsafeHoistedBf16Rewrites) {
  for (const auto& hlo : {
           absl::StrReplaceAll(kHoistedBf16Dequantizer, {{"[8192", "[8193"}}),
           absl::StrReplaceAll(kHoistedBf16Dequantizer,
                               {{"[8192", "[4097"}, {",8192]", ",4096]"}}),
           absl::StrReplaceAll(kHoistedBf16Dequantizer,
                               {{",8192]", ",10240]"}}),
           absl::StrReplaceAll(kHoistedBf16Dequantizer,
                               {{"  ROOT fusion.12", "  fusion.12"},
                                {"calls=dequantize\n}",
                                 "calls=dequantize\n"
                                 "  ROOT output = (bf16[8192,8192]{1,0}, "
                                 "f32[8192]{0}) tuple(fusion.12, inv)\n}"}}),
           absl::StrReplaceAll(
               kHoistedBf16Dequantizer,
               {{"  wide_input = f32[8192,8192]{1,0} convert(input)",
                 "  narrow_input = f16[8192,8192]{1,0} convert(input)\n"
                 "  wide_input = f32[8192,8192]{1,0} convert(narrow_input)"}}),
       }) {
    EXPECT_THAT(ParseAndRewrite(hlo, Config(), false), IsOk());
  }
}

TEST_F(TritonRowQuantizationRewriterTest, KeepsWideDequantizationForFastMath) {
  for (absl::string_view hlo :
       {kHoistedBf16Dequantizer, kLargeFp16Dequantizer}) {
    for (bool ftz : {false, true}) {
      auto config = Config(ftz);
      config.mutable_debug_options().set_xla_gpu_enable_fast_min_max(!ftz);
      EXPECT_THAT(ParseAndRewrite(hlo, config, false), IsOk());
    }
  }
}

TEST_F(TritonRowQuantizationRewriterTest, FusesBf16InverseRotaryQuantization) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto parsed,
      ParseAndRewrite(InverseRotaryQuantizationHlo(), Config(), true));
  HloModule* module = parsed.get();

  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_EQ(root->operand(0)->opcode(), HloOpcode::kBitcast);
  const HloInstruction* quantized = root->operand(0)->operand(0);
  const HloInstruction* scale = root->operand(1);
  ASSERT_EQ(quantized->opcode(), HloOpcode::kGetTupleElement);
  ASSERT_EQ(scale->opcode(), HloOpcode::kGetTupleElement);
  const HloInstruction* fusion = quantized->operand(0);
  EXPECT_EQ(fusion, scale->operand(0));
  ASSERT_TRUE(fusion->IsCustomFusion());
  EXPECT_EQ(scale->shape().element_type(), BF16);
  auto config = fusion->backend_config<GpuBackendConfig>();
  ASSERT_THAT(config.status(), IsOk());
  EXPECT_TRUE(config->fusion_backend_config().allow_gfx936_triton_mof());
  EXPECT_EQ(config->fusion_backend_config().block_level_fusion_config().num_warps(),
            4);
  EXPECT_THAT(RewriteAndVerify(module, false), IsOk());
}

TEST_F(TritonRowQuantizationRewriterTest, KeepsLiveRotaryReductionResult) {
  EXPECT_THAT(ParseAndRewrite(
                  InverseRotaryQuantizationHlo(/*with_extra_max_reader=*/true),
                  Config(), false),
              IsOk());
}

TEST_F(TritonRowQuantizationRewriterTest, FusesDirectInverseRotaryDtypes) {
  for (absl::string_view type : {"f16", "f32"}) {
    SCOPED_TRACE(type);
    TF_ASSERT_OK_AND_ASSIGN(
        auto parsed,
        ParseAndRewrite(DirectRotaryQuantizationHlo(type), Config(), true));
    HloModule* module = parsed.get();

    const HloInstruction* root =
        module->entry_computation()->root_instruction();
    const HloInstruction* scale = root->operand(1);
    ASSERT_EQ(scale->opcode(), HloOpcode::kGetTupleElement);
    const HloInstruction* fusion = scale->operand(0);
    EXPECT_EQ(fusion, root->operand(0)->operand(0)->operand(0));
    const PrimitiveType dtype = type == "f16" ? F16 : F32;
    EXPECT_EQ(scale->shape().element_type(), dtype);
    const HloInstruction* clamp =
        fusion->fused_expression_root()->operand(0)->operand(0);
    ASSERT_EQ(clamp->opcode(), HloOpcode::kClamp);
    const HloInstruction* quotient = clamp->operand(1)->operand(0);
    const HloInstruction* internal_scale =
        fusion->fused_expression_root()->operand(1);
    if (dtype == F16) {
      ASSERT_EQ(quotient->opcode(), HloOpcode::kConvert);
      EXPECT_EQ(quotient->shape().element_type(), F16);
      const HloInstruction* product = quotient->operand(0);
      ASSERT_EQ(product->opcode(), HloOpcode::kMultiply);
      const HloInstruction* broadcast = product->operand(1);
      ASSERT_EQ(broadcast->opcode(), HloOpcode::kBroadcast);
      EXPECT_THAT(broadcast->dimensions(), ::testing::ElementsAre(0, 1));
      const HloInstruction* reciprocal = broadcast->operand(0);
      ASSERT_EQ(reciprocal->opcode(), HloOpcode::kDivide);
      EXPECT_EQ(reciprocal->shape().element_type(), F32);
      EXPECT_EQ(reciprocal->operand(1)->operand(0), internal_scale);
    } else {
      ASSERT_EQ(quotient->opcode(), HloOpcode::kDivide);
      EXPECT_EQ(quotient->shape().element_type(), F32);
      EXPECT_EQ(quotient->operand(1)->operand(0), internal_scale);
    }
    auto config = fusion->backend_config<GpuBackendConfig>();
    ASSERT_THAT(config.status(), IsOk());
    EXPECT_TRUE(config->fusion_backend_config().allow_gfx936_triton_mof());
    const auto& launch =
        config->fusion_backend_config().block_level_fusion_config();
    EXPECT_EQ(launch.num_warps(), 4);
    EXPECT_THAT(launch.output_tiles(0).sizes(),
                ::testing::ElementsAre(dtype == F16 ? 2 : 1, 8, 2, 64));
    EXPECT_THAT(launch.output_tiles(1).sizes(),
                ::testing::ElementsAre(dtype == F16 ? 2 : 1, 8));
    EXPECT_EQ(launch.waves_per_eu(), 0);
    EXPECT_EQ(config->fusion_backend_config().lower_bounded_f16_to_s8(),
              dtype == F16);
    EXPECT_THAT(RewriteAndVerify(module, false), IsOk());
  }
}

TEST_F(TritonRowQuantizationRewriterTest, KeepsDistinctRotaryOperands) {
  EXPECT_THAT(
      ParseAndRewrite(absl::StrReplaceAll(DirectRotaryQuantizationHlo("f32"),
                                          {{"fusion(scale, sin, keys, cos)",
                                            "fusion(scale, cos, keys, sin)"}}),
                      Config(), false),
      IsOk());
}

TEST_F(TritonRowQuantizationRewriterTest, FusesInlinedRotaryScale) {
  for (absl::string_view type : {"f16", "f32"}) {
    SCOPED_TRACE(type);
    TF_ASSERT_OK_AND_ASSIGN(auto parsed,
                            ParseAndRewrite(DirectRotaryQuantizationHlo(
                                                type, /*inline_scale=*/true),
                                            Config(), true));
  }
}

TEST_F(TritonRowQuantizationRewriterTest, KeepsDifferentInlinedRotaryScale) {
  EXPECT_THAT(ParseAndRewrite(
                  absl::StrReplaceAll(
                      DirectRotaryQuantizationHlo("f32", /*inline_scale=*/true),
                      {{"inline_factor = f32[] constant(0.00787401572)",
                        "inline_factor = f32[] constant(0.01)"}}),
                  Config(), false),
              IsOk());
}

TEST_F(TritonRowQuantizationRewriterTest, KeepsInverseRotaryOnOtherTarget) {
  auto parsed = ParseAndReturnVerifiedModule(DirectRotaryQuantizationHlo("f16"),
                                             Config());
  ASSERT_THAT(parsed.status(), IsOk());
  auto device = Gfx936();
  device.set_gpu_compute_capability(stream_executor::GpuComputeCapability(
      stream_executor::RocmComputeCapability{"gfx938"}));
  TritonRowQuantizationRewriter rewriter(device, &context_);
  EXPECT_THAT(rewriter.Run(parsed->get()), IsOkAndHolds(false));
}

TEST_F(TritonRowQuantizationRewriterTest, TunesOnlyRmsScaleRows) {
  auto parsed = ParseAndReturnVerifiedModule(
      absl::StrReplaceAll(kRmsScale, {{R"("16","4096")", R"("8","4096")"}}),
      Config());
  ASSERT_THAT(parsed.status(), IsOk());
  HloModule* module = parsed->get();
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* q = root->operand(0);
  const HloInstruction* scale = root->operand(1);
  const std::string q_before = q->ToString();
  const std::string scale_body_before =
      scale->fused_expression_root()->ToString();
  ASSERT_THAT(RewriteAndVerify(module, true), IsOk());
  EXPECT_EQ(root->operand(0), q);
  EXPECT_EQ(root->operand(1), scale);
  EXPECT_EQ(q->ToString(), q_before);
  EXPECT_EQ(scale->fused_expression_root()->ToString(), scale_body_before);
  auto config = scale->backend_config<GpuBackendConfig>();
  ASSERT_THAT(config.status(), IsOk());
  const auto& launch =
      config->fusion_backend_config().block_level_fusion_config();
  EXPECT_EQ(launch.num_warps(), 8);
  EXPECT_EQ(launch.output_tiles(0).sizes(0), 2);
  EXPECT_THAT(RewriteAndVerify(module, false), IsOk());
}

TEST_F(TritonRowQuantizationRewriterTest,
       TunesFp32RmsQuantizationTileAndDivide) {
  auto parsed = ParseAndReturnVerifiedModule(kRmsScale, Config());
  ASSERT_THAT(parsed.status(), IsOk());
  HloModule* module = parsed->get();
  const HloInstruction* q =
      module->entry_computation()->root_instruction()->operand(0);
  ASSERT_THAT(RewriteAndVerify(module, true), IsOk());

  auto backend = q->backend_config<GpuBackendConfig>();
  ASSERT_THAT(backend.status(), IsOk());
  EXPECT_FALSE(q->IsMultiOutputFusion());
  EXPECT_FALSE(
      backend->fusion_backend_config().lower_bounded_f16_to_s8());
  EXPECT_TRUE(backend->fusion_backend_config()
                  .has_fp32_rms_quantization_scale_operand());
  EXPECT_EQ(
      backend->fusion_backend_config().fp32_rms_quantization_scale_operand(),
      1);
  const auto& config =
      backend->fusion_backend_config().block_level_fusion_config();
  EXPECT_EQ(config.num_warps(), 4);
  const HloInstruction* scale =
      module->entry_computation()->root_instruction()->operand(1);
  auto scale_backend_result = scale->backend_config<GpuBackendConfig>();
  ASSERT_THAT(scale_backend_result.status(), IsOk());
  const auto& scale_backend = *scale_backend_result;
  EXPECT_FALSE(scale_backend.fusion_backend_config()
                   .has_fp32_rms_quantization_scale_operand());
  const auto& scale_tile =
      scale_backend.fusion_backend_config().block_level_fusion_config();
  EXPECT_EQ(scale_tile.num_warps(), 8);
  EXPECT_EQ(scale_tile.output_tiles(0).sizes(0), 2);
  EXPECT_EQ(config.output_tiles(0).sizes(0), 2);
  EXPECT_EQ(config.output_tiles(0).sizes(1), 4096);

  const HloInstruction* quotient =
      q->fused_expression_root()->operand(0)->operand(1)->operand(0);
  ASSERT_EQ(quotient->opcode(), HloOpcode::kConvert);
  EXPECT_EQ(quotient->shape().element_type(), F32);
  const HloInstruction* product = quotient->operand(0);
  ASSERT_EQ(product->opcode(), HloOpcode::kMultiply);
  EXPECT_EQ(product->shape().element_type(), F64);
  ASSERT_EQ(product->operand(1)->opcode(), HloOpcode::kBroadcast);
  const HloInstruction* reciprocal = product->operand(1)->operand(0);
  EXPECT_EQ(reciprocal->opcode(), HloOpcode::kDivide);
  EXPECT_EQ(reciprocal->shape().dimensions().size(), 1);
  EXPECT_EQ(reciprocal->operand(1)->operand(0)->parameter_number(), 1);
  EXPECT_THAT(RewriteAndVerify(module, false), IsOk());
}

TEST_F(TritonRowQuantizationRewriterTest, KeepsOtherRmsScaleLayouts) {
  for (const auto& hlo : {
           absl::StrReplaceAll(kRmsScale, {{"[8192,4096]{1,0}",
                                            "[8192,4096]{0,1}"}}),
           absl::StrReplaceAll(kRmsScale, {{"8192", "64"}}),
       }) {
    EXPECT_THAT(ParseAndRewrite(hlo, Config(), false), IsOk());
  }
}

TEST_F(TritonRowQuantizationRewriterTest, FusesFp32RotaryIndexer) {
  auto module_result = ParseAndReturnVerifiedModule(kFp32Indexer, Config());
  ASSERT_THAT(module_result.status(), IsOk());
  const auto& module = *module_result;
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const auto abi = root->shape().ToString(/*print_layout=*/true);
  TritonRowQuantizationRewriter rewriter(Gfx936(), &context_);
  EXPECT_THAT(rewriter.Run(module.get()), IsOkAndHolds(true));
  ASSERT_THAT(verifier().Run(module.get()).status(), IsOk());
  EXPECT_EQ(root->shape().ToString(/*print_layout=*/true), abi);

  const HloInstruction* q = root->operand(0);
  const HloInstruction* scale = root->operand(1);
  ASSERT_EQ(q->opcode(), HloOpcode::kBitcast);
  ASSERT_EQ(scale->opcode(), HloOpcode::kBitcast);
  ASSERT_EQ(scale->operand(0)->opcode(), HloOpcode::kBitcast);
  const HloInstruction* q_gte = q->operand(0);
  const HloInstruction* scale_gte = scale->operand(0)->operand(0);
  ASSERT_EQ(q_gte->opcode(), HloOpcode::kGetTupleElement);
  ASSERT_EQ(scale_gte->opcode(), HloOpcode::kGetTupleElement);
  EXPECT_EQ(q_gte->tuple_index(), 0);
  EXPECT_EQ(scale_gte->tuple_index(), 1);
  const HloInstruction* fusion = q_gte->operand(0);
  EXPECT_EQ(fusion, scale_gte->operand(0));
  ASSERT_TRUE(fusion->IsCustomFusion());
  EXPECT_TRUE(fusion->IsMultiOutputFusion());
  EXPECT_TRUE(fusion->output_operand_aliasing().empty());
  EXPECT_EQ(fusion->operand_count(), 3);
  int fusions = 0;
  for (const HloInstruction* instr :
       module->entry_computation()->instructions()) {
    fusions += instr->opcode() == HloOpcode::kFusion;
  }
  EXPECT_EQ(fusions, 1);
  auto backend_result = fusion->backend_config<GpuBackendConfig>();
  ASSERT_THAT(backend_result.status(), IsOk());
  const auto& backend = *backend_result;
  const auto& config = backend.fusion_backend_config();
  EXPECT_EQ(config.kind(), "__triton");
  EXPECT_TRUE(config.allow_gfx936_triton_mof());
  EXPECT_FALSE(config.lower_bounded_f16_to_s8());
  const auto& block = config.block_level_fusion_config();
  EXPECT_EQ(block.num_warps(), 4);
  ASSERT_EQ(block.output_tiles_size(), 2);
  EXPECT_THAT(block.output_tiles(0).sizes(),
              ::testing::ElementsAre(4, 1, 2, 64));
  EXPECT_THAT(block.output_tiles(1).sizes(), ::testing::ElementsAre(4));
  EXPECT_THAT(RewriteAndVerify(module.get(), false), IsOk());
}

TEST_F(TritonRowQuantizationRewriterTest, KeepsUnsupportedIndexerGraphs) {
  const auto unsupported = {
      absl::StrReplaceAll(
          kFp32Indexer,
          {{"tuple(quant, bitcast.1.0)", "tuple(quant, bitcast.1.0, absmax)"},
           {"ROOT tuple.1.0 = (s8[4096,1,128]{2,1,0}, f32[4096,1,1]{2,1,0})",
            "ROOT tuple.1.0 = (s8[4096,1,128]{2,1,0}, f32[4096,1,1]{2,1,0}, "
            "f32[4096]{0})"},
           {"-> (s8[4096,1,128], f32[4096,1,1])",
            "-> (s8[4096,1,128], f32[4096,1,1], f32[4096])"}}),
      absl::StrReplaceAll(kFp32Indexer,
                          {{"quant_factor = f32[] constant(0.00787401572)",
                            "quant_factor = f32[] constant(0.00787401665)"}}),
      absl::StrReplaceAll(kFp32Indexer, {{"f32", "bf16"}}),
      absl::StrReplaceAll(kFp32Indexer, {{"f32", "f16"}}),
      absl::StrReplaceAll(kFp32Indexer, {{"[4096", "[<=4096"}}),
      absl::StrReplaceAll(
          kFp32Indexer,
          {{"  public_factor =",
            "  effect = f32[] custom-call(param_0.18), "
            "custom_call_target=\"effect\", custom_call_has_side_effect=true\n"
            "  public_factor ="}}),
  };
  TritonRowQuantizationRewriter rewriter(Gfx936(), &context_);
  for (const auto& hlo : unsupported) {
    SCOPED_TRACE(hlo);
    auto module_result = ParseAndReturnVerifiedModule(hlo, Config());
    ASSERT_THAT(module_result.status(), IsOk());
    const auto& module = *module_result;
    const std::string before = module->ToString();
    EXPECT_THAT(RewriteAndVerify(module.get(), false), IsOk());
    EXPECT_EQ(module->ToString(), before);
  }
}

TEST_F(TritonRowQuantizationRewriterTest, KeepsIndexerWithOutputAlias) {
  auto hlo = absl::StrReplaceAll(
      kFp32Indexer,
      {{"HloModule rotary_indexer",
        "HloModule rotary_indexer, input_output_alias={ {2}: (0, {}, "
        "may-alias) }"},
       {"tuple(quant, bitcast.1.0)", "tuple(quant, bitcast.1.0, k.1)"},
       {"ROOT tuple.1.0 = (s8[4096,1,128]{2,1,0}, f32[4096,1,1]{2,1,0})",
        "ROOT tuple.1.0 = (s8[4096,1,128]{2,1,0}, f32[4096,1,1]{2,1,0}, "
        "f32[4096,1,128]{2,1,0})"},
       {"-> (s8[4096,1,128], f32[4096,1,1])",
        "-> (s8[4096,1,128], f32[4096,1,1], f32[4096,1,128])"}});
  EXPECT_THAT(ParseAndRewrite(hlo, Config(), false), IsOk());
}

TEST_F(TritonRowQuantizationRewriterTest, KeepsRmsAndIndexerOnOtherTarget) {
  auto device = Gfx936();
  device.set_gpu_compute_capability(stream_executor::GpuComputeCapability(
      stream_executor::RocmComputeCapability{"gfx938"}));
  for (absl::string_view hlo : {kRmsScale, kFp32Indexer}) {
    EXPECT_THAT(ParseAndRewrite(hlo, Config(), false, device).status(),
                IsOk());
  }
}

TEST_F(TritonRowQuantizationRewriterTest, KeepsRmsAndIndexerWithFastMath) {
  auto config = Config();
  DebugOptions options = config.debug_options();
  options.set_xla_enable_fast_math(true);
  config.set_debug_options(options);
  for (absl::string_view hlo : {kRmsScale, kFp32Indexer}) {
    EXPECT_THAT(ParseAndRewrite(hlo, config, false), IsOk());
  }
}

TEST_F(TritonRowQuantizationRewriterTest, KeepsNonFp32Rms) {
  EXPECT_THAT(ParseAndRewrite(absl::StrReplaceAll(kRmsScale, {{"f32", "f16"}}),
                              Config(), false),
              IsOk());
}

constexpr absl::string_view kBf16RmsQuant = R"(
region_0.1 {
  reduce_sum.3 = f32[] parameter(0)
  reduce_sum.4 = f32[] parameter(1)
  ROOT reduce_sum.5.0 = f32[] add(reduce_sum.3, reduce_sum.4)
}

fused_computation.7 {
  constant.3.2 = bf16[] constant(-127)
  convert.40.1 = f32[] convert(constant.3.2)
  broadcast.15.5 = f32[8192,4096]{1,0} broadcast(convert.40.1), dimensions={}
  param_1.37 = bf16[8192,4096]{1,0} parameter(1)
  convert.74 = f32[8192,4096]{1,0} convert(param_1.37)
  square.8 = f32[8192,4096]{1,0} multiply(convert.74, convert.74)
  constant.43 = f32[] constant(0)
  reduce_sum.11 = f32[8192]{0} reduce(square.8, constant.43), dimensions={1}, to_apply=region_0.1
  constant.42 = f32[] constant(0.000244140625)
  broadcast.33 = f32[8192]{0} broadcast(constant.42), dimensions={}
  multiply.11 = f32[8192]{0} multiply(reduce_sum.11, broadcast.33)
  constant.41 = bf16[] constant(9.984e-07)
  broadcast.32 = bf16[8192]{0} broadcast(constant.41), dimensions={}
  convert.73 = f32[8192]{0} convert(broadcast.32)
  add.10 = f32[8192]{0} add(multiply.11, convert.73)
  rsqrt.9 = f32[8192]{0} rsqrt(add.10)
  convert.72 = bf16[8192]{0} convert(rsqrt.9)
  mul.23 = bf16[8192,4096]{1,0} broadcast(convert.72), dimensions={0}
  convert.71 = f32[8192,4096]{1,0} convert(mul.23)
  mul.22 = f32[8192,4096]{1,0} multiply(convert.74, convert.71)
  convert.70 = bf16[8192,4096]{1,0} convert(mul.22)
  convert.14.9 = f32[8192,4096]{1,0} convert(convert.70)
  param_2.34 = bf16[4096]{0} parameter(2)
  convert.41.1 = f32[4096]{0} convert(param_2.34)
  broadcast.16.9 = f32[8192,4096]{1,0} broadcast(convert.41.1), dimensions={1}
  mul.15.9 = f32[8192,4096]{1,0} multiply(convert.14.9, broadcast.16.9)
  param_0.41 = f32[8192]{0} parameter(0)
  broadcast.19.9 = f32[8192,4096]{1,0} broadcast(param_0.41), dimensions={0}
  div.15.9 = f32[8192,4096]{1,0} divide(mul.15.9, broadcast.19.9)
  round.0.7 = f32[8192,4096]{1,0} round-nearest-even(div.15.9)
  constant.2.2 = bf16[] constant(127)
  convert.44.1 = f32[] convert(constant.2.2)
  broadcast.21.5 = f32[8192,4096]{1,0} broadcast(convert.44.1), dimensions={}
  clamp.6 = f32[8192,4096]{1,0} clamp(broadcast.15.5, round.0.7, broadcast.21.5)
  convert.39.3 = bf16[8192,4096]{1,0} convert(clamp.6)
  ROOT convert_element_type.9.1 = s8[8192,4096]{1,0} convert(convert.39.3)
}

region_1.2.clone {
  reduce_max.0 = f32[] parameter(0)
  reduce_mainput = f32[] parameter(1)
  ROOT reduce_max.2.0 = f32[] maximum(reduce_max.0, reduce_mainput)
}

fused_computation.12 {
  param_1.38 = bf16[8192,4096]{1,0} parameter(1)
  convert.84 = f32[8192,4096]{1,0} convert(param_1.38)
  square.10 = f32[8192,4096]{1,0} multiply(convert.84, convert.84)
  constant.50 = f32[] constant(0)
  reduce_sum.13 = f32[8192]{0} reduce(square.10, constant.50), dimensions={1}, to_apply=region_0.1
  constant.49 = f32[] constant(0.000244140625)
  broadcast.37 = f32[8192]{0} broadcast(constant.49), dimensions={}
  multiply.13 = f32[8192]{0} multiply(reduce_sum.13, broadcast.37)
  constant.48 = bf16[] constant(9.984e-07)
  broadcast.36 = bf16[8192]{0} broadcast(constant.48), dimensions={}
  convert.83 = f32[8192]{0} convert(broadcast.36)
  add.12 = f32[8192]{0} add(multiply.13, convert.83)
  rsqrt.11 = f32[8192]{0} rsqrt(add.12)
  convert.82 = bf16[8192]{0} convert(rsqrt.11)
  mul.27 = bf16[8192,4096]{1,0} broadcast(convert.82), dimensions={0}
  convert.81 = f32[8192,4096]{1,0} convert(mul.27)
  mul.26 = f32[8192,4096]{1,0} multiply(convert.84, convert.81)
  convert.80 = bf16[8192,4096]{1,0} convert(mul.26)
  convert.14.11 = f32[8192,4096]{1,0} convert(convert.80)
  param_0.42 = bf16[4096]{0} parameter(0)
  convert.41.4 = f32[4096]{0} convert(param_0.42)
  broadcast.16.11 = f32[8192,4096]{1,0} broadcast(convert.41.4), dimensions={1}
  mul.15.11 = f32[8192,4096]{1,0} multiply(convert.14.11, broadcast.16.11)
  abs.1.5 = f32[8192,4096]{1,0} abs(mul.15.11)
  constant.12.1 = bf16[] constant(-inf)
  convert.20.1 = f32[] convert(constant.12.1)
  reduce_max.7.3 = f32[8192]{0} reduce(abs.1.5, convert.20.1), dimensions={1}, to_apply=region_1.2.clone
  constant.1.2 = bf16[] constant(0.007874)
  convert.42.1 = f32[] convert(constant.1.2)
  broadcast.18.1 = f32[8192]{0} broadcast(convert.42.1), dimensions={}
  ROOT multiply.3.1 = f32[8192]{0} multiply(reduce_max.7.3, broadcast.18.1)
}

ENTRY main {
  weight = bf16[4096]{0} parameter(1)
  input = bf16[8192,4096]{1,0} parameter(0)
  scale = f32[8192]{0} fusion(weight, input), kind=kCustom, calls=fused_computation.12, backend_config={"fusion_backend_config":{"kind":"__triton","block_level_fusion_config":{"num_warps":"8","num_ctas":1,"num_stages":1,"output_tiles":[{"sizes":["16"]}]}}}
  quant = s8[8192,4096]{1,0} fusion(scale, input, weight), kind=kCustom, calls=fused_computation.7, backend_config={"fusion_backend_config":{"kind":"__triton","block_level_fusion_config":{"num_warps":"8","num_ctas":1,"num_stages":1,"output_tiles":[{"sizes":["16","4096"]}]}}}
  external_scale = bf16[8192]{0} convert(scale)
  public_scale = bf16[8192,1]{1,0} bitcast(external_scale)
  ROOT tuple.1.0 = (s8[8192,4096]{1,0}, bf16[8192,1]{1,0}) tuple(quant, public_scale)
}
)";

constexpr absl::string_view kFp16RmsQuant = R"(
region_0.1 {
  reduce_sum.3 = f32[] parameter(0)
  reduce_sum.4 = f32[] parameter(1)
  ROOT reduce_sum.5.0 = f32[] add(reduce_sum.3, reduce_sum.4)
}

fused_computation.5 {
  constant.3.1 = f16[] constant(-127)
  max.0.3 = f16[8192,4096]{1,0} broadcast(constant.3.1), dimensions={}
  param_2.46 = f16[8192,4096]{1,0} parameter(2)
  square.14 = f16[8192,4096]{1,0} multiply(param_2.46, param_2.46)
  convert_element_type.35 = f32[8192,4096]{1,0} convert(square.14)
  constant.58 = f32[] constant(0)
  reduce_sum.17 = f32[8192]{0} reduce(convert_element_type.35, constant.58), dimensions={1}, to_apply=region_0.1
  constant.57 = f32[] constant(0.000244140625)
  broadcast.37 = f32[8192]{0} broadcast(constant.57), dimensions={}
  multiply.17 = f32[8192]{0} multiply(reduce_sum.17, broadcast.37)
  convert_element_type.34 = f16[8192]{0} convert(multiply.17)
  constant.56 = f16[] constant(1.0133e-06)
  broadcast.36 = f16[8192]{0} broadcast(constant.56), dimensions={}
  add.16 = f16[8192]{0} add(convert_element_type.34, broadcast.36)
  rsqrt.15 = f16[8192]{0} rsqrt(add.16)
  mul.35 = f16[8192,4096]{1,0} broadcast(rsqrt.15), dimensions={0}
  mul.34 = f16[8192,4096]{1,0} multiply(param_2.46, mul.35)
  param_1.38 = f16[4096]{0} parameter(1)
  mul.14.11 = f16[8192,4096]{1,0} broadcast(param_1.38), dimensions={1}
  mul.15.11 = f16[8192,4096]{1,0} multiply(mul.34, mul.14.11)
  param_0.29 = f16[8192]{0} parameter(0)
  div.14.7 = f16[8192,4096]{1,0} broadcast(param_0.29), dimensions={0}
  div.15.7 = f16[8192,4096]{1,0} divide(mul.15.11, div.14.7)
  round.0.5 = f16[8192,4096]{1,0} round-nearest-even(div.15.7)
  constant.2.1 = f16[] constant(127)
  min.0.3 = f16[8192,4096]{1,0} broadcast(constant.2.1), dimensions={}
  clamp.4 = f16[8192,4096]{1,0} clamp(max.0.3, round.0.5, min.0.3)
  ROOT convert_element_type.9.1 = s8[8192,4096]{1,0} convert(clamp.4)
}

region_1.2 {
  reduce_max.3 = f16[] parameter(0)
  reduce_max.4 = f16[] parameter(1)
  ROOT reduce_max.5.0 = f16[] maximum(reduce_max.3, reduce_max.4)
}

fused_computation.7 {
  param_1.37 = f16[8192,4096]{1,0} parameter(1)
  square.18 = f16[8192,4096]{1,0} multiply(param_1.37, param_1.37)
  convert_element_type.43 = f32[8192,4096]{1,0} convert(square.18)
  constant.72 = f32[] constant(0)
  reduce_sum.21 = f32[8192]{0} reduce(convert_element_type.43, constant.72), dimensions={1}, to_apply=region_0.1
  constant.71 = f32[] constant(0.000244140625)
  broadcast.45 = f32[8192]{0} broadcast(constant.71), dimensions={}
  multiply.21 = f32[8192]{0} multiply(reduce_sum.21, broadcast.45)
  convert_element_type.42 = f16[8192]{0} convert(multiply.21)
  constant.70 = f16[] constant(1.0133e-06)
  broadcast.44 = f16[8192]{0} broadcast(constant.70), dimensions={}
  add.20 = f16[8192]{0} add(convert_element_type.42, broadcast.44)
  rsqrt.19 = f16[8192]{0} rsqrt(add.20)
  mul.43 = f16[8192,4096]{1,0} broadcast(rsqrt.19), dimensions={0}
  mul.42 = f16[8192,4096]{1,0} multiply(param_1.37, mul.43)
  param_0.28 = f16[4096]{0} parameter(0)
  mul.14.15 = f16[8192,4096]{1,0} broadcast(param_0.28), dimensions={1}
  mul.15.15 = f16[8192,4096]{1,0} multiply(mul.42, mul.14.15)
  abs.1.5 = f16[8192,4096]{1,0} abs(mul.15.15)
  constant.12.1 = f16[] constant(-inf)
  reduce_max.7.3 = f16[8192]{0} reduce(abs.1.5, constant.12.1), dimensions={1}, to_apply=region_1.2
  constant.1.1 = f16[] constant(0.0078735)
  broadcast.4.1 = f16[8192]{0} broadcast(constant.1.1), dimensions={}
  ROOT multiply.3.1 = f16[8192]{0} multiply(reduce_max.7.3, broadcast.4.1)
}

ENTRY main {
  weight = f16[4096]{0} parameter(1)
  input = f16[8192,4096]{1,0} parameter(0)
  scale = f16[8192]{0} fusion(weight, input), kind=kCustom, calls=fused_computation.7, backend_config={"fusion_backend_config":{"kind":"__triton","block_level_fusion_config":{"num_warps":"8","num_ctas":1,"num_stages":1,"output_tiles":[{"sizes":["16"]}]}}}
  quant = s8[8192,4096]{1,0} fusion(scale, weight, input), kind=kCustom, calls=fused_computation.5, backend_config={"fusion_backend_config":{"kind":"__triton","block_level_fusion_config":{"num_warps":"8","num_ctas":1,"num_stages":1,"output_tiles":[{"sizes":["16","4096"]}]}}}
  public_scale = f16[8192,1]{1,0} bitcast(scale)
  ROOT tuple.1.0 = (s8[8192,4096]{1,0}, f16[8192,1]{1,0}) tuple(quant, public_scale)
}
)";

TEST_F(TritonRowQuantizationRewriterTest, FusesLowPrecisionRmsQuantization) {
  for (absl::string_view hlo : {kBf16RmsQuant, kFp16RmsQuant}) {
    auto module = ParseAndReturnVerifiedModule(hlo, Config());
    ASSERT_THAT(module.status(), IsOk());
    const auto* root = (*module)->entry_computation()->root_instruction();
    const Shape original_abi = root->shape();
    const auto* external = root->operand(1)->operand(0);
    const bool bf16 = external->shape().element_type() == BF16;
    ASSERT_THAT(RewriteAndVerify(module->get(), true), IsOk());
    EXPECT_EQ(root->shape(), original_abi);
    const HloInstruction* q = root->operand(0);
    const HloInstruction* scale = root->operand(1)->operand(0);
    if (bf16) {
      EXPECT_EQ(scale, external);
      ASSERT_EQ(scale->opcode(), HloOpcode::kConvert);
      scale = scale->operand(0);
    }
    ASSERT_EQ(q->opcode(), HloOpcode::kGetTupleElement);
    ASSERT_EQ(scale->opcode(), HloOpcode::kGetTupleElement);
    EXPECT_EQ(q->tuple_index(), 0);
    EXPECT_EQ(scale->tuple_index(), 1);
    const auto* fusion = q->operand(0);
    EXPECT_EQ(scale->operand(0), fusion);
    auto config = fusion->backend_config<GpuBackendConfig>();
    ASSERT_THAT(config.status(), IsOk());
    EXPECT_TRUE(
        config->fusion_backend_config().lower_bounded_f16_to_s8());
    const auto& block =
        config->fusion_backend_config().block_level_fusion_config();
    ASSERT_EQ(block.output_tiles_size(), 2);
    EXPECT_THAT(block.output_tiles(0).sizes(),
                ::testing::ElementsAre(bf16 ? 16 : 2, 4096));
    EXPECT_THAT(block.output_tiles(1).sizes(),
                ::testing::ElementsAre(bf16 ? 16 : 2));
    EXPECT_EQ(block.num_warps(), bf16 ? 8 : 4);
    EXPECT_EQ(block.waves_per_eu(), bf16 ? 4 : 0);
    EXPECT_EQ(block.num_ctas(), 1);
    EXPECT_EQ(block.num_stages(), 1);

    const auto* body = fusion->fused_instructions_computation();
    const auto* result = body->root_instruction();
    const auto* clamp = result->operand(0)->operand(0);
    if (bf16) {
      clamp = clamp->operand(0);
    }
    ASSERT_EQ(clamp->opcode(), HloOpcode::kClamp);
    const auto* quotient = clamp->operand(1)->operand(0);
    ASSERT_EQ(quotient->opcode(), HloOpcode::kConvert);
    EXPECT_EQ(quotient->shape().element_type(), bf16 ? F32 : F16);
    const auto* product = quotient->operand(0);
    ASSERT_EQ(product->opcode(), HloOpcode::kMultiply);
    const auto* reciprocal = product->operand(1)->operand(0);
    ASSERT_EQ(reciprocal->opcode(), HloOpcode::kDivide);
    EXPECT_EQ(reciprocal->shape().element_type(), bf16 ? F64 : F32);
    EXPECT_THAT(reciprocal->shape().dimensions(), ::testing::ElementsAre(8192));
    EXPECT_EQ(reciprocal->operand(1)->operand(0), result->operand(1));
    EXPECT_THAT(RewriteAndVerify(module->get(), false), IsOk());
  }
}

TEST_F(TritonRowQuantizationRewriterTest, RejectsLowPrecisionRmsNearMisses) {
  const std::string distinct_x = absl::StrReplaceAll(
      kFp16RmsQuant,
      {{"  scale = f16[8192]",
        "  other = f16[8192,4096]{1,0} parameter(2)\n  scale = f16[8192]"},
       {"quant = s8[8192,4096]{1,0} fusion(scale, weight, input)",
        "quant = s8[8192,4096]{1,0} fusion(scale, weight, other)"}});
  const std::string distinct_weight = absl::StrReplaceAll(
      kFp16RmsQuant,
      {{"  scale = f16[8192]",
        "  other = f16[4096]{0} parameter(2)\n  scale = f16[8192]"},
       {"quant = s8[8192,4096]{1,0} fusion(scale, weight, input)",
        "quant = s8[8192,4096]{1,0} fusion(scale, other, input)"}});
  const std::string different_epsilon = absl::StrReplaceAll(
      kFp16RmsQuant, {{"constant.56 = f16[] constant(1.0133e-06)",
                       "constant.56 = f16[] constant(2e-6)"}});
  const std::string extra_scale_reader = absl::StrReplaceAll(
      kFp16RmsQuant,
      {{"  ROOT tuple.1.0",
        "  extra = f16[8192]{0} negate(scale)\n  ROOT tuple.1.0"}});
  const std::string side_effect = absl::StrReplaceAll(
      kFp16RmsQuant,
      {{"  ROOT tuple.1.0",
        "  effect = token[] custom-call(), custom_call_target=\"test\", "
        "custom_call_has_side_effect=true\n  ROOT tuple.1.0"}});
  const std::string extra_max_reader = absl::StrReplaceAll(
      kFp16RmsQuant,
      {{"  ROOT multiply.3.1 = f16[8192]{0} multiply(reduce_max.7.3, "
        "broadcast.4.1)",
        "  standard = f16[8192]{0} multiply(reduce_max.7.3, broadcast.4.1)\n"
        "  extra = f16[8192]{0} negate(reduce_max.7.3)\n"
        "  ROOT used_extra = f16[8192]{0} add(standard, extra)"}});
  const std::string different_multiplier = absl::StrReplaceAll(
      kFp16RmsQuant, {{"constant.1.1 = f16[] constant(0.0078735)",
                       "constant.1.1 = f16[] constant(0.125)"}});
  const std::string transposed = absl::StrReplaceAll(
      kFp16RmsQuant, {{"[8192,4096]{1,0}", "[8192,4096]{0,1}"}});
  const std::string dynamic =
      absl::StrReplaceAll(kFp16RmsQuant, {{"[8192", "[<=8192"}});
  for (const auto* hlo : {&distinct_x, &distinct_weight, &different_epsilon,
                          &extra_scale_reader, &side_effect, &extra_max_reader,
                          &different_multiplier, &transposed, &dynamic}) {
    SCOPED_TRACE(hlo->c_str());
    ASSERT_NE(*hlo, kFp16RmsQuant);
    EXPECT_THAT(ParseAndRewrite(*hlo, Config(), false), IsOk());
  }
}

TEST_F(TritonRowQuantizationRewriterTest, RejectsDifferentRmsDagSharing) {
  const std::string hlo = absl::StrReplaceAll(
      kBf16RmsQuant,
      {{"  square.8 = f32[8192,4096]{1,0} multiply(convert.74, convert.74)",
        "  duplicate = f32[8192,4096]{1,0} convert(param_1.37)\n"
        "  square.8 = f32[8192,4096]{1,0} multiply(convert.74, duplicate)"}});
  ASSERT_NE(hlo, kBf16RmsQuant);
  EXPECT_THAT(ParseAndRewrite(hlo, Config(), false), IsOk());
}

TEST_F(TritonRowQuantizationRewriterTest,
       GuardsLowPrecisionRmsTargetAndOptions) {
  auto module = ParseAndReturnVerifiedModule(kFp16RmsQuant, Config());
  ASSERT_THAT(module.status(), IsOk());
  auto device = Gfx936();
  device.set_gpu_compute_capability(stream_executor::GpuComputeCapability(
      stream_executor::RocmComputeCapability{"gfx938"}));
  TritonRowQuantizationRewriter wrong_target(device, &context_);
  EXPECT_THAT(wrong_target.Run(module->get()), IsOkAndHolds(false));
  device = Gfx936();
  device.set_threads_per_warp(32);
  TritonRowQuantizationRewriter wrong_wave(device, &context_);
  EXPECT_THAT(wrong_wave.Run(module->get()), IsOkAndHolds(false));
  TritonRowQuantizationRewriter rewriter(Gfx936(), &context_);
  for (auto set_flag :
       {&DebugOptions::set_xla_enable_fast_math, &DebugOptions::set_xla_gpu_ftz,
        &DebugOptions::set_xla_gpu_enable_fast_min_max,
        &DebugOptions::set_xla_gpu_experimental_enable_tiling_propagation}) {
    DebugOptions options = Config().debug_options();
    (options.*set_flag)(true);
    (*module)->mutable_config().set_debug_options(options);
    EXPECT_THAT(RewriteAndVerify(module->get(), false), IsOk());
  }
  (*module)->mutable_config().set_debug_options(Config().debug_options());
  auto* root = (*module)->entry_computation()->root_instruction();
  ASSERT_THAT(root->mutable_operand(0)->AddControlDependencyTo(
                  root->mutable_operand(1)),
              IsOk());
  ASSERT_THAT(verifier().Run(module->get()).status(), IsOk());
  EXPECT_THAT(RewriteAndVerify(module->get(), false), IsOk());
  auto aliased = ParseAndReturnVerifiedModule(
      absl::StrReplaceAll(kFp16RmsQuant,
                          {{"  scale = f16[8192]",
                            "  alias_input = f16[8192,1]{1,0} "
                            "parameter(2)\n  scale = f16[8192]"}}),
      Config());
  ASSERT_THAT(aliased.status(), IsOk());
  ASSERT_THAT((*aliased)->input_output_alias_config().SetUpAlias({1}, 2, {}),
              IsOk());
  ASSERT_THAT(verifier().Run(aliased->get()).status(), IsOk());
  EXPECT_THAT(rewriter.Run(aliased->get()), IsOkAndHolds(false));
}

constexpr absl::string_view kRowAbsmaxF32 = R"(
HloModule absmax_tail
region_0.1 {
  reduce_max.4 = f32[] parameter(1)
  reduce_max.3 = f32[] parameter(0)
  ROOT reduce_max.5.0 = f32[] maximum(reduce_max.3, reduce_max.4)
}
fused_reduce {
  param_0.12 = f32[128,128]{1,0} parameter(0)
  abs.0.1 = f32[128,128]{1,0} abs(param_0.12)
  bitcast.1.1 = f32[64,256]{1,0} bitcast(abs.0.1)
  constant_7_1 = f32[] constant(-inf)
  ROOT reduce_max.7.1 = f32[64]{0} reduce(bitcast.1.1, constant_7_1), dimensions={1}, to_apply=region_0.1
}
fused_convert {
  constant_2_1 = f32[] constant(-127)
  broadcast.4.3 = f32[128,128]{1,0} broadcast(constant_2_1), dimensions={}
  param_0.14 = f32[128,128]{1,0} parameter(0)
  param_1.16 = f32[64]{0} parameter(1)
  div.10.3 = f32[64,256]{1,0} broadcast(param_1.16), dimensions={0}
  bitcast.2.3 = f32[128,128]{1,0} bitcast(div.10.3)
  div.0.3 = f32[128,128]{1,0} divide(param_0.14, bitcast.2.3)
  round.2.1 = f32[128,128]{1,0} round-nearest-even(div.0.3)
  constant_1_1 = f32[] constant(127)
  broadcast.6.3 = f32[128,128]{1,0} broadcast(constant_1_1), dimensions={}
  clamp.1.3 = f32[128,128]{1,0} clamp(broadcast.4.3, round.2.1, broadcast.6.3)
  ROOT convert_element_type.4.1 = s8[128,128]{1,0} convert(clamp.1.3)
}
fused_multiply {
  param_0.11 = f32[64]{0} parameter(0)
  constant_10 = f32[] constant(0.00787401572)
  broadcast.1.1 = f32[64]{0} broadcast(constant_10), dimensions={}
  ROOT multiply.1.1 = f32[64]{0} multiply(param_0.11, broadcast.1.1)
}
ENTRY main {
  values = f32[128,128]{1,0} parameter(0)
  input_reduce_fusion = f32[64]{0} fusion(values), kind=kInput, calls=fused_reduce
  loop_multiply_fusion = f32[64]{0} fusion(input_reduce_fusion), kind=kLoop, calls=fused_multiply
  loop_convert_fusion = s8[128,128]{1,0} fusion(values, loop_multiply_fusion), kind=kLoop, calls=fused_convert
  bitcast.3.0 = s8[64,256]{1,0} bitcast(loop_convert_fusion)
  bitcast.4.0 = f32[64,1]{1,0} bitcast(loop_multiply_fusion)
  ROOT tuple.1.0 = (s8[64,256]{1,0}, f32[64,1]{1,0}) tuple(bitcast.3.0, bitcast.4.0)
}
)";

constexpr absl::string_view kRowAbsmaxBF16 = R"(
HloModule absmax_tail
region_0.1.clone {
  reduce_max.1 = f32[] parameter(1)
  reduce_max.0 = f32[] parameter(0)
  ROOT reduce_max.2.0 = f32[] maximum(reduce_max.0, reduce_max.1)
}
fused_reduce {
  param_0.44 = bf16[128,128]{1,0} parameter(0)
  convert.17.14 = f32[128,128]{1,0} convert(param_0.44)
  abs.0.5 = f32[128,128]{1,0} abs(convert.17.14)
  convert.4.3 = bf16[128,128]{1,0} convert(abs.0.5)
  bitcast.1.3 = bf16[64,256]{1,0} bitcast(convert.4.3)
  convert.5.3 = f32[64,256]{1,0} convert(bitcast.1.3)
  constant_7_1 = bf16[] constant(-inf)
  convert.6.1 = f32[] convert(constant_7_1)
  ROOT reduce_max.7.1 = f32[64]{0} reduce(convert.5.3, convert.6.1), dimensions={1}, to_apply=region_0.1.clone
}
fused_convert {
  constant_2_2 = bf16[] constant(-127)
  convert.26.1 = f32[] convert(constant_2_2)
  broadcast.9.5 = f32[128,128]{1,0} broadcast(convert.26.1), dimensions={}
  param_0.37 = bf16[128,128]{1,0} parameter(0)
  convert.17.12 = f32[128,128]{1,0} convert(param_0.37)
  param_1.27 = bf16[64]{0} parameter(1)
  div.10.1 = bf16[64,256]{1,0} broadcast(param_1.27), dimensions={0}
  bitcast.2.5 = bf16[128,128]{1,0} bitcast(div.10.1)
  convert.18.5 = f32[128,128]{1,0} convert(bitcast.2.5)
  div.0.9 = f32[128,128]{1,0} divide(convert.17.12, convert.18.5)
  round.2.7 = f32[128,128]{1,0} round-nearest-even(div.0.9)
  constant_1_2 = bf16[] constant(127)
  convert.28.1 = f32[] convert(constant_1_2)
  broadcast.13.5 = f32[128,128]{1,0} broadcast(convert.28.1), dimensions={}
  clamp.1.5 = f32[128,128]{1,0} clamp(broadcast.9.5, round.2.7, broadcast.13.5)
  convert.25.3 = bf16[128,128]{1,0} convert(clamp.1.5)
  ROOT convert_element_type.4.1 = s8[128,128]{1,0} convert(convert.25.3)
}
fused_convert.1 {
  param_0.41 = f32[64]{0} parameter(0)
  constant_18 = bf16[] constant(0.007874)
  convert.27.1 = f32[] convert(constant_18)
  broadcast.11.3 = f32[64]{0} broadcast(convert.27.1), dimensions={}
  multiply.1.3 = f32[64]{0} multiply(param_0.41, broadcast.11.3)
  ROOT convert.16.1 = bf16[64]{0} convert(multiply.1.3)
}
ENTRY main {
  values = bf16[128,128]{1,0} parameter(0)
  input_reduce_fusion = f32[64]{0} fusion(values), kind=kInput, calls=fused_reduce
  loop_convert_fusion.1 = bf16[64]{0} fusion(input_reduce_fusion), kind=kLoop, calls=fused_convert.1
  loop_convert_fusion = s8[128,128]{1,0} fusion(values, loop_convert_fusion.1), kind=kLoop, calls=fused_convert
  bitcast.3.0 = s8[64,256]{1,0} bitcast(loop_convert_fusion)
  bitcast.4.0 = bf16[64,1]{1,0} bitcast(loop_convert_fusion.1)
  ROOT tuple.1.0 = (s8[64,256]{1,0}, bf16[64,1]{1,0}) tuple(bitcast.3.0, bitcast.4.0)
}
)";

TEST_F(TritonRowQuantizationRewriterTest, FusesRowAbsmaxTailWithoutFlags) {
  const std::string fp16 = absl::StrReplaceAll(kRowAbsmaxF32, {{"f32", "f16"}});
  const std::string reshape = absl::StrReplaceAll(
      kRowAbsmaxF32, {{"bitcast(abs.0.1)", "reshape(abs.0.1)"}});
  ASSERT_NE(reshape, kRowAbsmaxF32);
  for (absl::string_view hlo :
       {kRowAbsmaxF32, kRowAbsmaxBF16, absl::string_view(fp16),
        absl::string_view(reshape)}) {
    SCOPED_TRACE(hlo);
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndRewrite(hlo, Config(), true));
    const auto* root = module->entry_computation()->root_instruction();
    const auto* q = root->operand(0);
    while (q->opcode() == HloOpcode::kBitcast) {
      q = q->operand(0);
    }
    ASSERT_EQ(q->opcode(), HloOpcode::kGetTupleElement);
    const auto* fusion = q->operand(0);
    ASSERT_TRUE(fusion->IsCustomFusion());
    auto backend = fusion->backend_config<GpuBackendConfig>();
    ASSERT_THAT(backend.status(), IsOk());
    EXPECT_TRUE(backend->fusion_backend_config().allow_gfx936_triton_mof());
    const auto* quotient =
        fusion->fused_expression_root()->operand(0)->operand(0);
    if (hlo == kRowAbsmaxBF16) {
      quotient = quotient->operand(0)->operand(1)->operand(0);
      ASSERT_EQ(quotient->opcode(), HloOpcode::kConvert);
      EXPECT_EQ(quotient->shape().element_type(), F32);
      const auto* product = quotient->operand(0);
      ASSERT_EQ(product->opcode(), HloOpcode::kMultiply);
      EXPECT_EQ(product->shape().element_type(), F64);
      ASSERT_EQ(product->operand(1)->opcode(), HloOpcode::kBroadcast);
      const auto* reciprocal = product->operand(1)->operand(0);
      ASSERT_EQ(reciprocal->opcode(), HloOpcode::kDivide);
      EXPECT_EQ(reciprocal->shape().dimensions().size(), 1);
      EXPECT_EQ(reciprocal->operand(1)->operand(0)->shape().element_type(),
                BF16);
    } else {
      EXPECT_EQ(quotient->operand(1)->operand(0)->opcode(), HloOpcode::kDivide);
    }
    const auto* scale = root->operand(1)->operand(0);
    if (hlo == kRowAbsmaxBF16) {
      ASSERT_TRUE(scale->IsLoopFusion());
      EXPECT_EQ(scale->fused_expression_root()->opcode(), HloOpcode::kConvert);
      EXPECT_EQ(scale->operand(0)->shape().element_type(), F32);
      scale = scale->operand(0);
    }
    ASSERT_EQ(scale->opcode(), HloOpcode::kGetTupleElement);
    EXPECT_EQ(scale->operand(0), fusion);
    EXPECT_THAT(RewriteAndVerify(module.get(), false), IsOk());
  }
}

TEST_F(TritonRowQuantizationRewriterTest, RejectsUnsafeRowAbsmaxTails) {
  for (const auto& hlo :
       {absl::StrReplaceAll(
            kRowAbsmaxF32,
            {{"  ROOT tuple.1.0",
              "  extra = f32[64]{0} negate(loop_multiply_fusion)\n"
              "  ROOT tuple.1.0"}}),
        absl::StrReplaceAll(kRowAbsmaxF32,
                            {{"[64,256]{1,0} bitcast(abs.0.1)",
                              "[64,256]{0,1} reshape(abs.0.1)"}}),
        absl::StrReplaceAll(kRowAbsmaxF32,
                            {{"maximum(reduce_max.3, reduce_max.4)",
                              "add(reduce_max.3, reduce_max.4)"}}),
        absl::StrReplaceAll(kRowAbsmaxF32, {{"0.00787401572", "0.125"}})}) {
    ASSERT_NE(hlo, kRowAbsmaxF32);
    EXPECT_THAT(ParseAndRewrite(hlo, Config(), false), IsOk());
  }
}

TEST_F(TritonRowQuantizationRewriterTest,
       FusesRmsWithCustomPositiveEpsilonAndPreservesLiteral) {
  const std::string fp32_custom_eps =
      absl::StrReplaceAll(kRmsScale, {{"constant(1e-6)", "constant(1e-5)"}});
  ASSERT_NE(fp32_custom_eps, kRmsScale);
  {
    TF_ASSERT_OK_AND_ASSIGN(auto module,
                            ParseAndRewrite(fp32_custom_eps, Config(), true));
    bool saw_1e5 = false;
    for (const HloComputation* comp : module->computations()) {
      for (const HloInstruction* inst : comp->instructions()) {
        if (inst->opcode() == HloOpcode::kConstant &&
            inst->shape().element_type() == F32 &&
            inst->literal().GetFirstElement<float>() == 1e-5f) {
          saw_1e5 = true;
        }
      }
    }
    EXPECT_TRUE(saw_1e5);
  }
  for (absl::string_view bad : {"constant(0)", "constant(-1e-5)"}) {
    const std::string bad_fp32 =
        absl::StrReplaceAll(kRmsScale, {{"constant(1e-6)", bad}});
    EXPECT_THAT(ParseAndRewrite(bad_fp32, Config(), false), IsOk());
  }

  const std::string fp16_custom_eps = absl::StrReplaceAll(
      kFp16RmsQuant, {{"constant(1.0133e-06)", "constant(1e-5)"}});
  ASSERT_NE(fp16_custom_eps, kFp16RmsQuant);
  {
    TF_ASSERT_OK_AND_ASSIGN(auto module,
                            ParseAndRewrite(fp16_custom_eps, Config(), true));
    const auto* root = module->entry_computation()->root_instruction();
    const auto* quant_gte = root->operand(0);
    ASSERT_EQ(quant_gte->opcode(), HloOpcode::kGetTupleElement);
    const auto* fusion = quant_gte->operand(0);
    ASSERT_TRUE(fusion->IsCustomFusion());
    bool saw_eps = false;
    for (const HloInstruction* inst : fusion->fused_instructions()) {
      if (inst->opcode() == HloOpcode::kConstant &&
          inst->shape().element_type() == F16 &&
          static_cast<float>(inst->literal().GetFirstElement<Eigen::half>()) ==
              static_cast<float>(Eigen::half(1e-5f))) {
        saw_eps = true;
      }
    }
    EXPECT_TRUE(saw_eps);
  }
  const std::string fp16_zero_eps = absl::StrReplaceAll(
      kFp16RmsQuant, {{"constant(1.0133e-06)", "constant(0)"}});
  EXPECT_THAT(ParseAndRewrite(fp16_zero_eps, Config(), false), IsOk());
}

TEST_F(TritonRowQuantizationRewriterTest,
       FusesCommutativeOperandsAndMultiOutputRootTuples) {
  const std::string absmax_multi = absl::StrReplaceAll(
      kRowAbsmaxF32,
      {{"maximum(reduce_max.3, reduce_max.4)",
        "maximum(reduce_max.4, reduce_max.3)"},
       {"multiply(param_0.11, broadcast.1.1)",
        "multiply(broadcast.1.1, param_0.11)"},
       {"values = f32[128,128]{1,0} parameter(0)",
        "values = f32[128,128]{1,0} parameter(0)\n"
        "  extra_in = f32[128,128]{1,0} parameter(1)"},
       {"ROOT tuple.1.0 = (s8[64,256]{1,0}, f32[64,1]{1,0}) "
        "tuple(bitcast.3.0, bitcast.4.0)",
        "extra_out = f32[128,128]{1,0} negate(extra_in)\n"
        "  ROOT tuple.1.0 = (f32[128,128]{1,0}, s8[64,256]{1,0}, "
        "f32[64,1]{1,0}) tuple(extra_out, bitcast.3.0, bitcast.4.0)"}});
  ASSERT_NE(absmax_multi, kRowAbsmaxF32);
  {
    TF_ASSERT_OK_AND_ASSIGN(auto module,
                            ParseAndRewrite(absmax_multi, Config(), true));
    const auto* root = module->entry_computation()->root_instruction();
    ASSERT_EQ(root->opcode(), HloOpcode::kTuple);
    ASSERT_EQ(root->operand_count(), 3);
    EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kNegate);
    const auto* q = root->operand(1);
    while (q->opcode() == HloOpcode::kBitcast) {
      q = q->operand(0);
    }
    ASSERT_EQ(q->opcode(), HloOpcode::kGetTupleElement);
    const auto* fusion = q->operand(0);
    ASSERT_TRUE(fusion->IsCustomFusion());
    const auto* scale = root->operand(2);
    while (scale->opcode() == HloOpcode::kBitcast) {
      scale = scale->operand(0);
    }
    ASSERT_EQ(scale->opcode(), HloOpcode::kGetTupleElement);
    EXPECT_EQ(scale->operand(0), fusion);
    EXPECT_THAT(RewriteAndVerify(module.get(), false), IsOk());
  }

  const std::string rms_multi = absl::StrReplaceAll(
      kFp16RmsQuant,
      {{"add(reduce_sum.3, reduce_sum.4)", "add(reduce_sum.4, reduce_sum.3)"},
       {"add(convert_element_type.34, broadcast.36)",
        "add(broadcast.36, convert_element_type.34)"},
       {"add(convert_element_type.42, broadcast.44)",
        "add(broadcast.44, convert_element_type.42)"},
       {"ROOT tuple.1.0 = (s8[8192,4096]{1,0}, f16[8192,1]{1,0}) "
        "tuple(quant, public_scale)",
        "extra_out = f16[8192,4096]{1,0} negate(input)\n"
        "  ROOT tuple.1.0 = (f16[8192,4096]{1,0}, f16[8192,1]{1,0}, "
        "s8[8192,4096]{1,0}) tuple(extra_out, public_scale, quant)"}});
  ASSERT_NE(rms_multi, kFp16RmsQuant);
  {
    TF_ASSERT_OK_AND_ASSIGN(auto module,
                            ParseAndRewrite(rms_multi, Config(), true));
    const auto* root = module->entry_computation()->root_instruction();
    ASSERT_EQ(root->opcode(), HloOpcode::kTuple);
    ASSERT_EQ(root->operand_count(), 3);
    EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kNegate);
    const auto* scale = root->operand(1);
    while (scale->opcode() == HloOpcode::kBitcast) {
      scale = scale->operand(0);
    }
    ASSERT_EQ(scale->opcode(), HloOpcode::kGetTupleElement);
    const auto* quant = root->operand(2);
    ASSERT_EQ(quant->opcode(), HloOpcode::kGetTupleElement);
    EXPECT_EQ(scale->operand(0), quant->operand(0));
    EXPECT_TRUE(quant->operand(0)->IsCustomFusion());
    EXPECT_THAT(RewriteAndVerify(module.get(), false), IsOk());
  }
}

TEST_F(TritonRowQuantizationRewriterTest,
       PacksUnhoistedWideFp16DequantizationFor4096And6144) {
  constexpr absl::string_view kFoldedUnhoistedFp16 = R"(
HloModule folded_unhoisted_fp16
dequantize {
  values = f16[4096,COLS]{1,0} parameter(0)
  scale = f16[4096]{0} parameter(1)
  row_scale = f16[4096,COLS]{1,0} broadcast(scale), dimensions={0}
  quotient = f16[4096,COLS]{1,0} divide(values, row_scale)
  rounded = f16[4096,COLS]{1,0} round-nearest-even(quotient)
  lo = f16[] constant(-127)
  hi = f16[] constant(127)
  lower = f16[4096,COLS]{1,0} broadcast(lo), dimensions={}
  upper = f16[4096,COLS]{1,0} broadcast(hi), dimensions={}
  clamped = f16[4096,COLS]{1,0} clamp(lower, rounded, upper)
  zero = f16[] constant(0)
  zeros = f16[4096,COLS]{1,0} broadcast(zero), dimensions={}
  mag = f16[4096,COLS]{1,0} abs(clamped)
  nonzero = pred[4096,COLS]{1,0} compare(mag, zeros), direction=GT
  normalized = f16[4096,COLS]{1,0} select(nonzero, clamped, zeros)
  ROOT result = f16[4096,COLS]{1,0} multiply(normalized, row_scale)
}
ENTRY main {
  values = f16[4096,COLS]{1,0} parameter(0)
  scale = f16[4096]{0} parameter(1)
  ROOT result = f16[4096,COLS]{1,0} fusion(values, scale), kind=kLoop, calls=dequantize
}
)";
  se::DeviceDescription gfx938 = Gfx936();
  gfx938.set_gpu_compute_capability(
      se::GpuComputeCapability(se::RocmComputeCapability{"gfx938"}));
  for (absl::string_view cols : {"4096", "6144"}) {
    SCOPED_TRACE(cols);
    const std::string hlo =
        absl::StrReplaceAll(kFoldedUnhoistedFp16, {{"COLS", cols}});
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndRewrite(hlo, Config(), true));
    const auto* fusion = module->entry_computation()->root_instruction();
    ASSERT_TRUE(fusion->IsCustomFusion());
    ASSERT_EQ(fusion->operand_count(), 2);
    EXPECT_EQ(fusion->operand(1)->opcode(), HloOpcode::kBitcast);
    EXPECT_EQ(fusion->operand(1)->shape().element_type(), U32);
    EXPECT_THAT(fusion->operand(1)->shape().dimensions(),
                ::testing::ElementsAre(2048));
    EXPECT_THAT(RewriteAndVerify(module.get(), false), IsOk());

    TF_ASSERT_OK_AND_ASSIGN(auto m938,
                            ParseAndReturnVerifiedModule(hlo, Config()));
    EXPECT_THAT(TritonRowQuantizationRewriter(gfx938, &context_).Run(m938.get()),
                IsOkAndHolds(false));
  }
}

TEST_F(TritonRowQuantizationRewriterTest,
       FusesGeneralizedRmsShapesAcrossDtypes) {
  for (const auto& [rows, width, inv_width, orig_tile] : {
           std::tuple<absl::string_view, absl::string_view, absl::string_view,
                      absl::string_view>{"4096", "4096", "0.000244140625",
                                         "16"},
           {"8192", "4096", "0.000244140625", "2"},
           {"8192", "3584", "0.000279017857", "16"},
       }) {
    const std::string hlo = absl::StrReplaceAll(
        kRmsScale,
        {{"[8192,4096]", absl::StrCat("[", rows, ",", width, "]")},
         {"[8192]", absl::StrCat("[", rows, "]")},
         {"[4096]", absl::StrCat("[", width, "]")},
         {"0.000244140625", inv_width},
         {"\"sizes\":[\"16\",\"4096\"]",
          absl::StrCat("\"sizes\":[\"", orig_tile, "\",\"", width, "\"]")},
         {"\"sizes\":[\"16\"]",
          absl::StrCat("\"sizes\":[\"", orig_tile, "\"]")}});
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndRewrite(hlo, Config(), true));
    const auto* quant =
        module->entry_computation()->root_instruction()->operand(0);
    auto backend = quant->backend_config<GpuBackendConfig>();
    ASSERT_THAT(backend.status(), IsOk());
    EXPECT_EQ(backend->fusion_backend_config()
                  .block_level_fusion_config()
                  .output_tiles(0)
                  .sizes(0),
              2);
    EXPECT_TRUE(
        backend->fusion_backend_config().has_fp32_rms_quantization_scale_operand());
    EXPECT_THAT(RewriteAndVerify(module.get(), false), IsOk());
  }
  {
    const std::string fp32_5120 = absl::StrReplaceAll(
        kRmsScale,
        {{"4096", "5120"},
         {"0.000244140625", "0.0001953125"},
         {"\"sizes\":[\"16\",\"4096\"]", "\"sizes\":[\"8\",\"5120\"]"},
         {"\"sizes\":[\"16\"]", "\"sizes\":[\"8\"]"}});
    EXPECT_THAT(ParseAndRewrite(fp32_5120, Config(), false), IsOk());
  }
  {
    const std::string fp32_odd_rows = absl::StrReplaceAll(
        kRmsScale, {{"[8192,4096]", "[1025,4096]"}, {"[8192]", "[1025]"}});
    EXPECT_THAT(ParseAndRewrite(fp32_odd_rows, Config(), false), IsOk());
  }

  struct ShapeCase {
    absl::string_view rows;
    absl::string_view width;
    absl::string_view inv_width;
    absl::string_view orig_tile;
  };
  for (const ShapeCase& c : {
           ShapeCase{"1024", "4096", "0.000244140625", "16"},
           ShapeCase{"4096", "4096", "0.000244140625", "16"},
           ShapeCase{"8192", "2048", "0.00048828125", "32"},
           ShapeCase{"8192", "3584", "0.000279017857", "16"},
       }) {
    SCOPED_TRACE(c.width);
    const std::string hlo = absl::StrReplaceAll(
        kFp16RmsQuant,
        {{"[8192,4096]", absl::StrCat("[", c.rows, ",", c.width, "]")},
         {"[8192,1]", absl::StrCat("[", c.rows, ",1]")},
         {"[8192]", absl::StrCat("[", c.rows, "]")},
         {"[4096]", absl::StrCat("[", c.width, "]")},
         {"0.000244140625", c.inv_width},
         {"\"sizes\":[\"16\",\"4096\"]",
          absl::StrCat("\"sizes\":[\"", c.orig_tile, "\",\"", c.width, "\"]")},
         {"\"sizes\":[\"16\"]",
          absl::StrCat("\"sizes\":[\"", c.orig_tile, "\"]")}});
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndRewrite(hlo, Config(), true));
    const auto* q_gte =
        module->entry_computation()->root_instruction()->operand(0);
    ASSERT_EQ(q_gte->opcode(), HloOpcode::kGetTupleElement);
    const auto* fusion = q_gte->operand(0);
    ASSERT_TRUE(fusion->IsCustomFusion());
    auto backend = fusion->backend_config<GpuBackendConfig>();
    ASSERT_THAT(backend.status(), IsOk());
    EXPECT_TRUE(backend->fusion_backend_config().allow_gfx936_triton_mof());
    EXPECT_EQ(backend->fusion_backend_config()
                  .block_level_fusion_config()
                  .output_tiles(0)
                  .sizes(0),
              2);
    EXPECT_THAT(RewriteAndVerify(module.get(), false), IsOk());
  }
  {
    const std::string fp16_8192 = absl::StrReplaceAll(
        kFp16RmsQuant,
        {{"[8192,4096]", "[8192,8192]"},
         {"[4096]", "[8192]"},
         {"0.000244140625", "0.0001220703125"},
         {"\"sizes\":[\"16\",\"4096\"]", "\"sizes\":[\"8\",\"8192\"]"},
         {"\"sizes\":[\"16\"]", "\"sizes\":[\"8\"]"}});
    EXPECT_THAT(ParseAndRewrite(fp16_8192, Config(), false), IsOk());
  }

  {
    const std::string bf16_4096 = absl::StrReplaceAll(
        kBf16RmsQuant,
        {{"[8192,4096]", "[4096,4096]"},
         {"[8192,1]", "[4096,1]"},
         {"[8192]", "[4096]"},
         {"constant.41 = bf16[] constant(1e-06)\n"
          "  broadcast.32 = bf16[4096]{0} broadcast(constant.41), dimensions={}\n"
          "  convert.73 = f32[4096]{0} convert(broadcast.32)",
          "constant.41 = f32[] constant(1e-06)\n"
          "  convert.73 = f32[4096]{0} broadcast(constant.41), dimensions={}"},
         {"constant.55 = bf16[] constant(1e-06)\n"
          "  broadcast.40 = bf16[4096]{0} broadcast(constant.55), dimensions={}\n"
          "  convert.81 = f32[4096]{0} convert(broadcast.40)",
          "constant.55 = f32[] constant(1e-06)\n"
          "  convert.81 = f32[4096]{0} broadcast(constant.55), dimensions={}"}});
    TF_ASSERT_OK_AND_ASSIGN(auto module,
                            ParseAndRewrite(bf16_4096, Config(), true));
    const auto* q_gte =
        module->entry_computation()->root_instruction()->operand(0);
    ASSERT_EQ(q_gte->opcode(), HloOpcode::kGetTupleElement);
    EXPECT_TRUE(q_gte->operand(0)->IsCustomFusion());
    EXPECT_THAT(RewriteAndVerify(module.get(), false), IsOk());
  }
  {
    const std::string bf16_pure_f32 = R"(
region_0.1 {
  reduce_sum.3 = f32[] parameter(0)
  reduce_sum.4 = f32[] parameter(1)
  ROOT reduce_sum.5.0 = f32[] add(reduce_sum.3, reduce_sum.4)
}

region_1.2 {
  reduce_max.3 = f32[] parameter(0)
  reduce_max.4 = f32[] parameter(1)
  ROOT reduce_max.5.0 = f32[] maximum(reduce_max.3, reduce_max.4)
}

fused_q {
  constant_11 = f32[] constant(-127)
  max_bcast = f32[8192,3584]{1,0} broadcast(constant_11), dimensions={}
  param_1 = bf16[8192,3584]{1,0} parameter(1)
  conv_x = f32[8192,3584]{1,0} convert(param_1)
  sq = f32[8192,3584]{1,0} multiply(conv_x, conv_x)
  c0 = f32[] constant(0)
  rsum = f32[8192]{0} reduce(sq, c0), dimensions={1}, to_apply=region_0.1
  cinv = f32[] constant(0.000279017857)
  binv = f32[8192]{0} broadcast(cinv), dimensions={}
  mean = f32[8192]{0} multiply(rsum, binv)
  ceps = f32[] constant(1e-06)
  beps = f32[8192]{0} broadcast(ceps), dimensions={}
  add_eps = f32[8192]{0} add(mean, beps)
  rsq = f32[8192]{0} rsqrt(add_eps)
  brsq = f32[8192,3584]{1,0} broadcast(rsq), dimensions={0}
  normed = f32[8192,3584]{1,0} multiply(conv_x, brsq)
  param_2 = bf16[3584]{0} parameter(2)
  conv_w = f32[3584]{0} convert(param_2)
  bw = f32[8192,3584]{1,0} broadcast(conv_w), dimensions={1}
  scaled = f32[8192,3584]{1,0} multiply(normed, bw)
  param_0 = f32[8192]{0} parameter(0)
  bscale = f32[8192,3584]{1,0} broadcast(param_0), dimensions={0}
  div = f32[8192,3584]{1,0} divide(scaled, bscale)
  rnd = f32[8192,3584]{1,0} round-nearest-even(div)
  constant_10 = f32[] constant(127)
  min_bcast = f32[8192,3584]{1,0} broadcast(constant_10), dimensions={}
  clamped = f32[8192,3584]{1,0} clamp(max_bcast, rnd, min_bcast)
  bf16_q = bf16[8192,3584]{1,0} convert(clamped)
  ROOT out_q = s8[8192,3584]{1,0} convert(bf16_q)
}

fused_s {
  param_1 = bf16[8192,3584]{1,0} parameter(1)
  conv_x = f32[8192,3584]{1,0} convert(param_1)
  sq = f32[8192,3584]{1,0} multiply(conv_x, conv_x)
  c0 = f32[] constant(0)
  rsum = f32[8192]{0} reduce(sq, c0), dimensions={1}, to_apply=region_0.1
  cinv = f32[] constant(0.000279017857)
  binv = f32[8192]{0} broadcast(cinv), dimensions={}
  mean = f32[8192]{0} multiply(rsum, binv)
  ceps = f32[] constant(1e-06)
  beps = f32[8192]{0} broadcast(ceps), dimensions={}
  add_eps = f32[8192]{0} add(mean, beps)
  rsq = f32[8192]{0} rsqrt(add_eps)
  brsq = f32[8192,3584]{1,0} broadcast(rsq), dimensions={0}
  normed = f32[8192,3584]{1,0} multiply(conv_x, brsq)
  param_0 = bf16[3584]{0} parameter(0)
  conv_w = f32[3584]{0} convert(param_0)
  bw = f32[8192,3584]{1,0} broadcast(conv_w), dimensions={1}
  scaled = f32[8192,3584]{1,0} multiply(normed, bw)
  abs_v = f32[8192,3584]{1,0} abs(scaled)
  cinf = f32[] constant(-inf)
  rmax = f32[8192]{0} reduce(abs_v, cinf), dimensions={1}, to_apply=region_1.2
  cfac = f32[] constant(0.00787353516)
  bfac = f32[8192]{0} broadcast(cfac), dimensions={}
  ROOT out_s = f32[8192]{0} multiply(rmax, bfac)
}

ENTRY main {
  w = bf16[3584]{0} parameter(1)
  x = bf16[8192,3584]{1,0} parameter(0)
  scale = f32[8192]{0} fusion(w, x), kind=kCustom, calls=fused_s, backend_config={"fusion_backend_config":{"kind":"__triton","block_level_fusion_config":{"num_warps":"8","output_tiles":[{"sizes":["16"]}],"num_ctas":1,"num_stages":1}}}
  scale_bf16 = bf16[8192]{0} convert(scale)
  public_scale = bf16[8192,1]{1,0} bitcast(scale_bf16)
  quant = s8[8192,3584]{1,0} fusion(scale, x, w), kind=kCustom, calls=fused_q, backend_config={"fusion_backend_config":{"kind":"__triton","block_level_fusion_config":{"num_warps":"8","output_tiles":[{"sizes":["16","3584"]}],"num_ctas":1,"num_stages":1}}}
  ROOT tuple.1 = (s8[8192,3584]{1,0}, bf16[8192,1]{1,0}) tuple(quant, public_scale)
}
)";
    TF_ASSERT_OK_AND_ASSIGN(auto module,
                            ParseAndRewrite(bf16_pure_f32, Config(), true));
    const HloInstruction* fusion =
        module->entry_computation()->root_instruction()->operand(0);
    ASSERT_TRUE(fusion->IsCustomFusion());
    auto backend = fusion->backend_config<GpuBackendConfig>();
    ASSERT_THAT(backend.status(), IsOk());
    EXPECT_FALSE(backend->fusion_backend_config().allow_gfx936_triton_mof());
    EXPECT_TRUE(backend->fusion_backend_config().lower_bounded_f16_to_s8());
    EXPECT_EQ(backend->fusion_backend_config()
                  .block_level_fusion_config()
                  .output_tiles(0)
                  .sizes(0),
              16);
    EXPECT_THAT(RewriteAndVerify(module.get(), false), IsOk());
  }
}

}  // namespace
}  // namespace xla::gpu
