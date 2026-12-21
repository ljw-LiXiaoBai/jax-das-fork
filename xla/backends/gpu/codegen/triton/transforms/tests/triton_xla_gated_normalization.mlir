// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Modified by Hygon Information Technology Co., Ltd., 2026.

// Copyright 2026 The OpenXLA Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ==============================================================================
// RUN: xla-opt %s -triton-xla-implement-extern-element-wise="target=rocm" | FileCheck %s
// RUN: env XLA_HCU_ENABLE_GATED_DOT_FUSION=1 xla-opt %s -triton-xla-implement-extern-element-wise="target=rocm" | FileCheck %s --check-prefix=GATE
// RUN: env XLA_HCU_ENABLE_GATED_DOT_FUSION=0 xla-opt %s -triton-xla-implement-extern-element-wise="target=rocm" | FileCheck %s --check-prefix=OFF
// RUN: env XLA_HCU_ENABLE_GATED_DOT_FUSION=1 xla-opt %s -triton-xla-implement-extern-element-wise="target=cuda" | FileCheck %s --check-prefix=CUDA

module {
  llvm.func @__ocml_exp_f32(f32) -> f32

  // CHECK-LABEL: llvm.func @normalize
  // CHECK: llvm.cond_br
  // CHECK-DAG: llvm.call_intrinsic "llvm.amdgcn.rcp.f32"
  // CHECK-DAG: llvm.call_intrinsic "llvm.fma.f32"
  // CHECK-DAG: llvm.fdiv
  // CHECK: llvm.fmul
  // CHECK: llvm.cond_br
  // CHECK-DAG: llvm.call_intrinsic "llvm.amdgcn.rcp.f32"
  // CHECK-DAG: llvm.call_intrinsic "llvm.fma.f32"
  // CHECK-DAG: llvm.fdiv
  // CHECK: llvm.return
  // CUDA-LABEL: llvm.func @normalize
  // CUDA-NOT: llvm.cond_br
  // CUDA-NOT: llvm.amdgcn
  // CUDA: llvm.return
  llvm.func @normalize(%x0: f32, %x1: f32, %x2: f32, %x3: f32) -> f32 {
    %one = llvm.mlir.constant(1.0 : f32) : f32
    %e0 = llvm.call @__ocml_exp_f32(%x0) : (f32) -> f32
    %e1 = llvm.call @__ocml_exp_f32(%x1) : (f32) -> f32
    %e2 = llvm.call @__ocml_exp_f32(%x2) : (f32) -> f32
    %e3 = llvm.call @__ocml_exp_f32(%x3) : (f32) -> f32
    %d0 = llvm.fadd %e0, %one : f32
    %d1 = llvm.fadd %e1, %one : f32
    %d2 = llvm.fadd %e2, %one : f32
    %d3 = llvm.fadd %e3, %one : f32
    %r0 = llvm.fdiv %one, %d0 : f32
    %r1 = llvm.fdiv %one, %d1 : f32
    %r2 = llvm.fdiv %one, %d2 : f32
    %r3 = llvm.fdiv %one, %d3 : f32
    %g0 = llvm.fmul %x0, %r0 : f32
    %g1 = llvm.fmul %x1, %r1 : f32
    %g2 = llvm.fmul %x2, %r2 : f32
    %g3 = llvm.fmul %x3, %r3 : f32
    %a = llvm.fadd %g0, %g1 : f32
    %b = llvm.fadd %g2, %g3 : f32
    %den = llvm.fadd %a, %b : f32
    %q0 = llvm.fdiv %g0, %den : f32
    %q1 = llvm.fdiv %g1, %den : f32
    %q2 = llvm.fdiv %g2, %den : f32
    %q3 = llvm.fdiv %g3, %den : f32
    %p = llvm.fadd %q0, %q1 : f32
    %s = llvm.fadd %q2, %q3 : f32
    %out = llvm.fadd %p, %s : f32
    llvm.return %out : f32
  }

  // CHECK-LABEL: llvm.func @plain
  // CHECK-NOT: llvm.cond_br
  // CHECK-NOT: llvm.amdgcn
  // CHECK: llvm.return
  llvm.func @plain(%x0: f32, %x1: f32, %x2: f32, %x3: f32, %den: f32) -> f32 {
    %q0 = llvm.fdiv %x0, %den : f32
    %q1 = llvm.fdiv %x1, %den : f32
    %q2 = llvm.fdiv %x2, %den : f32
    %q3 = llvm.fdiv %x3, %den : f32
    %p = llvm.fadd %q0, %q1 : f32
    %s = llvm.fadd %q2, %q3 : f32
    %out = llvm.fadd %p, %s : f32
    llvm.return %out : f32
  }

  // GATE-LABEL: llvm.func @pack_high
  // GATE: llvm.call_intrinsic "llvm.amdgcn.perm"
  // GATE: llvm.return
  // OFF-LABEL: llvm.func @pack_high
  // OFF-NOT: llvm.amdgcn
  // OFF: llvm.return
  // CUDA-LABEL: llvm.func @pack_high
  // CUDA-NOT: llvm.amdgcn
  // CUDA: llvm.return
  llvm.func @pack_high(%a: i32, %b: i32) -> vector<2xbf16> {
    %shift = llvm.mlir.constant(16 : i32) : i32
    %zero = llvm.mlir.constant(0 : i32) : i32
    %one = llvm.mlir.constant(1 : i32) : i32
    %x = llvm.lshr %a, %shift : i32
    %y = llvm.lshr %b, %shift : i32
    %u = llvm.trunc %x : i32 to i16
    %v = llvm.trunc %y : i32 to i16
    %lo = llvm.bitcast %u : i16 to bf16
    %hi = llvm.bitcast %v : i16 to bf16
    %init = llvm.mlir.undef : vector<2xbf16>
    %t = llvm.insertelement %lo, %init[%zero : i32] : vector<2xbf16>
    %r = llvm.insertelement %hi, %t[%one : i32] : vector<2xbf16>
    llvm.return %r : vector<2xbf16>
  }

  // GATE-LABEL: llvm.func @keep_mixed
  // GATE-NOT: llvm.amdgcn
  // GATE: llvm.return
  llvm.func @keep_mixed(%a: i32, %b: bf16) -> vector<2xbf16> {
    %shift = llvm.mlir.constant(16 : i32) : i32
    %zero = llvm.mlir.constant(0 : i32) : i32
    %one = llvm.mlir.constant(1 : i32) : i32
    %x = llvm.lshr %a, %shift : i32
    %u = llvm.trunc %x : i32 to i16
    %lo = llvm.bitcast %u : i16 to bf16
    %init = llvm.mlir.undef : vector<2xbf16>
    %t = llvm.insertelement %lo, %init[%zero : i32] : vector<2xbf16>
    %r = llvm.insertelement %b, %t[%one : i32] : vector<2xbf16>
    llvm.return %r : vector<2xbf16>
  }
}
