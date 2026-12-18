// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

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

// RUN: emitters_opt %s -stablehlo-lower-to-arith='lower-bounded-f32-to-s8=true' | FileCheck %s --check-prefixes=DIRECT,FALLBACK
// RUN: emitters_opt %s -stablehlo-lower-to-arith | FileCheck %s --check-prefixes=GENERIC,FALLBACK

// DIRECT-LABEL: func.func @rounded
// DIRECT: %[[ROUNDED:.*]] = math.roundeven
// DIRECT: arith.maxnumf %[[ROUNDED]], %{{.*}}
// DIRECT: arith.minnumf
// DIRECT: arith.cmpf uno, %[[ROUNDED]], %[[ROUNDED]]
// DIRECT-NOT: arith.cmpf
// DIRECT: arith.fptosi
// DIRECT: return
// GENERIC-LABEL: func.func @rounded
// GENERIC: arith.cmpf ole
func.func @rounded(%x: tensor<8xf32>) -> tensor<8xi8> {
  %rounded = math.roundeven %x : tensor<8xf32>
  %lo = arith.constant dense<-127.0> : tensor<8xf32>
  %hi = arith.constant dense<127.0> : tensor<8xf32>
  %max = stablehlo.maximum %lo, %rounded : tensor<8xf32>
  %min = stablehlo.minimum %max, %hi : tensor<8xf32>
  %q = stablehlo.convert %min : (tensor<8xf32>) -> tensor<8xi8>
  return %q : tensor<8xi8>
}

// FALLBACK-LABEL: func.func @without_rne
// FALLBACK: arith.cmpf ole
func.func @without_rne(%x: tensor<8xf32>) -> tensor<8xi8> {
  %lo = arith.constant dense<-127.0> : tensor<8xf32>
  %hi = arith.constant dense<127.0> : tensor<8xf32>
  %max = stablehlo.maximum %lo, %x : tensor<8xf32>
  %min = stablehlo.minimum %max, %hi : tensor<8xf32>
  %q = stablehlo.convert %min : (tensor<8xf32>) -> tensor<8xi8>
  return %q : tensor<8xi8>
}

// DIRECT-LABEL: func.func @asymmetric_bounds
// DIRECT: %[[ROUNDED:.*]] = math.roundeven
// DIRECT: arith.maxnumf %[[ROUNDED]], %{{.*}}
// DIRECT: arith.minnumf
// DIRECT: arith.cmpf uno, %[[ROUNDED]], %[[ROUNDED]]
// DIRECT-NOT: arith.cmpf
// DIRECT: arith.fptosi
// DIRECT: return
// GENERIC-LABEL: func.func @asymmetric_bounds
// GENERIC: arith.cmpf ole
func.func @asymmetric_bounds(%x: tensor<8xf32>) -> tensor<8xi8> {
  %rounded = math.roundeven %x : tensor<8xf32>
  %lo = arith.constant dense<-128.0> : tensor<8xf32>
  %hi = arith.constant dense<127.0> : tensor<8xf32>
  %max = stablehlo.maximum %lo, %rounded : tensor<8xf32>
  %min = stablehlo.minimum %max, %hi : tensor<8xf32>
  %q = stablehlo.convert %min : (tensor<8xf32>) -> tensor<8xi8>
  return %q : tensor<8xi8>
}

// DIRECT-LABEL: func.func @reversed_clamp_order
// DIRECT: %[[ROUNDED:.*]] = math.roundeven
// DIRECT: arith.maxnumf %[[ROUNDED]], %{{.*}}
// DIRECT: arith.minnumf
// DIRECT: arith.cmpf uno, %[[ROUNDED]], %[[ROUNDED]]
// DIRECT-NOT: arith.cmpf
// DIRECT: arith.fptosi
// DIRECT: return
// GENERIC-LABEL: func.func @reversed_clamp_order
// GENERIC: arith.cmpf ole
func.func @reversed_clamp_order(%x: tensor<8xf32>) -> tensor<8xi8> {
  %rounded = math.roundeven %x : tensor<8xf32>
  %lo = arith.constant dense<-128.0> : tensor<8xf32>
  %hi = arith.constant dense<127.0> : tensor<8xf32>
  %min = stablehlo.minimum %rounded, %hi : tensor<8xf32>
  %max = stablehlo.maximum %lo, %min : tensor<8xf32>
  %q = stablehlo.convert %max : (tensor<8xf32>) -> tensor<8xi8>
  return %q : tensor<8xi8>
}

// FALLBACK-LABEL: func.func @out_of_range_bound
// FALLBACK: arith.cmpf ole
func.func @out_of_range_bound(%x: tensor<8xf32>) -> tensor<8xi8> {
  %rounded = math.roundeven %x : tensor<8xf32>
  %lo = arith.constant dense<-129.0> : tensor<8xf32>
  %hi = arith.constant dense<127.0> : tensor<8xf32>
  %max = stablehlo.maximum %lo, %rounded : tensor<8xf32>
  %min = stablehlo.minimum %max, %hi : tensor<8xf32>
  %q = stablehlo.convert %min : (tensor<8xf32>) -> tensor<8xi8>
  return %q : tensor<8xi8>
}
