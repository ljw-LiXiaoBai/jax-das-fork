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

// RUN: emitters_opt %s -stablehlo-lower-to-arith='lower-bounded-f16-to-s8=true' | FileCheck %s --check-prefixes=ON,FALLBACK
// RUN: emitters_opt %s -stablehlo-lower-to-arith | FileCheck %s --check-prefixes=OFF,FALLBACK

// ON-LABEL: func.func @rounded
// ON: %[[ROUND:.*]] = math.roundeven
// ON: arith.maxnumf %[[ROUND]], %{{.*}}
// ON: arith.minnumf
// ON: arith.cmpf uno
// ON: arith.fptosi {{.*}} : tensor<8xf32> to tensor<8xi8>
// OFF-LABEL: func.func @rounded
// OFF: arith.truncf {{.*}} : tensor<8xf32> to tensor<8xbf16>
// OFF: arith.cmpf ole
func.func @rounded(%x: tensor<8xf32>) -> tensor<8xi8> {
  %round = math.roundeven %x : tensor<8xf32>
  %lo = arith.constant dense<-127.0> : tensor<8xbf16>
  %hi = arith.constant dense<127.0> : tensor<8xbf16>
  %lower = stablehlo.convert %lo : (tensor<8xbf16>) -> tensor<8xf32>
  %upper = stablehlo.convert %hi : (tensor<8xbf16>) -> tensor<8xf32>
  %max = stablehlo.maximum %lower, %round : tensor<8xf32>
  %min = stablehlo.minimum %max, %upper : tensor<8xf32>
  %narrow = stablehlo.convert %min : (tensor<8xf32>) -> tensor<8xbf16>
  %q = stablehlo.convert %narrow : (tensor<8xbf16>) -> tensor<8xi8>
  return %q : tensor<8xi8>
}

// FALLBACK-LABEL: func.func @fractional
// FALLBACK: arith.truncf {{.*}} : tensor<8xf32> to tensor<8xbf16>
// FALLBACK: arith.cmpf ole
func.func @fractional(%x: tensor<8xf32>) -> tensor<8xi8> {
  %lo = arith.constant dense<-127.0> : tensor<8xf32>
  %hi = arith.constant dense<127.0> : tensor<8xf32>
  %max = stablehlo.maximum %lo, %x : tensor<8xf32>
  %min = stablehlo.minimum %max, %hi : tensor<8xf32>
  %narrow = stablehlo.convert %min : (tensor<8xf32>) -> tensor<8xbf16>
  %q = stablehlo.convert %narrow : (tensor<8xbf16>) -> tensor<8xi8>
  return %q : tensor<8xi8>
}

// ON-LABEL: func.func @asymmetric_bf16_to_s8
// ON: %[[ROUND:.*]] = math.roundeven
// ON: arith.maxnumf %[[ROUND]], %{{.*}}
// ON: arith.minnumf
// ON: arith.cmpf uno
// ON: arith.fptosi {{.*}} : tensor<8xf32> to tensor<8xi8>
// OFF-LABEL: func.func @asymmetric_bf16_to_s8
// OFF: arith.truncf {{.*}} : tensor<8xf32> to tensor<8xbf16>
// OFF: arith.cmpf ole
func.func @asymmetric_bf16_to_s8(%x: tensor<8xf32>) -> tensor<8xi8> {
  %round = math.roundeven %x : tensor<8xf32>
  %lo = arith.constant dense<-128.0> : tensor<8xbf16>
  %hi = arith.constant dense<127.0> : tensor<8xbf16>
  %lower = stablehlo.convert %lo : (tensor<8xbf16>) -> tensor<8xf32>
  %upper = stablehlo.convert %hi : (tensor<8xbf16>) -> tensor<8xf32>
  %max = stablehlo.maximum %lower, %round : tensor<8xf32>
  %min = stablehlo.minimum %max, %upper : tensor<8xf32>
  %narrow = stablehlo.convert %min : (tensor<8xf32>) -> tensor<8xbf16>
  %q = stablehlo.convert %narrow : (tensor<8xbf16>) -> tensor<8xi8>
  return %q : tensor<8xi8>
}

// ON-LABEL: func.func @reversed_clamp_bf16_to_s8
// ON: %[[ROUND:.*]] = math.roundeven
// ON: arith.maxnumf %[[ROUND]], %{{.*}}
// ON: arith.minnumf
// ON: arith.cmpf uno
// ON: arith.fptosi {{.*}} : tensor<8xf32> to tensor<8xi8>
// OFF-LABEL: func.func @reversed_clamp_bf16_to_s8
// OFF: arith.truncf {{.*}} : tensor<8xf32> to tensor<8xbf16>
// OFF: arith.cmpf ole
func.func @reversed_clamp_bf16_to_s8(%x: tensor<8xf32>) -> tensor<8xi8> {
  %round = math.roundeven %x : tensor<8xf32>
  %lo = arith.constant dense<-128.0> : tensor<8xbf16>
  %hi = arith.constant dense<127.0> : tensor<8xbf16>
  %lower = stablehlo.convert %lo : (tensor<8xbf16>) -> tensor<8xf32>
  %upper = stablehlo.convert %hi : (tensor<8xbf16>) -> tensor<8xf32>
  %min = stablehlo.minimum %round, %upper : tensor<8xf32>
  %max = stablehlo.maximum %lower, %min : tensor<8xf32>
  %narrow = stablehlo.convert %max : (tensor<8xf32>) -> tensor<8xbf16>
  %q = stablehlo.convert %narrow : (tensor<8xbf16>) -> tensor<8xi8>
  return %q : tensor<8xi8>
}

// FALLBACK-LABEL: func.func @out_of_range_bf16_to_s8
// FALLBACK: arith.truncf {{.*}} : tensor<8xf32> to tensor<8xbf16>
// FALLBACK: arith.cmpf ole
func.func @out_of_range_bf16_to_s8(%x: tensor<8xf32>) -> tensor<8xi8> {
  %round = math.roundeven %x : tensor<8xf32>
  %lo = arith.constant dense<-129.0> : tensor<8xf32>
  %hi = arith.constant dense<127.0> : tensor<8xf32>
  %max = stablehlo.maximum %lo, %round : tensor<8xf32>
  %min = stablehlo.minimum %max, %hi : tensor<8xf32>
  %narrow = stablehlo.convert %min : (tensor<8xf32>) -> tensor<8xbf16>
  %q = stablehlo.convert %narrow : (tensor<8xbf16>) -> tensor<8xi8>
  return %q : tensor<8xi8>
}
