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

// ON-LABEL: func.func @bounded_f16_to_s8
// ON: %[[LOW:.*]] = arith.maxnumf %arg0, %{{.*}} : tensor<8xf16>
// ON: %[[CLAMP:.*]] = arith.minnumf %[[LOW]], %{{.*}} : tensor<8xf16>
// ON-NEXT: %[[NAN:.*]] = arith.cmpf uno, %arg0, %arg0 : tensor<8xf16>
// ON-NEXT: %[[FINITE:.*]] = arith.select %[[NAN]], %{{.*}}, %[[CLAMP]]
// ON-NEXT: %[[RESULT:.*]] = arith.fptosi %[[FINITE]] : tensor<8xf16> to tensor<8xi8>
// ON-NEXT: return %[[RESULT]]
// OFF-LABEL: func.func @bounded_f16_to_s8
// OFF: arith.maximumf
// OFF: arith.minimumf
// OFF: arith.cmpf ole
// OFF: arith.cmpf oge
func.func @bounded_f16_to_s8(%input: tensor<8xf16>) -> tensor<8xi8> {
  %lower_scalar = arith.constant dense<-127.0> : tensor<f16>
  %lower = "stablehlo.broadcast_in_dim"(%lower_scalar) <{broadcast_dimensions = array<i64>}> : (tensor<f16>) -> tensor<8xf16>
  %upper = arith.constant dense<127.0> : tensor<8xf16>
  %lo = stablehlo.maximum %lower, %input : tensor<8xf16>
  %clamped = stablehlo.minimum %lo, %upper : tensor<8xf16>
  %converted = stablehlo.convert %clamped : (tensor<8xf16>) -> tensor<8xi8>
  return %converted : tensor<8xi8>
}

// FALLBACK-LABEL: func.func @dynamic_bound
// FALLBACK: arith.maximumf
// FALLBACK: arith.minimumf
// FALLBACK: arith.cmpf ole
// FALLBACK: arith.cmpf oge
func.func @dynamic_bound(%input: tensor<8xf16>, %upper: tensor<8xf16>) -> tensor<8xi8> {
  %lower = arith.constant dense<-127.0> : tensor<8xf16>
  %lo = stablehlo.maximum %lower, %input : tensor<8xf16>
  %clamped = stablehlo.minimum %lo, %upper : tensor<8xf16>
  %converted = stablehlo.convert %clamped : (tensor<8xf16>) -> tensor<8xi8>
  return %converted : tensor<8xi8>
}

// FALLBACK-LABEL: func.func @shared_clamp
// FALLBACK: arith.maximumf
// FALLBACK: arith.minimumf
// FALLBACK: arith.cmpf ole
// FALLBACK: arith.cmpf oge
func.func @shared_clamp(%input: tensor<8xf16>) -> (tensor<8xi8>, tensor<8xf16>) {
  %lower = arith.constant dense<-127.0> : tensor<8xf16>
  %upper = arith.constant dense<127.0> : tensor<8xf16>
  %lo = stablehlo.maximum %lower, %input : tensor<8xf16>
  %clamped = stablehlo.minimum %lo, %upper : tensor<8xf16>
  %converted = stablehlo.convert %clamped : (tensor<8xf16>) -> tensor<8xi8>
  return %converted, %clamped : tensor<8xi8>, tensor<8xf16>
}

// FALLBACK-LABEL: func.func @unsigned_result
// FALLBACK: arith.maximumf
// FALLBACK: arith.minimumf
// FALLBACK: arith.fptoui
// FALLBACK: arith.cmpf oge
func.func @unsigned_result(%input: tensor<8xf16>) -> tensor<8xui8> {
  %lower = arith.constant dense<-127.0> : tensor<8xf16>
  %upper = arith.constant dense<127.0> : tensor<8xf16>
  %lo = stablehlo.maximum %lower, %input : tensor<8xf16>
  %clamped = stablehlo.minimum %lo, %upper : tensor<8xf16>
  %converted = stablehlo.convert %clamped : (tensor<8xf16>) -> tensor<8xui8>
  return %converted : tensor<8xui8>
}

// ON-LABEL: func.func @asymmetric_f16_to_s8
// ON: arith.maxnumf
// ON: arith.minnumf
// ON: arith.cmpf uno
// ON-NOT: arith.cmpf ole
// ON: arith.fptosi {{.*}} : tensor<8xf16> to tensor<8xi8>
// OFF-LABEL: func.func @asymmetric_f16_to_s8
// OFF: arith.cmpf ole
func.func @asymmetric_f16_to_s8(%input: tensor<8xf16>) -> tensor<8xi8> {
  %lower = arith.constant dense<-128.0> : tensor<8xf16>
  %upper = arith.constant dense<127.0> : tensor<8xf16>
  %lo = stablehlo.maximum %lower, %input : tensor<8xf16>
  %clamped = stablehlo.minimum %lo, %upper : tensor<8xf16>
  %converted = stablehlo.convert %clamped : (tensor<8xf16>) -> tensor<8xi8>
  return %converted : tensor<8xi8>
}

// ON-LABEL: func.func @reversed_clamp_f16_to_s8
// ON: arith.maxnumf
// ON: arith.minnumf
// ON: arith.cmpf uno
// ON-NOT: arith.cmpf ole
// ON: arith.fptosi {{.*}} : tensor<8xf16> to tensor<8xi8>
// OFF-LABEL: func.func @reversed_clamp_f16_to_s8
// OFF: arith.cmpf ole
func.func @reversed_clamp_f16_to_s8(%input: tensor<8xf16>) -> tensor<8xi8> {
  %lower = arith.constant dense<-128.0> : tensor<8xf16>
  %upper = arith.constant dense<127.0> : tensor<8xf16>
  %hi = stablehlo.minimum %input, %upper : tensor<8xf16>
  %clamped = stablehlo.maximum %lower, %hi : tensor<8xf16>
  %converted = stablehlo.convert %clamped : (tensor<8xf16>) -> tensor<8xi8>
  return %converted : tensor<8xi8>
}

// FALLBACK-LABEL: func.func @out_of_range_f16_to_s8
// FALLBACK: arith.cmpf ole
func.func @out_of_range_f16_to_s8(%input: tensor<8xf16>) -> tensor<8xi8> {
  %lower = arith.constant dense<-129.0> : tensor<8xf16>
  %upper = arith.constant dense<127.0> : tensor<8xf16>
  %lo = stablehlo.maximum %lower, %input : tensor<8xf16>
  %clamped = stablehlo.minimum %lo, %upper : tensor<8xf16>
  %converted = stablehlo.convert %clamped : (tensor<8xf16>) -> tensor<8xi8>
  return %converted : tensor<8xi8>
}
