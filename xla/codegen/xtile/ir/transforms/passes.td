// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Modified by Hygon Information Technology Co., Ltd., 2026.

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

include "mlir/Pass/PassBase.td"

def VerifyLegalXTileOpsPass : Pass<"xtile-verify-legal-ops", "mlir::ModuleOp"> {
  let summary = "Verify that all ops in the module are legal";

  let description = [{
    This pass verifies that all ops in the module are legal, which is defined as
    the ops that are supported by all of the XTile backends.
  }];

}

def ConvertElementwise0DTensorToScalarPass
    : Pass<"convert-elementwise-0d-tensor-to-scalar"> {
  let summary = "Lowers 0D tensors of elementwise ops to scalars.";

  let dependentDialects = [
    "mlir::tensor::TensorDialect",
  ];
}

def LegalizeUnsignedIntegersAsSignlessPass
    : Pass<"legalize-unsigned-integers-as-signless"> {
  let summary = "Legalizes unsigned integers as signless.";
}

def StablehloLowerToArithPass : Pass<"stablehlo-lower-to-arith"> {
  let summary = "Lowers certain stablehlo ops to arith ops.";
  let description = [{
    This pass lowers stablehlo ops to arith ops.
  }];
  let options = [
    Option<"lower_bounded_f16_to_s8", "lower-bounded-f16-to-s8", "bool",
           "false", "Use a direct signed conversion for F16 or integral F32 narrowed to BF16, clamped within [-128, 127].">,
    Option<"lower_bounded_f32_to_s8", "lower-bounded-f32-to-s8", "bool",
           "false", "Use a direct signed conversion for rounded F32 clamped within [-128, 127].">,
  ];
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::math::MathDialect",
    "mlir::stablehlo::StablehloDialect",
  ];
}

def ExpandXtileComplexOpsPass : Pass<"expand-xtile-complex-ops", "mlir::ModuleOp"> {
  let summary = "Expand complex ops to operate on floats.";
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::math::MathDialect",
    "mlir::memref::MemRefDialect",
    "mlir::tensor::TensorDialect",
    "mlir::stablehlo::StablehloDialect",
  ];
}
