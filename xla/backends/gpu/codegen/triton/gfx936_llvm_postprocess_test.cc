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

#include "xla/backends/gpu/codegen/triton/gfx936_llvm_postprocess.h"

#include <iterator>
#include <memory>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsAMDGPU.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/SourceMgr.h"
#include "xla/codegen/emitters/kernel_arguments.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/launch_dimensions.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tsl/platform/statusor.h"

namespace xla::gpu {
namespace {

class Gfx936PostprocessTest : public HloHardwareIndependentTestBase {
 protected:
  std::unique_ptr<llvm::Module> ParseLlvm(const char* ir) {
    llvm::SMDiagnostic diagnostic;
    return llvm::parseAssemblyString(ir, diagnostic, context_);
  }

  llvm::LLVMContext context_;
};

TEST_F(Gfx936PostprocessTest, HoistsOnlyInBoundsRawScaleLoad) {
  constexpr char kIr[] = R"(
    declare ptr addrspace(8) @llvm.amdgcn.make.buffer.rsrc.p8.p0.i64(
        ptr, i16, i64, i32)
    declare i32 @llvm.amdgcn.workgroup.id.x()
    declare void @llvm.amdgcn.s.barrier()
    declare <2 x float> @llvm.amdgcn.raw.ptr.buffer.load.v2f32(
        ptr addrspace(8), i32, i32, i32)
    define void @kernel(ptr noalias align 8 %scale, ptr %out) {
      %group = call i32 @llvm.amdgcn.workgroup.id.x()
      %row = sext i32 %group to i64
      %pair = mul i64 %row, 2
      %addr = getelementptr float, ptr %scale, i64 %pair
      %rsrc = call ptr addrspace(8) @llvm.amdgcn.make.buffer.rsrc.p8.p0.i64(
          ptr %addr, i16 0, i64 -8, i32 159744)
      %load = call <2 x float> @llvm.amdgcn.raw.ptr.buffer.load.v2f32(
          ptr addrspace(8) %rsrc, i32 0, i32 0, i32 0)
      call void @llvm.amdgcn.s.barrier()
      %a = extractelement <2 x float> %load, i32 0
      %b = extractelement <2 x float> %load, i32 1
      %ad = fpext float %a to double
      %bd = fpext float %b to double
      %ar = fdiv double 1.0, %ad
      %br = fdiv double 1.0, %bd
      %r = fadd double %ar, %br
      store double %r, ptr %out
      ret void
    }
  )";
  auto module = ParseLlvm(kIr);
  ASSERT_NE(module, nullptr);
  llvm::Function& kernel = *module->getFunction("kernel");
  for (auto& inst : kernel.getEntryBlock()) {
    auto* call = llvm::dyn_cast<llvm::IntrinsicInst>(&inst);
    if (call &&
        call->getIntrinsicID() == llvm::Intrinsic::amdgcn_make_buffer_rsrc) {
      auto* extent = llvm::cast<llvm::ConstantInt>(call->getArgOperand(2));
      call->setArgOperand(2, llvm::ConstantInt::get(extent->getType(), 4));
      EXPECT_FALSE(HoistRmsScaleReciprocals(kernel, 0));
      call->setArgOperand(2, extent);
      break;
    }
  }
  EXPECT_TRUE(HoistRmsScaleReciprocals(kernel, 0));
  EXPECT_FALSE(llvm::verifyFunction(kernel));
  EXPECT_FALSE(HoistRmsScaleReciprocals(kernel, 0));
}

TEST_F(Gfx936PostprocessTest, StreamingStoreRequiresCapabilityAndGfx936) {
  auto module = ParseLlvm(R"(
    declare ptr addrspace(8) @llvm.amdgcn.make.buffer.rsrc.p8.p0.i64(
        ptr, i16, i64, i32)
    declare void @llvm.amdgcn.raw.ptr.buffer.store.v4i32(
        <4 x i32>, ptr addrspace(8), i32, i32, i32)
    define void @kernel(ptr %input, ptr %scale, ptr noalias %output) {
      %rsrc = call ptr addrspace(8) @llvm.amdgcn.make.buffer.rsrc.p8.p0.i64(
          ptr %output, i16 0, i64 -8, i32 159744)
      call void @llvm.amdgcn.raw.ptr.buffer.store.v4i32(
          <4 x i32> zeroinitializer, ptr addrspace(8) %rsrc, i32 0, i32 0,
          i32 0)
      ret void
    }
  )");
  ASSERT_NE(module, nullptr);
  llvm::Function& kernel = *module->getFunction("kernel");
  auto& store = llvm::cast<llvm::IntrinsicInst>(
      *std::next(kernel.getEntryBlock().begin()));
  std::vector<emitters::KernelArgument> args(
      3, emitters::KernelArgument(ShapeUtil::MakeShape(BF16, {8})));
  args.back().set_aliased(false);
  emitters::KernelArguments arguments(std::move(args));
  se::DeviceDescription device;
  device.set_threads_per_warp(64);
  device.set_gpu_compute_capability(
      se::GpuComputeCapability{se::RocmComputeCapability{"gfx936"}});
  FusionBackendConfig config;
  config.set_kind("__triton");
  auto aux = [&] {
    return llvm::cast<llvm::ConstantInt>(store.getArgOperand(4))
        ->getZExtValue();
  };
  ApplyGfx936QuantizationHints(config, device, LaunchDimensions(1, 256),
                               arguments, kernel);
  EXPECT_EQ(aux(), 0);
  config.set_is_wide_bf16_packed_dequantization(true);
  device.set_gpu_compute_capability(
      se::GpuComputeCapability{se::RocmComputeCapability{"gfx938"}});
  ApplyGfx936QuantizationHints(config, device, LaunchDimensions(1, 256),
                               arguments, kernel);
  EXPECT_EQ(aux(), 0);
  device.set_gpu_compute_capability(
      se::GpuComputeCapability{se::RocmComputeCapability{"gfx936"}});
  ApplyGfx936QuantizationHints(config, device, LaunchDimensions(1, 256),
                               arguments, kernel);
  EXPECT_EQ(aux(), 3);
  EXPECT_FALSE(llvm::verifyFunction(kernel));
}

TEST_F(Gfx936PostprocessTest, ProtectsOnlyMarkedGemmWithValidAbi) {
  TF_ASSERT_OK_AND_ASSIGN(auto hlo, ParseAndReturnVerifiedModule(R"(
    computation {
      carry = f32[1,1] parameter(0)
      lhs = s8[1,4] parameter(1)
      rhs = s8[4,1] parameter(2)
      dot = s32[1,1] dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      f = f32[1,1] convert(dot)
      scaled = f32[1,1] multiply(f, f)
      ROOT sum = f32[1,1] add(carry, scaled)
    }
    ENTRY main {
      carry = f32[1,1] parameter(0)
      lhs = s8[1,4] parameter(1)
      rhs = s8[4,1] parameter(2)
      ROOT fusion = f32[1,1] fusion(carry, lhs, rhs), kind=kCustom, calls=computation
    }
  )"));
  const auto& fusion =
      *Cast<HloFusionInstruction>(hlo->entry_computation()->root_instruction());
  for (bool same_slice : {false, true}) {
    auto module = ParseLlvm(R"(
      define float @kernel(ptr noalias %carry, ptr %lhs, ptr %rhs,
                           ptr noalias %output) {
        %x = load float, ptr %carry
        %p = fmul reassoc contract float %x, %x
        %sum = fadd reassoc contract float %p, %x
        ret float %sum
      }
      define void @wrong_abi(ptr %carry) { ret void }
    )");
    ASSERT_NE(module, nullptr);
    llvm::Function& kernel = *module->getFunction("kernel");
    const llvm::Instruction& sum =
        *kernel.getEntryBlock().getTerminator()->getPrevNode();
    std::vector<emitters::KernelArgument> args(
        4, emitters::KernelArgument(fusion.shape()));
    for (int i = 0; i < args.size(); ++i) {
      args[i].set_slice_index(i);
    }
    args.back().set_slice_index(same_slice ? 0 : 3);
    emitters::KernelArguments arguments(std::move(args));
    FusionBackendConfig config;
    ASSERT_TRUE(
        PreserveInt8GemmAccumulateSemantics(config, fusion, arguments, kernel)
            .ok());
    EXPECT_TRUE(sum.hasAllowContract());
    EXPECT_TRUE(sum.hasAllowReassoc());
    EXPECT_TRUE(kernel.getArg(0)->hasNoAliasAttr());

    config.set_preserve_int8_gemm_accumulate_rounding(true);
    EXPECT_EQ(PreserveInt8GemmAccumulateSemantics(
                  config, fusion, arguments, *module->getFunction("wrong_abi"))
                  .code(),
              absl::StatusCode::kInvalidArgument);
    ASSERT_TRUE(
        PreserveInt8GemmAccumulateSemantics(config, fusion, arguments, kernel)
            .ok());
    EXPECT_FALSE(sum.hasAllowContract());
    EXPECT_FALSE(sum.hasAllowReassoc());
    EXPECT_EQ(kernel.getArg(0)->hasNoAliasAttr(), !same_slice);
    EXPECT_EQ(kernel.getArg(3)->hasNoAliasAttr(), !same_slice);
  }
}

}  // namespace
}  // namespace xla::gpu
