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

#include <array>
#include <cstdint>

#include "absl/algorithm/container.h"
#include "absl/status/status.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsAMDGPU.h"
#include "llvm/IR/Operator.h"
#include "xla/codegen/emitters/kernel_arguments.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/service/gpu/launch_dimensions.h"
#include "xla/service/gpu/rocm_optimization_profile.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"

namespace xla::gpu {
namespace {

llvm::Value* BufferBase(llvm::Value* pointer) {
  while (auto* gep =
             llvm::dyn_cast<llvm::GEPOperator>(pointer->stripPointerCasts())) {
    pointer = gep->getPointerOperand();
  }
  return pointer->stripPointerCasts();
}

llvm::IntrinsicInst* BufferResource(llvm::Value* value) {
  auto* resource = llvm::dyn_cast<llvm::IntrinsicInst>(value);
  return resource != nullptr && resource->getIntrinsicID() ==
                                    llvm::Intrinsic::amdgcn_make_buffer_rsrc
             ? resource
             : nullptr;
}

// Load two adjacent FP32 values and compute their reciprocal after the block index is ready, matching original division.
}  // namespace

bool HoistRmsScaleReciprocals(llvm::Function& kernel, unsigned scale_operand) {
  if (kernel.size() != 1 || kernel.arg_empty() ||
      scale_operand >= kernel.arg_size() - 1) {
    return false;
  }
  llvm::Argument* scale = kernel.getArg(scale_operand);
  if (!scale->hasNoAliasAttr() ||
      scale->getParamAlign().valueOrOne() < llvm::Align(8)) {
    return false;
  }
  llvm::IntrinsicInst* load = nullptr;
  llvm::GetElementPtrInst* address = nullptr;
  llvm::Instruction* first_barrier = nullptr;
  llvm::Type* f32 = llvm::Type::getFloatTy(kernel.getContext());
  llvm::Type* pair = llvm::FixedVectorType::get(f32, 2);
  for (llvm::Instruction& instruction : kernel.getEntryBlock()) {
    auto* intrinsic = llvm::dyn_cast<llvm::IntrinsicInst>(&instruction);
    if (intrinsic == nullptr) {
      continue;
    }
    if (first_barrier == nullptr &&
        intrinsic->getIntrinsicID() == llvm::Intrinsic::amdgcn_s_barrier) {
      first_barrier = intrinsic;
    }
    if (intrinsic->getIntrinsicID() !=
        llvm::Intrinsic::amdgcn_raw_ptr_buffer_load) {
      continue;
    }
    auto* resource = BufferResource(intrinsic->getArgOperand(0));
    if (resource == nullptr ||
        BufferBase(resource->getArgOperand(0)) != scale) {
      continue;
    }
    // Triton's gfx936 raw descriptor uses zero stride, byte bounds and the legacy buffer data format.
    const auto* stride =
        llvm::dyn_cast<llvm::ConstantInt>(resource->getArgOperand(1));
    const auto* extent =
        llvm::dyn_cast<llvm::ConstantInt>(resource->getArgOperand(2));
    const auto* flags =
        llvm::dyn_cast<llvm::ConstantInt>(resource->getArgOperand(3));
    if (stride == nullptr || !stride->isZero() || extent == nullptr ||
        extent->getBitWidth() != 64 ||
        static_cast<uint32_t>(extent->getZExtValue()) < 8 || flags == nullptr ||
        !flags->equalsInt((7 << 12) | (4 << 15))) {
      return false;
    }
    auto* gep =
        llvm::dyn_cast<llvm::GetElementPtrInst>(resource->getArgOperand(0));
    if (load != nullptr || gep == nullptr || gep->getNumIndices() != 1 ||
        gep->getSourceElementType() != f32 ||
        gep->getPointerOperand()->stripPointerCasts() != scale ||
        intrinsic->getType() != pair ||
        !absl::c_all_of(
            llvm::drop_begin(intrinsic->args()), [](const llvm::Use& arg) {
              auto* value = llvm::dyn_cast<llvm::ConstantInt>(arg.get());
              return value != nullptr && value->isZero();
            })) {
      return false;
    }
    load = intrinsic;
    address = gep;
  }
  if (load == nullptr || first_barrier == nullptr || !load->hasNUses(2)) {
    return false;
  }
  auto* row_index =
      llvm::dyn_cast<llvm::BinaryOperator>(address->getOperand(1));
  if (row_index == nullptr ||
      row_index->getOpcode() != llvm::Instruction::Mul ||
      !row_index->comesBefore(first_barrier)) {
    return false;
  }
  auto* stride = llvm::dyn_cast<llvm::ConstantInt>(row_index->getOperand(1));
  auto* extension = llvm::dyn_cast<llvm::SExtInst>(row_index->getOperand(0));
  auto* group_id =
      extension == nullptr
          ? nullptr
          : llvm::dyn_cast<llvm::IntrinsicInst>(extension->getOperand(0));
  if (stride == nullptr || !stride->equalsInt(2) || group_id == nullptr ||
      group_id->getIntrinsicID() != llvm::Intrinsic::amdgcn_workgroup_id_x) {
    return false;
  }

  std::array<llvm::BinaryOperator*, 2> divides{};
  llvm::Type* f64 = llvm::Type::getDoubleTy(kernel.getContext());
  for (llvm::User* user : load->users()) {
    auto* element = llvm::dyn_cast<llvm::ExtractElementInst>(user);
    if (element == nullptr || !element->hasOneUse()) {
      return false;
    }
    auto* lane = llvm::dyn_cast<llvm::ConstantInt>(element->getIndexOperand());
    auto* wide = llvm::dyn_cast<llvm::FPExtInst>(*element->user_begin());
    if (lane == nullptr || lane->getZExtValue() >= divides.size() ||
        wide == nullptr || wide->getType() != f64 || !wide->hasOneUse()) {
      return false;
    }
    auto* reciprocal =
        llvm::dyn_cast<llvm::BinaryOperator>(*wide->user_begin());
    if (reciprocal == nullptr ||
        reciprocal->getOpcode() != llvm::Instruction::FDiv ||
        reciprocal->getOperand(1) != wide ||
        reciprocal->getOperand(0) != llvm::ConstantFP::get(f64, 1.0) ||
        reciprocal->getFastMathFlags().any() ||
        divides[lane->getZExtValue()] != nullptr) {
      return false;
    }
    divides[lane->getZExtValue()] = reciprocal;
  }

  llvm::IRBuilder<> builder(row_index->getNextNode());
  llvm::Value* uniform_base = builder.CreateAddrSpaceCast(
      scale, llvm::PointerType::get(kernel.getContext(), 1));
  llvm::Value* uniform_address =
      builder.CreateGEP(f32, uniform_base, row_index);
  auto* uniform_load =
      builder.CreateAlignedLoad(pair, uniform_address, llvm::Align(8));
  uniform_load->setMetadata(llvm::LLVMContext::MD_invariant_load,
                            llvm::MDNode::get(kernel.getContext(), {}));
  auto* wide_pair = llvm::FixedVectorType::get(f64, 2);
  llvm::Value* reciprocals =
      builder.CreateFDiv(llvm::ConstantFP::get(wide_pair, 1.0),
                         builder.CreateFPExt(uniform_load, wide_pair));
  for (unsigned lane = 0; lane < divides.size(); ++lane) {
    llvm::BinaryOperator* divide = divides[lane];
    auto* wide = llvm::cast<llvm::Instruction>(divide->getOperand(1));
    auto* element = llvm::cast<llvm::Instruction>(wide->getOperand(0));
    divide->replaceAllUsesWith(builder.CreateExtractElement(reciprocals, lane));
    divide->eraseFromParent();
    wide->eraseFromParent();
    element->eraseFromParent();
  }
  load->eraseFromParent();
  return true;
}

void ApplyGfx936QuantizationHints(const FusionBackendConfig& config,
                                  const se::DeviceDescription& device,
                                  const LaunchDimensions& launch,
                                  const emitters::KernelArguments& arguments,
                                  llvm::Function& kernel) {
  const bool rms = config.has_fp32_rms_quantization_scale_operand();
  if (!rms && !config.is_wide_bf16_packed_dequantization()) {
    return;
  }
  const auto& codegen =
      GetRocmOptimizationProfile(device.gpu_compute_capability()).codegen;
  const auto& args = arguments.args();
  if (codegen.raw_buffer_flavor != AmdgpuRawBufferFlavor::kGfx9LegacyGlcSlc ||
      device.threads_per_warp() != 64 || config.kind() != kTritonFusionKind ||
      args.size() != (rms ? 4 : 3) || kernel.arg_size() != args.size() ||
      args.back().aliased()) {
    return;
  }
  const Shape& output = args.back().shape();
  const unsigned scale = config.fp32_rms_quantization_scale_operand();
  if (rms &&
      (scale >= args.size() - 1 || args[scale].written() ||
       !args[scale].invariant() || args[scale].alignment() < 8 ||
       output.element_type() != S8 || output.dimensions().size() != 2 ||
       !output.is_static() || output.dimensions(0) % 2 != 0 ||
       !ShapeUtil::Equal(args[scale].shape(),
                         ShapeUtil::MakeShape(F32, {output.dimensions(0)})) ||
       launch != LaunchDimensions(output.dimensions(0) / 2, 256))) {
    return;
  }
  if (!rms && output.element_type() != BF16) {
    return;
  }
  llvm::Argument* result = kernel.getArg(args.size() - 1);
  if (!result->hasNoAliasAttr()) {
    return;
  }
  llvm::SmallVector<llvm::IntrinsicInst*, 2> stores;
  for (llvm::BasicBlock& block : kernel) {
    for (llvm::Instruction& instruction : block) {
      auto* store = llvm::dyn_cast<llvm::IntrinsicInst>(&instruction);
      if (store == nullptr ||
          store->getIntrinsicID() !=
              llvm::Intrinsic::amdgcn_raw_ptr_buffer_store) {
        continue;
      }
      auto* resource = BufferResource(store->getArgOperand(1));
      if (resource == nullptr ||
          BufferBase(resource->getArgOperand(0)) != result) {
        continue;
      }
      auto* aux = llvm::dyn_cast<llvm::ConstantInt>(store->getArgOperand(4));
      if (aux == nullptr || !aux->isZero() ||
          store->getArgOperand(0)->getType() !=
              llvm::FixedVectorType::get(
                  llvm::Type::getInt32Ty(kernel.getContext()), 4)) {
        return;
      }
      stores.push_back(store);
    }
  }
  if ((rms ? (stores.empty() || stores.size() > 4) : (stores.size() != 1)) ||
      (rms && !HoistRmsScaleReciprocals(kernel, scale))) {
    return;
  }
  for (llvm::IntrinsicInst* store : stores) {
    // On gfx936, raw-buffer store aux[1:0] selects SLC/GLC.
    store->setArgOperand(
        4,
        llvm::ConstantInt::get(llvm::Type::getInt32Ty(kernel.getContext()), 3));
  }
}

absl::Status PreserveInt8GemmAccumulateSemantics(
    const FusionBackendConfig& config, const HloFusionInstruction& fusion,
    const emitters::KernelArguments& arguments, llvm::Function& kernel) {
  if (!config.preserve_int8_gemm_accumulate_rounding()) {
    return absl::OkStatus();
  }
  const auto& args = arguments.args();
  const int64_t output_arg = fusion.operand_count();
  if (!fusion.shape().IsArray() || args.size() != output_arg + 1 ||
      kernel.arg_size() != args.size()) {
    return absl::InvalidArgumentError(
        "Marked int8 GEMM accumulate requires one LLVM argument per operand "
        "and one array output");
  }

  const HloInstruction* root = fusion.fused_expression_root();
  const HloInstruction* carry = nullptr;
  if (root->opcode() == HloOpcode::kAdd &&
      root->shape().element_type() == F32) {
    for (int i = 0; i < 2; ++i) {
      if (root->operand(i)->opcode() == HloOpcode::kParameter &&
          root->operand(1 - i)->opcode() == HloOpcode::kMultiply) {
        carry = root->operand(i);
        break;
      }
    }
  }
  if (carry == nullptr || carry->parameter_number() < 0 ||
      carry->parameter_number() >= output_arg) {
    return absl::InvalidArgumentError(
        "Marked int8 GEMM accumulate has an invalid carry argument");
  }
  const int64_t carry_arg = carry->parameter_number();
  if (args[carry_arg].slice_index() == args[output_arg].slice_index()) {
    kernel.removeParamAttr(carry_arg, llvm::Attribute::NoAlias);
    kernel.removeParamAttr(output_arg, llvm::Attribute::NoAlias);
  }
  // Preserve FP32 rounding of both multiply levels and the addition.
  for (llvm::BasicBlock& block : kernel) {
    for (llvm::Instruction& instruction : block) {
      if (instruction.getOpcode() == llvm::Instruction::FMul ||
          instruction.getOpcode() == llvm::Instruction::FAdd) {
        instruction.setHasAllowContract(false);
        instruction.setHasAllowReassoc(false);
      }
    }
  }
  return absl::OkStatus();
}

}  // namespace xla::gpu
