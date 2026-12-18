// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Modified by Hygon Information Technology Co., Ltd., 2026.

/* Copyright 2023 The OpenXLA Authors.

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

#include "xla/backends/gpu/transforms/sort_rewriter.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/libraries/cub/cub_scratch_size_deviceless_lookup.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/sort_utils.h"
#include "xla/literal_util.h"
#include "xla/primitive_util.h"
#include "xla/service/gpu/cublas_cudnn.h"
#include "xla/service/pattern_matcher.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

namespace m = match;

// Floating point numbers can be sorted in two ways:
// * Default order (aka total order):
//   -NaN < -Inf < -Finite < -0 < +0 < +Finite < +Inf < +NaN.
// * Numpy sorts NaNs last, even when negative:
//   -Inf < -Finite < +/-0 < +Finite < +Inf < +/-NaN.
//   Note that negative and positive zeros are considered equal and appear in
//   the result in the same order as they appear in the input. The same applies
//   to negative and positive NaNs.
enum class SortOrderType {
  kDefaultOrder,
  kNumpyOrder,
};

// Analyze sort comparer function.
struct SortComputationAnalysis {
  int key_operand;  // 0 or 1
  bool descending;
  SortOrderType sort_order;
  PrimitiveType key_type;
  std::optional<PrimitiveType> value_type;
};

// Returns sort info on compatible compare instructions. The instruction may
// belong to a computation that has 2 or 4 operands. If this is the root
// instruction of a computation with 4 parameters only succeeds in cases where
// 2 of the parameters are ignored.
std::optional<SortComputationAnalysis> AnalyzeCompareOp(
    const HloInstruction* maybe_compare_op) {
  // Root instruction must be a comparison with a valid direction.
  const HloCompareInstruction* compare =
      DynCast<HloCompareInstruction>(maybe_compare_op);
  if (compare == nullptr || compare->direction() == ComparisonDirection::kEq ||
      compare->direction() == ComparisonDirection::kNe) {
    return std::nullopt;
  }

  // Determine the sort order and the parameters used in the comparator.
  SortOrderType sort_order;
  int64_t index0, index1;
  auto [simple_sort_index0, simple_sort_index1] =
      MatchSimpleSortComparator(compare);
  if (simple_sort_index0 != -1 && simple_sort_index1 != -1) {
    sort_order = SortOrderType::kDefaultOrder;
    index0 = simple_sort_index0;
    index1 = simple_sort_index1;
  } else {
    auto [numpy_sort_index0, numpy_sort_index1] =
        MatchNumpySortComparator(compare);
    if (numpy_sort_index0 != -1 && numpy_sort_index1 != -1) {
      sort_order = SortOrderType::kNumpyOrder;
      index0 = numpy_sort_index0;
      index1 = numpy_sort_index1;
    } else {
      return std::nullopt;
    }
  }

  // When sorting a pair of tensors, the parameters should be adjacent.
  int first_index = std::min(index0, index1);
  if (first_index % 2 != 0 || std::max(index0, index1) != first_index + 1) {
    return std::nullopt;
  }

  // Return the tensor index and the sort direction.
  bool descending = compare->direction() == ComparisonDirection::kGt ||
                    compare->direction() == ComparisonDirection::kGe;
  bool reverse = first_index != index0;
  return SortComputationAnalysis{first_index / 2, descending != reverse,
                                 sort_order};
}

// Returns whether the argsort operation exceeds the memory threshold for CUB
// sort rewrite.
// The packing for CUB numpy order argsort consumes ~2x the memory of the input
// because it creates packed values that combine keys and indices.
bool IsNumpySortMemoryExpensive(const Shape& shape, PrimitiveType key_type,
                                PrimitiveType value_type) {
  const int64_t num_elements = ShapeUtil::ElementsIn(shape);
  const int64_t memory_increase_bytes =
      num_elements * (primitive_util::ByteWidth(key_type) +
                      primitive_util::ByteWidth(value_type));

  // Threshold is 2GB.
  // Note: We can consider making this configurable via a flag in the future.
  if (memory_increase_bytes >= 2LL * 1024 * 1024 * 1024) {
    VLOG(2) << "Sort memory increase (" << memory_increase_bytes
            << " bytes) exceeds the threshold for Numpy order argsort rewrite "
               "(2GB).";
    return true;
  }
  return false;
}

std::optional<SortComputationAnalysis> AnalyzeSortOp(
    const HloSortInstruction& sort_op) {
  auto computation = sort_op.called_computations().front();

  auto sort_analysis = AnalyzeCompareOp(computation->root_instruction());
  if (!sort_analysis.has_value()) {
    return std::nullopt;
  }

  PrimitiveType sort_key_type =
      sort_op.operand(sort_analysis->key_operand)->shape().element_type();
  // Sort values are only present if sorting a pair of tensors.
  std::optional<PrimitiveType> sort_value_type;
  if (sort_op.operand_count() == 2) {
    // The value operand of the sort op is either 0 or 1, the opposite of the
    // key operand.
    int value_index = 1 - sort_analysis->key_operand;
    sort_value_type = sort_op.operand(value_index)->shape().element_type();
  }
  // For sorting in Numpy order, synthetic keys are materialized. The synthetic
  // keys and the original values are sorted as pairs.
  if (sort_analysis->sort_order == SortOrderType::kNumpyOrder) {
    if (sort_key_type != BF16 && sort_key_type != F16 && sort_key_type != F32 &&
        sort_key_type != F64) {
      return std::nullopt;
    }
    // Sorting a pair of input tensors is supported via key packing if the key
    // is F16, BF16 or F32 and the value is S16 or S32.
    if (sort_op.operand_count() == 2) {
      // TODO: b/470413500 - add F8 types support.
      if ((sort_key_type != F32 && sort_key_type != F16 &&
           sort_key_type != BF16) ||
          (sort_value_type != S32 && sort_value_type != S16)) {
        return std::nullopt;
      }
      int total_bits = primitive_util::BitWidth(sort_key_type) +
                       primitive_util::BitWidth(sort_value_type.value());
      sort_key_type = primitive_util::UnsignedIntegralTypeForBitWidth(
          primitive_util::BitWidth(sort_key_type));
      sort_value_type = primitive_util::UnsignedIntegralTypeForBitWidth(
          total_bits <= 32 ? 32 : 64);

      if (IsNumpySortMemoryExpensive(sort_op.operand(0)->shape(), sort_key_type,
                                     *sort_value_type)) {
        return std::nullopt;
      }
    } else if (sort_op.operand_count() == 1) {
      // Cub cannot sort the original keys directly, hence treat them as values
      // in a key-value pair sort.
      sort_value_type = sort_key_type;
      // The synthetic keys used for sorting are unsigned integers.
      sort_key_type = primitive_util::UnsignedIntegralTypeForBitWidth(
          primitive_util::BitWidth(sort_key_type));
    } else {
      return std::nullopt;
    }
  }
  return SortComputationAnalysis{
      sort_analysis->key_operand, sort_analysis->descending,
      sort_analysis->sort_order, sort_key_type, sort_value_type};
}

// A prefix of a sorted array can be selected by retaining that prefix from each contiguous chunk and sorting the concatenated candidates.
struct SortPrefix {
  int64_t k;
  std::vector<std::pair<HloInstruction*, int64_t>> slices;
};

std::optional<SortPrefix> FindSortPrefix(const HloSortInstruction* sort) {
  const Shape& shape = sort->operand(0)->shape();
  int64_t rank = shape.dimensions().size();
  if (rank < 1 || rank > 2 || shape.is_dynamic() ||
      sort->sort_dimension() != rank - 1 || sort->IsRoot() ||
      !sort->control_predecessors().empty() ||
      !sort->control_successors().empty()) {
    return std::nullopt;
  }
  SortPrefix prefix{0, {}};
  auto add_slices = [&](const HloInstruction* value, int64_t index) {
    if (value->IsRoot() || !value->control_predecessors().empty() ||
        !value->control_successors().empty())
      return false;
    for (HloInstruction* user : value->users()) {
      if (user->opcode() != HloOpcode::kSlice) return false;
      for (int64_t d = 0; d < rank; ++d) {
        if (user->slice_starts(d) != 0 || user->slice_strides(d) != 1 ||
            (d != rank - 1 && user->slice_limits(d) != shape.dimensions(d))) {
          return false;
        }
      }
      prefix.k = std::max(prefix.k, user->slice_limits(rank - 1));
      prefix.slices.emplace_back(user, index);
    }
    return true;
  };
  if (sort->operand_count() == 1) {
    if (!add_slices(sort, 0)) return std::nullopt;
  } else {
    for (HloInstruction* user : sort->users()) {
      if (user->opcode() != HloOpcode::kGetTupleElement ||
          !add_slices(user, user->tuple_index())) {
        return std::nullopt;
      }
    }
  }
  if (prefix.slices.empty()) return std::nullopt;
  return prefix;
}

// Defined below; floating-point splitting must retain the backend ordering of an operation that would actually use radix sort.
bool IsCubCompatibleSort(const se::DeviceDescription& device_description,
                         const HloSortInstruction* sort_op);

// The bounds limit extra launches and candidate storage.
std::optional<SortPrefix> GetGfx936SortPrefix(
    const se::DeviceDescription& device, HloSortInstruction* sort) {
  const auto* rocm_cc =
      device.gpu_compute_capability().rocm_compute_capability();
  if (rocm_cc == nullptr || rocm_cc->gfx_version() != "gfx936" ||
      SortRewriter::SortMode() != SortRewriter::Mode::kAuto ||
      (sort->operand_count() != 1 && sort->operand_count() != 2)) {
    return std::nullopt;
  }
  auto analysis = AnalyzeSortOp(*sort);
  if (!analysis.has_value() ||
      analysis->sort_order != SortOrderType::kDefaultOrder) {
    return std::nullopt;
  }
  const auto* compare =
      Cast<HloCompareInstruction>(sort->to_apply()->root_instruction());
  if (compare->direction() != ComparisonDirection::kLt &&
      compare->direction() != ComparisonDirection::kGt)
    return std::nullopt;
  PrimitiveType key_type =
      sort->operand(analysis->key_operand)->shape().element_type();

  if (key_type != S32 && key_type != U32 && key_type != F32 &&
      key_type != F16) {
    return std::nullopt;
  }
  // Only stable pair sorts have a defined payload order for equal keys.
  if (sort->operand_count() == 2 && !sort->is_stable()) return std::nullopt;
  for (HloInstruction* operand : sort->operands()) {
    if (operand->shape().is_dynamic()) return std::nullopt;
  }
  auto prefix = FindSortPrefix(sort);
  if (!prefix.has_value() || prefix->k <= 16 || prefix->k > 64) {
    return std::nullopt;
  }
  if (key_type == F32 && !IsCubCompatibleSort(device, sort))
    return std::nullopt;
  const Shape& shape = sort->operand(0)->shape();
  int64_t n = shape.dimensions().back();
  int64_t batch = ShapeUtil::ElementsIn(shape) / n;
  // A single long FP32 row already uses efficient device-wide radix sort; splitting it adds launches and regressed the neighboring-shape sweep.
  if (key_type == F32 && batch == 1) return std::nullopt;
  if (n < 8192 || n > 262144 || batch < 1 || batch > 64 ||
      ShapeUtil::ElementsIn(shape) > 4194304) {
    return std::nullopt;
  }
  return prefix;
}

// Pack a total-order F16 key and its original ordinal into one S32 key.
absl::StatusOr<HloSortInstruction*> PackF16SortPrefix(
    HloSortInstruction* sort, const SortPrefix& prefix) {
  auto analysis = AnalyzeSortOp(*sort);
  TF_RET_CHECK(analysis.has_value());
  const auto* compare =
      Cast<HloCompareInstruction>(sort->to_apply()->root_instruction());
  int64_t key_index = analysis->key_operand;
  if (sort->operand_count() != 2 || analysis->key_type != F16 ||
      compare->order() != ComparisonOrder::kTotal ||
      sort->operand(0)->shape().dimensions().back() >= 65536) {
    return sort;
  }
  HloInstruction* ordinal = sort->mutable_operand(1 - key_index);
  if (ordinal->opcode() != HloOpcode::kIota ||
      ordinal->shape().element_type() != S32 ||
      Cast<HloIotaInstruction>(ordinal)->iota_dimension() !=
          sort->sort_dimension()) {
    return sort;
  }
  HloComputation* comp = sort->parent();
  Shape shape = ordinal->shape();
  auto constant = [&](int32_t value, const Shape& target) {
    HloInstruction* scalar = comp->AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<int32_t>(value)));
    return comp->AddInstruction(
        HloInstruction::CreateBroadcast(target, scalar, {}));
  };
  auto binary = [&](HloOpcode op, HloInstruction* a, HloInstruction* b) {
    return comp->AddInstruction(
        HloInstruction::CreateBinary(a->shape(), op, a, b));
  };
  auto ones_complement = [&](HloInstruction* bits) {
    return binary(
        HloOpcode::kXor,
        binary(HloOpcode::kAnd, bits, constant(0x7fffffff, bits->shape())),
        binary(HloOpcode::kShiftRightArithmetic, bits,
               constant(31, bits->shape())));
  };
  HloInstruction* raw =
      comp->AddInstruction(HloInstruction::CreateBitcastConvert(
          ShapeUtil::ChangeElementType(shape, U16),
          sort->mutable_operand(key_index)));
  HloInstruction* wide =
      comp->AddInstruction(HloInstruction::CreateConvert(shape, raw));
  HloInstruction* ordered =
      ones_complement(binary(HloOpcode::kShiftLeft, wide, constant(16, shape)));
  HloInstruction* low = ordinal;
  if (analysis->descending)
    low = binary(HloOpcode::kXor, low, constant(65535, shape));
  HloInstruction* packed =
      binary(HloOpcode::kOr,
             binary(HloOpcode::kAnd, ordered, constant(-65536, shape)), low);
  HloComputation::Builder builder("f16_ordinal_comparator");
  HloInstruction* lhs = builder.AddInstruction(
      HloInstruction::CreateParameter(0, ShapeUtil::MakeShape(S32, {}), "lhs"));
  HloInstruction* rhs = builder.AddInstruction(
      HloInstruction::CreateParameter(1, ShapeUtil::MakeShape(S32, {}), "rhs"));
  HloInstruction* root = builder.AddInstruction(HloInstruction::CreateCompare(
      ShapeUtil::MakeShape(PRED, {}), lhs, rhs,
      analysis->descending ? ComparisonDirection::kGt
                           : ComparisonDirection::kLt));
  HloComputation* comparator =
      comp->parent()->AddEmbeddedComputation(builder.Build(root));
  auto* packed_sort =
      Cast<HloSortInstruction>(comp->AddInstruction(HloInstruction::CreateSort(
          shape, sort->sort_dimension(), {packed}, comparator,
          /*is_stable=*/false)));
  packed_sort->set_metadata(sort->metadata());
  for (const auto& [slice, output_index] : prefix.slices) {
    Shape selected_shape = ShapeUtil::ChangeElementType(slice->shape(), S32);
    HloInstruction* selected = comp->AddInstruction(HloInstruction::CreateSlice(
        selected_shape, packed_sort, slice->slice_starts(),
        slice->slice_limits(), slice->slice_strides()));
    HloInstruction* result;
    if (output_index == key_index) {
      HloInstruction* bits =
          binary(HloOpcode::kShiftRightLogical, ones_complement(selected),
                 constant(16, selected_shape));
      HloInstruction* half_bits =
          comp->AddInstruction(HloInstruction::CreateConvert(
              ShapeUtil::ChangeElementType(selected_shape, U16), bits));
      result = comp->AddInstruction(
          HloInstruction::CreateBitcastConvert(slice->shape(), half_bits));
    } else {
      HloInstruction* indices = selected;
      if (analysis->descending)
        indices =
            binary(HloOpcode::kXor, indices, constant(65535, selected_shape));
      result =
          binary(HloOpcode::kAnd, indices, constant(65535, selected_shape));
    }
    // Remove the old sort explicitly after all its output slices are replaced; recursive dead-operand removal here could invalidate `sort` mid-rewrite.
    ABSL_ASSIGN_OR_RETURN(
        bool replaced,
        comp->ReplaceInstruction(slice, result, /*preserve_sharding=*/true,
                                 /*relay_control_dependency=*/true,
                                 /*remove_unused_operands=*/false));
    TF_RET_CHECK(replaced);
  }
  std::vector<HloInstruction*> users(sort->users().begin(),
                                     sort->users().end());
  for (HloInstruction* user : users) {
    TF_RET_CHECK(user->user_count() == 0);
    ABSL_RETURN_IF_ERROR(comp->RemoveInstruction(user));
  }
  ABSL_RETURN_IF_ERROR(comp->RemoveInstruction(sort));
  return packed_sort;
}

std::optional<SortPrefix> GetGfx936ShortTopkPrefix(
    const se::DeviceDescription& device, HloSortInstruction* sort) {
  const auto* rocm = device.gpu_compute_capability().rocm_compute_capability();
  if (rocm == nullptr || rocm->gfx_version() != "gfx936" ||
      SortRewriter::SortMode() != SortRewriter::Mode::kAuto ||
      (sort->operand_count() != 1 && sort->operand_count() != 2)) {
    return std::nullopt;
  }
  auto prefix = FindSortPrefix(sort);
  if (!prefix.has_value() || prefix->k < 1 || prefix->k > 16) {
    return std::nullopt;
  }
  const Shape& shape = sort->operand(0)->shape();
  int64_t n = shape.dimensions().back();
  if (n < 16 || n > 512 || ShapeUtil::ElementsIn(shape) == 0) {
    return std::nullopt;
  }
  auto analysis = AnalyzeSortOp(*sort);
  if (!analysis.has_value() || !analysis->descending ||
      analysis->sort_order != SortOrderType::kDefaultOrder) {
    return std::nullopt;
  }
  const auto* compare =
      Cast<HloCompareInstruction>(sort->to_apply()->root_instruction());
  if (compare->direction() != ComparisonDirection::kGt &&
      compare->direction() != ComparisonDirection::kLt) {
    return std::nullopt;
  }
  for (const HloInstruction* operand : sort->operands()) {
    if (operand->shape().is_dynamic()) return std::nullopt;
  }
  PrimitiveType type = analysis->key_type;
  if (type != S32 && type != U32 && type != F32 && type != F16) {
    return std::nullopt;
  }
  if (sort->operand_count() == 2) {
    const HloInstruction* indices = sort->operand(1 - analysis->key_operand);
    if (!sort->is_stable() || indices->opcode() != HloOpcode::kIota ||
        indices->shape().element_type() != S32 ||
        Cast<HloIotaInstruction>(indices)->iota_dimension() !=
            sort->sort_dimension()) {
      return std::nullopt;
    }
  }
  // F16 uses bitwise total order, preserving signed zeros and NaN payloads.
  if (type == F16 &&
      (sort->operand_count() != 2 ||
       Cast<HloCompareInstruction>(sort->to_apply()->root_instruction())
               ->order() != ComparisonOrder::kTotal)) {
    return std::nullopt;
  }
  if (type == F32 && !IsCubCompatibleSort(device, sort)) return std::nullopt;
  return prefix;
}

struct PackedBf16Topk {
  HloInstruction* input;
  std::vector<std::pair<HloInstruction*, int64_t>> outputs;
};

// Recognize the exact value/index representation emitted by TopkDecomposer.
std::optional<PackedBf16Topk> MatchPackedBf16Topk(HloSortInstruction* sort,
                                                  const SortPrefix& prefix) {
  if (sort->operand_count() != 1 || prefix.slices.size() != 1 ||
      sort->operand(0)->shape().element_type() != S32) {
    return std::nullopt;
  }
  HloInstruction* ordered;
  HloInstruction* iota;
  HloInstruction* bits;
  HloInstruction* sign_bits;
  HloInstruction* input;
  auto constant = [](int32_t value) {
    return m::Broadcast(m::ConstantScalar(value));
  };
  if (!Match(sort->mutable_operand(0),
             m::Xor(m::Or(m::Op(&ordered), constant(65535)), m::Iota(&iota))) ||
      Cast<HloIotaInstruction>(iota)->iota_dimension() !=
          sort->sort_dimension() ||
      !Match(ordered, m::Xor(m::And(m::Op(&bits), constant(0x7fffffff)),
                             m::ShiftRightArithmetic(m::Op(&sign_bits),
                                                     constant(31)))) ||
      bits != sign_bits ||
      !Match(bits,
             m::BitcastConvert(m::Convert(m::Op(&input).WithElementType(BF16))
                                   .WithElementType(F32)))) {
    return std::nullopt;
  }
  HloInstruction* slice = prefix.slices.front().first;
  // Packing is removed by this rewrite.
  std::vector<HloInstruction*> ancestors{slice};
  absl::flat_hash_set<HloInstruction*> visited;
  while (!ancestors.empty()) {
    HloInstruction* op = ancestors.back();
    ancestors.pop_back();
    if (op == input || !visited.insert(op).second) continue;
    if (visited.size() > 32 || !op->control_predecessors().empty() ||
        !op->control_successors().empty()) {
      return std::nullopt;
    }
    ancestors.insert(ancestors.end(), op->operands().begin(),
                     op->operands().end());
  }
  PackedBf16Topk match{input, {}};
  std::vector<HloInstruction*> pending(slice->users().begin(),
                                       slice->users().end());
  absl::flat_hash_set<HloInstruction*> seen;
  while (!pending.empty()) {
    HloInstruction* op = pending.back();
    pending.pop_back();
    if (!seen.insert(op).second) continue;
    if (seen.size() > 32 || !op->control_predecessors().empty() ||
        !op->control_successors().empty()) {
      return std::nullopt;
    }
    auto selected = m::Op().Is(slice);
    if (Match(op, m::Convert(
                      m::BitcastConvert(
                          m::And(m::Xor(m::And(selected, constant(0x7fffffff)),
                                        m::ShiftRightArithmetic(selected,
                                                                constant(31))),
                                 constant(-65536)))
                          .WithElementType(F32))
                      .WithElementType(BF16))) {
      match.outputs.emplace_back(op, 0);
      continue;
    }
    if (Match(op, m::And(m::Xor(selected, constant(65535)), constant(65535)))) {
      match.outputs.emplace_back(op, 1);
      continue;
    }
    if (op->IsRoot() || op->user_count() == 0 ||
        (op->opcode() != HloOpcode::kAnd && op->opcode() != HloOpcode::kXor &&
         op->opcode() != HloOpcode::kShiftRightArithmetic &&
         op->opcode() != HloOpcode::kBitcastConvert)) {
      return std::nullopt;
    }
    pending.insert(pending.end(), op->users().begin(), op->users().end());
  }
  if (match.outputs.empty()) return std::nullopt;
  return match;
}

absl::Status RewriteShortTopkPrefix(HloSortInstruction* sort,
                                    const SortPrefix& prefix) {
  auto analysis = AnalyzeSortOp(*sort);
  TF_RET_CHECK(analysis.has_value());
  HloComputation* comp = sort->parent();
  if (auto packed = MatchPackedBf16Topk(sort, prefix)) {
    Shape values_shape = ShapeUtil::ChangeElementType(
        prefix.slices.front().first->shape(), BF16);
    Shape indices_shape = ShapeUtil::ChangeElementType(values_shape, S32);
    HloInstruction* selected =
        comp->AddInstruction(HloInstruction::CreateCustomCall(
            ShapeUtil::MakeTupleShape({values_shape, indices_shape}),
            {packed->input}, sort->to_apply(), "__gpu$TopK", "",
            CustomCallApiVersion::API_VERSION_TYPED_FFI));
    selected->set_metadata(sort->metadata());
    // Recursive cleanup is safe after matching all consumers.
    for (const auto& [output, index] : packed->outputs) {
      HloInstruction* replacement =
          comp->AddInstruction(HloInstruction::CreateGetTupleElement(
              output->shape(), selected, index));
      ABSL_RETURN_IF_ERROR(comp->ReplaceInstruction(output, replacement));
    }
    return absl::OkStatus();
  }
  HloInstruction* keys = sort->mutable_operand(analysis->key_operand);
  Shape values_shape = keys->shape();
  values_shape.set_dimensions(values_shape.dimensions().size() - 1, prefix.k);
  Shape indices_shape = ShapeUtil::ChangeElementType(values_shape, S32);
  HloInstruction* selected =
      comp->AddInstruction(HloInstruction::CreateCustomCall(
          ShapeUtil::MakeTupleShape({values_shape, indices_shape}), {keys},
          sort->to_apply(), "__gpu$TopK", "",
          CustomCallApiVersion::API_VERSION_TYPED_FFI));
  selected->set_metadata(sort->metadata());
  HloInstruction* values = comp->AddInstruction(
      HloInstruction::CreateGetTupleElement(values_shape, selected, 0));
  HloInstruction* indices = comp->AddInstruction(
      HloInstruction::CreateGetTupleElement(indices_shape, selected, 1));
  for (const auto& [slice, output_index] : prefix.slices) {
    HloInstruction* source =
        output_index == analysis->key_operand ? values : indices;
    ABSL_RETURN_IF_ERROR(slice->ReplaceOperandWithDifferentShape(0, source));
  }
  if (sort->operand_count() > 1) {
    std::vector<HloInstruction*> users(sort->users().begin(),
                                       sort->users().end());
    for (HloInstruction* user : users) {
      TF_RET_CHECK(user->user_count() == 0);
      ABSL_RETURN_IF_ERROR(comp->RemoveInstruction(user));
    }
  }
  return comp->RemoveInstruction(sort);
}

absl::StatusOr<std::vector<HloSortInstruction*>> SplitSortPrefix(
    HloSortInstruction* sort, const SortPrefix& prefix) {
  HloComputation* comp = sort->parent();
  const Shape input_shape = sort->operand(0)->shape();
  int64_t rank = input_shape.dimensions().size();
  int64_t n = input_shape.dimensions().back();
  int64_t batch = ShapeUtil::ElementsIn(input_shape) / n;
  auto analysis = AnalyzeSortOp(*sort);
  TF_RET_CHECK(analysis.has_value());
  int64_t chunk = analysis->key_type == F32 ? 4096 : 1024;
  int64_t full_chunks = n / chunk;
  int64_t remainder = n % chunk;
  std::vector<HloSortInstruction*> created;
  auto add_sort = [&](const std::vector<HloInstruction*>& operands) {
    std::vector<Shape> shapes;
    for (HloInstruction* operand : operands) shapes.push_back(operand->shape());
    Shape shape =
        shapes.size() == 1 ? shapes[0] : ShapeUtil::MakeTupleShape(shapes);
    auto* result = Cast<HloSortInstruction>(
        comp->AddInstruction(HloInstruction::CreateSort(
            shape, 1, operands, sort->to_apply(), sort->is_stable())));
    result->set_metadata(sort->metadata());
    created.push_back(result);
    return result;
  };
  auto result_array = [&](HloSortInstruction* result,
                          int64_t index) -> HloInstruction* {
    if (result->operand_count() == 1) return result;
    return comp->AddInstruction(HloInstruction::CreateGetTupleElement(
        result->shape().tuple_shapes(index), result, index));
  };
  auto select_part = [&](int64_t start, int64_t width, int64_t rows,
                         int64_t local_n, int64_t local_k) {
    std::vector<HloInstruction*> operands;
    for (HloInstruction* input : sort->operands()) {
      PrimitiveType type = input->shape().element_type();
      std::vector<int64_t> starts(rank, 0),
          limits(input_shape.dimensions().begin(),
                 input_shape.dimensions().end());
      std::vector<int64_t> strides(rank, 1);
      starts.back() = start;
      limits.back() = start + width;
      Shape part_shape = input->shape();
      part_shape.set_dimensions(rank - 1, width);
      HloInstruction* part = comp->AddInstruction(HloInstruction::CreateSlice(
          part_shape, input, starts, limits, strides));
      operands.push_back(comp->AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(type, {rows, local_n}), part)));
    }
    HloSortInstruction* local_sort = add_sort(operands);
    std::vector<HloInstruction*> selected;
    for (int64_t i = 0; i < sort->operand_count(); ++i) {
      PrimitiveType type = operands[i]->shape().element_type();
      HloInstruction* slice = comp->AddInstruction(HloInstruction::CreateSlice(
          ShapeUtil::MakeShape(type, {rows, local_k}),
          result_array(local_sort, i), {0, 0}, {rows, local_k}, {1, 1}));
      selected.push_back(comp->AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(type, {batch, rows / batch * local_k}), slice)));
    }
    return selected;
  };
  std::vector<HloInstruction*> candidates =
      select_part(0, full_chunks * chunk, batch * full_chunks, chunk, prefix.k);
  if (remainder != 0) {
    // Sort the actual tail rather than introducing a sentinel: every bit pattern, including negative NaNs, remains a valid input value.
    std::vector<HloInstruction*> tail =
        select_part(full_chunks * chunk, remainder, batch, remainder,
                    std::min(prefix.k, remainder));
    for (int64_t i = 0; i < sort->operand_count(); ++i) {
      Shape merged = candidates[i]->shape();
      merged.set_dimensions(
          1, merged.dimensions(1) + tail[i]->shape().dimensions(1));
      candidates[i] = comp->AddInstruction(HloInstruction::CreateConcatenate(
          merged, {candidates[i], tail[i]}, 1));
    }
  }
  HloSortInstruction* final_sort = add_sort(candidates);
  std::vector<HloInstruction*> results;
  for (int64_t i = 0; i < sort->operand_count(); ++i) {
    HloInstruction* value = result_array(final_sort, i);
    if (rank == 1) {
      value = comp->AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(value->shape().element_type(),
                               {value->shape().dimensions(1)}),
          value));
    }
    results.push_back(value);
  }
  for (const auto& [slice, index] : prefix.slices) {
    ABSL_RETURN_IF_ERROR(
        slice->ReplaceOperandWithDifferentShape(0, results[index]));
  }
  if (sort->operand_count() > 1) {
    std::vector<HloInstruction*> users(sort->users().begin(),
                                       sort->users().end());
    for (HloInstruction* user : users) {
      TF_RET_CHECK(user->user_count() == 0);
      ABSL_RETURN_IF_ERROR(comp->RemoveInstruction(user));
    }
  }
  ABSL_RETURN_IF_ERROR(comp->RemoveInstruction(sort));
  return created;
}

// Returns whether the sort operation is supported by CUB.
bool AreOperandTypesSupportedByCub(
    const SortComputationAnalysis& sort_analysis) {
  PrimitiveType key_type = sort_analysis.key_type;
  std::optional<PrimitiveType> value_type = sort_analysis.value_type;
  if (!value_type.has_value()) {
    switch (key_type) {
      case BF16:
      case F16:
      case F32:
      case F64:
      case S8:
      case S16:
      case S32:
      case S64:
      case U8:
      case U16:
      case U32:
      case U64:
        return true;
      default:
        return false;
    }
  }
  auto value_bitwidth = primitive_util::BitWidth(*value_type);
  switch (key_type) {
    case U8:
    case U16:
    case S32:
    case U32:
    case U64:
    case F32:
      return value_bitwidth == 16 || value_bitwidth == 32 ||
             value_bitwidth == 64;
    default:
      return false;
  }
}

// Restore the result shape after sorting a pair of tensors.
// The trailing argument is the scratch buffer which should be discarded.
HloInstruction* UnpackResultPair(HloSortInstruction* sort_op,
                                 HloInstruction* custom_call, bool swap) {
  HloInstruction* gte0 =
      sort_op->AddInstruction(HloInstruction::CreateGetTupleElement(
          sort_op->operand(0)->shape(), custom_call, swap ? 1 : 0));
  HloInstruction* gte1 =
      sort_op->AddInstruction(HloInstruction::CreateGetTupleElement(
          sort_op->operand(1)->shape(), custom_call, swap ? 0 : 1));
  return sort_op->AddInstruction(HloInstruction::CreateTuple({gte0, gte1}));
}

// Add HLO ops to materialize sort keys for Numpy sort order from the sort op's
// operand.
HloInstruction* AddNumpySortKey(HloInstruction* operand, PrimitiveType key_type,
                                PrimitiveType value_type) {
  Shape value_shape = operand->shape();
  int64_t bit_width = primitive_util::BitWidth(value_type);
  Shape key_shape = ShapeUtil::ChangeElementType(value_shape, key_type);
  Shape pred_shape = ShapeUtil::ChangeElementType(value_shape, PRED);
  // Canonicalize zeros, i.e. replace -0 with +0.
  HloInstruction* const_zero = operand->AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::Zero(value_type)));
  HloInstruction* broadcasted_zero = operand->AddInstruction(
      HloInstruction::CreateBroadcast(value_shape, const_zero, {}));
  HloInstruction* is_zero =
      operand->AddInstruction(HloInstruction::CreateCompare(
          pred_shape, operand, broadcasted_zero, ComparisonDirection::kEq));
  HloInstruction* canonicalized_zeros =
      operand->AddInstruction(HloInstruction::CreateTernary(
          value_shape, HloOpcode::kSelect, is_zero, broadcasted_zero, operand));
  // Canonicalize NaNs, i.e. replace -NaN with NaN.
  HloInstruction* const_nan =
      operand->AddInstruction(HloInstruction::CreateConstant(
          LiteralUtil::NanValue(value_type).value()));
  HloInstruction* broadcasted_nan = operand->AddInstruction(
      HloInstruction::CreateBroadcast(value_shape, const_nan, {}));
  // Only NaNs are not equal to themselves.
  HloInstruction* is_nan =
      operand->AddInstruction(HloInstruction::CreateCompare(
          pred_shape, operand, operand, ComparisonDirection::kNe));
  HloInstruction* canonicalized_nans = operand->AddInstruction(
      HloInstruction::CreateTernary(value_shape, HloOpcode::kSelect, is_nan,
                                    broadcasted_nan, canonicalized_zeros));
  // To convert the input values into a radix-sortable bitwise representation,
  // the following transformations take place prior to sorting:
  // * For positive floating point values, the sign bit is inverted.
  // * For negative floating point values, the full key is inverted (kNot op).
  HloInstruction* is_negative =
      operand->AddInstruction(HloInstruction::CreateCompare(
          pred_shape, canonicalized_nans, broadcasted_zero,
          ComparisonDirection::kLt));
  HloInstruction* bitcast_convert = operand->AddInstruction(
      HloInstruction::CreateBitcastConvert(key_shape, canonicalized_nans));
  HloInstruction* constant_8000 =
      operand->AddInstruction(HloInstruction::CreateConstant(
          LiteralUtil::CreateR0(key_type, pow(2, bit_width - 1))));
  HloInstruction* broadcasted_8000 = operand->AddInstruction(
      HloInstruction::CreateBroadcast(key_shape, constant_8000, {}));
  HloInstruction* inverted_sign =
      operand->AddInstruction(HloInstruction::CreateBinary(
          key_shape, HloOpcode::kXor, broadcasted_8000, bitcast_convert));
  HloInstruction* inverted_bits = operand->AddInstruction(
      HloInstruction::CreateUnary(key_shape, HloOpcode::kNot, bitcast_convert));
  HloInstruction* sort_keys = operand->AddInstruction(
      HloInstruction::CreateTernary(key_shape, HloOpcode::kSelect, is_negative,
                                    inverted_bits, inverted_sign));
  return sort_keys;
}

// Packs keys and values for argsort with Numpy order.
// We pack the original key (casted to unsigned) and the value into a single
// packed pair. The packed pair will be the second operand of
// the sort (the payload).
// PackedPair = (OriginalKey << ValueBitWidth) | Value
std::pair<HloInstruction*, HloInstruction*> PackNumpySortPairs(
    HloSortInstruction* sort_op, HloInstruction* original_keys,
    HloInstruction* values, const SortComputationAnalysis& sort_analysis) {
  PrimitiveType original_key_type = original_keys->shape().element_type();
  PrimitiveType key_unsigned_type =
      primitive_util::UnsignedIntegralTypeForBitWidth(
          primitive_util::BitWidth(original_key_type));
  // 1. Synthesize Keys (F32 -> U32, F16/BF16 -> U16)
  HloInstruction* synth_keys =
      AddNumpySortKey(original_keys, key_unsigned_type, original_key_type);

  // 2. Values
  PrimitiveType value_type = values->shape().element_type();
  PrimitiveType value_unsigned_type =
      primitive_util::UnsignedIntegralTypeForBitWidth(
          primitive_util::BitWidth(value_type));
  HloInstruction* values_unsigned =
      sort_op->AddInstruction(HloInstruction::CreateBitcastConvert(
          ShapeUtil::ChangeElementType(values->shape(), value_unsigned_type),
          values));
  if (sort_analysis.descending) {
    values_unsigned = sort_op->AddInstruction(HloInstruction::CreateUnary(
        values_unsigned->shape(), HloOpcode::kNot, values_unsigned));
  }

  // 3. Original Keys (as Unsigned Key Type)
  HloInstruction* original_keys_unsigned =
      sort_op->AddInstruction(HloInstruction::CreateBitcastConvert(
          ShapeUtil::ChangeElementType(original_keys->shape(),
                                       key_unsigned_type),
          original_keys));

  // 4. Pack Pair: (OriginalKey << ValueBitWidth) | Value
  int total_bits = primitive_util::BitWidth(original_key_type) +
                   primitive_util::BitWidth(value_type);
  PrimitiveType packed_type = total_bits <= 32 ? U32 : U64;
  Shape packed_shape =
      ShapeUtil::ChangeElementType(synth_keys->shape(), packed_type);

  HloInstruction* values_packed = sort_op->AddInstruction(
      HloInstruction::CreateConvert(packed_shape, values_unsigned));
  HloInstruction* orig_keys_packed = sort_op->AddInstruction(
      HloInstruction::CreateConvert(packed_shape, original_keys_unsigned));

  int shift_amount = primitive_util::BitWidth(value_type);
  HloInstruction* constant_shift = sort_op->AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0(
          packed_type, static_cast<uint64_t>(shift_amount))));
  HloInstruction* broadcasted_shift = sort_op->AddInstruction(
      HloInstruction::CreateBroadcast(packed_shape, constant_shift, {}));

  HloInstruction* val_high = sort_op->AddInstruction(
      HloInstruction::CreateBinary(packed_shape, HloOpcode::kShiftLeft,
                                   orig_keys_packed, broadcasted_shift));
  HloInstruction* packed_pairs =
      sort_op->AddInstruction(HloInstruction::CreateBinary(
          packed_shape, HloOpcode::kOr, val_high, values_packed));

  return {synth_keys, packed_pairs};
}

// Unpacks the packed pair from argsort with Numpy order.
// PackedPair = (OriginalKey << ValueBitWidth) | Value
// Returns (OriginalKey, Value) if the key is the first operand,
// otherwise returns (Value, OriginalKey).
HloInstruction* UnpackNumpySortPairs(
    HloSortInstruction* sort_op, HloInstruction* custom_call,
    const SortComputationAnalysis& sort_analysis) {
  Shape packed_shape = custom_call->shape().tuple_shapes(1);
  HloInstruction* packed_pairs = sort_op->AddInstruction(
      HloInstruction::CreateGetTupleElement(packed_shape, custom_call, 1));

  Shape key_shape = sort_op->operand(sort_analysis.key_operand)->shape();
  Shape value_shape = sort_op->operand(1 - sort_analysis.key_operand)->shape();
  PrimitiveType packed_type = packed_shape.element_type();

  int shift_amount = primitive_util::BitWidth(value_shape.element_type());
  HloInstruction* constant_shift = sort_op->AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0(
          packed_type, static_cast<uint64_t>(shift_amount))));
  HloInstruction* broadcasted_shift = sort_op->AddInstruction(
      HloInstruction::CreateBroadcast(packed_shape, constant_shift, {}));

  // Extract Original Keys
  HloInstruction* original_keys_packed = sort_op->AddInstruction(
      HloInstruction::CreateBinary(packed_shape, HloOpcode::kShiftRightLogical,
                                   packed_pairs, broadcasted_shift));

  PrimitiveType original_key_type = key_shape.element_type();
  PrimitiveType key_unsigned_type =
      primitive_util::UnsignedIntegralTypeForBitWidth(
          primitive_util::BitWidth(original_key_type));

  HloInstruction* original_keys_unsigned =
      sort_op->AddInstruction(HloInstruction::CreateConvert(
          ShapeUtil::ChangeElementType(original_keys_packed->shape(),
                                       key_unsigned_type),
          original_keys_packed));
  HloInstruction* original_keys = sort_op->AddInstruction(
      HloInstruction::CreateBitcastConvert(key_shape, original_keys_unsigned));

  // Extract Values
  PrimitiveType value_type = value_shape.element_type();
  PrimitiveType value_unsigned_type =
      primitive_util::UnsignedIntegralTypeForBitWidth(
          primitive_util::BitWidth(value_type));
  HloInstruction* values_unsigned =
      sort_op->AddInstruction(HloInstruction::CreateConvert(
          ShapeUtil::ChangeElementType(packed_shape, value_unsigned_type),
          packed_pairs));
  if (sort_analysis.descending) {
    values_unsigned = sort_op->AddInstruction(HloInstruction::CreateUnary(
        values_unsigned->shape(), HloOpcode::kNot, values_unsigned));
  }
  HloInstruction* values = sort_op->AddInstruction(
      HloInstruction::CreateBitcastConvert(value_shape, values_unsigned));

  if (sort_analysis.key_operand == 0) {
    return sort_op->AddInstruction(
        HloInstruction::CreateTuple({original_keys, values}));
  }
  return sort_op->AddInstruction(
      HloInstruction::CreateTuple({values, original_keys}));
}

bool IsCubSortFasterOnH100(int bitwidth, int batch_size, int num_elements,
                           int sm_count) {
  // The numbers below are based on extensive benchmarks: see
  // b/407689882#comment35 and b/410480351 for more details.
  switch (bitwidth) {
    case 8:
      return batch_size == 1 ||
             (num_elements > 1300 && (batch_size > 8 || num_elements < 26000));
    case 16:
      return (batch_size == 1 && num_elements > (1 << 9)) ||
             (batch_size > 12 && num_elements > (1 << 16)) ||
             (batch_size > 14 && num_elements > (1 << 15)) ||
             (batch_size > 16 && num_elements > (1 << 14)) ||
             (batch_size > 18 && num_elements > (1 << 13)) ||
             (batch_size > 33 && num_elements > (1 << 12)) ||
             (batch_size > 66 && num_elements > (1 << 11));
    case 32:
      return (batch_size == 1 && num_elements > 22000) ||
             (batch_size > 26 && num_elements > (1 << 17)) ||
             (batch_size > 31 && num_elements > (1 << 16)) ||
             (batch_size > 38 && num_elements > (1 << 15)) ||
             (batch_size > 44 && num_elements > (1 << 14)) ||
             (batch_size > 52 && num_elements > (1 << 13)) ||
             (batch_size > 88 && batch_size <= sm_count &&
              num_elements > (1 << 12));
    case 64:
      return (batch_size == 1 && num_elements > (1 << 17)) ||
             (batch_size > 55 && num_elements > (1 << 17)) ||
             (batch_size > 70 && num_elements > (1 << 16)) ||
             (batch_size > 92 && num_elements > (1 << 15)) ||
             (((batch_size > 160 && batch_size <= 2 * sm_count) ||
               (batch_size > 354)) &&
              num_elements > (1 << 14));
    default:
      return false;
  }
}

bool IsCubSortFasterOnA100(int bitwidth, int batch_size, int num_elements,
                           int sm_count) {
  // The numbers below are based on extensive benchmarks: see
  // b/410480351#comment4 for more details.
  switch (bitwidth) {
    case 8:
      return batch_size == 1 ||
             (num_elements > 1000 && (batch_size > 5 || num_elements < 43000));
    case 16:
      return (batch_size == 1 && num_elements > (1 << 16)) ||
             (batch_size > 9 && num_elements > (1 << 17)) ||
             (batch_size > 13 && num_elements > (1 << 16)) ||
             (batch_size > 13 && num_elements > (1 << 15)) ||
             (batch_size > 13 && num_elements > (1 << 14)) ||
             (batch_size > 13 && num_elements > (1 << 13)) ||
             (batch_size > 27 && num_elements > (1 << 12)) ||
             (batch_size > 54 && num_elements > (1 << 11));
    case 32:
      return (batch_size == 1 && num_elements > (2 << 14)) ||
             (batch_size > 24 && num_elements > (1 << 17)) ||
             (batch_size > 30 && num_elements > (1 << 16)) ||
             (batch_size > 36 && num_elements > (1 << 15)) ||
             (batch_size > 39 && num_elements > (1 << 14)) ||
             (batch_size > 52 && num_elements > (1 << 13)) ||
             (batch_size > 144 && num_elements > (1 << 12));
    case 64:
      return (batch_size == 1 && num_elements > (1 << 16)) ||
             (batch_size > 46 && num_elements > (1 << 17)) ||
             (batch_size > 55 && num_elements > (1 << 16)) ||
             (batch_size > 72 && num_elements > (1 << 15)) ||
             (((batch_size > 138 && batch_size <= 2 * sm_count) ||
               (batch_size > 289)) &&
              num_elements > (1 << 14));
    default:
      return false;
  }
}

bool IsCubSortFasterOnBlackwell(int bitwidth, int batch_size, int num_elements,
                                int sm_count, bool has_values) {
  // TODO(b/527496803): Run a full set of benchmarks to determine the optimal
  // heuristic, similar to A100 and H100. The heuristic should be independent
  // and not fallback to H100.

  // Blackwell-tuned heuristics based on systematic sweeps.

  // For small elements, Bitonic sort is always faster due to low overhead.
  if (num_elements <= 1024) {
    return false;
  }

  if (bitwidth == 16) {
    // For 16-bit keys, CUB is faster starting at 4096 for all configurations.
    return num_elements >= 4096;
  }

  if (bitwidth == 32) {
    // For batch size 1, CUB is much faster starting at 4096.
    if (batch_size == 1) {
      return num_elements >= 4096;
    }

    // For batched sorts, CUB segmented sort can regress for small batches.
    // Use Hopper-style batch-size thresholds.
    if (num_elements >= 131072) {  // 1 << 17
      return batch_size > 26;
    }
    if (num_elements >= 65536) {  // 1 << 16
      return batch_size > 31;
    }
    if (num_elements >= 32768) {  // 1 << 15
      return batch_size > 38;
    }
    if (num_elements >= 16384) {  // 1 << 14
      return batch_size > 44;
    }
    if (num_elements >= 8192) {  // 1 << 13
      return batch_size > 52;
    }
    if (num_elements >= 4096) {  // 1 << 12
      return batch_size > 88 && batch_size < 128;
    }
    return false;
  }

  if (bitwidth == 64) {
    if (has_values) {
      // For 64-bit key-value sort (e.g. argsort with 64-bit indices), CUB
      // offers no speedup over Bitonic on Blackwell even for large sizes,
      // and can regress.
      return false;
    }
    // For 64-bit key-only sort, CUB is much faster for size >= 16384.
    return num_elements >= 16384;
  }

  // Fallback to H100 heuristics for other bitwidths (e.g. 8-bit).
  return IsCubSortFasterOnH100(bitwidth, batch_size, num_elements, sm_count);
}

// Returns whether a compatible sort should be rewritten based on the current
// sort mode and possibly a heuristic.
bool ShouldRewriteCompatibleSort(
    const se::DeviceDescription& device_description,
    const HloSortInstruction* sort_op) {
  if (SortRewriter::SortMode() == SortRewriter::Mode::kAlways) {
    return true;
  }

  const Shape& operand_shape = sort_op->operand(0)->shape();
  int num_elements = operand_shape.dimensions().back();
  if (num_elements == 0) {
    return false;
  }

  if (SortRewriter::SortMode() == SortRewriter::Mode::kAuto &&
      num_elements > 1024 && num_elements <= 4096) {
    const auto* rocm_cc =
        device_description.gpu_compute_capability().rocm_compute_capability();
    if (rocm_cc != nullptr && rocm_cc->gfx_version() == "gfx936") {
      auto analysis = AnalyzeSortOp(*sort_op);
      if (analysis.has_value()) {
        PrimitiveType key_type =
            sort_op->operand(analysis->key_operand)->shape().element_type();
        auto prefix = FindSortPrefix(sort_op);
        int64_t batch = ShapeUtil::ElementsIn(operand_shape) / num_elements;
        if ((key_type == S32 || key_type == U32) && prefix.has_value() &&
            prefix->k > 16 && prefix->k <= 64 && batch > 0 && batch <= 64) {
          // A small candidate set is cheaper with generated comparison sort.
          return false;
        }
      }
    }
  }

  if (SortRewriter::SortMode() == SortRewriter::Mode::kAuto) {
    // Short segments of 32-bit integer keys are faster with the generated comparison sort on gfx936.
    if (const auto* rocm_cc = device_description.gpu_compute_capability()
                                  .rocm_compute_capability();
        rocm_cc != nullptr && rocm_cc->gfx_version() == "gfx936" &&
        num_elements <= 1024) {
      // The first operand need not be the sort key.
      std::optional<SortComputationAnalysis> analysis = AnalyzeSortOp(*sort_op);
      if (analysis.has_value()) {
        PrimitiveType key_type =
            sort_op->operand(analysis->key_operand)->shape().element_type();
        if (key_type == S32 || key_type == U32) {
          return false;
        }
      }
    }
    if (auto* cuda_cc = device_description.gpu_compute_capability()
                            .cuda_compute_capability()) {
      int bitwidth = primitive_util::BitWidth(operand_shape.element_type());
      int batch_size = Product(operand_shape.dimensions()) / num_elements;

      if (cuda_cc->IsBlackwell()) {
        return IsCubSortFasterOnBlackwell(bitwidth, batch_size, num_elements,
                                          device_description.core_count(),
                                          sort_op->operand_count() == 2);
      }
      if (cuda_cc->IsHopper()) {
        return IsCubSortFasterOnH100(bitwidth, batch_size, num_elements,
                                     device_description.core_count());
      }
      if (cuda_cc->IsAmpere()) {
        return IsCubSortFasterOnA100(bitwidth, batch_size, num_elements,
                                     device_description.core_count());
      }
    }
  }

  // TODO(b/410480351): The default heuristic below is pretty bad in the general
  // case. Run benchmarks on different devices and add a heuristic per device.
  return Product(operand_shape.dimensions()) > 16384;
}

struct DevicelessLookupParams {
  std::string device_name;
  se::SemanticVersion cub_version;
  int32_t key_type_size;
  std::optional<int32_t> value_type_size;
  int64_t num_items;
  int64_t batch_size;

  std::string ToString() const {
    std::string value_size_str =
        value_type_size.has_value() ? absl::StrCat(*value_type_size) : "none";
    return absl::StrFormat(
        "device=%s, cub_version=%s, key_type_size=%d, value_type_size=%s, "
        "num_items=%d, batch_size=%d",
        device_name, cub_version.ToString(), key_type_size, value_size_str,
        num_items, batch_size);
  }
};

absl::StatusOr<DevicelessLookupParams> GetDevicelessLookupParams(
    const se::DeviceDescription& device_description,
    const HloSortInstruction& sort_op) {
  std::optional<SortComputationAnalysis> sort_analysis = AnalyzeSortOp(sort_op);
  // IsCubCompatibleSort already verified this will have a value.
  TF_RET_CHECK(sort_analysis.has_value());

  int32_t key_type_size =
      ShapeUtil::ByteSizeOfPrimitiveType(sort_analysis->key_type);
  std::optional<int32_t> value_type_size;
  if (sort_analysis->value_type.has_value()) {
    value_type_size =
        ShapeUtil::ByteSizeOfPrimitiveType(*sort_analysis->value_type);
  }

  const Shape& key_shape = sort_op.operand(sort_analysis->key_operand)->shape();
  int64_t num_items = Product(key_shape.dimensions());
  int64_t back_dim = key_shape.dimensions().back();
  TF_RET_CHECK(back_dim != 0);
  int64_t batch_size = num_items / back_dim;

  return DevicelessLookupParams{device_description.name(),
                                device_description.cub_version(),
                                key_type_size,
                                value_type_size,
                                num_items,
                                batch_size};
}

absl::StatusOr<bool> DevicelessTableHasDataForSort(
    const DevicelessLookupParams& params) {
  ABSL_ASSIGN_OR_RETURN(const CubScratchSizeDevicelessLookup& lookup,
                   CubScratchSizeDevicelessLookup::GetInstance());
  return lookup.CanLookup(params.cub_version, params.device_name,
                          params.key_type_size, params.value_type_size,
                          params.num_items, params.batch_size);
}

bool IsCubCompatibleSort(const se::DeviceDescription& device_description,
                         const HloSortInstruction* sort_op) {
  VLOG(1) << "Sort instruction: " << sort_op->name();
  if (sort_op->operand_count() != 1 && sort_op->operand_count() != 2) {
    VLOG(2) << "Unsupported operand count: " << sort_op->operand_count();
    return false;
  }

  for (const auto& op : sort_op->operands()) {
    if (op->shape().is_dynamic()) {
      VLOG(2) << "Dynamic shape is not supported: " << op->shape().ToString();
      return false;
    }
  }

  const Shape& operand_shape = sort_op->operand(0)->shape();
  if (sort_op->sort_dimension() != operand_shape.dimensions().size() - 1) {
    VLOG(2) << "Sort dimension should be the minor one";
    return false;
  }

  if (!ShouldRewriteCompatibleSort(device_description, sort_op)) {
    VLOG(2) << "Tensor shape and type will not see an improvement.";
    return false;
  }

  auto sort_analysis = AnalyzeSortOp(*sort_op);
  if (!sort_analysis.has_value()) {
    VLOG(2) << "Only simple compare computations are supported";
    return false;
  }
  if (!AreOperandTypesSupportedByCub(*sort_analysis)) {
    VLOG(2) << "Unsupported operand types (no compiled CUB kernels): "
            << PrimitiveType_Name(sort_analysis->key_type) << " "
            << (sort_analysis->value_type.has_value()
                    ? PrimitiveType_Name(sort_analysis->value_type.value())
                    : "");
    return false;
  }
  VLOG(2) << "Sort operation is compatible";
  return true;
}

absl::StatusOr<bool> ShouldRewriteSort(
    const se::DeviceDescription& device_description,
    const HloSortInstruction& sort, bool is_deviceless,
    bool is_early_exit_with_layouts,
    DebugOptions::DevicelessCubMode deviceless_cub_mode) {
  if (!IsCubCompatibleSort(device_description, &sort)) {
    return false;
  }

  // When compiling CUB sorts we need to determine the scratch size needed. The
  // CUB API to do so requires a device, so we need to differentiate between
  // deviceless and non-deviceless compilation here.
  ABSL_ASSIGN_OR_RETURN(DevicelessLookupParams lookup_params,
                   GetDevicelessLookupParams(device_description, sort));

  if (deviceless_cub_mode ==
      DebugOptions::DEVICELESS_CUB_FORCE_ON_NO_FALLBACK) {
    ABSL_ASSIGN_OR_RETURN(bool has_deviceless_data,
                     DevicelessTableHasDataForSort(lookup_params));
    if (!has_deviceless_data) {
      return absl::NotFoundError(absl::StrFormat(
          "Missing deviceless CUB scratch size data for sort. Lookup "
          "parameters: %s",
          lookup_params.ToString()));
    }
    return true;
  }

  // If we have a device we can always query the scratch space needed, so we can
  // always use CUB.
  if (!is_deviceless) {
    return true;
  }
  // Early exit compilations will exit before we need to determine the scratch
  // space, so its fine to re-write to CUB even without a device.
  if (is_early_exit_with_layouts) {
    return true;
  }

  if (deviceless_cub_mode == DebugOptions::DEVICELESS_CUB_DISABLED) {
    return false;
  }

  ABSL_ASSIGN_OR_RETURN(bool has_deviceless_data,
                   DevicelessTableHasDataForSort(lookup_params));
  if (has_deviceless_data) {
    return true;
  }

  if (deviceless_cub_mode == DebugOptions::DEVICELESS_CUB_NO_FALLBACK) {
    return absl::NotFoundError(absl::StrFormat(
        "Missing deviceless CUB scratch size data for sort. Lookup "
        "parameters: %s",
        lookup_params.ToString()));
  }

  TF_RET_CHECK(deviceless_cub_mode ==
               DebugOptions::DEVICELESS_CUB_WITH_FALLBACK);
  LOG_EVERY_N_SEC(WARNING, 60)
      << "Missing deviceless CUB scratch size data for sort. Using "
         "fallback sort algorithm rather than SortRewriter, "
         "which will be slower at runtime. \n"
         "To avoid this, compile with a GPU present, or add the "
         "deviceless CUB data for your device and CUB version to "
         "xla/backends/gpu/libraries/cub/data";
  return false;
}

}  // namespace

// Rewrites a single sort instruction with a custom call.
absl::StatusOr<bool> SortRewriter::RunOnInstruction(
    HloSortInstruction* sort_op) {
  // Get the sort tensor index and direction.
  SortComputationAnalysis sort_analysis = AnalyzeSortOp(*sort_op).value();

  // Values are only present if sorting a pair of tensors.
  HloInstruction* keys;
  HloInstruction* values = nullptr;
  bool sorting_pairs = sort_op->operand_count() == 2;

  keys = sort_op->mutable_operand(sort_analysis.key_operand);
  int value_index = 1 - sort_analysis.key_operand;
  if (sorting_pairs) {
    values = sort_op->mutable_operand(value_index);
  }
  // For sorting in Numpy order, materialize synthetic keys and treat the
  // original input as values.
  if (sort_analysis.sort_order == SortOrderType::kNumpyOrder &&
      sort_op->operand_count() == 1) {
    sorting_pairs = true;
    keys = AddNumpySortKey(sort_op->mutable_operand(sort_analysis.key_operand),
                           sort_analysis.key_type,
                           sort_analysis.value_type.value());
    values = sort_op->mutable_operand(sort_analysis.key_operand);
  }

  // Support for argsort (sort pairs) with Numpy order.
  // We pack the original key and the value into a single
  // packed pair. The packed pair will be the second operand of the sort.
  if (sort_analysis.sort_order == SortOrderType::kNumpyOrder &&
      sort_op->operand_count() == 2) {
    std::pair<HloInstruction*, HloInstruction*> packed = PackNumpySortPairs(
        sort_op, sort_op->mutable_operand(sort_analysis.key_operand),
        sort_op->mutable_operand(1 - sort_analysis.key_operand), sort_analysis);
    keys = packed.first;
    values = packed.second;
  }

  // Build the resulting shape for the custom call.
  std::vector<Shape> shapes{keys->shape()};
  std::vector<HloInstruction*> operands{keys};
  if (values != nullptr) {
    shapes.push_back(values->shape());
    operands.push_back(values);
  }
  // The last shape corresponds to the scratch buffer. In this pass we put 1 as
  // the scratch size, but later the actual size will be set by the
  // AssignCubScratchSize pass.
  shapes.push_back(ShapeUtil::MakeShape(U8, {/*scratch_size=*/1}));
  Shape call_shape = ShapeUtil::MakeTupleShape(absl::MakeSpan(shapes));

  // Build the custom call instruction.
  HloInstruction* custom_call =
      sort_op->AddInstruction(HloInstruction::CreateCustomCall(
          call_shape, absl::MakeSpan(operands),
          kCubDeviceRadixSortUnassignedScratchSizeTarget));

  // Store sort direction in SortOptions backend config. The
  // EstimateCubScratchSize pass will convert this to an FFI custom call with
  // MLIR dictionary attributes when rewriting to the final FFI target.
  SortOptions sort_options;
  sort_options.set_descending(sort_analysis.descending);
  ABSL_RETURN_IF_ERROR(custom_call->set_backend_config(sort_options));

  // Build the replacement instruction.
  HloInstruction* replacement;
  if (!sorting_pairs) {
    replacement =
        sort_op->parent()->AddInstruction(HloInstruction::CreateGetTupleElement(
            sort_op->shape(), custom_call, 0));
  } else if (sort_analysis.sort_order == SortOrderType::kNumpyOrder) {
    if (sort_op->operand_count() == 1) {
      // Discard the synthetic keys generated for sorting in Numpy order.
      replacement =
          sort_op->AddInstruction(HloInstruction::CreateGetTupleElement(
              values->shape(), custom_call, 1));
    } else {
      replacement = UnpackNumpySortPairs(sort_op, custom_call, sort_analysis);
    }
  } else {
    replacement = UnpackResultPair(sort_op, custom_call,
                                   /*swap=*/sort_analysis.key_operand == 1);
  }

  // Replace sort operation with custom call followed by GTE.
  ABSL_RETURN_IF_ERROR(sort_op->parent()->ReplaceInstruction(sort_op, replacement));
  return true;
}

// Rewrites the sorts in the given computation into calls to CUB.
absl::StatusOr<bool> SortRewriter::RunOnComputation(
    HloComputation* computation,
    DebugOptions::DevicelessCubMode deviceless_cub_mode) {
  bool changed = false;
  // Visit a snapshot: splitting adds HLO instructions to the computation.
  if (!is_deviceless_) {
    std::vector<HloSortInstruction*> original_sorts;
    for (HloInstruction* inst : computation->MakeInstructionPostOrder()) {
      if (auto* sort = DynCast<HloSortInstruction>(inst))
        original_sorts.push_back(sort);
    }
    for (HloSortInstruction* sort : original_sorts) {
      auto short_prefix = GetGfx936ShortTopkPrefix(device_description_, sort);
      if (short_prefix.has_value()) {
        ABSL_RETURN_IF_ERROR(RewriteShortTopkPrefix(sort, *short_prefix));
        changed = true;
        continue;
      }
      auto prefix = GetGfx936SortPrefix(device_description_, sort);
      if (!prefix.has_value()) continue;
      ABSL_ASSIGN_OR_RETURN(sort, PackF16SortPrefix(sort, *prefix));
      prefix = FindSortPrefix(sort);
      TF_RET_CHECK(prefix.has_value());
      auto analysis = AnalyzeSortOp(*sort);
      ABSL_ASSIGN_OR_RETURN(auto created, SplitSortPrefix(sort, *prefix));
      // Preserve radix-sort floating ordering even on a small tail.
      if (analysis->key_type == F32) {
        for (HloSortInstruction* part : created) {
          ABSL_ASSIGN_OR_RETURN(bool rewritten, RunOnInstruction(part));
          changed |= rewritten;
        }
      }
      changed = true;
    }
  }
  std::vector<HloSortInstruction*> sort_ops;
  for (auto* inst : computation->instructions()) {
    HloSortInstruction* sort = DynCast<HloSortInstruction>(inst);
    if (sort == nullptr) {
      continue;
    }
    ABSL_ASSIGN_OR_RETURN(
        bool should_rewrite,
        ShouldRewriteSort(device_description_, *sort, is_deviceless_,
                          is_early_exit_with_layouts_, deviceless_cub_mode));
    if (should_rewrite) {
      sort_ops.push_back(sort);
    }
  }

  for (auto* sort : sort_ops) {
    ABSL_ASSIGN_OR_RETURN(bool result, RunOnInstruction(sort));
    changed |= result;
  }
  return changed;
}

// Replace compatible sort operations with custom calls.
absl::StatusOr<bool> SortRewriter::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  auto deviceless_cub_mode =
      module->config().debug_options().xla_gpu_deviceless_cub_mode();
  if (is_deviceless_ && !is_early_exit_with_layouts_ &&
      deviceless_cub_mode == DebugOptions::DEVICELESS_CUB_DISABLED) {
    LOG(WARNING) << "Using fallback sort algorithm rather than SortRewriter, "
                    "which will be slower at runtime. To avoid this, "
                    "compile with a GPU present.";
  }
  XLA_VLOG_LINES(3, "SortRewriter::RunImpl(), before:\n" + module->ToString());
  bool changed = false;
  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    ABSL_ASSIGN_OR_RETURN(bool result,
                     RunOnComputation(computation, deviceless_cub_mode));
    changed |= result;
  }
  XLA_VLOG_LINES(3, "SortRewriter::RunImpl(), after:\n" + module->ToString());
  return changed;
}

}  // namespace xla::gpu
