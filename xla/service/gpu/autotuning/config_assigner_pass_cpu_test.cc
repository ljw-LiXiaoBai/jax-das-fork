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

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_replace.h"
#include "xla/backends/autotuner/backends.pb.h"
#include "xla/backends/autotuner/codegen_backend.h"
#include "xla/backends/autotuner/mock_codegen_backend.h"
#include "xla/backends/gpu/autotuner/legacy_cache.h"
#include "xla/backends/gpu/target_config/target_config.h"
#include "xla/hlo/evaluator/hlo_evaluator.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/literal_util.h"
#include "xla/service/executable.h"
#include "xla/service/gpu/autotuning/config_assigner_pass.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/hlo_verifier.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/device_description.pb.h"
#include "xla/stream_executor/platform_id.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla.pb.h"

namespace xla::gpu {
namespace {

TEST(ConfigAssignerPassCpuTest, FilteredExplicitAllowlistDoesNotCallFactory) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto target, GpuTargetConfig::FromProto(se::GpuTargetConfigProto()));
  DebugOptions options;
  options.set_xla_gpu_cublas_fallback(true);
  options.set_xla_gpu_experimental_disable_binary_libraries(true);
  options.add_xla_gpu_experimental_autotune_backends(
      autotuner::ROCBLAS_FISSION);
  auto get_backends = [&] {
    return ConfigAssignerPass::GetEnabledBackends(nullptr, nullptr, &target,
                                                  nullptr, options, nullptr, {},
                                                  nullptr, se::PlatformId{});
  };
  TF_ASSERT_OK_AND_ASSIGN(auto enabled, get_backends());
  EXPECT_TRUE(enabled.empty());

  target.device_description.set_rocm_compute_capability("gfx936");
  options.set_xla_gpu_experimental_disable_binary_libraries(false);
  EXPECT_FALSE(get_backends().ok());
  options.set_xla_gpu_cublas_fallback(false);
  TF_ASSERT_OK_AND_ASSIGN(auto without_fallback, get_backends());
  EXPECT_TRUE(without_fallback.empty());

  options.clear_xla_gpu_experimental_autotune_backends();
  EXPECT_FALSE(get_backends().ok());
}

class BlasFissionConfigAssignerCpuTest : public HloHardwareIndependentTestBase {
 protected:
  void CheckSelection(bool cached, bool allow_fallback, bool use_default) {
    using absl_testing::IsOk;
    using ::testing::_;
    using ::testing::Return;
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
      HloModule module
      computation {
        lhs = s8[16,32] parameter(0)
        rhs = s8[32,16] parameter(1)
        ROOT dot = s32[16,16] dot(lhs, rhs),
            lhs_contracting_dims={1}, rhs_contracting_dims={0}
      }
      ENTRY main {
        lhs = s8[16,32] parameter(0)
        rhs = s8[32,16] parameter(1)
        ROOT fusion = s32[16,16] fusion(lhs, rhs), kind=kCustom,
            calls=computation,
            backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
      }
    )"));
    TF_ASSERT_OK_AND_ASSIGN(
        auto target, GpuTargetConfig::FromProto(se::GpuTargetConfigProto()));
    target.device_description.set_rocm_compute_capability("gfx936");
    DebugOptions options;
    options.set_xla_gpu_cublas_fallback(allow_fallback);
    options.set_xla_gpu_autotune_level(0);
    options.set_xla_gpu_deterministic_ops(true);

    LegacyCache cache("", options.xla_gpu_experimental_autotune_cache_mode(),
                      target.device_description);
    cache.ClearCache();
    if (cached) {
      LegacyCache::Config config;
      config.codegen_backend = autotuner::ROCBLAS_FISSION;
      auto* root = module->entry_computation()->root_instruction();
      ASSERT_THAT(cache.Insert(root, config), IsOk());
      ASSERT_TRUE(cache.Lookup(root).has_value());
    }

    auto rocblas = std::make_unique<testing::NiceMock<MockCodegenBackend>>();
    ON_CALL(*rocblas, name()).WillByDefault(Return("rocblas_fission"));
    ON_CALL(*rocblas, backend())
        .WillByDefault(Return(autotuner::ROCBLAS_FISSION));
    EXPECT_CALL(*rocblas, GetSupportedConfigs).Times(0);
    EXPECT_CALL(*rocblas, GetDefaultConfig).Times(0);
    if (allow_fallback) {
      EXPECT_CALL(*rocblas, ApplyConfig(_, _))
          .WillOnce(Return(absl::OkStatus()));
    } else {
      EXPECT_CALL(*rocblas, ApplyConfig(_, _)).Times(0);
    }

    auto triton = std::make_unique<testing::NiceMock<MockCodegenBackend>>();
    ON_CALL(*triton, name()).WillByDefault(Return("triton"));
    ON_CALL(*triton, backend()).WillByDefault(Return(autotuner::TRITON));
    if (!allow_fallback) {
      std::vector<std::unique_ptr<BackendConfig>> configs;
      configs.push_back(std::make_unique<BackendConfig>());
      EXPECT_CALL(*triton, GetSupportedConfigs)
          .WillOnce(Return(std::move(configs)));
      if (use_default) {
        EXPECT_CALL(*triton, Compile(_, _))
            .WillOnce(Return(absl::InternalError("compile failed")));
        EXPECT_CALL(*triton, GetDefaultConfig)
            .WillOnce(Return(std::make_unique<BackendConfig>()));
      } else {
        EXPECT_CALL(*triton, Compile(_, _))
            .WillOnce(Return(std::unique_ptr<Executable>()));
        EXPECT_CALL(*triton, GetDefaultConfig).Times(0);
      }
      EXPECT_CALL(*triton, ApplyConfig(_, _))
          .WillOnce(Return(absl::OkStatus()));
    } else {
      EXPECT_CALL(*triton, GetSupportedConfigs).Times(0);
      EXPECT_CALL(*triton, ApplyConfig(_, _)).Times(0);
    }

    std::vector<std::unique_ptr<CodegenBackend>> backends;
    backends.push_back(std::move(rocblas));
    backends.push_back(std::move(triton));
    TF_ASSERT_OK_AND_ASSIGN(
        auto pass, ConfigAssignerPass::Create(
                       [&backends] { return std::move(backends); }, options,
                       target.device_description.gpu_compute_capability(),
                       nullptr, nullptr, &target, nullptr, nullptr, {}));
    EXPECT_THAT(pass->Run(module.get(), {}), absl_testing::IsOkAndHolds(true));
    cache.ClearCache();
  }
};

TEST_F(BlasFissionConfigAssignerCpuTest, RespectsFallbackOnCacheHit) {
  CheckSelection(/*cached=*/true, /*allow_fallback=*/true,
                 /*use_default=*/false);
  CheckSelection(/*cached=*/true, /*allow_fallback=*/false,
                 /*use_default=*/false);
}

TEST_F(BlasFissionConfigAssignerCpuTest, ExcludesBackendWithoutAutotuning) {
  CheckSelection(/*cached=*/false, /*allow_fallback=*/false,
                 /*use_default=*/false);
  CheckSelection(/*cached=*/false, /*allow_fallback=*/false,
                 /*use_default=*/true);
}

TEST(ConfigAssignerPassCpuTest, ReusesRegularRowsWithCompatibleSemantics) {
  int checked = 0, evaluated = 0;
  for (const char* dtype : {"f32", "f16", "bf16"}) {
    for (int group : {1, 2, 3, 4, 16}) {
      for (int producer : {0, 1, 2, 3}) {
        for (int special = 0; special < 10; ++special) {
          std::string hlo = R"(
HloModule row_reuse
wrapped {
  x = $D[2,3]{$L} parameter(0)
  ROOT b = $D[2,$G,3]{$B} broadcast(x), dimensions={0,2}
}
row_fusion {
  x = $D[2,3]{$L} parameter(0)
  b = $D[2,$G,3]{$B} broadcast(x), dimensions={0,2}
  ROOT r = $D[$M,3]{1,0} bitcast(b)
}
ENTRY main {
  $INPUT
  w = $D[3,3]{1,0} parameter(1)
  call = ($D[$M,3]{$O}, s8[64]{0}) custom-call(r,w), custom_call_target="__cublas$lt$matmul",
    backend_config={"gemm_backend_config":{"alpha_real":1,"alpha_imag":0,"beta":0,"epilogue":"DEFAULT","selected_algorithm":"89","lhs_stride":"$S","rhs_stride":"9","dot_dimension_numbers":{"lhs_contracting_dimensions":["1"],"rhs_contracting_dimensions":["0"]},"precision_config":{"operand_precision":["DEFAULT","DEFAULT"]}}}
  ROOT output = $D[$M,3]{$O} get-tuple-element(call), index=0
}
)";
          std::string input;
          if (producer == 0)
            input =
                "x = $D[2,3]{$L} parameter(0)\nb = $D[2,$G,3]{$B} "
                "broadcast(x), dimensions={0,2}\nr = $D[$M,3]{1,0} bitcast(b)";
          if (producer == 1)
            input =
                "x = $D[2,3]{$L} parameter(0)\nr = $D[$M,3]{1,0} fusion(x), "
                "kind=kLoop, calls=row_fusion";
          if (producer == 2)
            input =
                "x = $D[2,3]{$L} parameter(0)\nb = $D[2,$G,3]{$B} fusion(x), "
                "kind=kLoop, calls=wrapped\nr = $D[$M,3]{1,0} bitcast(b)";
          if (producer == 3) input = "r = $D[$M,3]{1,0} parameter(0)";
          hlo = absl::StrReplaceAll(hlo, {{"$INPUT", input}});
          hlo = absl::StrReplaceAll(hlo,
                                    {{"$D", dtype},
                                     {"$G", std::to_string(group)},
                                     {"$M", std::to_string(2 * group)},
                                     {"$S", std::to_string(6 * group)},
                                     {"$L", special == 3 ? "0,1" : "1,0"},
                                     {"$B", special == 8 ? "1,2,0" : "2,1,0"},
                                     {"$O", special == 9 ? "0,1" : "1,0"}});
          auto parsed = ParseAndReturnUnverifiedModule(hlo);
          ASSERT_TRUE(parsed.ok());
          auto module = std::move(*parsed);
          auto* call =
              module->entry_computation()->GetInstructionWithName("call");
          ASSERT_TRUE(call != nullptr);
          auto config = call->backend_config<gpu::GpuBackendConfig>();
          ASSERT_TRUE(config.ok());
          if (special == 1) config->mutable_gemm_backend_config()->set_beta(1);
          if (special == 2)
            config->mutable_gemm_backend_config()->set_epilogue(
                gpu::GemmBackendConfig::RELU);
          ASSERT_TRUE(call->set_backend_config(*config).ok());
          if (special == 4)
            Cast<HloCustomCallInstruction>(call)
                ->set_custom_call_has_side_effect(true);
          if (special == 5)
            call->set_output_to_operand_aliasing({{{0}, {0, {}}}});
          if (special == 6)
            ASSERT_TRUE(
                call->mutable_operand(1)->AddControlDependencyTo(call).ok());
          if (special == 7)
            call->set_sharding(HloSharding::SingleTuple(
                call->shape(), HloSharding::Replicate()));
          {
            auto verified = HloVerifier(true, false).Run(module.get());
            if (!verified.ok()) {
              FAIL() << dtype << " group=" << group << " producer=" << producer
                     << " special=" << special << " " << verified.status();
            }
          }
          bool expected = std::string(dtype) == "f32" && group > 1 &&
                          producer != 3 && special == 0;
          auto before = module->Clone();
          auto changed = gpu::DeduplicateRegularRowGemm(call);
          ASSERT_TRUE(changed.ok());
          ASSERT_TRUE((*changed != call) == expected);
          {
            auto verified = HloVerifier(true, false).Run(module.get());
            if (!verified.ok()) {
              FAIL() << dtype << " group=" << group << " producer=" << producer
                     << " special=" << special << " " << verified.status();
            }
          }
          auto again = gpu::DeduplicateRegularRowGemm(*changed);
          ASSERT_TRUE(again.ok());
          ASSERT_TRUE(*again == *changed);
          if (expected) {
            ASSERT_TRUE((*changed)->operand(0)->shape().dimensions(0) == 2);
            ASSERT_TRUE((*changed)->shape().tuple_shapes(0).dimensions(0) == 2);
            ASSERT_TRUE(module->entry_computation()
                            ->root_instruction()
                            ->shape()
                            .dimensions(0) == 2 * group);
            auto after_config =
                (*changed)->backend_config<gpu::GpuBackendConfig>();
            ASSERT_TRUE(after_config.ok());
            ASSERT_TRUE(after_config->gemm_backend_config()
                            .precision_config()
                            .SerializeAsString() ==
                        config->gemm_backend_config()
                            .precision_config()
                            .SerializeAsString());
            ASSERT_TRUE(
                !after_config->gemm_backend_config().has_selected_algorithm());
            Literal x = LiteralUtil::CreateR2<float>(
                {{0.125f, -3.5f, 7.0f}, {-0.25f, 9.0f, -1.5f}});
            Literal w = LiteralUtil::CreateR2<float>({{0.5f, -2.25f, 1.0f},
                                                      {-1.0f, 0.25f, 3.0f},
                                                      {2.0f, -4.0f, 0.5f}});
            auto evaluator = []() {
              auto eval = std::make_unique<HloEvaluator>();
              eval->set_custom_call_handler(
                  [](const HloInstruction* instruction,
                     absl::Span<const Literal*> inputs)
                      -> absl::StatusOr<Literal> {
                    Literal out(instruction->shape().tuple_shapes(0));
                    for (int64_t i = 0; i < out.shape().dimensions(0); ++i)
                      for (int64_t j = 0; j < 3; ++j) {
                        float value = 0;
                        for (int64_t k = 0; k < 3; ++k)
                          value += inputs[0]->Get<float>({i, k}) *
                                   inputs[1]->Get<float>({k, j});
                        out.Set<float>({i, j}, value);
                      }
                    Literal scratch = LiteralUtil::CreateR1<int8_t>(
                        std::vector<int8_t>(64, 0));
                    return LiteralUtil::MakeTuple({&out, &scratch});
                  });
              return eval;
            };
            auto a = evaluator()->Evaluate(*before, {&x, &w});
            ASSERT_TRUE(a.ok());
            auto b = evaluator()->Evaluate(*module, {&x, &w});
            ASSERT_TRUE(b.ok());
            ASSERT_TRUE(a->size_bytes() == b->size_bytes());
            ASSERT_TRUE(std::memcmp(a->untyped_data(), b->untyped_data(),
                                    a->size_bytes()) == 0);
            ++evaluated;
          }
          ++checked;
        }
      }
    }
  }
  EXPECT_EQ(checked, 600);
  EXPECT_EQ(evaluated, 12);
}

enum class ExpertGemmKind { kBatched, kGrouped, kSeparate };

absl::Status CheckDistinctExpertWeights(int experts, ExpertGemmKind kind,
                                        int repeats, bool signed_weights,
                                        bool empty_group) {
  const bool separate = kind == ExpertGemmKind::kSeparate;
  std::vector<int> sizes(experts, 2);
  if (empty_group) {
    sizes.front() = 0;
    sizes.back() = 4;
  }
  const int rows = 2 * experts * (separate ? repeats : 1);
  std::string hlo = "HloModule distinct_experts\nENTRY main {\n"
                    "x = f32[2,2]{1,0} parameter(0)\n";
  if (separate) {
    if (repeats > 1) {
      absl::StrAppend(&hlo, "b = f32[2,", repeats,
                      ",2]{2,1,0} broadcast(x), dimensions={0,2}\n", "r = f32[",
                      2 * repeats, ",2]{1,0} bitcast(b)\n");
    }
    for (int e = 0; e < experts; ++e) {
      absl::StrAppend(
          &hlo, "w", e, " = f32[2,2]{1,0} parameter(", e + 1, ")\ncall", e,
          " = (f32[", 2 * repeats, ",2]{1,0}, s8[0]{0}) custom-call(",
          repeats > 1 ? "r" : "x", ", w", e,
          "), custom_call_target=\"__cublas$lt$matmul\", "
          "backend_config={\"gemm_backend_config\":{\"alpha_real\":1,\"beta\":"
          "0,\"epilogue\":\"DEFAULT\",\"selected_algorithm\":\"0\",\"dot_"
          "dimension_numbers\":{\"lhs_contracting_dimensions\":[\"1\"],\"rhs_"
          "contracting_dimensions\":[\"0\"]},\"precision_config\":{\"operand_"
          "precision\":[\"DEFAULT\",\"DEFAULT\"]}}}\n",
          "out", e, " = f32[", 2 * repeats, ",2]{1,0} get-tuple-element(call",
          e, "), index=0\n");
    }
    absl::StrAppend(&hlo, "ROOT result = f32[", rows, ",2]{1,0} concatenate(");
    for (int e = 0; e < experts; ++e)
      absl::StrAppend(&hlo, e ? "," : "", "out", e);
    absl::StrAppend(&hlo, "), dimensions={0}\n}\n");
  } else {
    absl::StrAppend(&hlo, "w = f32[", experts,
                    ",2,2]{2,1,0} parameter(1)\nb = f32[", experts,
                    ",2,2]{2,1,0} broadcast(x), dimensions={1,2}\n");
    if (kind == ExpertGemmKind::kBatched) {
      absl::StrAppend(
          &hlo, "call = (f32[", experts,
          ",2,2]{2,1,0}, s8[0]{0}) custom-call(b,w), "
          "custom_call_target=\"__cublas$lt$matmul\", "
          "backend_config={\"gemm_backend_config\":{\"alpha_real\":1,\"beta\":"
          "0,\"dot_dimension_numbers\":{\"lhs_batch_dimensions\":[\"0\"],\"rhs_"
          "batch_dimensions\":[\"0\"],\"lhs_contracting_dimensions\":[\"2\"],"
          "\"rhs_contracting_dimensions\":[\"1\"]}}}\n",
          "out = f32[", experts,
          ",2,2]{2,1,0} get-tuple-element(call), index=0\n",
          "ROOT result = f32[", rows, ",2]{1,0} reshape(out)\n}\n");
    } else {
      absl::StrAppend(&hlo, "r = f32[", rows,
                      ",2]{1,0} bitcast(b)\nsizes = s32[", experts,
                      "]{0} constant({");
      for (int e = 0; e < experts; ++e)
        absl::StrAppend(&hlo, e ? "," : "", sizes[e]);
      absl::StrAppend(
          &hlo, "})\nROOT call = f32[", rows,
          ",2]{1,0} custom-call(r,w,sizes), "
          "custom_call_target=\"__cublas$lt$groupedMatmul\", "
          "backend_config={\"grouped_gemm_backend_config\":{\"gemm_backend_"
          "config\":{\"alpha_real\":1,\"beta\":0,\"dot_dimension_numbers\":{"
          "\"lhs_contracting_dimensions\":[\"1\"],\"rhs_contracting_"
          "dimensions\":[\"1\"]}},\"ragged_dot_dimension_numbers\":{\"dot_"
          "dimension_numbers\":{\"lhs_contracting_dimensions\":[\"1\"],\"rhs_"
          "contracting_dimensions\":[\"1\"]},\"lhs_ragged_dimensions\":[\"0\"],"
          "\"rhs_group_dimensions\":[\"0\"]}}}\n}\n");
    }
  }
  ABSL_ASSIGN_OR_RETURN(auto module, ParseAndReturnUnverifiedModule(hlo));
  ABSL_RETURN_IF_ERROR(HloVerifier(true, false).Run(module.get()).status());
  auto before = module->Clone();
  const std::string original = module->ToString();
  int rewritten = 0;
  for (HloInstruction *instruction :
       module->entry_computation()->MakeInstructionPostOrder()) {
    if (instruction->opcode() != HloOpcode::kCustomCall)
      continue;
    const HloInstruction *weight = instruction->operand(1);
    ABSL_ASSIGN_OR_RETURN(HloInstruction * result,
                          DeduplicateRegularRowGemm(instruction));
    if (result != instruction) {
      ++rewritten;
      int restorations = 0;
      for (const HloInstruction *candidate :
           module->entry_computation()->instructions()) {
        if (candidate->opcode() != HloOpcode::kBitcast)
          continue;
        const HloInstruction *broadcast = candidate->operand(0);
        if (broadcast->opcode() != HloOpcode::kBroadcast)
          continue;
        const HloInstruction *value = broadcast->operand(0);
        if (value->opcode() == HloOpcode::kGetTupleElement &&
            value->operand(0) == result && value->tuple_index() == 0)
          ++restorations;
      }
      TF_RET_CHECK(restorations == 1);
      TF_RET_CHECK(result->operand(1) == weight);
      TF_RET_CHECK(result->shape().tuple_shapes(0).dimensions(0) == 2);
    }
  }
  TF_RET_CHECK(rewritten == (separate && repeats > 1 ? experts : 0));
  if (rewritten == 0)
    TF_RET_CHECK(module->ToString() == original);
  ABSL_RETURN_IF_ERROR(HloVerifier(true, false).Run(module.get()).status());
  std::vector<Literal> values;
  values.reserve(experts + 1);
  values.push_back(LiteralUtil::CreateR2<float>({{1, 2}, {3, 4}}));
  auto scale = [signed_weights](int e) {
    return static_cast<float>((signed_weights && e % 2 ? -1 : 1) * (e + 1));
  };
  if (separate) {
    for (int e = 0; e < experts; ++e)
      values.push_back(
          LiteralUtil::CreateR2<float>({{scale(e), 0}, {0, scale(e)}}));
  } else {
    Literal weights(ShapeUtil::MakeShape(F32, {experts, 2, 2}));
    for (int e = 0; e < experts; ++e)
      for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
          weights.Set<float>({e, i, j}, i == j ? scale(e) : 0);
    values.push_back(std::move(weights));
  }
  std::vector<const Literal *> args;
  for (const Literal &value : values)
    args.push_back(&value);
  auto evaluate = [&](const HloModule &program) -> absl::StatusOr<Literal> {
    HloEvaluator evaluator;
    evaluator.set_custom_call_handler(
        [](const HloInstruction *call,
           absl::Span<const Literal *> inputs) -> absl::StatusOr<Literal> {
          const bool tuple = call->shape().IsTuple();
          Literal output(tuple ? call->shape().tuple_shapes(0) : call->shape());
          if (inputs.size() == 3) {
            int row = 0;
            for (int e = 0; e < inputs[2]->shape().dimensions(0); ++e) {
              for (int count = 0; count < inputs[2]->Get<int32_t>({e});
                   ++count, ++row) {
                for (int j = 0; j < 2; ++j) {
                  float value = 0;
                  for (int d = 0; d < 2; ++d)
                    value += inputs[0]->Get<float>({row, d}) *
                             inputs[1]->Get<float>({e, d, j});
                  output.Set<float>({row, j}, value);
                }
              }
            }
          } else if (output.shape().dimensions().size() == 3) {
            for (int e = 0; e < output.shape().dimensions(0); ++e)
              for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j) {
                  float value = 0;
                  for (int d = 0; d < 2; ++d)
                    value += inputs[0]->Get<float>({e, i, d}) *
                             inputs[1]->Get<float>({e, d, j});
                  output.Set<float>({e, i, j}, value);
                }
          } else {
            for (int i = 0; i < output.shape().dimensions(0); ++i)
              for (int j = 0; j < 2; ++j) {
                float value = 0;
                for (int d = 0; d < 2; ++d)
                  value += inputs[0]->Get<float>({i, d}) *
                           inputs[1]->Get<float>({d, j});
                output.Set<float>({i, j}, value);
              }
          }
          if (!tuple)
            return output;
          Literal scratch =
              LiteralUtil::CreateR1<int8_t>(std::vector<int8_t>{});
          return LiteralUtil::MakeTuple({&output, &scratch});
        });
    return evaluator.Evaluate(program, args);
  };
  ABSL_ASSIGN_OR_RETURN(Literal expected, evaluate(*before));
  ABSL_ASSIGN_OR_RETURN(Literal actual, evaluate(*module));
  TF_RET_CHECK(expected.size_bytes() == actual.size_bytes());
  TF_RET_CHECK(std::memcmp(expected.untyped_data(), actual.untyped_data(),
                           actual.size_bytes()) == 0);
  int cursor = 0;
  for (int e = 0; e < experts; ++e) {
    const int count = separate ? 2 * repeats : sizes[e];
    for (int i = 0; i < count; ++i, ++cursor)
      for (int j = 0; j < 2; ++j) {
        int xrow = separate ? i / repeats : cursor % 2;
        TF_RET_CHECK(actual.Get<float>({cursor, j}) ==
                     (2 * xrow + j + 1) * scale(e));
      }
  }
  return absl::OkStatus();
}

TEST(ConfigAssignerPassCpuTest, DistinctBatchedExpertWeightsAreNotReused) {
  for (int experts : {2, 3, 4}) {
    for (bool signed_weights : {false, true}) {
      SCOPED_TRACE(
          absl::StrCat("experts=", experts, " signed=", signed_weights));
      ABSL_ASSERT_OK(CheckDistinctExpertWeights(
          experts, ExpertGemmKind::kBatched, 1, signed_weights, false));
    }
  }
}

TEST(ConfigAssignerPassCpuTest, DistinctGroupedExpertWeightsAreNotReused) {
  for (int experts : {2, 3, 4}) {
    for (bool signed_weights : {false, true}) {
      for (bool empty_group : {false, true}) {
        SCOPED_TRACE(absl::StrCat("experts=", experts, " signed=",
                                  signed_weights, " empty=", empty_group));
        ABSL_ASSERT_OK(CheckDistinctExpertWeights(
            experts, ExpertGemmKind::kGrouped, 1, signed_weights, empty_group));
      }
    }
  }
}

TEST(ConfigAssignerPassCpuTest, SeparateExpertWeightsAreNotMerged) {
  for (int experts : {2, 3, 4}) {
    for (bool signed_weights : {false, true}) {
      SCOPED_TRACE(
          absl::StrCat("experts=", experts, " signed=", signed_weights));
      ABSL_ASSERT_OK(CheckDistinctExpertWeights(
          experts, ExpertGemmKind::kSeparate, 1, signed_weights, false));
    }
  }
}

TEST(ConfigAssignerPassCpuTest, RowReuseKeepsEachExpertsWeightAndUsesBitcast) {
  for (int experts : {2, 3, 4}) {
    for (bool signed_weights : {false, true}) {
      for (int repeats : {2, 3, 8}) {
        SCOPED_TRACE(absl::StrCat("experts=", experts, " signed=",
                                  signed_weights, " repeats=", repeats));
        ABSL_ASSERT_OK(
            CheckDistinctExpertWeights(experts, ExpertGemmKind::kSeparate,
                                       repeats, signed_weights, false));
      }
    }
  }
}

absl::Status CheckMeasuredBenefit() {
  const std::vector<double> base{100, 101, 102, 100, 99, 100, 101};
  TF_RET_CHECK(RegularRowGemmMeasuredBenefit(base, {70, 71, 72, 70, 69, 70, 71})
                   .IsAllowed());
  TF_RET_CHECK(RegularRowGemmMeasuredBenefit(base, base).IsForbidden());
  TF_RET_CHECK(RegularRowGemmMeasuredBenefit(base, {97, 98, 99, 97, 96, 97, 98})
                   .IsForbidden());
  TF_RET_CHECK(
      RegularRowGemmMeasuredBenefit(base, {70, 71, 72, 100, 69, 70, 71})
          .IsForbidden());
  TF_RET_CHECK(RegularRowGemmMeasuredBenefit(base, {70, 71, 72, 0, 69, 70, 71})
                   .IsForbidden());
  TF_RET_CHECK(RegularRowGemmMeasuredBenefit(
                   base, {70, 71, 72, std::numeric_limits<double>::infinity(),
                          69, 70, 71})
                   .IsForbidden());
  TF_RET_CHECK(RegularRowGemmMeasuredBenefit(
                   base, {70, 71, 72, std::numeric_limits<double>::quiet_NaN(),
                          69, 70, 71})
                   .IsForbidden());
  TF_RET_CHECK(
      RegularRowGemmMeasuredBenefit({100, 100}, {50, 50}).IsForbidden());
  TF_RET_CHECK(RegularRowGemmMeasuredBenefit(base, {50, 50}).IsForbidden());
  TF_RET_CHECK(
      RegularRowGemmMeasuredBenefit({100, 200, 300, 400, 500, 600, 700},
                                    {90, 190, 290, 390, 490, 590, 690})
          .IsForbidden());
  TF_RET_CHECK(
      RegularRowGemmMeasurementAgreement(200, 80, 190, 70).IsAllowed());
  TF_RET_CHECK(RegularRowGemmMeasurementAgreement(20, 15, 11, 8).IsForbidden());
  TF_RET_CHECK(RegularRowGemmMeasurementAgreement(40000, 27840, 31580, 21430)
                   .IsForbidden());
  TF_RET_CHECK(
      RegularRowGemmMeasurementAgreement(100, 90, 100, 110).IsForbidden());
  TF_RET_CHECK(
      RegularRowGemmMeasurementAgreement(100, 90, 90, 80).IsForbidden());
  TF_RET_CHECK(
      RegularRowGemmMeasurementAgreement(100, 50, 0, 40).IsForbidden());
  return absl::OkStatus();
}

absl::Status CheckMeasuredSelection(int mode) {
  const std::string hlo = R"(
HloModule cost_selection
ENTRY main {
 x = f32[2,3]{1,0} parameter(0)
 w = f32[3,5]{1,0} parameter(1)
 b = f32[2,4,3]{2,1,0} broadcast(x), dimensions={0,2}
 r = f32[8,3]{1,0} bitcast(b)
 call = (f32[8,5]{1,0}, s8[0]{0}) custom-call(r,w), custom_call_target="__cublas$lt$matmul", backend_config={"gemm_backend_config":{"alpha_real":1,"beta":0,"epilogue":"DEFAULT","selected_algorithm":"9","dot_dimension_numbers":{"lhs_contracting_dimensions":["1"],"rhs_contracting_dimensions":["0"]}}}
 ROOT out = f32[8,5]{1,0} get-tuple-element(call), index=0
}
)";
  ABSL_ASSIGN_OR_RETURN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto* entry = module->entry_computation();
  auto* call = entry->root_instruction()->mutable_operand(0);
  const HloInstruction* rhs = call->operand(1);
  if (mode == 4) {  // Another consumer needs the original expanded input.
    auto* extra = entry->AddInstruction(HloInstruction::CreateUnary(
        call->operand(0)->shape(), HloOpcode::kNegate,
        call->mutable_operand(0)));
    entry->set_root_instruction(
        entry->AddInstruction(
            HloInstruction::CreateTuple({entry->root_instruction(), extra})),
        true);
  }
  if (mode == 5) {  // Scratch is observable.
    auto* scratch =
        entry->AddInstruction(HloInstruction::CreateGetTupleElement(call, 1));
    entry->set_root_instruction(
        entry->AddInstruction(
            HloInstruction::CreateTuple({entry->root_instruction(), scratch})),
        true);
  }
  if (mode == 6)
    ABSL_RETURN_IF_ERROR(
        entry->parameter_instruction(1)->AddControlDependencyTo(call));
  *module->mutable_entry_computation_layout() =
      module->compute_computation_layout();
  const std::string before = module->ToString();
  bool tuned = false, evaluated = false;
  ABSL_ASSIGN_OR_RETURN(
      bool changed,
      SelectRegularRowGemm(
          call,
          [&](HloInstruction* compact) -> absl::Status {
            tuned = true;
            TF_RET_CHECK(module->ToString() == before);
            TF_RET_CHECK(compact->shape().tuple_shapes(0).dimensions(0) == 2);
            TF_RET_CHECK(compact->operand(1)->opcode() ==
                         HloOpcode::kParameter);
            if (mode == 2) return absl::InternalError("test tuning failed");
            ABSL_ASSIGN_OR_RETURN(auto config,
                                  compact->backend_config<GpuBackendConfig>());
            config.mutable_gemm_backend_config()->set_selected_algorithm(27);
            config.mutable_gemm_backend_config()->set_autotune_workspace_size(
                128);
            *compact->mutable_shape()->mutable_tuple_shapes(1) =
                ShapeUtil::MakeShape(S8, {128});
            return compact->set_backend_config(config);
          },
          [&](const HloModule& original,
              const HloModule& candidate) -> absl::StatusOr<Decision> {
            evaluated = true;
            TF_RET_CHECK(module->ToString() == before);
            TF_RET_CHECK(ShapeUtil::Equal(
                original.entry_computation()->root_instruction()->shape(),
                candidate.entry_computation()->root_instruction()->shape()));
            TF_RET_CHECK(original.entry_computation()->num_parameters() == 2);
            TF_RET_CHECK(candidate.entry_computation()->num_parameters() == 2);
            for (int i = 0; i < 2; ++i)
              TF_RET_CHECK(ShapeUtil::Equal(original.entry_computation()
                                                ->parameter_instruction(i)
                                                ->shape(),
                                            candidate.entry_computation()
                                                ->parameter_instruction(i)
                                                ->shape()));
            TF_RET_CHECK(original.ToString().find("f32[2,4,3]") !=
                         std::string::npos);
            TF_RET_CHECK(candidate.ToString().find("f32[2,4,5]") !=
                         std::string::npos);
            if (mode == 3) return absl::InternalError("test profiling failed");
            return mode == 0
                       ? Decision::Allow()
                       : Decision::Forbid("test output mismatch or no benefit");
          }));
  TF_RET_CHECK(changed == (mode == 0));
  TF_RET_CHECK(tuned == (mode < 4));
  TF_RET_CHECK(evaluated == (mode < 4 && mode != 2));
  if (!changed)
    TF_RET_CHECK(module->ToString() == before);
  else {
    int compact_count = 0;
    for (auto* value : entry->instructions())
      if (value->opcode() == HloOpcode::kCustomCall) {
        ++compact_count;
        TF_RET_CHECK(value->operand(1) == rhs);
        TF_RET_CHECK(value->shape().tuple_shapes(0).dimensions(0) == 2);
        TF_RET_CHECK(value->shape().tuple_shapes(1).dimensions(0) == 128);
        ABSL_ASSIGN_OR_RETURN(auto config,
                              value->backend_config<GpuBackendConfig>());
        TF_RET_CHECK(config.gemm_backend_config().selected_algorithm() == 27);
      }
    TF_RET_CHECK(compact_count == 1);
  }
  ABSL_RETURN_IF_ERROR(HloVerifier(true, false).Run(module.get()).status());
  return absl::OkStatus();
}

TEST(ConfigAssignerPassCpuTest, MeasuredRowReuseRequiresStableBenefit) {
  ABSL_ASSERT_OK(CheckMeasuredBenefit());
}
TEST(ConfigAssignerPassCpuTest, MeasuredRowReuseCommitsWinningAlgorithm) {
  ABSL_ASSERT_OK(CheckMeasuredSelection(0));
}
TEST(ConfigAssignerPassCpuTest, MeasuredRowReuseRetainsOriginalOnFailure) {
  for (int mode : {1, 2, 3}) ABSL_ASSERT_OK(CheckMeasuredSelection(mode));
}
TEST(ConfigAssignerPassCpuTest,
     MeasuredRowReusePreservesSharedAndObservableValues) {
  for (int mode : {4, 5, 6}) ABSL_ASSERT_OK(CheckMeasuredSelection(mode));
}

enum class RowCase {
  kWin,
  kReject,
  kProfilerError,
  kSplitK,
  kShared,
  kTiny,
  kPrecision,
  kWrongAxis,
  kNoProfiler,
  kTuneError,
  kTunedSplitK,
  kOtherBackend
};

absl::Status CheckTritonRows(RowCase mode) {
  std::string hlo = R"(
HloModule row_test
projection {
  w = f32[3,2]{1,0} parameter(0)
  g = f32[4]{0} parameter(1)
  x = f32[2,3]{1,0} parameter(2)
  bx = f32[2,2,3]{2,1,0} broadcast(x), dimensions={0,2}
  v = f32[4,3]{1,0} bitcast(bx)
  d = f32[4,2]{1,0} dot(v,w), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  bg = f32[4,2]{1,0} broadcast(g), dimensions={0}
  ROOT y = f32[4,2]{1,0} multiply(d,bg)
}
combine {
  p = f32[4,2]{1,0} parameter(0)
  a = f32[2,2]{1,0} slice(p), slice={[0:4:2],[0:2]}
  b = f32[2,2]{1,0} slice(p), slice={[1:4:2],[0:2]}
  ROOT sum = f32[2,2]{1,0} add(a,b)
}
ENTRY main {
  x = f32[2,3]{1,0} parameter(0)
  w = f32[3,2]{1,0} parameter(1)
  g = f32[4]{0} parameter(2)
  mm = f32[4,2]{1,0} fusion(w,g,x), kind=kCustom, calls=projection, backend_config={"fusion_backend_config":{"kind":"__triton_gemm","triton_gemm_config":{"block_m":"2","block_k":"8","block_n":"16","split_k":"1","group_size":"4"}}}
  ROOT out = f32[2,2]{1,0} fusion(mm), kind=kLoop, calls=combine
}
)";
  if (mode == RowCase::kWrongAxis) hlo.replace(hlo.find("{0,2}"), 5, "{1,2}");
  if (mode == RowCase::kPrecision)
    hlo.insert(hlo.find("\n  bg ="), ", operand_precision={highest,highest}");
  ABSL_ASSIGN_OR_RETURN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto* entry = module->entry_computation();
  auto* loop = entry->root_instruction();
  auto* gemm = loop->mutable_operand(0);
  ABSL_ASSIGN_OR_RETURN(auto backend, gemm->backend_config<GpuBackendConfig>());
  auto* config = backend.mutable_fusion_backend_config();
  if (mode == RowCase::kSplitK)
    config->mutable_triton_gemm_config()->set_split_k(2);
  if (mode == RowCase::kTiny)
    config->mutable_triton_gemm_config()->set_block_m(4);
  if (mode == RowCase::kOtherBackend) config->set_kind("__other");
  ABSL_RETURN_IF_ERROR(gemm->set_backend_config(backend));
  if (mode == RowCase::kShared) {
    entry->set_root_instruction(
        entry->AddInstruction(HloInstruction::CreateTuple({loop, gemm})), true);
  }
  const auto before = module->Clone();
  const std::string text = module->ToString();
  bool measured = false;
  RegularRowGemmEvaluator evaluate =
      [&](const HloModule& baseline,
          const HloModule& candidate) -> absl::StatusOr<Decision> {
    measured = true;
    TF_RET_CHECK(module->ToString() == text);
    TF_RET_CHECK(baseline.entry_computation()->num_parameters() == 3);
    TF_RET_CHECK(candidate.entry_computation()->num_parameters() == 3);
    TF_RET_CHECK(candidate.ToString().find("f32[2,2,2]") != std::string::npos);
    if (mode == RowCase::kProfilerError)
      return absl::InternalError("test profiler failed");
    if (mode == RowCase::kReject)
      return Decision::Forbid("test output differs");
    return Decision::Allow();
  };
  if (mode == RowCase::kNoProfiler) evaluate = nullptr;
  bool tuned = false;
  auto tune = [&](HloInstruction* compact) -> absl::Status {
    tuned = true;
    TF_RET_CHECK(module->ToString() == text);
    ABSL_ASSIGN_OR_RETURN(auto pending,
                          compact->backend_config<GpuBackendConfig>());
    TF_RET_CHECK(!pending.fusion_backend_config().has_triton_gemm_config());
    if (mode == RowCase::kTuneError)
      return absl::InternalError("test tuning failed");
    auto* tile = config->mutable_triton_gemm_config();
    tile->set_group_size(2);
    if (mode == RowCase::kTunedSplitK) tile->set_split_k(2);
    return compact->set_backend_config(backend);
  };
  ABSL_ASSIGN_OR_RETURN(bool changed,
                        SelectRepeatedTritonGemm(gemm, tune, evaluate));
  TF_RET_CHECK(tuned == (measured || mode == RowCase::kTuneError ||
                         mode == RowCase::kTunedSplitK));
  TF_RET_CHECK(measured == (mode == RowCase::kWin || mode == RowCase::kReject ||
                            mode == RowCase::kProfilerError));
  TF_RET_CHECK(changed == (mode == RowCase::kWin));
  if (!changed) {
    TF_RET_CHECK(module->ToString() == text);
    return absl::OkStatus();
  }
  ABSL_RETURN_IF_ERROR(HloVerifier(true, false).Run(module.get()).status());
  TF_RET_CHECK(loop->operand_count() == 2);
  for (auto* op : loop->operands()) {
    if (op->opcode() == HloOpcode::kParameter) continue;
    TF_RET_CHECK(op->IsCustomFusion());
    TF_RET_CHECK(op->shape().dimensions(0) == 2);
    ABSL_ASSIGN_OR_RETURN(auto winner, op->backend_config<GpuBackendConfig>());
    TF_RET_CHECK(winner.SerializeAsString() == backend.SerializeAsString());
  }
  Literal x = LiteralUtil::CreateR2<float>({{1, -2, 3}, {4, 5, -6}});
  Literal w = LiteralUtil::CreateR2<float>({{2, 1}, {4, 3}, {5, -1}});
  Literal g = LiteralUtil::CreateR1<float>({0.25f, 0.75f, 0.5f, -0.125f});
  std::vector<const Literal*> args{&x, &w, &g};
  ABSL_ASSIGN_OR_RETURN(Literal expected,
                        HloEvaluator().Evaluate(*before, args));
  ABSL_ASSIGN_OR_RETURN(Literal actual, HloEvaluator().Evaluate(*module, args));
  TF_RET_CHECK(expected.size_bytes() == actual.size_bytes());
  TF_RET_CHECK(std::memcmp(expected.untyped_data(), actual.untyped_data(),
                           actual.size_bytes()) == 0);
  return absl::OkStatus();
}

TEST(ConfigAssignerPassCpuTest, CompactTritonCommitsMeasuredTileAndWeights) {
  ABSL_ASSERT_OK(CheckTritonRows(RowCase::kWin));
}

TEST(ConfigAssignerPassCpuTest, CompactTritonRetainsOriginalOnRejection) {
  for (auto mode :
       {RowCase::kReject, RowCase::kProfilerError, RowCase::kSplitK,
        RowCase::kShared, RowCase::kTiny, RowCase::kPrecision,
        RowCase::kWrongAxis, RowCase::kNoProfiler, RowCase::kTuneError,
        RowCase::kTunedSplitK, RowCase::kOtherBackend}) {
    ABSL_ASSERT_OK(CheckTritonRows(mode));
  }
}

} // namespace
} // namespace xla::gpu
