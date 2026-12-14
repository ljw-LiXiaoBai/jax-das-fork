#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon Information Technology Co., Ltd., 2026.

# Usage:
#   build_tools/hcu/run_xla_full_ci.sh --config=hcu --config=ci_single_gpu [extra bazel flags...]
#   build_tools/hcu/run_xla_full_ci.sh --config=hcu --config=ci_multi_gpu  [extra bazel flags...]
#
# Build/test split (both modes share the Bazel cache below):
#   --build   Build the test binaries only (--build_tests_only), run nothing.
#   --test    Build what is missing and run the tests. This is the default.
#
# Environment overrides:
#   DTK_DIR                  DTK installation, default /opt/dtk
#   AILLVM_DIR               HCU LLVM installation, default ${DTK_DIR}/aillvm
#   ARTIFACTS_DIR            run artifact logs, default <workspace>/ci-artifacts
#   MAX_JOBS                 bazel --jobs
#   HIP_VISIBLE_DEVICES      cards this run may use, unset means every card

set -ex

SCRIPT_DIR=$(realpath "$(dirname "$0")")
WORKSPACE_DIR=$(realpath "${SCRIPT_DIR}/../..")

DTK_DIR="${DTK_DIR:-/opt/dtk}"
AILLVM_DIR="${AILLVM_DIR:-${DTK_DIR}/aillvm}"
HCU_CLANG="${AILLVM_DIR}/bin/clang"

if [[ ! -x "${HCU_CLANG}" ]]; then
    echo "HCU LLVM clang not found: ${HCU_CLANG}" >&2
    echo "Set AILLVM_DIR=/path/to/aillvm." >&2
    exit 1
fi

EXCLUDED_TESTS=(
# hcu support MaxGridDim to 2147483647 but rocm just support 65535
    "GpuKernelTilingTest.ReductionInputTooLarge"
# The HipnnConvolution_1257 algorithm in convolution_test exhibits FP32-to-FP16 conversion mismatches against the IEEE standard
# This behavior is intentionally designed in DTK, so the test is skipped
    "Convolve2D_1x3x3x5_3x3x5x3_Valid/1.Types"
# gpu_hlo_schedule_test abort on test exit, wait DTK fix
    "GpuHloScheduleParameterizedTest/*"
# Tiling params not support on rocm for too large shard memory using
    "TritonFusionNumericsVerifierTestSuite/TritonFusionNumericsVerifierTest.VerifyMultipleNestedFusionNumerics/*"
# HCU Triton backend cannot legalize the f8e5m2->f32 upcast
    "DotTestTestSuite/DotTest.IsTritonSupportedExecutesCorrectlyForDot/f8e5m2_dot"
# Align with rocm upstream excluded tests
    "MxScaledDotExecutionTest.MxFp4Fp8MixedBatchedCorrectness"
    "NumericTestsForBlas/NumericTestsForBlas.Infinity/dot_tf32_tf32_f32_x3"
    "HloOpProfilerTest.BasicMeasurementsAreCorrect"
    "PrngTest.PassInGlobalRngSeed"
    "ConvolutionTest.Convolve3D_1x4x2x3x3_2x2x2x3x3_Valid*"
    "ConvolutionTest.Convolve_1x1x4x4_1x1x2x2_Valid*"
    "ConvolutionTest.Convolve_1x1x4x4_1x1x2x2_Same*"
    "ConvolutionTest.Convolve_1x1x4x4_1x1x3x3_Same*"
    "StreamExecutorGpuClientTest.NumaNode"
)

HCU_PROFILER_ENABLED=0
if bash "${SCRIPT_DIR}/hcu_utils.sh" profiler_supported "${DTK_DIR}"; then
    HCU_PROFILER_ENABLED=1
else
    EXCLUDED_TESTS+=(
        "HloOpProfilerTest.*"
        "MatmulPerfTableGenTest.ProfilesSmallMatmul"
        "CommandBufferProfilingTestSuite/CommandBufferProfilingTest.*"
    )
fi

TAG_FILTERS=$(HCU_PROFILER_ENABLED="${HCU_PROFILER_ENABLED}" bash "${SCRIPT_DIR}/hcu_tag_filters.sh")

TARGET_SET_ARGS=()
PASSTHROUGH_ARGS=()
BUILD_ONLY=0
GPU_MODE="single_gpu"
for arg in "$@"; do
    case "$arg" in
        --build)
            BUILD_ONLY=1
            ;;
        --test)
            BUILD_ONLY=0
            ;;
        --local_test_jobs=*)
            LOCAL_TEST_JOBS=${arg#--local_test_jobs=}
            ;;
        --config=ci_multi_gpu)
            TAG_FILTERS="${TAG_FILTERS},multi_gpu"
            GPU_MODE="multi_gpu"
            PASSTHROUGH_ARGS+=("$arg")
            ;;
        --config=ci_single_gpu)
            TAG_FILTERS="${TAG_FILTERS},requires-gpu-rocm,requires-gpu-amd,-multi_gpu"
            GPU_MODE="single_gpu"
            PASSTHROUGH_ARGS+=("$arg")
            ;;
        --config=hcu_sgpu|--config=hcu_mgpu)
            TARGET_SET_ARGS+=("$arg")
            ;;
        *)
            PASSTHROUGH_ARGS+=("$arg")
            ;;
    esac
done

COMMAND_ARGS=(test --config=hcu_test)
TARGET_PATTERN_ARGS=()
MODE_ARGS=()
if ((BUILD_ONLY)); then
    COMMAND_ARGS=(build)
    MODE_ARGS=(--build_tests_only)
    if ((${#TARGET_SET_ARGS[@]})); then
        TARGET_PATTERN_ARGS=(//xla/...)
    fi
    TARGET_SET_ARGS=()
fi

DISK_CACHE_DIR="/ci_public/${GITHUB_REPOSITORY#*/}/runs/xla-bazel-cache"
CACHE_ARGS=()
if mkdir -p "${DISK_CACHE_DIR}/repository" 2>/dev/null; then
    CACHE_ARGS+=(
        --disk_cache="${DISK_CACHE_DIR}"
        --repository_cache="${DISK_CACHE_DIR}/repository"
    )
else
    echo "WARNING: ${DISK_CACHE_DIR} is not writable, running without the bazel cache." >&2
fi

JOBS_ARGS=()
if [[ -n "${MAX_JOBS:-}" ]]; then
    JOBS_ARGS+=(--jobs="${MAX_JOBS}")
fi

TEST_FILTER_ARG=()
if ((${#EXCLUDED_TESTS[@]})); then
    TEST_FILTER_ARG=(--test_filter="-$(IFS=:; echo "${EXCLUDED_TESTS[*]}")")
fi

ARTIFACTS_DIR="${ARTIFACTS_DIR:-${WORKSPACE_DIR}/ci-artifacts}"
PROFLOG_DIR="${ARTIFACTS_DIR}/proflogs"
TESTLOG_DIR="${ARTIFACTS_DIR}/testlogs"
mkdir -p "${PROFLOG_DIR}"

cd "${WORKSPACE_DIR}"

HIPBLASLT_ENV_FILE="${DTK_DIR}/env.hipblaslt"
if [[ -z "${HIPBLASLT_TENSILE_LIBPATH:-}" && -f "${HIPBLASLT_ENV_FILE}" ]]; then
    # shellcheck source=/dev/null
    source "${HIPBLASLT_ENV_FILE}"
fi
HIPBLASLT_TEST_ENV_ARGS=()
if [[ -n "${HIPBLASLT_TENSILE_LIBPATH:-}" ]]; then
    HIPBLASLT_TEST_ENV_ARGS+=("--test_env=HIPBLASLT_TENSILE_LIBPATH=${HIPBLASLT_TENSILE_LIBPATH}")
fi

ALLOCATED_DEVICES=""
DEVICE_COUNT=0
ROCMINFO="${ROCMINFO:-${DTK_DIR}/bin/rocminfo}"
if [[ -n "${HIP_VISIBLE_DEVICES:-}" ]]; then
    ALLOCATED_DEVICES=$(bash "${SCRIPT_DIR}/hcu_utils.sh" verify_devices \
        "${ROCMINFO}" "${HIP_VISIBLE_DEVICES}")
    DEVICE_COUNT=$(printf '%s\n' "${ALLOCATED_DEVICES}" | wc -w | tr -d ' ')
else
    DEVICE_COUNT=$(bash "${SCRIPT_DIR}/hcu_utils.sh" count_devices "${ROCMINFO}")
fi

if [[ -z "${LOCAL_TEST_JOBS:-}" ]]; then
    if [[ "${GPU_MODE}" == "multi_gpu" ]]; then
        LOCAL_TEST_JOBS=1
    else
        LOCAL_TEST_JOBS=${DEVICE_COUNT}
        ((LOCAL_TEST_JOBS >= 1)) || LOCAL_TEST_JOBS=1
    fi
fi
echo "HCU mode ${GPU_MODE}: ${DEVICE_COUNT} card(s), --local_test_jobs=${LOCAL_TEST_JOBS}" >&2

DEVICE_ENV_ARGS=()
if ((DEVICE_COUNT > 0)); then
    DEVICE_LIST=$(printf '%s\n' "${ALLOCATED_DEVICES}" | tr -s ' ' ',')
    if [[ -z "${DEVICE_LIST}" ]]; then
        DEVICE_LIST=$(seq -s, 0 $((DEVICE_COUNT - 1)))
    fi
    DEVICE_ENV_ARGS+=("--test_env=HIP_VISIBLE_DEVICES=${DEVICE_LIST}")
    echo "Forwarding HIP_VISIBLE_DEVICES=${DEVICE_LIST} to the tests." >&2
fi

# Keep this run's console output and the failed tests' logs for the artifacts.
BAZEL_LOG="${ARTIFACTS_DIR}/bazel-$(date +%Y%m%d-%H%M%S).log"

set +e
bazel --bazelrc="${SCRIPT_DIR}/hcu_xla.bazelrc" "${COMMAND_ARGS[@]}" \
    --build_tag_filters="${TAG_FILTERS}" \
    --test_tag_filters="${TAG_FILTERS}" \
    --profile="${PROFLOG_DIR}/profile.json.gz" \
    --spawn_strategy=local \
    --strategy=TestRunner=local \
    --nokeep_going \
    --cache_test_results=yes \
    --curses=no \
    --color=yes \
    "${MODE_ARGS[@]}" \
    "${CACHE_ARGS[@]}" \
    "${JOBS_ARGS[@]}" \
    "${TEST_FILTER_ARG[@]}" \
    "${HIPBLASLT_TEST_ENV_ARGS[@]}" \
    "${DEVICE_ENV_ARGS[@]}" \
    --local_test_jobs="${LOCAL_TEST_JOBS}" \
    "${PASSTHROUGH_ARGS[@]}" \
    --repo_env=ROCM_PATH="${DTK_DIR}" \
    --action_env=ROCM_PATH="${DTK_DIR}" \
    --action_env=CLANG_COMPILER_PATH="${HCU_CLANG}" \
    "${TARGET_SET_ARGS[@]}" \
    "${TARGET_PATTERN_ARGS[@]}" 2>&1 | tee "${BAZEL_LOG}"
BAZEL_RETVAL=${PIPESTATUS[0]}
set -e

bash "${SCRIPT_DIR}/hcu_utils.sh" collect_failed_test_logs "${BAZEL_LOG}" "${TESTLOG_DIR}"

exit "${BAZEL_RETVAL}"
