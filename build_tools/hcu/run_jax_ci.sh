#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
#
# The script is maintained in XLA (build_tools/hcu/) but *runs in JAX workspace*
#
# Environment overrides:
#   HIP_VISIBLE_DEVICES      cards this run may use, unset means every card

set -ex -o history -o allexport

source ci/envs/default.env

DTK_DIR="${DTK_DIR:-/opt/dtk}"
AILLVM_DIR="${AILLVM_DIR:-${DTK_DIR}/aillvm}"
TF_ROCM_AMDGPU_TARGETS="${TF_ROCM_AMDGPU_TARGETS:-gfx906,gfx926,gfx928,gfx936,gfx938,gfx92a}"
HCU_CODEGEN_CONFIG="${HCU_CODEGEN_CONFIG:-hcu}"
HCU_CLANG="${AILLVM_DIR}/bin/clang"
HCU_CLANGXX="${AILLVM_DIR}/bin/clang++"
if [[ ! -x "${HCU_CLANG}" ]]; then
  echo "HCU LLVM clang not found: ${HCU_CLANG}" >&2
  echo "Set AILLVM_DIR=/path/to/aillvm." >&2
  exit 1
fi

if [[ -z "$JAXCI_XLA_GIT_DIR" && "$JAXCI_CLONE_MAIN_XLA" != 1 ]]; then
    export JAXCI_CLONE_MAIN_XLA=1
fi

source "ci/utilities/setup_build_environment.sh"

OVERRIDE_XLA_REPO=""
if [[ -n "$JAXCI_XLA_GIT_DIR" ]]; then
  OVERRIDE_XLA_REPO="--override_repository=xla=${JAXCI_XLA_GIT_DIR}"
fi

# align with rocm upstream
TAG_FILTERS="jax_test_gpu,-config-cuda-only,-manual"
TESTS_TO_IGNORE=(
    -//tests/pallas:pallas_test_gpu
    -//tests/pallas:ops_test_gpu
    -//tests/pallas:ops_test_mgpu_gpu
    -//tests/pallas:pallas_shape_poly_test_gpu
    -//tests/pallas:pallas_vmap_test_gpu
    -//tests/pallas:triton_pallas_test_gpu
    -//tests:export_harnesses_multi_platform_test_gpu
    -//tests:jet_test_gpu
    -//tests:lax_autodiff_test_gpu
    -//tests:lax_numpy_setops_test_gpu
    -//tests:lax_numpy_test_gpu
    -//tests:lax_test_gpu
    -//tests:linalg_test_gpu
    -//tests:logging_test_gpu
    -//tests:random_lax_test_gpu
    -//tests:scipy_signal_test_gpu
    -//tests:stax_test_gpu
    -//tests:ode_test_gpu
    -//tests:lobpcg_test_gpu
    -//tests:scipy_stats_test_gpu
    -//tests:nn_test_gpu
    -//tests:lax_scipy_sparse_test_gpu
    -//tests:lax_scipy_spectral_dac_test_gpu
    -//tests:lax_scipy_special_functions_test_gpu
    -//tests:cholesky_update_test_gpu
    -//tests:api_test_gpu
    -//tests:ann_test_gpu
    -//tests:experimental_rnn_test_gpu
    -//tests:lax_vmap_test_gpu
    -//tests:qdwh_test_gpu
    -//tests:scaled_dot_test_gpu
    -//tests:scipy_spatial_test_gpu
    -//tests:shape_poly_test_gpu
    -//tests:sparsify_test_gpu
    -//tests:lax_numpy_reducers_test_gpu
    -//tests:scipy_optimize_test_gpu
)

GPU_MODE="single_gpu"
BUILD_ONLY=0
BAZEL_ARGS=()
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
        --single_gpu)
            GPU_MODE="single_gpu"
            ;;
        --multi_gpu)
            GPU_MODE="multi_gpu"
            ;;
        --//jax:build_jaxlib=false)
            # Tests to ignore for pre-built plugin wheels.
            TESTS_TO_IGNORE+=(
                -//tests:buffer_callback_test_gpu
            )
            BAZEL_ARGS+=("$arg")
            ;;
        *)
            BAZEL_ARGS+=("$arg")
            ;;
    esac
done

if [[ -z "$ROCMINFO" || ! -x "$ROCMINFO" ]]; then
  for candidate in "${ROCM_PATH:-/opt/dtk}/bin/rocminfo" "/opt/dtk/bin/rocminfo"; do
    if [[ -x "$candidate" ]]; then
      ROCMINFO="$candidate"
      break
    fi
  done
fi

ALLOCATED_DEVICES=""
if [[ -n "${HIP_VISIBLE_DEVICES:-}" ]]; then
  # HIP wants "2,3", CIsmi and k8s may print "2 3"; accept both.
  ALLOCATED_DEVICES=$(printf '%s\n' "${HIP_VISIBLE_DEVICES}" | tr -s ',[:space:]' ' ' | sed -e 's/^ *//' -e 's/ *$//')
  # Ids resolve inside the container and HIP ignores unusable ones, so probe each id alone.
  if [[ -x "${ROCMINFO:-}" ]]; then
    verified=""
    dropped=()
    for id in ${ALLOCATED_DEVICES}; do
      count=$(ROCR_VISIBLE_DEVICES="${id}" "${ROCMINFO}" 2>/dev/null \
        | grep -c "Name: *gfx" || true)
      [[ "${count}" =~ ^[0-9]+$ ]] || count=0
      if ((count > 0)); then
        verified+="${verified:+ }${id}"
      else
        dropped+=("${id}")
      fi
    done
    if ((${#dropped[@]})); then
      echo "WARNING: ${ROCMINFO} cannot enumerate card(s) ${dropped[*]} of HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES}." >&2
      echo "         ids resolve inside the container, check the scheduler's assignment; dropping them." >&2
      if [[ -z "${verified}" ]]; then
        echo "ERROR: none of the requested cards is usable in this container." >&2
        exit 1
      fi
      ALLOCATED_DEVICES="${verified}"
    fi
  fi
  TF_GPU_COUNT=$(printf '%s\n' "${ALLOCATED_DEVICES}" | wc -w | tr -d ' ')
else
  if [[ -z "$ROCMINFO" || ! -x "$ROCMINFO" ]]; then
    echo "ERROR: cannot locate rocminfo (looked in runfiles and \${ROCM_PATH:-/opt/dtk}/bin)." >&2
    echo "Refusing to run: without a device count, tests would run unlocked and share one HCU." >&2
    exit 1
  fi

  TF_GPU_COUNT=$("$ROCMINFO" | grep -c "Name: *gfx" || true)
fi

TF_TESTS_PER_GPU=${TF_TESTS_PER_GPU:-4}
if [[ "$TF_GPU_COUNT" -eq 0 ]]; then
  if ((BUILD_ONLY)); then
    echo "No usable HCU device; building the test binaries only." >&2
    TF_GPU_COUNT=1
  else
    echo "No usable HCU device (HIP_VISIBLE_DEVICES='${HIP_VISIBLE_DEVICES:-}', rocminfo='${ROCMINFO:-}')" >&2
    exit 1
  fi
fi

echo "HCU devices: ${TF_GPU_COUNT} (${ALLOCATED_DEVICES:-all reported by ${ROCMINFO:-rocminfo}}), tests per device: ${TF_TESTS_PER_GPU}"

# Comma-separated list of the cards this run may use; HIP rejects an empty value.
DEVICE_LIST=$(printf '%s\n' "${ALLOCATED_DEVICES}" | tr -s ' ' ',')
if [[ -z "${DEVICE_LIST}" ]]; then
    DEVICE_LIST=$(seq -s, 0 $((TF_GPU_COUNT - 1)))
fi

# One test per card; a multi-GPU test owns the whole set.
if [[ "$GPU_MODE" == "multi_gpu" ]]; then
    LOCAL_TEST_JOBS=${LOCAL_TEST_JOBS:-1}
    TAG_FILTERS="${TAG_FILTERS},multiaccelerator"
    MODE_ARGS=(
        --run_under=
        --test_sharding_strategy=disabled
        --test_env=HIP_VISIBLE_DEVICES="${DEVICE_LIST}"
    )
else
    LOCAL_TEST_JOBS=${LOCAL_TEST_JOBS:-${TF_GPU_COUNT}}
    ((LOCAL_TEST_JOBS >= 1)) || LOCAL_TEST_JOBS=1
    TAG_FILTERS="${TAG_FILTERS},gpu,-multiaccelerator"
    MODE_ARGS=(
        --run_under=@xla//build_tools/hcu:parallel_gpu_execute
        --test_env=HIP_VISIBLE_DEVICES="${DEVICE_LIST}"
        --test_env=TF_GPU_COUNT="${TF_GPU_COUNT}"
        --test_env=TF_TESTS_PER_GPU="${TF_TESTS_PER_GPU}"
    )
fi
MODE_ARGS+=(--local_test_jobs="${LOCAL_TEST_JOBS}")

echo "HCU mode ${GPU_MODE}: cards ${DEVICE_LIST}, --local_test_jobs=${LOCAL_TEST_JOBS}"

HIPBLASLT_ENV_FILE="${DTK_DIR}/env.hipblaslt"
if [[ -z "${HIPBLASLT_TENSILE_LIBPATH:-}" && -f "${HIPBLASLT_ENV_FILE}" ]]; then
    source "${HIPBLASLT_ENV_FILE}"
fi
HIPBLASLT_TEST_ENV_ARGS=()
if [[ -n "${HIPBLASLT_TENSILE_LIBPATH:-}" ]]; then
    HIPBLASLT_TEST_ENV_ARGS+=("--test_env=HIPBLASLT_TENSILE_LIBPATH=${HIPBLASLT_TENSILE_LIBPATH}")
fi

DISK_CACHE_DIR="/ci_public/${GITHUB_REPOSITORY#*/}/runs/jax-bazel-cache"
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

COMMAND_ARGS=(test)
if ((BUILD_ONLY)); then
    COMMAND_ARGS=(build)
fi

ARTIFACTS_DIR="${ARTIFACTS_DIR:-ci-artifacts}"
PROFLOG_DIR="${ARTIFACTS_DIR}/proflogs"
TESTLOG_DIR="${ARTIFACTS_DIR}/testlogs"
BAZEL_LOG="${ARTIFACTS_DIR}/bazel-$(date +%Y%m%d-%H%M%S).log"
mkdir -p "${PROFLOG_DIR}"

collect_failed_test_logs() {
    local log="$1"
    local dest="$2"
    local target rel
    [[ -f "${log}" && -d bazel-testlogs ]] || return 0
    {
        # "FAIL: //pkg:target (see ...test.log)" and "//pkg:target FAILED in 3 out of 3"
        sed -e 's/\x1b\[[0-9;]*m//g' "${log}" \
            | grep -oE '^(FAIL|TIMEOUT|FLAKY|INCOMPLETE): //[^ ]+' | sed -e 's/^[A-Z]*: //'
        sed -e 's/\x1b\[[0-9;]*m//g' "${log}" \
            | awk '/^\/\// && /(FAILED|TIMEOUT|FLAKY|INCOMPLETE|NO STATUS)/ {print $1}'
    } | sed -e 's/(.*//' | sort -u | while read -r target; do
        rel="${target#//}"
        rel="${rel/:/\/}"
        if [[ -n "${target}" && "${target}" == //* && -e "bazel-testlogs/${rel}" ]]; then
            mkdir -p "${dest}/${rel}"
            cp -a "bazel-testlogs/${rel}/." "${dest}/${rel}/" 2>/dev/null || true
            echo "collected test log: ${dest}/${rel}"
        fi
    done
}

# Don't abort before the test XMLs are collected.
set +e

bazel --bazelrc=build/rocm/rocm.bazelrc "${COMMAND_ARGS[@]}" \
    --config=rocm \
    --config="${HCU_CODEGEN_CONFIG}" \
    $OVERRIDE_XLA_REPO \
    --repo_env=ROCM_PATH="${DTK_DIR}" \
    --action_env=ROCM_PATH="${DTK_DIR}" \
    --test_env=ROCM_PATH="${DTK_DIR}" \
    --action_env=TF_HIPCC_CLANG=1 \
    --action_env=CLANG_COMPILER_PATH="${HCU_CLANG}" \
    --repo_env=CC="${HCU_CLANG}" \
    --repo_env=CXX="${HCU_CLANGXX}" \
    --repo_env=BAZEL_COMPILER="${HCU_CLANG}" \
    --repo_env=TF_ROCM_AMDGPU_TARGETS="${TF_ROCM_AMDGPU_TARGETS}" \
    --action_env=TF_ROCM_AMDGPU_TARGETS="${TF_ROCM_AMDGPU_TARGETS}" \
    --repo_env=HERMETIC_PYTHON_VERSION="${JAXCI_HERMETIC_PYTHON_VERSION}" \
    --//jax:build_jaxlib="${JAXCI_BUILD_JAXLIB}" \
    --//jax:build_jax="${JAXCI_BUILD_JAX}" \
    --action_env=JAX_ENABLE_X64="${JAXCI_ENABLE_X64}" \
    --test_env=XLA_PYTHON_CLIENT_ALLOCATOR=platform \
    --test_env=TF_CPP_MIN_LOG_LEVEL=0 \
    --test_env=JAX_SKIP_SLOW_TESTS=true \
    --test_env=JAX_EXCLUDE_TEST_TARGETS=PmapTest.testSizeOverflow \
    --profile="${PROFLOG_DIR}/profile.json.gz" \
    "${CACHE_ARGS[@]}" \
    "${JOBS_ARGS[@]}" \
    --test_output=errors \
    --test_verbose_timeout_warnings \
    --build_tag_filters="${TAG_FILTERS}" \
    --test_tag_filters="${TAG_FILTERS}" \
    --spawn_strategy=local \
    --strategy=TestRunner=local \
    --color=yes \
    "${HIPBLASLT_TEST_ENV_ARGS[@]}" \
    "${MODE_ARGS[@]}" \
    "${BAZEL_ARGS[@]}" \
    -- \
    //tests:gpu_tests \
    //tests:backend_independent_tests \
    //tests/pallas:gpu_tests \
    //tests/pallas:backend_independent_tests \
    //jaxlib/tools:check_gpu_wheel_sources_test \
    "${TESTS_TO_IGNORE[@]}" 2>&1 | tee "${BAZEL_LOG}"

bazel_retval=${PIPESTATUS[0]}

set -e

collect_failed_test_logs "${BAZEL_LOG}" "${TESTLOG_DIR}"

if ((BUILD_ONLY)); then
    echo "build only: no test XML files to collect."
else
    bash ci/utilities/collect_bazel_test_xmls.sh "${ARTIFACTS_DIR}"
fi

exit "${bazel_retval}"
