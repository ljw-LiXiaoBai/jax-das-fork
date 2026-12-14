#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon Information Technology Co., Ltd., 2026.

set -euo pipefail

hcu_profiler_supported() {
    local dtk_dir="${1:-/opt/dtk}"
    local version_file="${dtk_dir}/.info/rocm_version"
    local release major minor
    [[ -f "${version_file}" ]] || return 1
    release=$(sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' "${version_file}")
    [[ "${release}" =~ ^[[:space:]]*([0-9]+)\.([0-9]+) ]] || return 1
    major=$((10#${BASH_REMATCH[1]}))
    minor=$((10#${BASH_REMATCH[2]}))
    (( major > 27 || (major == 27 && minor >= 4) )) || return 1
    [[ -f "${dtk_dir}/lib/librocprofiler-sdk.so" &&
       -f "${dtk_dir}/lib/librocprofiler-sdk-roctx.so" &&
       -f "${dtk_dir}/include/rocprofiler-sdk/rocprofiler.h" &&
       -f "${dtk_dir}/include/rocprofiler-sdk-roctx/roctx.h" ]]
}

hcu_normalize_devices() {
    printf '%s\n' "${1:-}" | tr -s ',[:space:]' ' ' \
        | sed -e 's/^ *//' -e 's/ *$//'
}

hcu_verify_devices() {
    local rocminfo="$1"
    local visible="$2"
    local normalized id count
    local -a ids=() verified=() dropped=()
    local -A seen=()
    normalized=$(hcu_normalize_devices "${visible}")
    read -r -a ids <<< "${normalized}"
    for id in "${ids[@]}"; do
        if [[ -n "${seen["${id}"]+x}" ]]; then
            continue
        fi
        seen["${id}"]=1
        if [[ ! "${id}" =~ ^[0-9]+$ ]]; then
            dropped+=("${id}")
        elif [[ ! -x "${rocminfo}" ]]; then
            verified+=("${id}")
        else
            count=$(ROCR_VISIBLE_DEVICES="${id}" "${rocminfo}" 2>/dev/null \
                | grep -c "Name: *gfx" || true)
            if (( count > 0 )); then
                verified+=("${id}")
            else
                dropped+=("${id}")
            fi
        fi
    done
    if ((${#dropped[@]})); then
        echo "WARNING: unusable HCU card(s): ${dropped[*]} from HIP_VISIBLE_DEVICES=${visible}." >&2
    fi
    if ((${#verified[@]} == 0)); then
        echo "ERROR: none of the requested cards is usable in this container." >&2
        return 1
    fi
    printf '%s\n' "${verified[*]}"
}

hcu_count_devices() {
    local rocminfo="$1"
    local count=0
    if [[ -x "${rocminfo}" ]]; then
        count=$("${rocminfo}" 2>/dev/null | grep -c "Name: *gfx" || true)
        [[ "${count}" =~ ^[0-9]+$ ]] || count=0
    fi
    printf '%s\n' "${count}"
}

hcu_collect_failed_test_logs() {
    local log="$1"
    local dest="$2"
    local target rel
    [[ -f "${log}" && -d bazel-testlogs ]] || return 0
    {
        sed -e 's/\x1b\[[0-9;]*m//g' "${log}" \
            | grep -oE '^(FAIL|TIMEOUT|FLAKY|INCOMPLETE): //[^ ]+' \
            | sed -e 's/^[A-Z]*: //' || true
        sed -e 's/\x1b\[[0-9;]*m//g' "${log}" \
            | awk '/^\/\// && /(FAILED|TIMEOUT|FLAKY|INCOMPLETE|NO STATUS)/ {print $1}'
    } | sed -e 's/(.*//' | sort -u | while read -r target; do
        rel="${target#//}"
        rel="${rel/:/\/}"
        if [[ -n "${target}" && "${target}" == //* && -e "bazel-testlogs/${rel}" ]]; then
            mkdir -p "${dest}/${rel}"
            if cp -a "bazel-testlogs/${rel}/." "${dest}/${rel}/" 2>/dev/null; then
                echo "collected test log: ${dest}/${rel}"
            else
                echo "WARNING: failed to collect test log: ${dest}/${rel}" >&2
            fi
        fi
    done
}

hcu_action="${1:-}"
if (($#)); then shift; fi
case "${hcu_action}" in
    profiler_supported) hcu_profiler_supported "$@" ;;
    normalize_devices) hcu_normalize_devices "$@" ;;
    verify_devices) hcu_verify_devices "$@" ;;
    count_devices) hcu_count_devices "$@" ;;
    collect_failed_test_logs) hcu_collect_failed_test_logs "$@" ;;
    *) echo "Usage: hcu_utils.sh {profiler_supported|normalize_devices|verify_devices|count_devices|collect_failed_test_logs} [args...]" >&2; exit 2 ;;
esac
