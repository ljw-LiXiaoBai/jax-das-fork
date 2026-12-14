# Modified by Hygon Information Technology Co., Ltd., 2026.

load("@rules_cc//cc:cc_import.bzl", "cc_import")
load("@rules_cc//cc:cc_library.bzl", "cc_library")

# Macros for building ROCm code.
def if_rocm(if_true, if_false = []):
    """Shorthand for select()'ing on whether we're building with ROCm.

    Returns a select statement which evaluates to if_true if we're building
    with ROCm enabled.  Otherwise, the select statement evaluates to if_false.

    """
    return select({
        "@local_config_rocm//rocm:using_hipcc": if_true,
        "//conditions:default": if_false,
    })

def rocm_default_copts():
    """Default options for all ROCm compilations."""
    return if_rocm(["-x", "rocm"])

def rocm_copts(opts = []):
    """Gets the appropriate set of copts for (maybe) ROCm compilation.

      If we're doing ROCm compilation, returns copts for our particular ROCm
      compiler.  If we're not doing ROCm compilation, returns an empty list.

      """
    return rocm_default_copts() + select({
        "//conditions:default": [],
        "@local_config_rocm//rocm:using_hipcc": ([
            "",
        ]),
    }) + if_rocm_is_configured(opts)

def rocm_gpu_architectures():
    """Returns a list of supported GPU architectures."""
    return %{rocm_gpu_architectures}

def rocm_version_number():
    """Returns a list of supported GPU architectures."""
    return %{rocm_version_number}

def if_hcu_profiler_enabled(if_true, if_false = []):
    """Selects profiler dependencies for supported HCU releases."""
    return if_true if %{hcu_profiler_enabled} else if_false

def hcu_profiler_sdk_library(name, data, interface_library, deps):
    """Imports the HCU profiler SDK when the installed DTK supports it."""
    if %{hcu_profiler_enabled}:
        rocm_lib_import(name, interface_library, data, deps)
    else:
        cc_library(
            name = name,
            data = data,
            deps = deps + [":rocm_headers_includes", ":rocm_rpath"],
            visibility = ["//visibility:public"],
        )

def if_gpu_is_configured(if_true, if_false = []):
    """Tests if ROCm or CUDA or SYCL was enabled during the configure process."""
    return select({"//conditions:default": %{gpu_is_configured}})

def if_cuda_or_rocm(if_true, if_false = []):
    """Tests if ROCm or CUDA was enabled during the configure process.

    Unlike if_rocm() or if_cuda(), this does not require that we are building
    with --config=rocm or --config=cuda, respectively. Used to allow non-GPU
    code to depend on ROCm or CUDA libraries.

    """
    return select({"//conditions:default": %{cuda_or_rocm}})

def if_rocm_is_configured(if_true, if_false = []):
    """Tests if the ROCm was enabled during the configure process.

    Unlike if_rocm(), this does not require that we are building with
    --config=rocm. Used to allow non-ROCm code to depend on ROCm libraries.
    """
    return if_true if %{rocm_is_configured} else if_false

def is_rocm_configured():
    """
    Returns True if ROCm is configured. False otherwise.
    """
    return %{rocm_is_configured}

def if_rocm_hipblaslt(x):
    """ 
    hipBlasLt is always available: kept for compatibility with Tensorflow.
    """
    return select({"//conditions:default": x})

def rocm_library(copts = [], deps = [], **kwargs):
    """Wrapper over cc_library which adds default ROCm options."""
    deps = list(deps)
    if "@local_config_rocm//rocm:rocm_headers" not in deps:
        deps.append("@local_config_rocm//rocm:rocm_headers")
    cc_library(copts = rocm_default_copts() + copts, deps = deps, **kwargs)

def get_rbe_amdgpu_pool(is_single_gpu = False):
    return "%{single_gpu_rbe_pool}" if is_single_gpu else "%{multi_gpu_rbe_pool}"

def rocm_lib_import(name, interface_library, data, deps):
    cc_import(
        name = name + "_interface",
        shared_library = interface_library,
        visibility = ["//visibility:private"],
    )
    cc_library(
        name = name + "_libs",
        data = data,
        deps = deps,
        visibility = ["//visibility:private"],
    )
    cc_library(
        name = name,
        deps = [
            ":{}_interface".format(name),
            ":{}_libs".format(name),
            ":rocm_headers_includes",
            ":rocm_rpath",
        ],
        visibility = ["//visibility:public"],
    )
