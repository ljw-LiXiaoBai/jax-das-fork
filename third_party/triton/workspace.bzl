# Copyright 2026 The OpenXLA Authors. All Rights Reserved.
# Modified by Hygon Information Technology Co., Ltd., 2026.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =============================================================================

"""Provides the repository macro to import Triton."""

load("//third_party:repo.bzl", "tf_mirror_urls")
load(
    "//third_party/triton:intel_xpu/workspace.bzl",
    "XPU_TRITON_COMMIT",
    "XPU_TRITON_SHA256",
    "use_xpu_triton",
)
load("//third_party/triton:oss_only/series.bzl", "oss_only_patch_list")

# Pinned HCU Triton revision, bundled in-tree as triton-${TRITON_COMMIT}.tar.gz.
TRITON_COMMIT = "dc1d0e6d40c09e72241495bc00c15247b7092d96"
TRITON_SHA256 = "364e3095b962fb7c3a77b36a6e65919b9459c7001283f765c4e885ce62d66eed"

# This is a custom repository rule (in place of the standard tf_http_archive)
# so that the Intel XPU backend source can be used in place of the upstream
# Triton when building XLA for the oneAPI backend (ENABLE_INTEL_XPU_TRITON=1).
def _triton_archive_impl(repository_ctx):
    patch_files = repository_ctx.attr.patch_file
    sha256 = repository_ctx.attr.sha256
    strip_prefix = repository_ctx.attr.strip_prefix
    urls = repository_ctx.attr.urls

    use_xpu = use_xpu_triton(repository_ctx)
    if use_xpu:
        sha256 = XPU_TRITON_SHA256
        patch_files = oss_only_patch_list + [
            "//third_party/triton:intel_xpu/intel_build.patch",
        ]
        strip_prefix = "intel-xpu-backend-for-triton-" + XPU_TRITON_COMMIT
        urls = tf_mirror_urls("https://github.com/intel/intel-xpu-backend-for-triton/archive/{}.tar.gz".format(XPU_TRITON_COMMIT))

    # Override archive via TRITON_GZ and TRITON_GZ_STRIP_PREFIX without tracking local paths.
    triton_gz = repository_ctx.os.environ.get("TRITON_GZ", "")
    if triton_gz and not use_xpu:
        if "://" not in triton_gz:
            if not triton_gz.startswith("/"):
                fail("TRITON_GZ must be an absolute path or a URL: " + triton_gz)
            triton_gz = "file://" + triton_gz
        urls = [triton_gz]
        sha256 = repository_ctx.os.environ.get("TRITON_GZ_SHA256", "")
        strip_prefix = repository_ctx.os.environ.get(
            "TRITON_GZ_STRIP_PREFIX",
            strip_prefix,
        )
    elif not use_xpu:
        strip_prefix = "triton-" + TRITON_COMMIT
        sha256 = TRITON_SHA256
        archive = repository_ctx.path(Label("//third_party/triton:" + strip_prefix + ".tar.gz"))
        urls = ["file://" + str(archive)]

    # Resolve labels before download_and_extract to prevent
    # unnecessary re-downloads. Borrowed from tf_http_archive.
    for patch_file in patch_files:
        repository_ctx.path(Label(patch_file))

    repository_ctx.download_and_extract(
        url = urls,
        sha256 = sha256,
        stripPrefix = strip_prefix,
    )
    for patch_file in patch_files:
        repository_ctx.patch(repository_ctx.path(Label(patch_file)), strip = 1)

triton_archive = repository_rule(
    implementation = _triton_archive_impl,
    attrs = {
        "patch_file": attr.string_list(),
        "sha256": attr.string(mandatory = True),
        "strip_prefix": attr.string(mandatory = True),
        "urls": attr.string_list(mandatory = True),
    },
    environ = [
        "ENABLE_INTEL_XPU_TRITON",
        "TRITON_GZ",
        "TRITON_GZ_SHA256",
        "TRITON_GZ_STRIP_PREFIX",
    ],
)

def repo():
    """Imports Triton."""

    triton_archive(
        name = "triton",
        sha256 = TRITON_SHA256,
        strip_prefix = "triton-" + TRITON_COMMIT,
        urls = tf_mirror_urls("https://github.com/triton-lang/triton/archive/{}.tar.gz".format(TRITON_COMMIT)),
        patch_file = [
            "//third_party/triton:common/hcu-adaptation.patch",
        ],
    )
