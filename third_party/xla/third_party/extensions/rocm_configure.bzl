# Copyright 2026 The OpenXLA Authors. All Rights Reserved.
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

"""Module extension for rocm."""

load("@rules_ml_toolchain//gpu/rocm:hipcc_configure.bzl", "hipcc_configure")
load("//third_party/gpus:rocm_configure.bzl", "rocm_configure")

def _rocm_configure_ext_impl(mctx):
    # The ROCm distribution (@rocm_hermetic_dist) and config_rocm_hipcc come
    # from rules_ml_toolchain's rocm_hermetic_download_ext.
    rocm_configure(
        name = "local_config_rocm",
        rocm_dist = "@rocm_hermetic_dist//:rocm_root",
    )

    # TODO: remove once JAX takes config_rocm_hipcc from rules_ml_toolchain.
    # JAX still uses this repo and override_repo()s rules_ml_toolchain's with
    # it; XLA itself does not use it.
    hipcc_configure(
        name = "config_rocm_hipcc",
        rocm_dist = "@rocm_hermetic_dist//:rocm_root",
    )
    return mctx.extension_metadata(reproducible = True)

rocm_configure_ext = module_extension(
    implementation = _rocm_configure_ext_impl,
)
