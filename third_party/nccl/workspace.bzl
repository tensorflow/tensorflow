# Copyright 2026 The TensorFlow Authors. All Rights Reserved.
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

"""Loads the nccl library, used by TF."""

load("@rules_ml_toolchain//gpu/nccl:nccl_redist_init_repository.bzl", "nccl_redist_init_repository")
load("//third_party:repo.bzl", "tf_http_archive", "tf_mirror_urls")

def repo():
    tf_http_archive(
        name = "nccl_archive",
        build_file = "@xla//third_party/nccl:archive.BUILD",
        patch_file = ["@xla//third_party/nccl:archive.patch"],
        sha256 = "9550e73644455572e33c526ee50e956bbd42376f69b66d01f925d6c448b49651",
        strip_prefix = "nccl-2.32.7-1",
        urls = tf_mirror_urls("https://github.com/NVIDIA/nccl/archive/refs/tags/v2.32.7-1.tar.gz"),
    )

def _nccl_redist_ext_impl(ctx):
    nccl_redist_init_repository(
        patches = ["//third_party/nccl:nccl_wheel.patch"],
    )
    return ctx.extension_metadata(reproducible = True)

nccl_redist_ext = module_extension(
    implementation = _nccl_redist_ext_impl,
)
