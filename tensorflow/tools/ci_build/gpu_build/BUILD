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
# ==============================================================================

# Description:
# TensorFlow is a computational framework, primarily for use in machine
# learning applications.

# copybara:comment_begin(oss-only)
load("@rules_ml_toolchain//cc/libcxx:libcxx_wrapper.bzl", "libcxx_wrapper")
# copybara:comment_end

load("@rules_shell//shell:sh_binary.bzl", "sh_binary")

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    licenses = ["notice"],
)

# copybara:comment_begin(oss-only)
sh_binary(
    name = "parallel_gpu_execute_bin",
    srcs = ["parallel_gpu_execute.sh"],
)

libcxx_wrapper(
    name = "parallel_gpu_execute",
    run_under = ":parallel_gpu_execute_bin",
    tags = [],
    visibility = ["//visibility:public"],
)
# copybara:comment_end_and_uncomment_begin
# sh_binary(
# name = "parallel_gpu_execute",
# srcs = ["parallel_gpu_execute.sh"],
# )
# copybara:uncomment_end

filegroup(
    name = "all_files",
    srcs = glob(
        ["**/*"],
        exclude = [
            "**/METADATA",
            "**/OWNERS",
        ],
    ),
    visibility = ["//visibility:private"],
)
