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
# ==============================================================================

load("@xla//third_party/rules_python/python:py_binary.bzl", "py_binary")
load("@xla//third_party/rules_python/python:py_library.bzl", "py_library")
load("@xla//third_party/rules_python/python:py_test.bzl", "py_test")

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = ["//visibility:private"],
    licenses = ["notice"],
)

exports_files(
    [
        "hlo/hlo_gemma4_2b_bf16.hlo",
        "hlo/nv_maxtext_1n1g_jit_train_step_before_optimization.hlo",
    ],
    visibility = ["//xla/pjrt/gpu:__pkg__"],
)

py_library(
    name = "json_to_tensorboard_lib",
    srcs = ["json_to_tensorboard.py"],
    type_checking = False,
    deps = [
        "@pypi//tensorboardx",
        # copybara:uncomment "//third_party/py/tensorboardX/proto:event_py_pb2",
        # copybara:uncomment "//third_party/py/tensorboardX/proto:summary_py_pb2",
    ],
)

py_binary(
    name = "json_to_tensorboard",
    srcs = ["json_to_tensorboard.py"],
    type_checking = False,
    deps = [":json_to_tensorboard_lib"],
)

py_test(
    name = "test_json_to_tensorboard",
    srcs = ["test_json_to_tensorboard.py"],
    type_checking = False,
    deps = [
        ":json_to_tensorboard_lib",
        "@pypi//tensorboardx",  # buildcleaner: keep
        # copybara:uncomment "//third_party/py/tensorboardX/proto:event_py_pb2",
    ],
)
