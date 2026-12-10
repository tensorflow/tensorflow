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

load("@xla//third_party/rules_python/python:py_binary.bzl", "py_binary")

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = [
        "//tensorflow/core/tfrt/mlrt/kernel:__subpackages__",
    ],
)

filegroup(
    name = "testdata",
    srcs = [
        "gen_checkpoint_data/saved_model.pb",
        "gen_checkpoint_data/variables/variables.data-00000-of-00001",
        "gen_checkpoint_data/variables/variables.index",
    ],
    visibility = ["//visibility:public"],
)

py_binary(
    name = "gen_checkpoint",
    srcs = ["gen_checkpoint.py"],
    strict_deps = True,
    type_checking = False,
    deps = [
        "//tensorflow/python/compat:v2_compat",
        "//tensorflow/python/eager/polymorphic_function",
        "//tensorflow/python/framework:constant_op",
        "//tensorflow/python/framework:dtypes",
        "//tensorflow/python/framework:ops",
        "//tensorflow/python/framework:tensor",
        "//tensorflow/python/module",
        "//tensorflow/python/ops:variables",
        "//tensorflow/python/saved_model",
        "//tensorflow/python/saved_model:save_options",
        "@absl_py//absl:app",
        "@absl_py//absl/flags",
        "@absl_py//absl/logging",
    ],
)

genrule(
    name = "checkpoint_data",
    srcs = [],
    outs = [
        "gen_checkpoint_data/variables/variables.data-00000-of-00001",
        "gen_checkpoint_data/variables/variables.index",
        "gen_checkpoint_data/saved_model.pb",
    ],
    cmd = "$(location gen_checkpoint)" + " --saved_model_path=$(RULEDIR)/gen_checkpoint_data",
    tools = ["gen_checkpoint"],
)
