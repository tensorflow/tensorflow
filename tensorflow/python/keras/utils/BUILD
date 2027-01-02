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
#   Contains the Keras Utilities (internal TensorFlow version).

load("@xla//third_party/rules_python/python:defs.bzl", "py_library")
load("//tensorflow:tensorflow.default.bzl", "tf_py_strict_test")

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    # TODO(scottzhu): Remove non-keras deps from TF.
    default_visibility = [
        "//tensorflow/python/feature_column:__pkg__",
        "//tensorflow/python/keras:__subpackages__",
        "//tensorflow/tools/pip_package:__pkg__",
        "//tensorflow/tools/pip_package:__subpackages__",
    ],
    licenses = ["notice"],
)

filegroup(
    name = "all_py_srcs",
    srcs = glob(["*.py"]),
    visibility = ["//tensorflow/python/keras/google/private_tf_api_test:__pkg__"],
)

py_library(
    name = "utils",
    srcs = [
        "__init__.py",
    ],
    strict_deps = False,
    type_checking = False,
    deps = [
        ":all_utils",
    ],
)

py_library(
    name = "all_utils",
    srcs = [
        "all_utils.py",
    ],
    strict_deps = False,
    type_checking = False,
    deps = [
        ":control_flow_util",
        ":engine_utils",
        ":generic_utils",
        ":layer_utils",
        ":np_utils",
        ":vis_utils",
    ],
)

py_library(
    name = "control_flow_util",
    srcs = ["control_flow_util.py"],
    strict_deps = False,
    type_checking = False,
    deps = [],
)

py_library(
    name = "data_utils",
    srcs = ["data_utils.py"],
    strict_deps = False,
    type_checking = False,
    deps = [
        ":generic_utils",
        ":io_utils",
        ":tf_inspect",
        "//tensorflow/python/framework:tensor",
        "//third_party/py/numpy",
    ],
)

py_library(
    name = "engine_utils",
    srcs = [
        "conv_utils.py",
        "losses_utils.py",
    ],
    strict_deps = False,
    type_checking = False,
    deps = [
        ":data_utils",
        ":io_utils",
        "//tensorflow/python/framework:tensor_conversion",
        "//tensorflow/python/keras:backend",
    ],
)

py_library(
    name = "io_utils",
    srcs = ["io_utils.py"],
    strict_deps = False,
    type_checking = False,
)

py_library(
    name = "tf_utils",
    srcs = ["tf_utils.py"],
    strict_deps = False,
    type_checking = False,
    deps = [
        ":object_identity",
        "//tensorflow/python/distribute/coordinator:cluster_coordinator",
        "//tensorflow/python/eager:context",
        "//tensorflow/python/framework:composite_tensor",
        "//tensorflow/python/framework:ops",
        "//tensorflow/python/framework:tensor",
        "//tensorflow/python/framework:tensor_shape",
        "//tensorflow/python/framework:tensor_util",
        "//tensorflow/python/ops:control_flow_ops",
        "//tensorflow/python/ops:variables",
        "//tensorflow/python/util:nest",
    ],
)

py_library(
    name = "generic_utils",
    srcs = [
        "generic_utils.py",
    ],
    strict_deps = False,
    type_checking = False,
    deps = [
        ":tf_contextlib",
        ":tf_inspect",
        "//tensorflow/python/util:nest",
        "//tensorflow/python/util:tf_decorator_py",
        "//third_party/py/numpy",
    ],
)

py_library(
    name = "mode_keys",
    srcs = [
        "mode_keys.py",
    ],
    strict_deps = False,
    type_checking = False,
    deps = [
        "//tensorflow/python/saved_model/model_utils:mode_keys",
    ],
)

py_library(
    name = "layer_utils",
    srcs = [
        "kernelized_utils.py",
        "layer_utils.py",
    ],
    strict_deps = False,
    type_checking = False,
    deps = [
        ":engine_utils",
        "//tensorflow/python/keras:backend",
        "//tensorflow/python/util:nest",
        "//third_party/py/numpy",
    ],
)

py_library(
    name = "metrics_utils",
    srcs = [
        "metrics_utils.py",
    ],
    strict_deps = False,
    type_checking = False,
    deps = [
        ":engine_utils",
        ":generic_utils",
        ":tf_utils",
        "//tensorflow/python/distribute",
        "//tensorflow/python/framework:dtypes",
        "//tensorflow/python/framework:ops",
        "//tensorflow/python/framework:tensor",
        "//tensorflow/python/framework:tensor_conversion",
        "//tensorflow/python/ops:array_ops",
        "//tensorflow/python/ops:check_ops",
        "//tensorflow/python/ops:control_flow_ops",
        "//tensorflow/python/ops:math_ops",
        "//tensorflow/python/ops:nn_ops",
        "//tensorflow/python/ops:weights_broadcast_ops",
        "//tensorflow/python/ops/losses",
        "//tensorflow/python/ops/ragged:ragged_tensor",
        "//tensorflow/python/ops/ragged:ragged_util",
        "//tensorflow/python/tpu:tpu_lib",
        "//tensorflow/python/util:tf_decorator_py",
    ],
)

py_library(
    name = "version_utils",
    srcs = [
        "version_utils.py",
    ],
    strict_deps = False,
    type_checking = False,
    deps = [
        "//tensorflow/python/framework:ops",
    ],
)

py_library(
    name = "np_utils",
    srcs = [
        "np_utils.py",
    ],
    strict_deps = False,
    type_checking = False,
    deps = [
        "//third_party/py/numpy",
    ],
)

py_library(
    name = "object_identity",
    srcs = ["object_identity.py"],
    strict_deps = False,
    type_checking = False,
    deps = [],
)

py_library(
    name = "tf_contextlib",
    srcs = ["tf_contextlib.py"],
    strict_deps = False,
    type_checking = False,
    deps = [
        "//tensorflow/python/util:tf_decorator_py",
    ],
)

py_library(
    name = "tf_inspect",
    srcs = ["tf_inspect.py"],
    strict_deps = False,
    type_checking = False,
    deps = [
        "//tensorflow/python/util:tf_decorator_py",
    ],
)

tf_py_strict_test(
    name = "tf_inspect_test",
    size = "small",
    srcs = ["tf_inspect_test.py"],
    deps = [
        ":tf_inspect",
        "//tensorflow/python/platform:client_testlib",
    ],
)

py_library(
    name = "vis_utils",
    srcs = [
        "vis_utils.py",
    ],
    strict_deps = False,
    type_checking = False,
    deps = [
        "//tensorflow/python/util:nest",
    ],
)

py_library(
    name = "dataset_creator",
    srcs = [
        "dataset_creator.py",
    ],
    strict_deps = False,
    type_checking = False,
    deps = [
        "//tensorflow/python/types:data",
        "//tensorflow/python/util:tf_export",
    ],
)
