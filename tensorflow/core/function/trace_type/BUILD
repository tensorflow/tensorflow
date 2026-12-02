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

load("@rules_python//python:proto.bzl", "py_proto_library")
load("@xla//third_party/rules_python/python:py_library.bzl", "py_library")
load("//tensorflow:tensorflow.bzl", "py_test")
load(
    "//tensorflow/core/platform:build_config.bzl",
    "tf_proto_library",
)

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    licenses = ["notice"],
)

py_library(
    name = "trace_type",
    srcs = [
        "__init__.py",
        "trace_type_builder.py",
    ],
    type_checking = True,
    visibility = ["//tensorflow:internal"],
    deps = [
        ":custom_nest_trace_type",
        ":default_types",
        ":serialization",
        ":util",
        "//tensorflow/python/types:trace",
        "//tensorflow/python/util:custom_nest_protocol",
    ],
)

py_library(
    name = "util",
    srcs = [
        "util.py",
    ],
    type_checking = True,
    visibility = ["//tensorflow:internal"],
    deps = [
        "//third_party/py/numpy",
    ],
)

py_test(
    name = "trace_type_test",
    srcs = ["trace_type_test.py"],
    strict_deps = True,
    # TODO(b/213375459): For continous benchmark monitoring
    visibility = ["//learning/brain/contrib/eager/python/examples:__pkg__"],
    deps = [
        ":custom_nest_trace_type",
        ":default_types",
        ":trace_type",
        #internal proto upb dep
        "//third_party/py/numpy",
        "//tensorflow/python/compat:v2_compat",
        "//tensorflow/python/data/ops:dataset_ops",
        "//tensorflow/python/data/ops:iterator_ops",
        "//tensorflow/python/eager:def_function",
        "//tensorflow/python/framework:combinations",
        "//tensorflow/python/framework:constant_op",
        "//tensorflow/python/framework:dtypes",
        "//tensorflow/python/framework:tensor",
        "//tensorflow/python/framework:tensor_spec",
        "//tensorflow/python/framework:test_lib",
        "//tensorflow/python/ops:array_ops",
        "//tensorflow/python/ops:resource_variable_ops",
        "//tensorflow/python/ops:variables",
        "//tensorflow/python/ops/ragged:ragged_tensor",
        "//tensorflow/python/platform:client_testlib",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_library(
    name = "default_types",
    srcs = [
        "default_types.py",
    ],
    type_checking = True,
    visibility = ["//tensorflow:internal"],
    deps = [
        ":serialization",
        ":util",
        "//tensorflow/core/function/trace_type:default_types_proto_py",
        "//tensorflow/python/types:trace",
        "//tensorflow/python/util:custom_nest_protocol",
    ],
)

py_test(
    name = "default_types_test",
    srcs = ["default_types_test.py"],
    strict_deps = True,
    deps = [
        ":default_types",
        ":serialization",
        #internal proto upb dep
        "//third_party/py/numpy",
        "//tensorflow/python/platform:client_testlib",
        "//tensorflow/python/types:trace",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_library(
    name = "custom_nest_trace_type",
    srcs = [
        "custom_nest_trace_type.py",
    ],
    type_checking = True,
    visibility = ["//tensorflow:internal"],
    deps = [
        ":util",
        "//tensorflow/python/types:trace",
        "//tensorflow/python/util:custom_nest_protocol",
    ],
)

py_test(
    name = "custom_nest_trace_type_test",
    srcs = ["custom_nest_trace_type_test.py"],
    strict_deps = True,
    deps = [
        ":custom_nest_trace_type",
        ":default_types",
        #internal proto upb dep
        "//tensorflow/python/platform:client_testlib",
        "//tensorflow/python/types:trace",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_library(
    name = "serialization",
    srcs = [
        "serialization.py",
    ],
    type_checking = True,
    visibility = ["//tensorflow:internal"],
    deps = ["//tensorflow/core/function/trace_type:serialization_proto_py"],
)

py_test(
    name = "serialization_test",
    srcs = ["serialization_test.py"],
    strict_deps = True,
    deps = [
        ":serialization",
        #internal proto upb dep
        "//tensorflow/core/function/trace_type:serialization_test_proto_py",
        "//tensorflow/python/platform:client_testlib",
    ],
)

tf_proto_library(
    name = "serialization_proto",
    srcs = [
        "serialization.proto",
    ],
    visibility = ["//tensorflow:internal"],
)

tf_proto_library(
    name = "serialization_test_proto",
    srcs = [
        "serialization_test.proto",
    ],
    protodeps = [
        ":serialization_proto",
    ],
    visibility = ["//tensorflow:internal"],
)

tf_proto_library(
    name = "default_types_proto",
    srcs = [
        "default_types.proto",
    ],
    protodeps = [
        ":serialization_proto",
    ],
    visibility = ["//tensorflow:internal"],
)

# copybara:uncomment_begin(google-only)
# py_proto_library(
#     name = "serialization_py_pb2",
#     visibility = ["//tensorflow:internal"],
#     deps = [":serialization_proto"],
# )
#
# py_proto_library(
#     name = "serialization_test_py_pb2",
#     visibility = ["//tensorflow:internal"],
#     deps = [":serialization_test_proto"],
# )
#
# py_proto_library(
#     name = "default_types_py_pb2",
#     visibility = ["//tensorflow:internal"],
#     deps = [":default_types_proto"],
# )
# copybara:uncomment_end
