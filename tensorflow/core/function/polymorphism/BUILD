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
    name = "type_dispatch",
    srcs = [
        "type_dispatch.py",
    ],
    type_checking = True,
    visibility = ["//visibility:private"],
    deps = [
        ":function_type",
    ],
)

py_test(
    name = "type_dispatch_test",
    srcs = ["type_dispatch_test.py"],
    strict_deps = True,
    deps = [
        ":function_type",
        ":type_dispatch",
        #internal proto upb dep
        "//tensorflow/python/platform:client_testlib",
        "//tensorflow/python/types:trace",
    ],
)

py_library(
    name = "function_cache",
    srcs = ["function_cache.py"],
    type_checking = True,
    visibility = [
        "//tensorflow/python/eager:__subpackages__",
    ],
    deps = [
        ":function_type",
        "//tensorflow/core/function/polymorphism:type_dispatch",
        "//tensorflow/core/function/trace_type",
    ],
)

py_test(
    name = "function_cache_test",
    size = "medium",
    srcs = ["function_cache_test.py"],
    strict_deps = True,
    # TODO(b/213375459): For continuous benchmark monitoring
    visibility = ["//learning/brain/contrib/eager/python/examples:__pkg__"],
    deps = [
        ":function_cache",
        #internal proto upb dep
        "//tensorflow/core/function/polymorphism:function_type",
        "//tensorflow/core/function/trace_type",
        "//tensorflow/python/ops:array_ops",
        "//tensorflow/python/platform:client_testlib",
        "//tensorflow/python/types:trace",
    ],
)

py_library(
    name = "function_type",
    srcs = [
        "function_type.py",
    ],
    type_checking = True,
    visibility = ["//tensorflow:internal"],
    deps = [
        "//tensorflow/core/function/polymorphism:function_type_proto_py",
        "//tensorflow/core/function/trace_type",
        "//tensorflow/core/function/trace_type:serialization",
        "//tensorflow/python/types:core",
        "//tensorflow/python/types:trace",
        "@absl_py//absl/logging",
    ],
)

tf_proto_library(
    name = "function_type_proto",
    srcs = [
        "function_type.proto",
    ],
    protodeps = [
        "//tensorflow/core/function/trace_type:serialization_proto",
    ],
    visibility = ["//visibility:private"],
)

# copybara:uncomment_begin(google-only)
# py_proto_library(
#     name = "function_type_py_pb2",
#     visibility = ["//visibility:private"],
#     deps = [":function_type_proto"],
# )
# copybara:uncomment_end

py_test(
    name = "function_type_test",
    srcs = ["function_type_test.py"],
    strict_deps = True,
    deps = [
        ":function_type",
        #internal proto upb dep
        "//tensorflow/core/function/polymorphism:function_type_proto_py",
        "//tensorflow/core/function/trace_type",
        "//tensorflow/core/function/trace_type:serialization",
        "//tensorflow/python/framework:func_graph",
        "//tensorflow/python/platform:client_testlib",
        "//tensorflow/python/types:trace",
        "@absl_py//absl/testing:parameterized",
    ],
)
