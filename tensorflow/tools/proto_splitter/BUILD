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
#   Utilities for splitting and joining large protos > 2GB.

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_python//python:proto.bzl", "py_proto_library")
load("@xla//third_party/rules_python/python:py_library.bzl", "py_library")
load(
    "//tensorflow:tensorflow.bzl",
    "if_oss",
    "py_test",
    "tf_cc_test",
)
load(
    "//tensorflow/core/platform:build_config.bzl",
    "tf_proto_library",
)

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = [
        "__subpackages__",
        "//tensorflow:internal",
    ],
    licenses = ["notice"],
)

tf_proto_library(
    name = "versions_proto",
    srcs = ["versions.proto"],
    make_default_target_header_only = True,
)

tf_proto_library(
    name = "chunk_proto",
    srcs = ["chunk.proto"],
    make_default_target_header_only = True,
    protodeps = [":versions_proto"],
)

# OSS-only: Required to link the impl files.
cc_library(
    name = "protos_impl",
    deps = if_oss([
        "//tensorflow/tools/proto_splitter:chunk_proto_cc_impl",
        "//tensorflow/tools/proto_splitter:versions_proto_cc_impl",
        "//tensorflow/tools/proto_splitter/testdata:test_message_proto_cc_impl",
    ]),
)

# copybara:uncomment_begin(google-only)
#
# py_proto_library(
#     name = "versions_proto_py_pb2",
#     deps = [
#         ":versions_proto",
#     ],
# )
#
# py_proto_library(
#     name = "chunk_proto_py_pb2",
#     deps = [
#         ":chunk_proto",
#     ],
# )
#
# copybara:uncomment_end

py_library(
    name = "split",
    srcs = ["split.py"],
    type_checking = True,
    deps = [
        ":chunk_proto_py",
        ":util",
        ":version",
        ":versions_proto_py",
        "//tensorflow/python/lib/io:file_io",
        "@absl_py//absl/logging",
        "@riegeli//python/riegeli",
    ],
)

py_library(
    name = "version",
    srcs = ["version.py"],
    type_checking = True,
)

py_test(
    name = "split_test",
    srcs = ["split_test.py"],
    strict_deps = True,
    tags = [
        "no_mac",  # b/291933687
        "no_windows",  # b/291001524
    ],
    type_checking = False,
    deps = [
        ":chunk_proto_py",
        ":split",
        ":versions_proto_py",
        #internal proto upb dep
        "//tensorflow/python/platform:client_testlib",
        "//tensorflow/tools/proto_splitter/testdata:test_message_proto_py",
        "@absl_py//absl/testing:parameterized",
        "@riegeli//python/riegeli",
    ],
)

py_library(
    name = "constants",
    srcs = ["constants.py"],
    type_checking = True,
    visibility = ["//visibility:public"],
)

py_library(
    name = "split_graph_def",
    srcs = ["split_graph_def.py"],
    type_checking = True,
    deps = [
        ":constants",
        ":split",
        ":util",
        "//tensorflow/core:protos_all_py",
        "//tensorflow/python/framework:tensor_util",
    ],
)

py_test(
    name = "split_graph_def_test",
    srcs = ["split_graph_def_test.py"],
    strict_deps = True,
    tags = [
        "no_mac",  # b/291933687
        "no_windows",  # b/291001524
    ],
    type_checking = False,
    deps = [
        ":chunk_proto_py",
        ":constants",
        ":split_graph_def",
        ":util",
        #internal proto upb dep
        "//tensorflow/core:protos_all_py",
        "//tensorflow/python/platform:client_testlib",
        "//tensorflow/tools/proto_splitter/python:test_util",
    ],
)

py_library(
    name = "util",
    srcs = ["util.py"],
    type_checking = True,
    deps = [":chunk_proto_py"],
)

py_test(
    name = "util_test",
    srcs = ["util_test.py"],
    strict_deps = True,
    type_checking = False,
    deps = [
        ":util",
        #internal proto upb dep
        "//tensorflow/python/platform:client_testlib",
        "//tensorflow/tools/proto_splitter/testdata:test_message_proto_py",
    ],
)

cc_library(
    name = "merge_impl",
    srcs = [
        "merge.cc",
        "merge.h",
    ],
    deps = [
        ":chunk_proto_cc",
        "//tensorflow/core:lib",
        "//tensorflow/tools/proto_splitter/cc:util",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@riegeli//riegeli/base:object",
        "@riegeli//riegeli/bytes:fd_reader",
        "@riegeli//riegeli/bytes:string_reader",
        "@riegeli//riegeli/records:record_reader",
        "@tsl//tsl/platform:protobuf",
    ] + if_oss([
        "//tensorflow/tools/proto_splitter:protos_impl",
    ]),
)

cc_library(
    name = "merge",
    hdrs = ["merge.h"],
    visibility = [
        "//tensorflow:internal",
        "//tensorflow/cc/experimental/tf2:__subpackages__",
        "//tensorflow/cc/saved_model/image_format:__subpackages__",
        "//waymo/ml/deploy:__subpackages__",
    ],
    deps = [
        ":chunk_proto_cc",
        ":merge_impl",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings:string_view",
        "@riegeli//riegeli/bytes:fd_reader",
        "@riegeli//riegeli/records:record_reader",
        "@tsl//tsl/platform:protobuf",
    ] + if_oss([
        "//tensorflow/tools/proto_splitter:protos_impl",
    ]),
)

tf_cc_test(
    name = "merge_test",
    srcs = ["merge_test.cc"],
    data = [
        "//tensorflow/cc/saved_model:testdata/chunked_saved_model/chunked_model/saved_model.cpb",
        "//tensorflow/cc/saved_model:testdata/chunked_saved_model/chunked_model/saved_model.pbtxt",
        "//tensorflow/tools/proto_splitter/testdata:bf-split-tree.cpb",
        "//tensorflow/tools/proto_splitter/testdata:bf-split-tree.pbtxt",
        "//tensorflow/tools/proto_splitter/testdata:df-split-tree.cpb",
        "//tensorflow/tools/proto_splitter/testdata:df-split-tree.pbtxt",
        "//tensorflow/tools/proto_splitter/testdata:many-field.cpb",
        "//tensorflow/tools/proto_splitter/testdata:many-field.pbtxt",
        "//tensorflow/tools/proto_splitter/testdata:split-large-constant.cpb",
        "//tensorflow/tools/proto_splitter/testdata:split-large-constant.pbtxt",
        "//tensorflow/tools/proto_splitter/testdata:split-large-nodes.cpb",
        "//tensorflow/tools/proto_splitter/testdata:split-large-nodes.pbtxt",
        "//tensorflow/tools/proto_splitter/testdata:split-lots-nodes.cpb",
        "//tensorflow/tools/proto_splitter/testdata:split-lots-nodes.pbtxt",
        "//tensorflow/tools/proto_splitter/testdata:split-standard.cpb",
        "//tensorflow/tools/proto_splitter/testdata:split-standard.pbtxt",
        "//tensorflow/tools/proto_splitter/testdata:split-tree.pbtxt",
    ],
    tags = [
        "no_mac",  # b/291933687
        "no_windows",  # b/291001524
    ],
    deps = [
        ":chunk_proto_cc",
        ":merge",
        "//tensorflow/core:protos_all_cc",
        "//tensorflow/core:test",
        "//tensorflow/core/platform:path",
        "//tensorflow/tools/proto_splitter/cc:test_util",
        "//tensorflow/tools/proto_splitter/cc:util",
        "//tensorflow/tools/proto_splitter/testdata:test_message_proto_cc",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
        "@tsl//tsl/platform:env",
        "@tsl//tsl/platform:protobuf",
        "@tsl//tsl/platform:statusor",
        "@xla//xla/tsl/platform:env",
    ] + if_oss([
        "//tensorflow/tools/proto_splitter:protos_impl",
    ]),
)
