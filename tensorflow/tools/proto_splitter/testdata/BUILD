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
load("@xla//third_party/rules_python/python:py_binary.bzl", "py_binary")
load(
    "//tensorflow/core/platform:build_config.bzl",
    "tf_proto_library",
)

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = ["//tensorflow/tools/proto_splitter:__subpackages__"],
    licenses = ["notice"],
)

exports_files([
    "df-split-tree.cpb",
    "df-split-tree.pbtxt",
    "bf-split-tree.cpb",
    "bf-split-tree.pbtxt",
    "split-tree.pbtxt",
    "split-large-nodes.cpb",
    "split-large-nodes.pb",
    "split-large-nodes.pbtxt",
    "split-standard.cpb",
    "split-standard.pb",
    "split-standard.pbtxt",
    "split-large-constant.cpb",
    "split-large-constant.pbtxt",
    "split-lots-nodes.cpb",
    "split-lots-nodes.pb",
    "split-lots-nodes.pbtxt",
    "split-large-constant.cpb",
    "split-large-constant.pb",
    "split-large-constant.pbtxt",
    "function-large-nodes.pb",
    "function-lots-of-nodes.pb",
    "graph-def-and-function.pb",
    "many-field.cpb",
    "many-field.pbtxt",
])

tf_proto_library(
    name = "test_message_proto",
    srcs = ["test_message.proto"],
    make_default_target_header_only = True,
    visibility = [
        "//tensorflow/cc/saved_model:__subpackages__",
        "//tensorflow/tools/proto_splitter:__subpackages__",
    ],
)

# copybara:uncomment_begin(google-only)
#
# py_proto_library(
#     name = "test_message_proto_py_pb2",
#     deps = [
#         ":test_message_proto",
#     ],
# )
#
# py_binary(
#     name = "split_gen",
#     srcs = ["split_gen.py"],
#     strict_deps = True,
#     type_checking = False,
#     deps = [
#         ":test_message_proto_py_pb2",
#         "//tensorflow/python/lib/io:file_io",
#         "//tensorflow/tools/proto_splitter:chunk_proto_py_pb2",
#         "//tensorflow/tools/proto_splitter:split",
#         "//tensorflow/tools/proto_splitter:util",
#         "@absl_py//absl:app",
#         "@absl_py//absl/flags",
#         "@absl_py//absl/logging",
#     ],
# )
#
# py_binary(
#     name = "split_graph_def_gen",
#     srcs = ["split_graph_def_gen.py"],
#     strict_deps = True,
#     type_checking = False,
#     deps = [
#         "//tensorflow/core:protos_all_py",
#         "//tensorflow/python/lib/io:file_io",
#         "//tensorflow/tools/proto_splitter:constants",
#         "//tensorflow/tools/proto_splitter:split_graph_def",
#         "//tensorflow/tools/proto_splitter/python:test_util",
#         "@absl_py//absl:app",
#         "@absl_py//absl/flags",
#         "@absl_py//absl/logging",
#     ],
# )
#
# py_binary(
#     name = "split_saved_model_gen",
#     srcs = ["split_saved_model_gen.py"],
#     strict_deps = True,
#     type_checking = False,
#     deps = [
#         "//tensorflow/core:protos_all_py",
#         "//tensorflow/python/lib/io:file_io",
#         "//tensorflow/tools/proto_splitter:constants",
#         "//tensorflow/tools/proto_splitter/python:saved_model",
#         "//tensorflow/tools/proto_splitter/python:test_util",
#         "@absl_py//absl:app",
#         "@absl_py//absl/flags",
#         "@absl_py//absl/logging",
#     ],
# )
#
# py_binary(
#     name = "many_field_gen",
#     srcs = ["many_field_gen.py"],
#     strict_deps = True,
#     type_checking = False,
#     deps = [
#         ":test_message_proto_py_pb2",
#         "//tensorflow/python/lib/io:file_io",
#         "//tensorflow/tools/proto_splitter:split",
#         "@absl_py//absl:app",
#         "@absl_py//absl/flags",
#     ],
# )
#
# copybara:uncomment_end
