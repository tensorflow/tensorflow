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

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("//xla:xla.default.bzl", "xla_cc_test")
load("//xla/tsl:tsl.bzl", "internal_visibility")
load("//xla/tsl:tsl.default.bzl", "get_compatible_with_portable")
load(
    "//xla/tsl/platform:build_config.bzl",
    "tf_proto_library",
)

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = internal_visibility([":friends"]),
    licenses = ["notice"],
)

package_group(
    name = "friends",
    includes = [
        "//xla:friends",
    ],
)

tf_proto_library(
    name = "gpu_executable_proto",
    srcs = ["gpu_executable.proto"],
    deps = [
        ":dense_data_intermediate_proto",
        "//xla:shape_util_proto",
        "//xla:xla_data_proto",
        "//xla:xla_proto",
        "//xla/backends/gpu/runtime:thunk_proto",
        "//xla/service:gpu_topology_proto",
        "//xla/service:hlo_proto",
        "//xla/service/cpu:executable_proto",
        "//xla/stream_executor:gpu_compute_capability_proto",
        "//xla/stream_executor/abi:executable_abi_version_proto",
    ],
)

cc_library(
    name = "dense_data_intermediate",
    srcs = ["dense_data_intermediate.cc"],
    hdrs = ["dense_data_intermediate.h"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        ":dense_data_intermediate_proto_cc",
        "//xla:literal",
        "//xla:shape_util",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
    ],
)

tf_proto_library(
    name = "dense_data_intermediate_proto",
    srcs = ["dense_data_intermediate.proto"],
)

xla_cc_test(
    name = "dense_data_intermediate_test",
    srcs = ["dense_data_intermediate_test.cc"],
    deps = [
        ":dense_data_intermediate",
        ":dense_data_intermediate_proto_cc",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:types",
        "//xla/tests:xla_internal_test_main",
        "@com_google_googletest//:gtest",
    ],
)
