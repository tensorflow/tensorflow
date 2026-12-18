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

load("//xla/tsl:tsl.bzl", "internal_visibility", "tsl_copts")
load("//xla/tsl/mkl:build_defs.bzl", "if_onednn_async")
load("//xla/tsl/mkl:graph.bzl", "onednn_cc_test")
load("//xla/tsl/platform:rules_cc.bzl", "cc_library")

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

cc_library(
    name = "convolution_thunk_serdes",
    srcs = ["convolution_thunk_serdes.cc"],
    hdrs = ["convolution_thunk_serdes.h"],
    deps = [
        "//xla/backends/cpu/runtime:convolution_dims",
        "//xla/backends/cpu/runtime:convolution_thunk",
        "//xla/backends/cpu/runtime:thunk",
        "//xla/backends/cpu/runtime:thunk_proto_cc",
        "//xla/backends/cpu/runtime:thunk_proto_serdes_impl",
        "//xla/backends/cpu/runtime:thunk_proto_serdes_utils",
        "//xla/hlo/ir:hlo",
        "//xla/runtime:resource_use",
        "//xla/service:buffer_allocation",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@tsl//tsl/platform:casts",
    ],
    alwayslink = 1,
)

cc_library(
    name = "copy_thunk_serdes",
    srcs = ["copy_thunk_serdes.cc"],
    hdrs = ["copy_thunk_serdes.h"],
    deps = [
        "//xla/backends/cpu/runtime:copy_thunk",
        "//xla/backends/cpu/runtime:thunk",
        "//xla/backends/cpu/runtime:thunk_proto_cc",
        "//xla/backends/cpu/runtime:thunk_proto_serdes_impl",
        "//xla/backends/cpu/runtime:thunk_proto_serdes_utils",
        "//xla/hlo/ir:hlo",
        "//xla/runtime:resource_use",
        "//xla/service:buffer_allocation",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@tsl//tsl/platform:casts",
    ],
    alwayslink = 1,
)

cc_library(
    name = "dot_thunk_serdes",
    srcs = ["dot_thunk_serdes.cc"],
    hdrs = ["dot_thunk_serdes.h"],
    deps = [
        "//xla/backends/cpu/runtime:dot_thunk",
        "//xla/backends/cpu/runtime:thunk",
        "//xla/backends/cpu/runtime:thunk_proto_cc",
        "//xla/backends/cpu/runtime:thunk_proto_serdes_impl",
        "//xla/backends/cpu/runtime:thunk_proto_serdes_utils",
        "//xla/hlo/ir:hlo",
        "//xla/runtime:resource_use",
        "//xla/service:buffer_allocation",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@tsl//tsl/platform:casts",
    ],
    alwayslink = 1,
)

cc_library(
    name = "ynn_fusion_thunk_serdes",
    srcs = ["ynn_fusion_thunk_serdes.cc"],
    hdrs = ["ynn_fusion_thunk_serdes.h"],
    deps = [
        "//xla:util",
        "//xla/backends/cpu:ynn_emitter",
        "//xla/backends/cpu:ynn_fusion_options_proto_cc",
        "//xla/backends/cpu:ynn_support",
        "//xla/backends/cpu/runtime:thunk",
        "//xla/backends/cpu/runtime:thunk_proto_cc",
        "//xla/backends/cpu/runtime:thunk_proto_serdes_impl",
        "//xla/backends/cpu/runtime:thunk_proto_serdes_utils",
        "//xla/backends/cpu/runtime/ynnpack:ynn_fusion_thunk",
        "//xla/backends/cpu/runtime/ynnpack:ynn_interop",
        "//xla/hlo/ir:hlo",
        "//xla/runtime:resource_use",
        "//xla/service:buffer_allocation",
        "//xla/stream_executor:device_address",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@tsl//tsl/platform:casts",
    ],
    alwayslink = 1,
)

cc_library(
    name = "collective_thunk_serdes",
    srcs = ["collective_thunk_serdes.cc"],
    hdrs = ["collective_thunk_serdes.h"],
    deps = [
        "//xla:util",
        "//xla/backends/cpu/runtime:all_gather_thunk",
        "//xla/backends/cpu/runtime:all_reduce_thunk",
        "//xla/backends/cpu/runtime:all_to_all_thunk",
        "//xla/backends/cpu/runtime:collective_permute_thunk",
        "//xla/backends/cpu/runtime:collective_thunk",
        "//xla/backends/cpu/runtime:reduce_scatter_thunk",
        "//xla/backends/cpu/runtime:thunk",
        "//xla/backends/cpu/runtime:thunk_proto_cc",
        "//xla/backends/cpu/runtime:thunk_proto_serdes_impl",
        "//xla/backends/cpu/runtime:thunk_proto_serdes_utils",
        "//xla/core/collectives:reduction_kind",
        "//xla/hlo/ir:hlo",
        "//xla/runtime:resource_use",
        "//xla/service:buffer_allocation",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@tsl//tsl/platform:casts",
    ],
    alwayslink = 1,
)

cc_library(
    name = "custom_call_thunk_serdes",
    srcs = ["custom_call_thunk_serdes.cc"],
    hdrs = ["custom_call_thunk_serdes.h"],
    copts = tsl_copts(),
    deps = [
        "//xla:xla_data_proto_cc",
        "//xla/backends/cpu/runtime:custom_call_thunk",
        "//xla/backends/cpu/runtime:thunk",
        "//xla/backends/cpu/runtime:thunk_proto_cc",
        "//xla/backends/cpu/runtime:thunk_proto_serdes_impl",
        "//xla/backends/cpu/runtime:thunk_proto_serdes_utils",
        "//xla/hlo/ir:hlo",
        "//xla/runtime:resource_use",
        "//xla/service:buffer_allocation",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@tsl//tsl/platform:casts",
    ] + if_onednn_async(
        [":onednn_custom_call_thunk_serdes_impl"],
        [":onednn_custom_call_thunk_serdes_stub"],
    ),
    alwayslink = 1,
)

cc_library(
    name = "onednn_custom_call_thunk_serdes_impl",
    srcs = ["onednn_custom_call_thunk_serdes.cc"],
    hdrs = ["onednn_custom_call_thunk_serdes.h"],
    tags = ["manual"],
    deps = [
        "//xla/backends/cpu/libraries/onednn:onednn_config_proto_cc",
        "//xla/backends/cpu/runtime:thunk",
        "//xla/backends/cpu/runtime:thunk_proto_cc",
        "//xla/backends/cpu/runtime:thunk_proto_serdes_utils",
        "//xla/backends/cpu/runtime/onednn:onednn_op_thunk",
        "//xla/service:buffer_allocation",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

cc_library(
    name = "onednn_custom_call_thunk_serdes_stub",
    srcs = ["onednn_custom_call_thunk_serdes_stub.cc"],
    hdrs = ["onednn_custom_call_thunk_serdes.h"],
    tags = ["manual"],
    deps = [
        "//xla/backends/cpu/runtime:thunk",
        "//xla/backends/cpu/runtime:thunk_proto_cc",
        "//xla/service:buffer_allocation",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
    ],
)

onednn_cc_test(
    name = "onednn_custom_call_thunk_serdes_test",
    srcs = ["onednn_custom_call_thunk_serdes_test.cc"],
    deps = [
        ":custom_call_thunk_serdes",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:shape_util",
        "//xla/backends/cpu/libraries/onednn:onednn_config_proto_cc",
        "//xla/backends/cpu/runtime:thunk",
        "//xla/backends/cpu/runtime:thunk_proto_cc",
        "//xla/backends/cpu/runtime:thunk_proto_serdes",
        "//xla/backends/cpu/runtime:thunk_testlib",
        "//xla/backends/cpu/runtime/onednn:onednn_op_thunk",
        "//xla/service:buffer_allocation",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
        "@tsl//tsl/platform:casts",
    ],
)

cc_library(
    name = "fft_thunk_serdes",
    srcs = ["fft_thunk_serdes.cc"],
    hdrs = ["fft_thunk_serdes.h"],
    deps = [
        "//xla/backends/cpu/runtime:fft_thunk",
        "//xla/backends/cpu/runtime:thunk",
        "//xla/backends/cpu/runtime:thunk_proto_cc",
        "//xla/backends/cpu/runtime:thunk_proto_serdes_impl",
        "//xla/backends/cpu/runtime:thunk_proto_serdes_utils",
        "//xla/hlo/ir:hlo",
        "//xla/runtime:resource_use",
        "//xla/service:buffer_allocation",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@tsl//tsl/platform:casts",
    ],
    alwayslink = 1,
)

# Utility target to link all thunk serdes implementations.
cc_library(
    name = "all_thunk_serdes",
    deps = [
        ":collective_thunk_serdes",
        ":convolution_thunk_serdes",
        ":copy_thunk_serdes",
        ":custom_call_thunk_serdes",
        ":dot_thunk_serdes",
        ":fft_thunk_serdes",
        ":ynn_fusion_thunk_serdes",
    ],
    alwayslink = 1,
)
