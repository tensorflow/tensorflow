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
load("//xla/tsl:tsl.default.bzl", "get_compatible_with_portable")
load("//xla/tsl/platform:build_config.bzl", "tf_proto_library")

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = [":friends"],
    licenses = ["notice"],
)

package_group(
    name = "friends",
    includes = [
        "//xla:friends",
    ],
)

tf_proto_library(
    name = "xtile_config_proto",
    srcs = ["xtile_config.proto"],
    make_default_target_header_only = True,
    deps = ["//xla:xla_data_proto"],
)

cc_library(
    name = "tiling_from_block_parameters",
    srcs = ["tiling_from_block_parameters.cc"],
    hdrs = [
        "tiling_from_block_parameters.h",
    ],
    compatible_with = get_compatible_with_portable(),
    deps = [
        ":block_level_parameters",
        ":xtile_config_proto_cc",
        "//xla:status_macros",
        "//xla:util",
        "//xla/hlo/analysis/tiling:tile",
        "//xla/hlo/ir:hlo",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@llvm-project//llvm:Support",
    ],
)

xla_cc_test(
    name = "tiling_from_block_parameters_test",
    srcs = ["tiling_from_block_parameters_test.cc"],
    deps = [
        ":block_level_parameters",
        ":tiling_from_block_parameters",
        ":xtile_config_proto_cc",
        "//xla:status_macros",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/core:backend_configs_proto_cc",
        "//xla/hlo/analysis:symbolic_map",
        "//xla/hlo/analysis/tiling:tile",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/hlo/utils:hlo_traversal",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest_main",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:IR",
    ],
)

cc_library(
    name = "block_level_parameters",
    srcs = ["block_level_parameters.cc"],
    hdrs = [
        "block_level_parameters.h",
    ],
    compatible_with = get_compatible_with_portable(),
    deps = [":xtile_config_proto_cc"],
)

xla_cc_test(
    name = "block_level_parameters_test",
    srcs = ["block_level_parameters_test.cc"],
    deps = [
        ":block_level_parameters",
        ":xtile_config_proto_cc",
        "//xla/tsl/util/proto:parse_text_proto",
        "//xla/tsl/util/proto:proto_matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "tiling_config_verifier",
    srcs = ["tiling_config_verifier.cc"],
    hdrs = ["tiling_config_verifier.h"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        ":anchor_ref",
        ":xtile_config_proto_cc",
        "//xla:shape_util",
        "//xla/hlo/analysis/tiling:tiling_util",
        "//xla/hlo/ir:hlo",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@llvm-project//llvm:Support",
    ],
)

xla_cc_test(
    name = "tiling_config_verifier_test",
    srcs = ["tiling_config_verifier_test.cc"],
    deps = [
        ":tiling_config_verifier",
        ":xtile_config_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/tsl/platform:test",
        "//xla/tsl/util/proto:parse_text_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "peer_ops",
    hdrs = ["peer_ops.h"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        "//xla/hlo/ir:hlo",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/strings:string_view",
    ],
)

xla_cc_test(
    name = "peer_ops_test",
    srcs = ["peer_ops_test.cc"],
    deps = [
        ":peer_ops",
        ":xtile_config_proto_cc",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla/hlo/ir:hlo",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "phased_kernel_plan",
    srcs = ["phased_kernel_plan.cc"],
    hdrs = ["phased_kernel_plan.h"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        ":block_level_parameters",
        ":peer_ops",
        ":tiling_from_block_parameters",
        ":xtile_config_proto_cc",
        "//xla:shape_util",
        "//xla:status_macros",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla/codegen/xtile/ir:xtile",
        "//xla/hlo/analysis:indexing_analysis",
        "//xla/hlo/analysis:interval",
        "//xla/hlo/analysis:symbolic_map",
        "//xla/hlo/analysis/tiling:scheduling",
        "//xla/hlo/analysis/tiling:tile",
        "//xla/hlo/analysis/tiling:tiled_hlo",
        "//xla/hlo/analysis/tiling:tiling_util",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/utils:hlo_traversal",
        "//xla/service:hlo_module_config",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/types:span",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:IR",
    ],
)

xla_cc_test(
    name = "phased_kernel_plan_test",
    srcs = ["phased_kernel_plan_test.cc"],
    deps = [
        ":peer_ops",
        ":phased_kernel_plan",
        "//xla:xla_data_proto_cc",
        "//xla/codegen/xtile/ir:xtile",
        "//xla/hlo/analysis/tiling:scheduling",
        "//xla/hlo/analysis/tiling:tile",
        "//xla/hlo/analysis/tiling:tiled_hlo",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/hlo/testlib:verified_hlo_module",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:source_location",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@llvm-project//mlir:IR",
    ],
)

cc_library(
    name = "anchor_ref",
    srcs = ["anchor_ref.cc"],
    hdrs = ["anchor_ref.h"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        "//xla:shape_util",
        "//xla/hlo/ir:hlo",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

xla_cc_test(
    name = "anchor_ref_test",
    srcs = ["anchor_ref_test.cc"],
    deps = [
        ":anchor_ref",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)
