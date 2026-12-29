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

# Integrates Shardy into the current XLA pipeline.

load("//xla:xla.default.bzl", "xla_cc_binary", "xla_cc_test")
load("//xla/tsl:tsl.bzl", "internal_visibility")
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
    name = "shardy_xla_pass",
    srcs = ["shardy_xla_pass.cc"],
    hdrs = ["shardy_xla_pass.h"],
    deps = [
        ":constants",
        ":utils",
        "//xla:shape_layout",
        "//xla:shape_util",
        "//xla:status_macros",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/ir:hlo_module_metadata",
        "//xla/hlo/ir:stack_frames",
        "//xla/hlo/parallel:hlo_parallel_utils",
        "//xla/hlo/pass:hlo_pass",
        "//xla/hlo/pass:hlo_pass_context",
        "//xla/hlo/pass:hlo_pass_options",
        "//xla/hlo/pass:hlo_pass_registry",
        "//xla/hlo/transforms/simplifiers:hlo_dce",
        "//xla/hlo/transforms/simplifiers:tuple_simplifier",
        "//xla/hlo/translate:stablehlo",
        "//xla/hlo/utils:hlo_sharding_util",
        "//xla/service:computation_layout",
        "//xla/service:dump",
        "//xla/service:hlo_proto_cc",
        "//xla/service/spmd/shardy/sdy_round_trip:pipelines",
        "//xla/service/spmd/shardy/stablehlo_round_trip:stablehlo_export",
        "//xla/service/spmd/shardy/stablehlo_round_trip:stablehlo_import",
        "//xla/tsl/framework/mlir:status_scoped_diagnostic_handler",
        "//xla/tsl/platform:env",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_googlesource_code_re2//:re2",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:Support",
        "@shardy//shardy/common:file_utils",
        "@shardy//shardy/dialect/sdy/ir:dialect",
        "@shardy//shardy/dialect/sdy/transforms/common:partitioner_stage",
        "@shardy//shardy/dialect/sdy/transforms/common:propagation_options",
        "@shardy//shardy/dialect/sdy/transforms/export:utils",
        "@shardy//shardy/dialect/sdy/transforms/propagation:passes",
        "@tsl//tsl/platform",
        "@tsl//tsl/platform:path",
    ],
    alwayslink = True,
)

cc_library(
    name = "utils",
    srcs = ["utils.cc"],
    hdrs = ["utils.h"],
    deps = [
        ":constants",
        "//xla/hlo/ir:hlo_sharding",
        "//xla/hlo/ir:mesh_and_axis",
        "//xla/hlo/ir:named_sharding",
        "//xla/hlo/translate/hlo_to_mhlo:hlo_utils",
        "//xla/mlir_hlo:hlo_dialect_registration",
        "//xla/service/spmd/shardy/extensions:custom_call_extensions",
        "//xla/service/spmd/shardy/extensions:mhlo_extensions",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:AsmParser",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:FuncExtensions",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
        "@shardy//shardy/dialect/sdy/ir:dialect",
        "@shardy//shardy/dialect/sdy/ir:register",
        "@stablehlo//:stablehlo_ops",
    ],
)

xla_cc_test(
    name = "utils_test",
    srcs = ["utils_test.cc"],
    deps = [
        ":utils",
        "//xla/hlo/ir:hlo_sharding",
        "//xla/hlo/parser:hlo_parser",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@shardy//shardy/dialect/sdy/ir:dialect",
    ],
)

cc_library(
    name = "constants",
    hdrs = ["constants.h"],
    deps = ["@llvm-project//llvm:Support"],
)

cc_library(
    name = "shardy_manual_computation_inliner",
    srcs = ["shardy_manual_computation_inliner.cc"],
    hdrs = ["shardy_manual_computation_inliner.h"],
    deps = [
        ":constants",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/pass:hlo_pass_registry",
        "//xla/hlo/transforms:call_inliner",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
    alwayslink = True,
)

xla_cc_test(
    name = "shardy_manual_computation_inliner_test",
    srcs = ["shardy_manual_computation_inliner_test.cc"],
    deps = [
        ":shardy_manual_computation_inliner",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_cc_test(
    name = "shardy_xla_pass_test",
    srcs = ["shardy_xla_pass_test.cc"],
    deps = [
        ":constants",
        ":shardy_xla_pass",
        "//xla:array",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/ir:mesh_and_axis",
        "//xla/hlo/ir:named_sharding",
        "//xla/hlo/ir:tile_assignment",
        "//xla/hlo/parser:hlo_parser",
        "//xla/hlo/testlib:filecheck",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/hlo/utils:hlo_matchers",
        "//xla/pjrt/c:pjrt_c_api_custom_partitioner_extension_hdrs",
        "//xla/python:custom_partition_callback",
        "//xla/python:inspect_sharding",
        "//xla/service:computation_layout",
        "//xla/service:custom_call_sharding_helper",
        "//xla/service/spmd:sharding_format_picker",
        "//xla/tsl/platform:env",
        "//xla/tsl/testing:temporary_directory",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@shardy//shardy/dialect/sdy/transforms/common:partitioner_stage",
        "@shardy//shardy/dialect/sdy/transforms/common:propagation_options",
        "@tsl//tsl/platform:path",
    ],
)

xla_cc_binary(
    name = "sdy_opt",
    srcs = ["sdy_opt_main.cc"],
    deps = [
        "//xla/mlir_hlo:hlo_dialect_registration",
        "//xla/mlir_hlo:stablehlo_extension_passes",
        "//xla/service/spmd/shardy/extensions:custom_call_extensions",
        "//xla/service/spmd/shardy/extensions:mhlo_extensions",
        "//xla/service/spmd/shardy/round_trip_common:import_constants",
        "//xla/service/spmd/shardy/round_trip_common:import_sdy_custom_calls",
        "//xla/service/spmd/shardy/round_trip_common:open_while_free_vars_sharding",
        "//xla/service/spmd/shardy/sdy_round_trip:dedup_meshes",
        "//xla/service/spmd/shardy/sdy_round_trip:export_ops",
        "//xla/service/spmd/shardy/sdy_round_trip:export_shardy_attrs",
        "//xla/service/spmd/shardy/sdy_round_trip:import_shardy_attrs",
        "//xla/service/spmd/shardy/sdy_round_trip:pipelines",
        "//xla/service/spmd/shardy/sdy_round_trip:shard_map_export",
        "//xla/service/spmd/shardy/sdy_round_trip:shard_map_import",
        "//xla/service/spmd/shardy/sdy_round_trip/test_utils:stablehlo_to_hlo_to_stablehlo",
        "//xla/service/spmd/shardy/sdy_round_trip/test_utils:testing_pipeline",
        "//xla/service/spmd/shardy/stablehlo_round_trip:export_callback_custom_calls",
        "//xla/service/spmd/shardy/stablehlo_round_trip:export_manual_reduction_collectives_cc",
        "//xla/service/spmd/shardy/stablehlo_round_trip:export_ops",
        "//xla/service/spmd/shardy/stablehlo_round_trip:export_shardings",
        "//xla/service/spmd/shardy/stablehlo_round_trip:shard_map_export",
        "//xla/service/spmd/shardy/stablehlo_round_trip:stablehlo_export",
        "//xla/service/spmd/shardy/stablehlo_round_trip:stablehlo_import",
        "@llvm-project//mlir:AllPassesAndDialects",
        "@llvm-project//mlir:FuncExtensions",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:MlirOptLib",
        "@llvm-project//mlir:RegisterAllPasses",  # build_cleaner: keep
        "@shardy//shardy/dialect/sdy/ir:register",
        "@shardy//shardy/dialect/sdy/transforms:passes",
    ],
)
