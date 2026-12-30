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

load(
    "@local_config_rocm//rocm:build_defs.bzl",
    "if_rocm_is_configured",
)
load(
    "@local_config_sycl//sycl:build_defs.bzl",
    "if_sycl_is_configured",
)
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("//xla:lit.bzl", "lit_device_test", "lit_test_suite")
load("//xla:xla.default.bzl", "xla_cc_binary", "xla_cc_test")
load("//xla/tests:build_defs.bzl", "AMD_GPU_ANY_BACKEND", "xla_test")
load("//xla/tsl:tsl.bzl", "if_google")
load(
    "//xla/tsl/platform/default:cuda_build_defs.bzl",
    "if_cuda_is_configured",
)

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    licenses = ["notice"],
)

cc_library(
    name = "triton_test_correctness_lib",
    testonly = 1,
    srcs = ["triton_test_correctness_lib.cc"],
    hdrs = ["triton_test_correctness_lib.h"],
    deps = [
        "//xla:error_spec",
        "//xla:literal",
        "//xla/tests:literal_test_util",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest_for_library",
    ],
)

xla_cc_test(
    name = "triton_test_correctness_test",
    srcs = ["triton_test_correctness_test.cc"],
    deps = [
        ":triton_test_correctness_lib",
        "//xla:error_spec",
        "//xla:literal",
        "//xla:literal_util",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_cc_binary(
    name = "triton_test_correctness",
    testonly = 1,
    srcs = ["triton_test_correctness.cc"],
    linkopts = ["-Wl,-rpath,$$ORIGIN/../lit_lib"],
    deps = [
        ":triton_test_correctness_lib",
        "//xla:debug_options_flags",
        "//xla:error_spec",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:parse_flags_from_env",
        "//xla/hlo/ir:hlo",
        "//xla/service:gpu_plugin",
        "//xla/tests:hlo_interpreter_reference_mixin",
        "//xla/tests:hlo_test_base",
        "//xla/tests:pjrt_gpu_client_registry",
        "//xla/tests:test_utils",
        "//xla/tools:hlo_module_loader",
        "//xla/tsl/util:command_line_flags",
        "@com_google_absl//absl/log",
        "@com_google_googletest//:gtest",
    ] + if_cuda_is_configured([
        "//xla/stream_executor/cuda:all_runtime",
    ]) + if_rocm_is_configured([
        "//xla/stream_executor/rocm:all_runtime",
    ]) + if_sycl_is_configured([
        "//xla/stream_executor/sycl:all_runtime",
    ]),
)

deviceless_tests = [
    "bitcast/bitcast_reduce_stride1.hlo",
    "collectives/all_reduce.hlo",
    "collectives/all_gather.hlo",
    "collectives/all_gather_two_shot.hlo",
    "collectives/all_gather_two_shot_variadic.hlo",
    "concat/concat_active_scalar_constant.hlo",
    "concat/concat_offset_not_a_multiple_of_tile_size.hlo",
    "concat/concat_prune_inactive.hlo",
    "concat/concat_strided_slice_misaligned.hlo",
    "concat/concat_xtile.hlo",
    "constraints/max_tensor_elements_violation.hlo",
    "dot/duplicate_dot_operand.hlo",
    "ragged_dot/group_size_contracting.hlo",
    "ragged_dot/group_size_multiple_tiles_per_pid.hlo",
    "ragged_dot/group_size_non_contracting.hlo",
    "ragged_dot/group_size_non_contracting_transposed_schedule.hlo",
    "ragged_dot/group_size_padded_tile.hlo",
    "reduce/reduce_minor_extra_out.hlo",
    "reduce/reduce_to_scalar_extra_out.hlo",
    "reduce_window/gather_reduce_window_gather.hlo",
    "reduce_window/reduce_window_2d.hlo",
    "reduce_window/reduce_window_batched.hlo",
    "reduce_window/reduce_window_invalid_combiner.hlo",
    "reduce_window/reduce_window_large_padded.hlo",
    "reduce_window/reduce_window_non_neutral_init.hlo",
    "reduce_window/reduce_window_padded.hlo",
    "reduce_window/reduce_window_unit_window.hlo",
    "scatter/scatter_fused_operand_rejected.hlo",
    "scatter/scatter_mixed_types_rejected.hlo",
    "scatter/scatter_partial_slice_unaligned_rejected.hlo",
    "scatter/scatter_pred_combiner_rejected.hlo",
    "scatter/scatter_shared_operand_rejected.hlo",
    "scatter/scatter_unsigned_indices_rejected.hlo",
    "scatter/scatter_variadic_rejected.hlo",
    "slice/slice_extra_out_padding.hlo",
    "tiling_config/fusion_to_tiled_hlo.hlo",
    "tiling_config/variadic_collective.hlo",
]

lit_test_suite(
    name = "deviceless_tests",
    srcs = deviceless_tests,
    cfg = "//xla:lit.cfg.py",
    tools = [
        "//xla/backends/gpu/codegen/triton/tools:fusion_to_tiled_hlo",
        "//xla/backends/gpu/codegen/triton/tools:fusion_to_triton",
        "@llvm-project//llvm:FileCheck",
    ],
)

lit_device_test(
    name = "tests",
    srcs = glob(
        include = ["**/*.hlo"],
        exclude = deviceless_tests,
    ),
    backends = [
        "h100",
        "b200",
    ],
    data = [
        "//xla/backends/gpu/target_config:all_gpu_specs",
    ],
    tags_override = {
        "dot/dot.hlo": ["nozapfhahn"],
        "dot/dot_concat.hlo": ["nozapfhahn"],
        "dot/dot_major_lhs_contract.hlo": ["nozapfhahn"],
        "dot/dot_minor_rhs_contract.hlo": ["nozapfhahn"],
        "dot/dot_transpose_tma.hlo": ["nozapfhahn"],
        "dot/dot_unit_tile_sizes.hlo": ["nozapfhahn"],
        "dot/layout_021_201_210.hlo": ["nozapfhahn"],
        "dot/layout_201_012_201.hlo": ["nozapfhahn"],
        "dot/layout_210_210_102.hlo": ["nozapfhahn"],
        "dot/layout_210_210_210.hlo": ["nozapfhahn"],
        "dot/masked_dot.hlo": ["nozapfhahn"],
        "dot/reshape_of_pad.hlo": ["nozapfhahn"],
        "normalization/generic_emitter_multi_tiled_dims.hlo": ["nozapfhahn"],
        "scaled_dot/scaled_dot.hlo": ["nozapfhahn"],
    },
    tools = [
        ":triton_test_correctness",
        "//xla/backends/gpu/codegen/triton/tools:fusion_to_triton",
        "//xla/tools:hlo-opt",
        "@llvm-project//llvm:FileCheck",
    ],
)

xla_cc_test(
    name = "fusion_emitter_deviceless_test",
    srcs = ["fusion_emitter_deviceless_test.cc"],
    tags = ["no_oss"],  # Doesn't pass in OSS when building with the `fusion_emitter_stub`.
    deps = [
        "//xla:comparison_util",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/codegen/triton:triton_kernel_source",
        "//xla/backends/gpu/codegen/triton:triton_wrapper_result",
        "//xla/backends/gpu/codegen/triton:xtile_compiler",
        "//xla/backends/gpu/core:backend_configs_proto_cc",
        "//xla/backends/gpu/target_lowering:target_constants",
        "//xla/codegen/emitters:symbolic_expr_context_mlir",
        "//xla/codegen/xtile:block_level_parameters",
        "//xla/codegen/xtile:tiling_from_block_parameters",
        "//xla/hlo/analysis:symbolic_map",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:filecheck",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:gpu_device_info_for_tests",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/stream_executor/gpu:tma_metadata",
        "//xla/tests:xla_internal_test_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest",
        "@llvm-project//llvm:TargetParser",
        "@llvm-project//llvm:ir_headers",
        "@llvm-project//mlir:IR",
    ],
)

xla_test(
    name = "fusion_emitter_device_test",
    srcs = ["fusion_emitter_device_test.cc"],
    backends = [
        "a100",
        "h100",
        "b200",
        AMD_GPU_ANY_BACKEND,
    ],
    shard_count = 20,
    tags = ["no_mac"],
    deps = [
        "//xla:autotuning_proto_cc",
        "//xla:error_spec",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:shape_util",
        "//xla:types",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu:gpu_compiler",
        "//xla/backends/gpu/codegen/triton:support",
        "//xla/backends/gpu/codegen/triton:test_utils",
        "//xla/backends/gpu/codegen/triton:xtile_compiler",
        "//xla/backends/gpu/codegen/triton:xtile_test_base",
        "//xla/backends/gpu/core:backend_configs_proto_cc",
        "//xla/backends/gpu/hlo/transforms:composite_rewriter",
        "//xla/backends/gpu/target_lowering:target_constants",
        "//xla/backends/gpu/tests:gpu_pjrt_codegen_test",
        "//xla/codegen/xtile:block_level_parameters",
        "//xla/codegen/xtile:xtile_config_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/parser:hlo_parser",
        "//xla/hlo/testlib:filecheck",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/hlo/utils:hlo_query",
        "//xla/service:algorithm_util",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:gpu_device_info_for_tests",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/stream_executor/rocm:rocm_compute_capability",
        "//xla/tests:hlo_interpreter_reference_mixin",
        "//xla/tests:test_utils",
        "//xla/tests:xla_internal_test_main",  # fixdeps: keep
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
        "@eigen_archive//:eigen3",
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:TargetParser",
        "@llvm-project//llvm:ir_headers",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Pass",
        "@tsl//tsl/platform:path",
    ],
)

xla_test(
    name = "scaled_dot_device_test",
    srcs = ["scaled_dot_device_test.cc"],
    backends = [
        "a100",
        "h100",
        "b200",
        AMD_GPU_ANY_BACKEND,
    ],
    shard_count = 20,
    tags = ["no_mac"],
    deps = [
        "//xla:comparison_util",
        "//xla:error_spec",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:types",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu:gpu_compiler",
        "//xla/backends/gpu/codegen/triton:test_utils",
        "//xla/backends/gpu/codegen/triton:xtile_compiler",
        "//xla/backends/gpu/codegen/triton:xtile_test_base",
        "//xla/backends/gpu/core:backend_configs_proto_cc",
        "//xla/backends/gpu/hlo/transforms:composite_rewriter",
        "//xla/backends/gpu/tests:gpu_pjrt_codegen_test",
        "//xla/codegen/xtile:block_level_parameters",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/parser:hlo_parser",
        "//xla/hlo/testlib:filecheck",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:gpu_device_info_for_tests",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/tests:hlo_interpreter_reference_mixin",
        "//xla/tests:test_utils",
        "//xla/tests:xla_internal_test_main",  # fixdeps: keep
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/random:distributions",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:IR",
    ],
)

xla_test(
    name = "fusion_emitter_large_test",
    srcs = ["fusion_emitter_large_test.cc"],
    backend_tags = {
        "h100": [
            # Needs full H100, otherwise we run OOM.
            "full",
        ],
    },
    backends = [
        "a100",
        "h100",
        "b200",
        AMD_GPU_ANY_BACKEND,
    ],
    shard_count = 3,
    tags = [
        "no_mac",
        "no_oss",  # requires-mem:16g tag doesn't work in open source
        "nozapfhahn",  # Times out under coverage
    ] + if_google([
        "requires-mem:16g",
    ]),
    deps = [
        "//xla:error_spec",
        "//xla:xla_proto_cc",
        "//xla/tests:hlo_pjrt_interpreter_reference_mixin",
        "//xla/tests:hlo_pjrt_test_base",
        "//xla/tests:xla_internal_test_main",  # fixdeps: keep
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest",
    ],
)

xla_test(
    name = "fusion_emitter_parametrized_test",
    srcs = ["fusion_emitter_parametrized_test.cc"],
    backends = [
        "a100",
        "h100",
        "b200",
        AMD_GPU_ANY_BACKEND,
    ],
    shard_count = 4,
    tags = ["no_mac"],
    deps = [
        "//xla:comparison_util",
        "//xla:error_spec",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/codegen/triton:support",
        "//xla/backends/gpu/codegen/triton:test_utils",
        "//xla/backends/gpu/tests:hlo_pjrt_gpu_test_base",
        "//xla/hlo/ir:hlo",
        "//xla/stream_executor:device_description",
        "//xla/tests:hlo_pjrt_interpreter_reference_mixin",
        "//xla/tests:xla_internal_test_main",  # fixdeps: keep
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
    ],
)

xla_cc_test(
    name = "fusion_emitter_shared_dialect_test",
    srcs = ["fusion_emitter_shared_dialect_test.cc"],
    tags = ["no_mac"],
    deps = [
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/codegen/triton:xtile_test_base",
        "//xla/codegen/xtile:block_level_parameters",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/parser:hlo_parser",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/tests:xla_internal_test_main",  # fixdeps: keep
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest",
    ],
)

xla_test(
    name = "fusion_emitter_int4_device_test",
    srcs = ["fusion_emitter_int4_device_test.cc"],
    backend_tags = {
        # Intermittently aborts with HSA_STATUS_ERROR_ILLEGAL_INSTRUCTION on the
        # MI350X CI runners; excluded from ROCm CI via --config=no_flaky.
        AMD_GPU_ANY_BACKEND: ["flaky"],
    },
    backends = [
        "a100",
        "h100",
        "b200",
        AMD_GPU_ANY_BACKEND,
    ],
    shard_count = 10,
    tags = ["no_mac"],
    deps = [
        "//xla:autotuning_proto_cc",
        "//xla:error_spec",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/core:backend_configs_proto_cc",
        "//xla/backends/gpu/tests:hlo_pjrt_gpu_test_base",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:filecheck",
        "//xla/stream_executor:device_description",
        "//xla/tests:hlo_interpreter_reference_mixin",
        "//xla/tests:xla_internal_test_main",  # fixdeps: keep
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest",
        "@tsl//tsl/platform:path",
    ],
)
