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
load("//xla:lit.bzl", "enforce_glob", "lit_test_suite")
load(
    "//xla/stream_executor:build_defs.bzl",
    "if_gpu_is_configured",
)
load("//xla/tsl:tsl.default.bzl", "filegroup")

# hlo-opt tool.
load(
    "//xla/tsl/platform/default:cuda_build_defs.bzl",
    "if_cuda_is_configured",
)

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = ["//xla:internal"],
    licenses = ["notice"],
)

cc_library(
    name = "compiled_opt_lib",
    testonly = True,
    srcs = ["compiled_opt_lib.cc"],
    hdrs = ["compiled_opt_lib.h"],
    deps = [
        "//xla:debug_options_flags",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/hlo/transforms:scatter_determinism_expander",
        "//xla/backends/gpu/hlo/transforms:scatter_expander",
        "//xla/backends/gpu/hlo/transforms:scatter_slice_simplifier",
        "//xla/backends/gpu/hlo/transforms/collectives:all_gather_dynamic_slice_simplifier",
        "//xla/backends/gpu/hlo/transforms/collectives:all_reduce_splitter",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/tools/hlo_opt:opt_lib",
        "//xla/hlo/transforms:call_inliner",
        "//xla/hlo/transforms:sharding_remover",
        "//xla/hlo/transforms:topk_rewriter",
        "//xla/hlo/transforms:while_loop_invariant_code_motion",
        "//xla/hlo/transforms/collectives:all_reduce_simplifier",
        "//xla/hlo/transforms/collectives:all_to_all_decomposer",
        "//xla/hlo/transforms/collectives:reduce_scatter_reassociate",
        "//xla/hlo/transforms/collectives:while_loop_all_reduce_code_motion",
        "//xla/hlo/transforms/expanders:batched_gather_scatter_normalizer",
        "//xla/hlo/transforms/expanders:bitcast_dtypes_expander",
        "//xla/hlo/transforms/expanders:gather_expander",
        "//xla/hlo/transforms/expanders:map_inliner",
        "//xla/hlo/transforms/expanders:scatter_simplifier",
        "//xla/hlo/transforms/expanders:select_and_scatter_expander",
        "//xla/hlo/transforms/expanders:triangular_solve_expander",
        "//xla/hlo/transforms/simplifiers:conditional_simplifier",
        "//xla/hlo/transforms/simplifiers:conditional_to_select",
        "//xla/hlo/transforms/simplifiers:while_loop_constant_sinking",
        "//xla/hlo/transforms/simplifiers:while_loop_simplifier",
        "//xla/service:compiler",
        "//xla/service:executable",
        "//xla/service:hlo_graph_dumper",
        "//xla/service:platform_util",
        "//xla/service/spmd:sharding_format_picker",
        "//xla/service/spmd/shardy:shardy_xla_pass",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:stream_executor_h",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

cc_library(
    name = "gpu_opt",
    testonly = True,
    srcs = if_gpu_is_configured(["gpu_opt.cc"]),
    tags = ["gpu"],
    deps = [
        ":compiled_opt_lib",
        "//xla:shape_util",
        "//xla/backends/gpu:gpu_compiler",
        "//xla/backends/gpu/hlo/analysis:alias_info",
        "//xla/backends/gpu/hlo/analysis:nvptx_alias_info",
        "//xla/backends/gpu/hlo/transforms:cudnn_custom_call_converter",
        "//xla/backends/gpu/hlo/transforms:dot_algorithm_rewriter",
        "//xla/backends/gpu/hlo/transforms:dot_bf16_demotion",
        "//xla/backends/gpu/hlo/transforms:dot_dimension_sorter",
        "//xla/backends/gpu/hlo/transforms:dot_normalizer",
        "//xla/backends/gpu/hlo/transforms:dot_operand_converter",
        "//xla/backends/gpu/hlo/transforms:gemm_broadcast_folding_rewriter",
        "//xla/backends/gpu/hlo/transforms:reduce_scatter_creator",
        "//xla/backends/gpu/hlo/transforms:reduction_degenerate_dim_remover",
        "//xla/backends/gpu/hlo/transforms:reduction_dimension_grouper",
        "//xla/backends/gpu/hlo/transforms:reduction_layout_normalizer",
        "//xla/backends/gpu/hlo/transforms:sanitize_constant_names",
        "//xla/backends/gpu/hlo/transforms:topk_specializer",
        "//xla/backends/gpu/hlo/transforms:topk_splitter",
        "//xla/backends/gpu/hlo/transforms:windowed_einsum_handler",
        "//xla/backends/gpu/hlo/transforms/collectives:all_gather_optimizer",
        "//xla/backends/gpu/hlo/transforms/fusion:gemm_fusion",
        "//xla/backends/gpu/target_config",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/tools/hlo_opt:opt_lib",
        "//xla/hlo/transforms:copy_insertion",
        "//xla/hlo/transforms:host_offloader",
        "//xla/hlo/transforms/simplifiers:gemv_rewriter",
        "//xla/hlo/transforms/simplifiers:hlo_memory_scheduler",
        "//xla/service:buffer_value",
        "//xla/service:compiler",
        "//xla/service:dump",
        "//xla/service:executable",
        "//xla/service:gpu_topology",
        "//xla/service:hlo_graph_dumper",
        "//xla/service:llvm_compiler",
        "//xla/service/llvm_ir:llvm_util",
        "//xla/service/spmd:schedule_aware_collective_ops_cse",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:gpu_device_info_for_tests",
        "//xla/stream_executor:platform",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/stream_executor/platform:initialize",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@llvm-project//llvm:Linker",
        "@llvm-project//llvm:ir_headers",
    ] + if_gpu_is_configured([
        "//xla/service:gpu_plugin_without_collectives",
        "//xla/backends/gpu/runtime:gpu_executable",
    ]) + if_cuda_is_configured([
        "//xla/stream_executor:cuda_platform",
    ]) + if_rocm_is_configured([
        "//xla/stream_executor:rocm_platform",
    ]) + if_sycl_is_configured([
        "//xla/stream_executor:sycl_platform",
    ]),
    alwayslink = True,  # Initializer needs to run.
)

cc_library(
    name = "cpu_opt",
    testonly = True,
    srcs = ["cpu_opt.cc"],
    deps = [
        ":compiled_opt_lib",
        "//xla:debug_options_flags",
        "//xla:shape_util",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/backends/cpu:target_machine_options",
        "//xla/backends/cpu/codegen:cpu_features",
        "//xla/backends/cpu/codegen:ir_compiler",
        "//xla/backends/cpu/codegen:target_machine_features",
        "//xla/backends/cpu/transforms:conv_canonicalization",
        "//xla/backends/cpu/transforms:cpu_instruction_fusion",
        "//xla/backends/cpu/transforms:cpu_layout_assignment",
        "//xla/backends/cpu/transforms:parallel_task_assignment",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/tools/hlo_opt:opt_lib",
        "//xla/hlo/transforms:change_op_data_type",
        "//xla/hlo/transforms:copy_insertion",
        "//xla/hlo/transforms:dynamic_padder",
        "//xla/hlo/transforms:host_offloader",
        "//xla/hlo/transforms:sharding_propagation",
        "//xla/hlo/transforms/expanders:batchnorm_expander",
        "//xla/hlo/transforms/simplifiers:hlo_memory_scheduler",
        "//xla/hlo/transforms/simplifiers:recognize_reduce_window",
        "//xla/hlo/transforms/simplifiers:transpose_folding",
        "//xla/service:buffer_value",
        "//xla/service:cpu_plugin",
        "//xla/service:dynamic_dimension_inference",
        "//xla/service:executable",
        "//xla/service:hlo_execution_profile",
        "//xla/service:hlo_graph_dumper",
        "//xla/service:hlo_module_config",
        "//xla/service:hlo_profile_printer_data_cc",
        "//xla/service:hlo_proto_cc",
        "//xla/service/cpu:cpu_executable",
        "//xla/service/cpu:dot_op_emitter",
        "//xla/service/cpu:executable_proto_cc",
        "//xla/service/llvm_ir:llvm_util",
        "//xla/service/spmd:spmd_partitioner",
        "//xla/stream_executor/host:host_platform",
        "//xla/stream_executor/platform:initialize",
        "//xla/tsl/platform:logging",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@llvm-project//llvm:MC",
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:Target",
        "@tsl//tsl/platform:platform_port",
    ],
    alwayslink = True,  # Initializer needs to run.
)

lit_test_suite(
    name = "hlo_opt_tests",
    srcs = enforce_glob(
        [
            "tests/cpu_hlo.hlo",
            "tests/cpu_llvm.hlo",
            "tests/cpu_hlo_pass.hlo",
            "tests/gpu_hlo.hlo",
            "tests/gpu_hlo_backend.hlo",
            "tests/gpu_hlo_buffers.hlo",
            "tests/gpu_hlo_collective_cse.hlo",
            "tests/gpu_hlo_collective_topology.hlo",
            "tests/gpu_hlo_llvm.hlo",
            "tests/gpu_hlo_pass.hlo",
            "tests/gpu_hlo_ptx.hlo",
            "tests/gpu_hlo_unoptimized_llvm.hlo",
            "tests/gpu_hlo_html.hlo",
            "tests/list_passes.hlo",
            "tests/run_pass_with_input.hlo",
        ],
        include = [
            "tests/*.hlo",
        ],
    ),
    args = if_cuda_is_configured([
        "--param=PTX=PTX",
        "--param=GPU=a100_pcie_80",
    ]) + if_rocm_is_configured([
        "--param=PTX=GCN",
        "--param=GPU=mi200",
    ]) + if_sycl_is_configured([
        "--param=PTX=ONEAPI",
        "--param=GPU=bmg_g21",
    ]),
    cfg = "//xla:lit.cfg.py",
    data = [":test_utilities"],
    default_tags = ["gpu"],  # Needs to run in a build with a gpu configured.
    tags_override = {
        "tests/gpu_hlo_collective_topology.hlo": ["cuda-only"],
        "tests/gpu_hlo_ptx.hlo": ["cuda-only"],
    },
    tools = [
        "//xla/tools:hlo-opt",
        "@llvm-project//llvm:FileCheck",
    ],
)

# Bundle together all of the test utilities that are used by tests.
filegroup(
    name = "test_utilities",
    testonly = True,
    data = [
        "//xla/backends/gpu/target_config:all_gpu_specs",
        "//xla/tools:hlo-opt",
        "@llvm-project//llvm:FileCheck",
    ],
)
