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
    "//xla:xla.default.bzl",
    "xla_cc_test",
    "xla_internal",
)
load("//xla/tests:build_defs.bzl", "xla_test")
load("//xla/tsl:tsl.bzl", "internal_visibility", "tsl_copts")
load("//xla/tsl:tsl.default.bzl", "filegroup", "get_compatible_with_portable", "if_include_google_deps")
load("//xla/tsl/mkl:build_defs.bzl", "if_graph_api", "if_onednn")
load("//xla/tsl/mkl:graph.bzl", "onednn_cc_library")
load("//xla/tsl/platform:build_config.bzl", "tf_proto_library")
load(
    "//xla/tsl/platform:build_config_root.bzl",
    "if_llvm_aarch64_available",
    "if_llvm_powerpc_available",
    "if_llvm_riscv_available",
    "if_llvm_system_z_available",
    "if_llvm_x86_available",
)
load("//xla/tsl/platform:rules_cc.bzl", "cc_library")
load(":build_defs.bzl", "runtime_copts")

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
    name = "test_header_helper",
    testonly = True,
    hdrs = ["test_target_triple_helper.h"],
)

filegroup(
    name = "runtime_srcs",
    srcs = ["//xla/backends/cpu/runtime:runtime_srcs"],
    visibility = internal_visibility([":friends"]),
)

filegroup(
    name = "runtime_hdrs",
    srcs = ["//xla/backends/cpu/runtime:runtime_hdrs"],
    visibility = internal_visibility([":friends"]),
)

cc_library(
    name = "cpu_xfeed",
    srcs = ["cpu_xfeed.cc"],
    hdrs = ["cpu_xfeed.h"],
    deps = [
        "//xla:literal",
        "//xla:literal_util",
        "//xla:shape_util",
        "//xla:status_macros",
        "//xla:types",
        "//xla:util",
        "//xla/backends/cpu/runtime:xfeed_manager",
        "//xla/service:hlo_cost_analysis",
        "//xla/service:shaped_buffer",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@tsl//tsl/platform:errors",
        "@tsl//tsl/platform:logging",
        "@tsl//tsl/platform:notification",
    ],
)

cc_library(
    name = "cpu_transfer_manager",
    srcs = ["cpu_transfer_manager.cc"],
    hdrs = ["cpu_transfer_manager.h"],
    deps = [
        ":cpu_xfeed",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:shape_util",
        "//xla:status_macros",
        "//xla:types",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla/backends/cpu/runtime:xfeed_manager",
        "//xla/service:compiler",
        "//xla/service:generic_transfer_manager",
        "//xla/service:transfer_manager",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/host:host_platform_id",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@tsl//tsl/platform:errors",
        "@tsl//tsl/platform:logging",
    ],
    alwayslink = True,  # Contains per-platform transfer manager registration
)

cc_library(
    name = "cpu_compiler_pure",
    srcs = [
        "cpu_compiler.cc",
    ],
    hdrs = [
        "cpu_compiler.h",
    ],
    copts = tsl_copts(),
    deps = [
        ":backend_config_proto_cc",
        ":cpu_aot_compilation_result",
        ":cpu_aot_loader",
        ":cpu_executable",
        ":cpu_float_support",
        ":cpu_options",
        ":dot_op_emitter",
        ":executable_proto_cc",
        ":function_library_loader",
        ":metrics",
        ":orc_function_library_loader",
        ":thunk_emitter",
        "//xla:comparison_util",
        "//xla:literal_pool",
        "//xla:shape_pool",
        "//xla:shape_util",
        "//xla:status_macros",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/backends/cpu:alias_info",
        "//xla/backends/cpu:alignment",
        "//xla/backends/cpu:constant_allocation",
        "//xla/backends/cpu:custom_fusion_configs",
        "//xla/backends/cpu:export_hlo",
        "//xla/backends/cpu:target_machine_options",
        "//xla/backends/cpu:ynn_support",
        "//xla/backends/cpu/codegen:builtin_definition_generator",
        "//xla/backends/cpu/codegen:execution_engine",
        "//xla/backends/cpu/codegen:ir_compiler",
        "//xla/backends/cpu/codegen:jit_compiler",
        "//xla/backends/cpu/codegen:kernel_api_ir_builder",
        "//xla/backends/cpu/codegen:target_machine_features",
        "//xla/backends/cpu/runtime:function_library",
        "//xla/backends/cpu/runtime:thunk",
        "//xla/backends/cpu/runtime:thunk_proto_cc",  # buildcleaner: keep (registers thunk serializers used by Export)
        "//xla/backends/cpu/runtime:thunk_proto_cc_impl",  # buildcleaner: keep (registers thunk serializers used by Export)
        "//xla/backends/cpu/runtime:thunk_proto_serdes",  # buildcleaner: keep (registers thunk serializers used by Export)
        "//xla/backends/cpu/transforms:conv_canonicalization",
        "//xla/backends/cpu/transforms:cpu_instruction_fusion",
        "//xla/backends/cpu/transforms:cpu_layout_assignment",
        "//xla/backends/cpu/transforms:cpu_multi_output_fusion",
        "//xla/backends/cpu/transforms:embedded_while_loop_unroller",
        "//xla/backends/cpu/transforms:fusion_wrapper",
        "//xla/backends/cpu/transforms:library_rewriter",
        "//xla/backends/cpu/transforms:parallel_task_assignment",
        "//xla/backends/cpu/transforms:small_while_loop_hoisting_pass",
        "//xla/backends/cpu/transforms/collectives:all_reduce_combiner",
        "//xla/hlo/analysis:hlo_ordering",
        "//xla/hlo/ir:dfs_hlo_visitor_with_default",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/pass:hlo_pass",
        "//xla/hlo/pass:hlo_pass_pipeline",
        "//xla/hlo/transforms:call_inliner",
        "//xla/hlo/transforms:change_op_data_type",
        "//xla/hlo/transforms:control_dep_rewriter",
        "//xla/hlo/transforms:copy_insertion",
        "//xla/hlo/transforms:dynamic_padder",
        "//xla/hlo/transforms:layout_assignment",
        "//xla/hlo/transforms:literal_canonicalizer",
        "//xla/hlo/transforms:nullary_function_wrap_inliner",
        "//xla/hlo/transforms:operand_upcaster",
        "//xla/hlo/transforms:propagate_call_metadata",
        "//xla/hlo/transforms:shape_canonicalizer",
        "//xla/hlo/transforms:sharding_propagation",
        "//xla/hlo/transforms:sharding_remover",
        "//xla/hlo/transforms:strip_memory_placement_annotations",
        "//xla/hlo/transforms:topk_rewriter",
        "//xla/hlo/transforms:while_loop_invariant_code_motion",
        "//xla/hlo/transforms:while_loop_trip_count_annotator",
        "//xla/hlo/transforms/collectives:all_reduce_promotion",
        "//xla/hlo/transforms/collectives:all_to_all_decomposer",
        "//xla/hlo/transforms/collectives:async_collective_custom_call_rewriter",
        "//xla/hlo/transforms/collectives:async_collective_replacer",
        "//xla/hlo/transforms/collectives:collective_permute_cse",
        "//xla/hlo/transforms/expanders:batched_gather_scatter_normalizer",
        "//xla/hlo/transforms/expanders:batchnorm_expander",
        "//xla/hlo/transforms/expanders:bitcast_dtypes_expander",
        "//xla/hlo/transforms/expanders:cholesky_expander",
        "//xla/hlo/transforms/expanders:comparison_expander",
        "//xla/hlo/transforms/expanders:dot_decomposer",
        "//xla/hlo/transforms/expanders:dynamic_index_splitter",
        "//xla/hlo/transforms/expanders:eigh_expander",
        "//xla/hlo/transforms/expanders:elementary_function_expander",
        "//xla/hlo/transforms/expanders:gather_expander",
        "//xla/hlo/transforms/expanders:logistic_expander",
        "//xla/hlo/transforms/expanders:map_inliner",
        "//xla/hlo/transforms/expanders:optimization_barrier_expander",
        "//xla/hlo/transforms/expanders:permutation_sort_expander",
        "//xla/hlo/transforms/expanders:qr_expander",
        "//xla/hlo/transforms/expanders:reduce_decomposer",
        "//xla/hlo/transforms/expanders:reshape_decomposer",
        "//xla/hlo/transforms/expanders:rng_bit_generator_expander",
        "//xla/hlo/transforms/expanders:rng_expander",
        "//xla/hlo/transforms/expanders:scan_expander",
        "//xla/hlo/transforms/expanders:scatter_expander",
        "//xla/hlo/transforms/expanders:scatter_simplifier",
        "//xla/hlo/transforms/expanders:select_and_scatter_expander",
        "//xla/hlo/transforms/expanders:shuffle_expander",
        "//xla/hlo/transforms/expanders:stochastic_convert_decomposer",
        "//xla/hlo/transforms/expanders:triangular_solve_expander",
        "//xla/hlo/transforms/simplifiers:algebraic_simplifier",
        "//xla/hlo/transforms/simplifiers:batch_dot_simplification",
        "//xla/hlo/transforms/simplifiers:broadcast_canonicalizer",
        "//xla/hlo/transforms/simplifiers:conditional_canonicalizer",
        "//xla/hlo/transforms/simplifiers:conditional_simplifier",
        "//xla/hlo/transforms/simplifiers:conditional_to_select",
        "//xla/hlo/transforms/simplifiers:convolution_group_converter",
        "//xla/hlo/transforms/simplifiers:dynamic_dimension_simplifier",
        "//xla/hlo/transforms/simplifiers:flatten_call_graph",
        "//xla/hlo/transforms/simplifiers:float_normalization",
        "//xla/hlo/transforms/simplifiers:gather_simplifier",
        "//xla/hlo/transforms/simplifiers:gemv_rewriter",
        "//xla/hlo/transforms/simplifiers:hlo_computation_deduplicator",
        "//xla/hlo/transforms/simplifiers:hlo_constant_folding",
        "//xla/hlo/transforms/simplifiers:hlo_cse",
        "//xla/hlo/transforms/simplifiers:hlo_dce",
        "//xla/hlo/transforms/simplifiers:hlo_memory_scheduler",
        "//xla/hlo/transforms/simplifiers:optimize_input_output_buffer_alias",
        "//xla/hlo/transforms/simplifiers:recognize_reduce_window",
        "//xla/hlo/transforms/simplifiers:reduce_window_resizer",
        "//xla/hlo/transforms/simplifiers:reduce_window_rewriter",
        "//xla/hlo/transforms/simplifiers:reshape_mover",
        "//xla/hlo/transforms/simplifiers:result_caster",
        "//xla/hlo/transforms/simplifiers:simplify_fp_conversions",
        "//xla/hlo/transforms/simplifiers:sort_simplifier",
        "//xla/hlo/transforms/simplifiers:sub_byte_normalization",
        "//xla/hlo/transforms/simplifiers:transpose_folding",
        "//xla/hlo/transforms/simplifiers:tree_reduction_rewriter",
        "//xla/hlo/transforms/simplifiers:tuple_simplifier",
        "//xla/hlo/transforms/simplifiers:while_loop_constant_sinking",
        "//xla/hlo/transforms/simplifiers:while_loop_simplifier",
        "//xla/hlo/transforms/simplifiers:zero_sized_hlo_elimination",
        "//xla/service:buffer_assignment",
        "//xla/service:call_graph",
        "//xla/service:compiled_module",
        "//xla/service:compiler",
        "//xla/service:cpu_gpu_shape_verifier",
        "//xla/service:dump",
        "//xla/service:dynamic_dimension_inference",
        "//xla/service:executable",
        "//xla/service:float_support",
        "//xla/service:hlo_cost_analysis",
        "//xla/service:hlo_module_config",
        "//xla/service:hlo_proto_cc",
        "//xla/service:hlo_verifier",
        "//xla/service:llvm_compiler",
        "//xla/service:logical_buffer",
        "//xla/service:multi_module_driver",
        "//xla/service:slow_operation_alarm",
        "//xla/service:xla_transform",
        "//xla/service/llvm_ir:llvm_command_line_options",
        "//xla/service/llvm_ir:llvm_util",
        "//xla/service/spmd:spmd_partitioner",
        "//xla/service/spmd/shardy:constants",
        "//xla/service/spmd/shardy:shardy_xla_pass",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/host:host_platform_id",
        "//xla/tsl/concurrency:executor",
        "//xla/tsl/platform:env",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/log:vlog_is_on",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/types:span",
        "@llvm-project//llvm:Core",
        "@llvm-project//llvm:Linker",
        "@llvm-project//llvm:MC",
        "@llvm-project//llvm:Object",
        "@llvm-project//llvm:OrcJIT",
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:Target",
        "@llvm-project//llvm:TargetParser",
        "@tsl//tsl/platform:logging",
        "@tsl//tsl/platform:platform_port",
        "@tsl//tsl/profiler/lib:traceme",
        "@tsl//tsl/profiler/lib:traceme_encode",
    ] + if_llvm_aarch64_available([
        "@llvm-project//llvm:AArch64CodeGen",  # fixdeps: keep
    ]) + if_llvm_powerpc_available([
        "@llvm-project//llvm:PowerPCCodeGen",  # fixdeps: keep
    ]) + if_llvm_riscv_available([
        "@llvm-project//llvm:RISCVCodeGen",  # fixdeps: keep
    ]) + if_llvm_system_z_available([
        "@llvm-project//llvm:SystemZCodeGen",  # fixdeps: keep
    ]) + if_llvm_x86_available([
        "@llvm-project//llvm:X86CodeGen",  # fixdeps: keep
    ]) + if_onednn([
        ":onednn_float_support",
        "//xla/backends/cpu/transforms:onednn_contraction_rewriter",
        "//xla/backends/cpu/transforms:onednn_ops_rewriter",
    ]),
)

cc_library(
    name = "cpu_aot_compilation_result",
    srcs = ["cpu_aot_compilation_result.cc"],
    hdrs = ["cpu_aot_compilation_result.h"],
    deps = [
        ":cpu_executable",
        ":executable_proto_cc",
        "//xla:util",
        "//xla/backends/cpu:alias_info",
        "//xla/backends/cpu:buffer_allocation_info",
        "//xla/backends/cpu:buffer_allocation_info_util",
        "//xla/backends/cpu:constant_allocation",
        "//xla/backends/cpu:target_machine_options",
        "//xla/backends/cpu/runtime:function_library",
        "//xla/backends/cpu/runtime:thunk",
        "//xla/backends/cpu/runtime:thunk_proto_cc",
        "//xla/backends/cpu/runtime:thunk_proto_serdes_impl",
        "//xla/hlo/ir:hlo",
        "//xla/service:buffer_assignment",
        "//xla/service:buffer_value",
        "//xla/service:compiler",
        "//xla/service:executable",
        "//xla/service:hlo_cost_analysis",
        "//xla/service:hlo_module_config",
        "//xla/service:hlo_profile_printer_data_cc",
        "//xla/service:hlo_proto_cc",
        "//xla/stream_executor:platform",
        "//xla/stream_executor/host:host_platform_id",
        "//xla/tsl/lib/strings:proto_serialization",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    # The old target name will still be used so that dependencies won't break.
    # In the future, dependencies should be cleaned up and relinked to the above
    # target if registration is not necessary.
    name = "cpu_compiler",
    srcs = ["cpu_compiler_registerer.cc"],
    hdrs = [
        "cpu_compiler.h",
    ],
    deps = [
        "cpu_compiler_pure",
        ":cpu_aot_compilation_result",
        ":executable_proto_cc",
        "//xla:util",
        "//xla/backends/cpu/codegen:ir_compiler",
        "//xla/backends/cpu/codegen:target_machine_features",
        "//xla/hlo/ir:hlo",
        "//xla/service:buffer_assignment",
        "//xla/service:compiled_module",
        "//xla/service:compiler",
        "//xla/service:executable",
        "//xla/service:hlo_cost_analysis",
        "//xla/service:hlo_proto_cc",
        "//xla/service:llvm_compiler",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/host:host_platform_id",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:Target",
        "@llvm-project//llvm:TargetParser",
    ] + if_include_google_deps(
        xla_internal(["//xla/backends/cpu/google:export_hlo"]),
    ),
    alwayslink = True,  # Contains compiler registration
)

xla_test(
    name = "cpu_compiler_test",
    srcs = ["cpu_compiler_test.cc"],
    backends = [
        "cpu",
    ],
    test_cpu_fast_compile = True,
    deps = [
        ":cpu_compiler",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/service:buffer_assignment",
        "//xla/service:hlo_module_config",
        "//xla/tests:hlo_pjrt_test_base",
        "//xla/tests:xla_internal_test_main",
        "//xla/tsl/lib/monitoring:collected_metrics",
        "//xla/tsl/lib/monitoring:collection_registry",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest",
        "@tsl//tsl/platform",
    ],
)

tf_proto_library(
    name = "executable_proto",
    srcs = ["executable.proto"],
    deps = [
        "//xla:xla_proto",
        "//xla/backends/cpu/runtime:thunk_proto",
        "//xla/service:hlo_proto",
    ],
)

cc_library(
    name = "cpu_executable",
    srcs = ["cpu_executable.cc"],
    hdrs = ["cpu_executable.h"],
    deps = [
        ":executable_proto_cc",
        "//xla:executable_run_options",
        "//xla:shape_tree",
        "//xla:shape_util",
        "//xla:status_macros",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla/backends/cpu:constant_allocation",
        "//xla/backends/cpu:target_machine_options",
        "//xla/backends/cpu/runtime:buffer_allocations",
        "//xla/backends/cpu/runtime:function_library",
        "//xla/backends/cpu/runtime:thread_pool_task_runner",
        "//xla/backends/cpu/runtime:thunk",
        "//xla/backends/cpu/runtime:thunk_executor",
        "//xla/backends/cpu/runtime:xfeed_manager",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/ir:hlo_module_metadata",
        "//xla/service:buffer_assignment",
        "//xla/service:custom_call_status",
        "//xla/service:custom_call_status_internal",
        "//xla/service:executable",
        "//xla/service:hlo_module_executable",
        "//xla/service:hlo_profile_printer_data_cc",
        "//xla/service:hlo_proto_cc",
        "//xla/service:hlo_value",
        "//xla/service:maybe_owning_device_address",
        "//xla/service:shaped_buffer",
        "//xla/service:xla_debug_info_manager",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:device_address_allocator",
        "//xla/tsl/concurrency:async_value",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:dynamic_annotations",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/types:span",
        "@eigen_archive//:eigen3",
        "@tsl//tsl/platform:denormal",
        "@tsl//tsl/platform:setround",
        "@tsl//tsl/profiler/lib:traceme",
    ],
)

xla_cc_test(
    name = "dot_op_emitter_test",
    srcs = ["dot_op_emitter_test.cc"],
    deps = [
        ":dot_op_emitter",
        ":target_machine_features_stub",
        "//xla:xla_proto_cc",
        "//xla/backends/cpu:alignment",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/service:hlo_module_config",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "target_machine_features_stub",
    testonly = 1,
    hdrs = ["target_machine_features_stub.h"],
    deps = [
        "//xla/backends/cpu/codegen:target_machine_features",
        "//xla/codegen:device_spec",
        "@com_google_absl//absl/log",
    ],
)

cc_library(
    name = "thunk_emitter",
    srcs = ["thunk_emitter.cc"],
    hdrs = ["thunk_emitter.h"],
    copts = tsl_copts(),
    local_defines = if_graph_api(["XLA_ONEDNN_USE_GRAPH_API=1"]),
    deps = [
        ":backend_config_proto_cc",
        ":cpu_options",
        ":dot_op_emitter",
        ":ir_emission_utils",
        ":parallel_fusion_emitter",
        "//xla:comparison_util",
        "//xla:shape_util",
        "//xla:status_macros",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla/backends/cpu:alignment",
        "//xla/backends/cpu:custom_fusion_configs",
        "//xla/backends/cpu:onednn_emitter",
        "//xla/backends/cpu:onednn_support",
        "//xla/backends/cpu:ynn_emitter",
        "//xla/backends/cpu:ynn_support",
        "//xla/backends/cpu/codegen:computation_kernel_arguments",
        "//xla/backends/cpu/codegen:fusion_compiler",
        "//xla/backends/cpu/codegen:fusion_emitter",
        "//xla/backends/cpu/codegen:ir_compiler",
        "//xla/backends/cpu/codegen:kernel_api_ir_builder",
        "//xla/backends/cpu/codegen:symbol_name_util",
        "//xla/backends/cpu/codegen:target_machine_features",
        "//xla/backends/cpu/codegen:thunk_sequence_kernel_emitter",
        "//xla/backends/cpu/codegen/emitters:pad_to_static_kernel_emitter",
        "//xla/backends/cpu/codegen/emitters:slice_to_dynamic_kernel_emitter",
        "//xla/backends/cpu/runtime:all_gather_thunk",
        "//xla/backends/cpu/runtime:all_reduce_thunk",
        "//xla/backends/cpu/runtime:all_to_all_thunk",
        "//xla/backends/cpu/runtime:call_thunk",
        "//xla/backends/cpu/runtime:collective_permute_thunk",
        "//xla/backends/cpu/runtime:collective_thunk",
        "//xla/backends/cpu/runtime:conditional_thunk",
        "//xla/backends/cpu/runtime:convolution_thunk",
        "//xla/backends/cpu/runtime:copy_thunk",
        "//xla/backends/cpu/runtime:custom_call_thunk",
        "//xla/backends/cpu/runtime:dot_thunk",
        "//xla/backends/cpu/runtime:fft_thunk",
        "//xla/backends/cpu/runtime:infeed_thunk",
        "//xla/backends/cpu/runtime:kernel_thunk",
        "//xla/backends/cpu/runtime:logical_id_thunk",
        "//xla/backends/cpu/runtime:outfeed_thunk",
        "//xla/backends/cpu/runtime:reduce_scatter_thunk",
        "//xla/backends/cpu/runtime:rng_seed_thunk",
        "//xla/backends/cpu/runtime:rng_state_resource",
        "//xla/backends/cpu/runtime:rng_state_thunk",
        "//xla/backends/cpu/runtime:sort_thunk",
        "//xla/backends/cpu/runtime:thunk",
        "//xla/backends/cpu/runtime:thunk_executor",
        "//xla/backends/cpu/runtime:topk_thunk",
        "//xla/backends/cpu/runtime:while_thunk",
        "//xla/backends/cpu/runtime/onednn:onednn_fusion_thunk",
        "//xla/backends/cpu/runtime/ynnpack:ynn_fusion_thunk",
        "//xla/backends/cpu/runtime/ynnpack:ynn_interop",
        "//xla/codegen:kernel_definition",
        "//xla/codegen:kernel_spec",
        "//xla/codegen:llvm_kernel_source",
        "//xla/codegen:mlir_kernel_source",
        "//xla/codegen/emitters:computation_fingerprint",
        "//xla/codegen/emitters:kernel_api_builder",
        "//xla/codegen/emitters:kernel_arguments",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/utils:sort_utils",
        "//xla/runtime:execution_graph",
        "//xla/runtime:resource_use",
        "//xla/runtime:work_group",
        "//xla/service:buffer_assignment",
        "//xla/service:collective_ops_utils",
        "//xla/service:decision",
        "//xla/service:dump",
        "//xla/service:hlo_module_config",
        "//xla/service:hlo_proto_cc",
        "//xla/service:pattern_matcher",
        "//xla/service:shaped_slice",
        "//xla/service/llvm_ir:llvm_util",
        "//xla/stream_executor:device_address",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:logging",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/types:span",
        "@llvm-project//llvm:OrcJIT",
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:ir_headers",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
        "@tsl//tsl/platform:platform_port",
        "@tsl//tsl/profiler/lib:traceme",
    ] + if_onednn([
        "//xla/backends/cpu/runtime/onednn:onednn_op_thunk",
    ]),
)

cc_library(
    name = "dot_op_emitter",
    srcs = ["dot_op_emitter.cc"],
    hdrs = [
        "dot_op_emitter.h",
    ],
    deps = [
        ":cpu_options",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/backends/cpu/codegen:target_machine_features",
        "//xla/hlo/ir:hlo",
        "//xla/service:hlo_module_config",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/log:check",
    ],
)

cc_library(
    name = "runtime_matmul",
)

cc_library(
    name = "runtime_single_threaded_conv2d",
)

cc_library(
    name = "runtime_single_threaded_matmul",
)

cc_library(
    name = "runtime_single_threaded_matmul_nomkl",
    compatible_with = get_compatible_with_portable(),
    copts = runtime_copts(),
    visibility = ["//visibility:public"],
    deps = [
        "@com_google_absl//absl/base:core_headers",
        "@eigen_archive//:eigen3",
    ],
)

cc_library(
    name = "ir_emission_utils",
    srcs = ["ir_emission_utils.cc"],
    hdrs = ["ir_emission_utils.h"],
    deps = [
        "//xla:shape_util",
        "//xla:util",
        "//xla:window_util",
        "//xla:xla_data_proto_cc",
        "//xla/backends/cpu:alignment",
        "//xla/backends/cpu/codegen:target_machine_features",
        "//xla/backends/cpu/codegen:work_dimensions_util",
        "//xla/codegen:device_spec",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/transforms/expanders:scatter_simplifier",
        "//xla/hlo/transforms/expanders:scatter_utils",
        "@com_google_absl//absl/log:check",
    ],
)

xla_cc_test(
    name = "ir_emission_utils_test",
    srcs = ["ir_emission_utils_test.cc"],
    deps = [
        ":ir_emission_utils",
        ":target_machine_features_stub",
        "//xla/codegen:device_spec",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/hlo/testlib:test",
        "//xla/tests:xla_internal_test_main",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "parallel_cost_model",
    srcs = ["parallel_cost_model.cc"],
    hdrs = ["parallel_cost_model.h"],
    deps = [
        ":cpu_options",
        ":ir_emission_utils",
        "//xla:literal",
        "//xla:shape_util",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla/backends/cpu/codegen:target_machine_features",
        "//xla/backends/cpu/codegen:work_dimensions_util",
        "//xla/backends/cpu/codegen/tiled:tiled_fusion_support",
        "//xla/codegen:device_spec",
        "//xla/codegen:intrinsic_lib",
        "//xla/codegen/intrinsic",
        "//xla/hlo/ir:hlo",
        "//xla/service:hlo_cost_analysis",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@llvm-project//llvm:Analysis",
    ],
)

cc_library(
    name = "cpu_options",
    srcs = ["cpu_options.cc"],
    hdrs = ["cpu_options.h"],
    deps = [
        "//xla/service:hlo_module_config",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

xla_cc_test(
    name = "cpu_eigen_tensor_alignment_test",
    size = "small",
    srcs = ["cpu_eigen_tensor_alignment_test.cc"],
    deps = [
        ":ir_emission_utils",
        ":target_machine_features_stub",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/hlo/testlib:test",
        "//xla/tests:xla_internal_test_main",
    ],
)

xla_cc_test(
    name = "vectorized_reduce_with_no_vector_registers_test",
    size = "small",
    srcs = ["vectorized_reduce_with_no_vector_registers_test.cc"],
    tags = ["not_run:arm"],
    target_compatible_with = ["@platforms//cpu:x86_64"],
    deps = [
        ":cpu_compiler",
        ":cpu_transfer_manager",
        ":test_header_helper",
        "//xla:util",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/hlo/testlib:test",
        "//xla/service:compiler",
        "//xla/tests:xla_internal_test_main",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest",
        "@llvm-project//llvm:Analysis",
        "@llvm-project//llvm:Core",
        "@llvm-project//llvm:MC",
        "@llvm-project//llvm:Target",
        "@llvm-project//llvm:TargetParser",
    ],
)

tf_proto_library(
    name = "onednn_config_proto",
    srcs = ["onednn_config.proto"],
)

tf_proto_library(
    name = "backend_config_proto",
    srcs = ["backend_config.proto"],
    deps = [
        ":onednn_config_proto",
        "//xla/backends/cpu:xnn_fusion_options_proto",
        "//xla/backends/cpu:ynn_fusion_options_proto",
        "//xla/codegen/xtile:xtile_config_proto",
    ],
)

onednn_cc_library(
    name = "onednn_util",
    srcs = ["onednn_util.cc"],
    hdrs = [
        "onednn_util.h",
    ],
    copts = runtime_copts() + tsl_copts(),
    visibility = ["//visibility:public"],
    deps = [
        ":backend_config_proto_cc",
        ":onednn_config_proto_cc",
        "//xla:xla_data_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/tsl/mkl:onednn",
        "//xla/tsl/platform:env",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/synchronization",
        "@eigen_archive//:eigen3",
        "@tsl//tsl/platform:platform_port",
    ],
)

onednn_cc_library(
    name = "onednn_memory_util",
    srcs = ["onednn_memory_util.cc"],
    hdrs = ["onednn_memory_util.h"],
    copts = runtime_copts() + tsl_copts(),
    visibility = ["//visibility:public"],
    deps = [
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla/tsl/mkl:onednn",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
    ],
)

onednn_cc_library(
    name = "onednn_matmul",
    srcs = ["onednn_matmul.cc"],
    hdrs = ["onednn_matmul.h"],
    copts = runtime_copts() + tsl_copts(),
    visibility = ["//visibility:public"],
    deps = [
        ":backend_config_proto_cc",
        ":onednn_config_proto_cc",
        ":onednn_memory_util",
        ":onednn_util",
        "//xla:executable_run_options",
        "//xla:literal",
        "//xla:shape_util",
        "//xla/hlo/ir:hlo",
        "//xla/tsl/mkl:onednn",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@eigen_archive//:eigen3",
        "@tsl//tsl/platform:platform_port",
    ],
)

onednn_cc_library(
    name = "onednn_convolution",
    srcs = ["onednn_convolution.cc"],
    hdrs = ["onednn_convolution.h"],
    copts = runtime_copts() + tsl_copts(),
    visibility = ["//visibility:public"],
    deps = [
        ":backend_config_proto_cc",
        ":onednn_config_proto_cc",
        ":onednn_memory_util",
        ":onednn_util",
        "//xla:executable_run_options",
        "//xla:shape_util",
        "//xla/hlo/ir:hlo",
        "//xla/tsl/mkl:onednn",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status:statusor",
        "@eigen_archive//:eigen3",
    ],
)

onednn_cc_library(
    name = "onednn_layer_norm",
    srcs = ["onednn_layer_norm.cc"],
    hdrs = [
        "onednn_layer_norm.h",
    ],
    copts = runtime_copts() + tsl_copts(),
    visibility = ["//visibility:public"],
    deps = [
        ":backend_config_proto_cc",
        ":onednn_config_proto_cc",
        ":onednn_memory_util",
        "//xla:executable_run_options",
        "//xla/tsl/mkl:onednn",
        "//xla/tsl/platform:env",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/synchronization",
        "@eigen_archive//:eigen3",
        "@tsl//tsl/platform:platform_port",
    ],
)

onednn_cc_library(
    name = "onednn_softmax",
    srcs = ["onednn_softmax.cc"],
    hdrs = [
        "onednn_softmax.h",
    ],
    copts = runtime_copts() + tsl_copts(),
    visibility = ["//visibility:public"],
    deps = [
        ":backend_config_proto_cc",
        ":onednn_config_proto_cc",
        ":onednn_memory_util",
        "//xla:executable_run_options",
        "//xla/tsl/mkl:onednn",
        "//xla/tsl/platform:env",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/synchronization",
        "@eigen_archive//:eigen3",
        "@tsl//tsl/platform:platform_port",
    ],
)

onednn_cc_library(
    name = "onednn_pattern_utils",
    hdrs = ["onednn_pattern_utils.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":onednn_util",
        "//xla/hlo/ir:hlo",
        "//xla/service:pattern_matcher",
    ],
)

onednn_cc_library(
    name = "onednn_float_support",
    srcs = ["onednn_float_support.cc"],
    hdrs = ["onednn_float_support.h"],
    copts = tsl_copts(),
    deps = [
        "//xla/backends/cpu/transforms:onednn_contraction_rewriter",
        "//xla/hlo/ir:hlo",
        "//xla/service:float_support",
    ],
)

cc_library(
    name = "cpu_float_support",
    hdrs = ["cpu_float_support.h"],
    copts = tsl_copts(),
    deps = [
        "//xla:xla_data_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/service:float_support",
    ],
)

xla_cc_test(
    name = "cpu_float_support_test",
    srcs = ["cpu_float_support_test.cc"],
    deps = [
        ":cpu_float_support",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla/backends/cpu/codegen:target_machine_test_base",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/hlo/transforms/simplifiers:float_normalization",
        "//xla/service:hlo_module_config",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "cpu_symbol_repository",
    hdrs = ["cpu_symbol_repository.h"],
    deps = [
        "//xla:xla_proto_cc",
        "//xla/backends/cpu:target_machine_options",
        "//xla/service:symbol_repository",
    ],
)

cc_library(
    name = "cpu_executable_run_options",
    hdrs = ["cpu_executable_run_options.h"],
    deps = ["//xla/backends/cpu/collectives:cpu_collectives"],
)

cc_library(
    name = "metrics",
    srcs = ["metrics.cc"],
    hdrs = ["metrics.h"],
    deps = [
        "//xla/tsl/lib/monitoring:counter",
        "@com_google_absl//absl/strings",
        "@tsl//tsl/platform",
        "@tsl//tsl/platform:stacktrace",
        "@tsl//tsl/profiler/lib:traceme",
    ],
)

cc_library(
    name = "parallel_fusion_emitter",
    srcs = ["parallel_fusion_emitter.cc"],
    hdrs = ["parallel_fusion_emitter.h"],
    deps = [
        "//xla/backends/cpu/codegen:fusion_compiler",
        "//xla/backends/cpu/codegen:fusion_emitter",
        "//xla/codegen:device_spec",
        "//xla/codegen:kernel_definition",
        "//xla/codegen:kernel_spec",
        "//xla/codegen:llvm_kernel_source",
        "//xla/codegen:mlir_kernel_source",
        "//xla/hlo/ir:hlo",
        "//xla/service:buffer_assignment",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/synchronization",
        "@llvm-project//mlir:IR",
    ],
)

xla_test(
    name = "parallel_fusion_emitter_test",
    srcs = ["parallel_fusion_emitter_test.cc"],
    backends = [
        "cpu",
    ],
    deps = [
        ":parallel_fusion_emitter",
        "//xla/backends/cpu/codegen:fusion_compiler",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:filecheck",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/service/llvm_ir:llvm_util",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:threadpool_interface",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
        "@llvm-project//llvm:OrcJIT",
        "@llvm-project//llvm:ir_headers",
        "@llvm-project//mlir:IR",
    ],
)

xla_cc_test(
    name = "metrics_test",
    srcs = ["metrics_test.cc"],
    tags = [
        # Streamz recording doesn't work in OSS.
        "no_oss",
    ],
    deps = [
        ":metrics",
        "//xla/tests:xla_internal_test_main",
        "//xla/tsl/lib/monitoring:collected_metrics",
        "//xla/tsl/lib/monitoring:collection_registry",
        "@tsl//tsl/platform:test",
    ],
)

cc_library(
    name = "function_library_loader",
    srcs = ["function_library_loader.cc"],
    hdrs = ["function_library_loader.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":executable_proto_cc",
        "//xla:util",
        "//xla/backends/cpu/runtime:function_library",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:any_span",
    ],
)

cc_library(
    name = "cpu_aot_loader",
    srcs = ["cpu_aot_loader.cc"],
    hdrs = ["cpu_aot_loader.h"],
    deps = [
        ":cpu_aot_compilation_result",
        ":executable_proto_cc",
        ":function_library_loader",
        "//xla:util",
        "//xla/backends/cpu:target_machine_options",
        "//xla/backends/cpu/runtime:function_library",
        "//xla/service:compiled_module",
        "//xla/service:executable",
        "//xla/service:hlo_module_config",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:Target",
        "@llvm-project//llvm:TargetParser",
    ],
)

cc_library(
    name = "orc_function_library_loader",
    srcs = ["orc_function_library_loader.cc"],
    hdrs = ["orc_function_library_loader.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":executable_proto_cc",
        ":function_library_loader",
        "//xla:util",
        "//xla/backends/cpu/codegen:builtin_definition_generator",
        "//xla/backends/cpu/codegen:execution_engine",
        "//xla/backends/cpu/codegen:object_loader",
        "//xla/backends/cpu/runtime:function_library",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:any_span",
        "@com_google_absl//absl/types:span",
        "@llvm-project//llvm:OrcJIT",
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:ir_headers",
    ],
)

cc_library(
    name = "shared_object_function_library_loader",
    hdrs = ["shared_object_function_library_loader.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":executable_proto_cc",
        ":function_library_loader",
        "//xla:util",
        "//xla/backends/cpu/runtime:function_library",
        "//xla/backends/cpu/runtime:shared_object_function_library",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
    ],
)

xla_cc_test(
    name = "cpu_aot_loader_test",
    srcs = ["cpu_aot_loader_test.cc"],
    deps = [
        ":cpu_aot_loader",
        ":executable_proto_cc",
        ":function_library_loader",
        "//xla/backends/cpu:target_machine_options",
        "//xla/backends/cpu/runtime:function_library",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/parser:hlo_parser",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_cc_test(
    name = "cpu_aot_shared_object_loader_test",
    srcs = ["cpu_aot_shared_object_loader_test.cc"],
    data = [
        "//xla/backends/cpu/lite_aot/tests:add_so_aot",
        "//xla/backends/cpu/lite_aot/tests:dot_so_aot",
        "//xla/backends/cpu/lite_aot/tests:math_so_aot",
        "//xla/backends/cpu/lite_aot/tests:multiple_outputs_so_aot",
    ],
    tags = [
        "no_mac",
        "no_windows",
        "not_run:arm",
    ],
    target_compatible_with = select({
        "//xla/tsl:linux_aarch64": [],
        "//xla/tsl:linux_x86_64": [],
        "//conditions:default": ["@platforms//os:none"],
    }),
    deps = [
        ":executable_proto_cc",
        ":shared_object_function_library_loader",
        "//xla/tsl/platform:env",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
        "@tsl//tsl/platform",
        "@tsl//tsl/platform:path",
    ],
)

xla_cc_test(
    name = "cpu_compiler_internals_test",
    srcs = ["cpu_compiler_internals_test.cc"],
    deps = [
        ":cpu_compiler_pure",
        ":cpu_executable",
        ":cpu_options",
        ":thunk_emitter",
        "//xla:comparison_util",
        "//xla/backends/cpu/runtime:collective_thunk",
        "//xla/backends/cpu/runtime:kernel_thunk",
        "//xla/backends/cpu/runtime:thunk",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/service:executable",
        "//xla/service:llvm_compiler",
        "//xla/tests:xla_internal_test_main",
        "//xla/tsl/lib/core:status_test_util",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_googletest//:gtest",
        "@llvm-project//llvm:Core",
        "@llvm-project//llvm:Support",
    ],
)
