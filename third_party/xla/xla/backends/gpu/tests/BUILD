# Description: GPU-specific XLA tests. For example, codegen tests that
# verify the IR emitted.

load("@local_config_cuda//cuda:build_defs.bzl", "cuda_library")
load("@local_config_rocm//rocm:build_defs.bzl", "if_rocm_is_configured")
load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("//xla:lit.bzl", "enforce_glob", "lit_test_suite_for_gpus")
load("//xla:xla.default.bzl", "xla_cc_test")
load(
    "//xla/tests:build_defs.bzl",
    "AMD_GPU_ANY_BACKEND",
    "AMD_GPU_DEFAULT_BACKENDS",
    "GPU_BACKENDS",
    "GPU_DEFAULT_BACKENDS",
    "INTEL_GPU_DEFAULT_BACKENDS",
    "NVIDIA_GPU_ANY_BACKEND",
    "NVIDIA_GPU_BACKENDS",
    "NVIDIA_GPU_DEFAULT_BACKENDS",
    "xla_test",
)
load("//xla/tsl:tsl.bzl", "if_google", "if_oss")
load("//xla/tsl:tsl.default.bzl", "filegroup")
load(
    "//xla/tsl/platform/default:cuda_build_defs.bzl",
    "if_cuda_is_configured",
)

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

# Filegroup used to collect source files for dependency checking.
filegroup(
    name = "c_srcs",
    data = glob([
        "**/*.cc",
        "**/*.h",
    ]),
)

cc_library(
    name = "hlo_gpu_test_base_interface",
    hdrs = ["hlo_gpu_test_base_interface.h"],
    deps = [
        "//xla/backends/gpu/target_config",
        "//xla/service:compiler",
        "//xla/stream_executor:device_description",
    ],
)

cc_library(
    name = "gpu_pjrt_codegen_test",
    testonly = True,
    srcs = ["gpu_pjrt_codegen_test.cc"],
    hdrs = ["gpu_pjrt_codegen_test.h"],
    tags = ["gpu"],
    deps = [
        ":hlo_pjrt_gpu_test_base",
        "//xla:shape_util",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu:gpu_compiler",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:filecheck",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/service:compiler",
        "//xla/service:executable",
        "//xla/service:gpu_plugin",
        "//xla/service:gpu_topology",
        "//xla/service:hlo_module_config",
        "//xla/service:hlo_runner_interface",
        "//xla/service:llvm_compiler",
        "//xla/tests:codegen_utils",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_for_library",
    ],
)

cc_library(
    name = "hlo_pjrt_gpu_test_base",
    testonly = True,
    srcs = ["hlo_pjrt_gpu_test_base.cc"],
    hdrs = ["hlo_pjrt_gpu_test_base.h"],
    deps = [
        ":hlo_gpu_test_base_interface",
        "//xla/backends/gpu/target_config",
        "//xla/pjrt:pjrt_client",
        "//xla/pjrt:pjrt_compiler",
        "//xla/service:compiler",
        "//xla/service:gpu_plugin",
        "//xla/service:pjrt_gpu_utils",
        "//xla/service:platform_util",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:device_description_proto_cc",
        "//xla/stream_executor:platform",
        "//xla/tests:aot_utils",
        "//xla/tests:hlo_pjrt_test_base",
        "//xla/tests:hlo_runner_agnostic_test_base",
        "//xla/tests:pjrt_client_registry",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status:statusor",
    ],
)

cc_library(
    name = "hlo_legacy_gpu_test_base",
    testonly = True,
    hdrs = ["hlo_legacy_gpu_test_base.h"],
    deps = [
        ":hlo_gpu_test_base_interface",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla/backends/gpu/target_config",
        "//xla/service:backend",
        "//xla/service:compiler",
        "//xla/service:interpreter_plugin",  # reference backend
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:platform",
        "//xla/tests/restricted:hlo_test_base_legacy",
        "@com_google_absl//absl/base:core_headers",
    ],
)

xla_test(
    name = "element_wise_row_vectorization_test",
    srcs = ["element_wise_row_vectorization_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        "//xla:error_spec",
        "//xla/tests:hlo_pjrt_interpreter_reference_mixin",
        "//xla/tests:hlo_pjrt_test_base",
        "//xla/tests:xla_internal_test_main",
        "//xla/tsl/platform:test",
    ],
)

xla_test(
    name = "pred_arithmetic_test",
    srcs = ["pred_arithmetic_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        "//xla:literal_util",
        "//xla/tests:hlo_pjrt_interpreter_reference_mixin",
        "//xla/tests:hlo_pjrt_test_base",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "async_kernel_launch_test",
    srcs = ["async_kernel_launch_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        "//xla:debug_options_flags",
        "//xla:error_spec",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:xla_proto_cc",
        "//xla/service:hlo_module_config",
        "//xla/tests:hlo_pjrt_interpreter_reference_mixin",
        "//xla/tests:hlo_pjrt_test_base",
        "//xla/tests:literal_test_util",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "locality_domain_compute_test",
    srcs = ["locality_domain_compute_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        "//xla:error_spec",
        "//xla:side_effect_util",
        "//xla/hlo/ir:hlo",
        "//xla/service:platform_util",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:stream_executor_h",
        "//xla/tests:hlo_interpreter_reference_mixin",
        "//xla/tests:hlo_test_base",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "command_buffer_test",
    srcs = ["command_buffer_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    # TSAN reports a false positive for the test due to noninstrumented CUDA library code.
    env = {"TSAN_OPTIONS": "ignore_noninstrumented_modules=1"},
    deps = [
        "//xla:error_spec",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/ffi",
        "//xla/backends/gpu/runtime:collective_memory",
        "//xla/backends/gpu/runtime:collective_params",
        "//xla/ffi",
        "//xla/hlo/ir:hlo",
        "//xla/pjrt:pjrt_client",
        "//xla/service:hlo_module_config",
        "//xla/service:hlo_runner",
        "//xla/service:hlo_runner_interface",
        "//xla/service:platform_util",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/tests:hlo_interpreter_reference_mixin",
        "//xla/tests:hlo_test_base",
        "//xla/tests:literal_test_util",
        "//xla/tests:test_utils",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "async_command_buffer_test",
    srcs = ["async_command_buffer_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":hlo_pjrt_gpu_test_base",
        "//xla:debug_options_flags",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:xla_proto_cc",
        "//xla/service:hlo_module_config",
        "//xla/tests:literal_test_util",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "float_conversions_test",
    srcs = ["float_conversions_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":gpu_pjrt_codegen_test",
        "//xla:error_spec",
        "//xla/tests:hlo_pjrt_interpreter_reference_mixin",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "gpu_spmd_e2e_compile_test",
    size = "small",
    #TODO(b/450135639): Remove timeout override once the test is fixed.
    timeout = "moderate",
    srcs = ["gpu_spmd_e2e_compile_test.cc"],
    backend_tags = {
        "gb200": ["broken"],
    },
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        "//xla:debug_options_flags",
        "//xla:xla_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/utils:hlo_query",
        "//xla/service:device_assignment",
        "//xla/service:hlo_module_config",
        "//xla/service:hlo_runner_interface",
        "//xla/tests:hlo_pjrt_test_base",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "gpu_too_many_blocks_test",
    srcs = ["gpu_too_many_blocks_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":gpu_pjrt_codegen_test",
        "//xla/hlo/ir:hlo",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "horizontal_fusion_test",
    srcs = ["horizontal_fusion_test.cc"],
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = ["cuda-only"],
    deps = [
        ":gpu_pjrt_codegen_test",
        "//xla:error_spec",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/hlo/transforms/fusion:horizontal_fusion",
        "//xla/hlo/testlib:filecheck",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/tests:hlo_interpreter_reference_mixin",
        "//xla/tsl/lib/core:status_test_util",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "swap_conv_operands_test",
    srcs = [
        "swap_conv_operands_test.cc",
    ],
    backend_tags = {
        "gb200": ["broken"],
    },
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = [
        "cuda-only",
        "nozapfhahn",
    ],
    deps = [
        ":hlo_pjrt_gpu_test_base",
        "//xla:error_spec",
        "//xla:xla_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:filecheck",
        "//xla/stream_executor:device_description",
        "//xla/tests:hlo_pjrt_interpreter_reference_mixin",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "reduction_vectorization_test",
    srcs = [
        "reduction_vectorization_test.cc",
    ],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":gpu_pjrt_codegen_test",
        "//xla:error_spec",
        "//xla:xla_proto_cc",
        "//xla/hlo/parser:hlo_parser",
        "//xla/stream_executor:device_description",
        "//xla/tests:hlo_pjrt_interpreter_reference_mixin",
        "//xla/tsl/platform:test",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "parallel_reduction_test",
    srcs = [
        "parallel_reduction_test.cc",
    ],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":gpu_pjrt_codegen_test",
        ":hlo_pjrt_gpu_test_base",
        "//xla:error_spec",
        "//xla:literal_util",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/tests:hlo_pjrt_interpreter_reference_mixin",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "gpu_compilation_parallelism_test",
    srcs = ["gpu_compilation_parallelism_test.cc"],
    backend_tags = {
        # TODO(b/445172709): Re-enable once fixed.
        "b200": ["broken"],
        "gb200": ["broken"],  # TODO(b/505574653): re-enable when fixed.
        "gb300": ["broken"],  # TODO(b/505574653): re-enable when fixed.
    },
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":gpu_pjrt_codegen_test",
        "//xla:xla_proto_cc",
        "//xla/hlo/testlib:verified_hlo_module",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "gpu_copy_test",
    srcs = ["gpu_copy_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":gpu_pjrt_codegen_test",
        "//xla:error_spec",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/hlo/transforms:dynamic_slice_copy",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/tests:hlo_pjrt_interpreter_reference_mixin",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "gpu_copy_alone_test",
    srcs = [
        "gpu_copy_alone_test.cc",
    ],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":gpu_pjrt_codegen_test",
        "//xla:error_spec",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/tests:hlo_pjrt_interpreter_reference_mixin",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "gpu_dyn_shape_test",
    srcs = ["gpu_dyn_shape_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":gpu_pjrt_codegen_test",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:shape_util",
        "//xla:types",
        "//xla:xla_data_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:verified_hlo_module",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "gpu_triton_custom_call_test",
    srcs = ["gpu_triton_custom_call_test.cc"],
    backends = [
        "a100",
        "h100",
        "v100",
        "b200",
        AMD_GPU_ANY_BACKEND,
    ],
    deps = [
        ":gpu_pjrt_codegen_test",
        ":hlo_pjrt_gpu_test_base",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/tests:literal_test_util",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
    ],
)

xla_test(
    name = "dynamic_slice_fusion_v2_test",
    srcs = ["dynamic_slice_fusion_v2_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":hlo_pjrt_gpu_test_base",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/core:backend_configs_proto_cc",
        "//xla/backends/gpu/ffi",
        "//xla/backends/gpu/runtime:while_loop",
        "//xla/codegen/xtile:xtile_config_proto_cc",
        "//xla/ffi",
        "//xla/hlo/ir:hlo",
        "//xla/service:hlo_module_config",
        "//xla/service:hlo_runner_interface",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:stream",
        "//xla/tests:literal_test_util",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "gpu_ftz_test",
    srcs = ["gpu_ftz_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":gpu_pjrt_codegen_test",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:verified_hlo_module",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "gpu_index_test",
    srcs = ["gpu_index_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":gpu_pjrt_codegen_test",
        "//xla:comparison_util",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/hlo/ir:hlo",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "gpu_infeed_test",
    srcs = ["infeed_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    tags = ["pjrt_migration_candidate"],
    use_legacy_runtime = True,
    deps = [
        "//xla:array3d",
        "//xla:array4d",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:shape_util",
        "//xla/client:local_client",
        "//xla/hlo/builder:xla_builder",
        "//xla/hlo/testlib:test_helpers",
        "//xla/tests:client_library_test_base",
        "//xla/tsl/platform:env",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "gpu_kernel_tiling_test",
    srcs = ["gpu_kernel_tiling_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":gpu_pjrt_codegen_test",
        "//xla:error_spec",
        "//xla:xla_proto_cc",
        "//xla/core/autotuner:backends_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/service:hlo_module_config",
        "//xla/service:platform_util",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor/rocm:rocm_compute_capability",
        "//xla/tests:hlo_pjrt_interpreter_reference_mixin",
        "@com_google_absl//absl/status",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "gpu_ldg_test",
    srcs = ["gpu_ldg_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":gpu_pjrt_codegen_test",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/core/autotuner:backends_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/service:hlo_module_config",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "gpu_noalias_test",
    srcs = ["gpu_noalias_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":gpu_pjrt_codegen_test",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "gpu_unrolling_test",
    srcs = ["gpu_unrolling_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":gpu_pjrt_codegen_test",
        "//xla:debug_options_flags",
        "//xla:xla_proto_cc",
        "//xla/core/autotuner:backends_proto_cc",
        "//xla/service:hlo_module_config",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "gpu_alignment_test",
    srcs = ["gpu_alignment_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":gpu_pjrt_codegen_test",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "rng_get_and_update_state_test",
    srcs = ["rng_get_and_update_state_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":gpu_pjrt_codegen_test",
        "//xla:executable_run_options",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/runtime:gpu_executable",
        "//xla/backends/gpu/runtime:rng_get_and_update_state_thunk",
        "//xla/backends/gpu/runtime:thunk",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/service:buffer_allocation",
        "//xla/service:executable",
        "//xla/service:hlo_runner_interface",
        "//xla/service:service_executable_run_options",
        "//xla/service:shaped_buffer",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_address_allocator",
        "//xla/stream_executor:stream_executor_h",
        "//xla/tsl/platform:env",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/numeric:int128",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "gpu_atomic_test",
    srcs = ["gpu_atomic_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":gpu_pjrt_codegen_test",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:types",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/stream_executor/rocm:rocm_compute_capability",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "gpu_convolution_regression_test",
    srcs = ["gpu_convolution_regression_test.cc"],
    backend_args = {gpu: [
        "--xla_enable_hlo_passes_only=layout-assignment,gpu-conv-algorithm-picker",
        "--xla_gpu_crash_on_verification_failures",
    ] for gpu in NVIDIA_GPU_BACKENDS},
    backends = GPU_DEFAULT_BACKENDS,
    tags = [
        "manual",
        "no_oss",
        "notap",
    ],
    deps = [
        "//xla:debug_options_flags",
        "//xla/service:hlo_module_config",
        "//xla/tests:hlo_pjrt_test_base",
        "//xla/tests:xla_internal_test_main",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest",
    ],
)

xla_test(
    name = "select_and_scatter_test",
    srcs = ["select_and_scatter_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        "//xla:error_spec",
        "//xla/tests:hlo_pjrt_interpreter_reference_mixin",
        "//xla/tests:hlo_pjrt_test_base",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "ragged_dot_test",
    srcs = ["ragged_dot_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        "//xla:error_spec",
        "//xla:literal_util",
        "//xla/tests:hlo_pjrt_interpreter_reference_mixin",
        "//xla/tests:hlo_pjrt_test_base",
        "//xla/tests:test_utils",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "regression_dot_test",
    srcs = ["regression_dot_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        "//xla:error_spec",
        "//xla:literal_util",
        "//xla/tests:hlo_pjrt_interpreter_reference_mixin",
        "//xla/tests:hlo_pjrt_test_base",
        "//xla/tests:test_utils",
        "//xla/tsl/platform:statusor",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "kernel_cache_regression_test",
    srcs = ["kernel_cache_regression_test.cc"],
    backends = [
        "a100",
        "h100",
        "b200",
        AMD_GPU_ANY_BACKEND,
    ] + if_oss([
        NVIDIA_GPU_ANY_BACKEND,
    ]),
    deps = [
        ":hlo_pjrt_gpu_test_base",
        "//xla:error_spec",
        "//xla/stream_executor:device_description",
        "//xla/tests:hlo_pjrt_interpreter_reference_mixin",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "sorting_test",
    srcs = ["sorting_test.cc"],
    # HeapLeakChecker spinlock contention makes tests much slower.
    args = if_google(["--heap_check="]),
    backends = GPU_DEFAULT_BACKENDS,
    shard_count = 15,
    deps = [
        "//xla:error_spec",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:shape_util",
        "//xla:types",
        "//xla:xla_data_proto_cc",
        "//xla/backends/gpu/hlo/transforms:sort_rewriter",
        "//xla/hlo/ir:hlo",
        "//xla/tests:hlo_interpreter_reference_mixin",
        "//xla/tests:hlo_test_base",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
        "@eigen_archive//:eigen3",
    ],
)

# NVIDIA GPUs the hlo lit tests run on.
_CUDA_LIT_GPUS = [
    "a100_pcie_80",
    "a6000",
    "b200",
    "h100_sxm",
]

# ROCm GPUs the hlo lit tests run on. Mirrors `rocm_gpus` in //xla:lit.bzl.
_ROCM_LIT_GPUS = [
    "gfx1250_strict",
    "mi200",
    "mi300",
    "mi350",
    "mi450",
]

# hlo lit tests that are NVIDIA-only. Skipped on every GPU in _ROCM_LIT_GPUS,
# so a new ROCm GPU does not have to repeat them in its skip list below.
_CUDA_ONLY_HLO_TESTS = [
    "pdl.hlo",
]

# Per-GPU skips, on top of _CUDA_ONLY_HLO_TESTS. Each entry should say why.
_ROCM_SKIPPED_HLO_TESTS = {
    "mi200": [
        # gfx90a cannot run this GEMM through hipBLASLt and the legacy cublas
        # fallback is gone, so GemmRewriter fails the compile.
        "dot_bf16.hlo",
        "element_wise_row_vectorization.hlo",
        "scatter_bf16.hlo",
        "reduce_unnested.hlo",
        "reduction_vectorization_sm_all.hlo",
        "triton_async_copy.hlo",
        # TODO: re-enable once mi200.txtpb sets registers_per_block_limit.
        "triton_scan_bf16.hlo",
    ],
    "gfx1250_strict": [
        # TODO: re-enable once gfx1250_strict.txtpb sets
        # registers_per_block_limit.
        "triton_scan_bf16.hlo",
    ],
    "mi450": [
        # TODO: re-enable once mi450.txtpb sets registers_per_block_limit.
        # Verified failing on mi450: ScanRewriterTriton does not produce the
        # __triton scan fusion, so the CHECK-HLO block does not match.
        "triton_scan_bf16.hlo",
    ],
}

lit_test_suite_for_gpus(
    name = "hlo_lit_tests",
    srcs = enforce_glob(
        [
            "bitcast-convert.hlo",
            "calling_convention.hlo",
            "dot_bf16.hlo",
            "kernel_reuse.hlo",
            "memory_bandwidth_fusion.hlo",
            "offload_scan_output.hlo",
            "pad_to_static.hlo",
            "reduce_fold_zero_add.hlo",
            "reduce-precision.hlo",
            "pdl.hlo",
            "single_instruction.hlo",
            "slice_to_dynamic.hlo",
            "sorting.hlo",
            "sub_byte_collectives.hlo",
            "triton_async_copy.hlo",
            "triton_calling_convention.hlo",
            "triton_naming.hlo",
            "triton_scan_bf16.hlo",
            "triton_single_row_reduction.hlo",
            "triton_tdm_elemwise.hlo",
            "vectorization.hlo",
            "zero_clamp_abs_index.hlo",
        ],
        include = [
            "*.hlo",
        ],
        exclude = ["cute_dsl_vector_add.hlo"],
    ),
    cfg = "//xla:lit.cfg.py",
    default_tags = ["gpu"],  # Needs to run in a build with a gpu configured.
    disabled_on_gpus = {
        gpu: _ROCM_SKIPPED_HLO_TESTS.get(gpu, []) + _CUDA_ONLY_HLO_TESTS
        for gpu in _ROCM_LIT_GPUS
    },
    gpus = _CUDA_LIT_GPUS + _ROCM_LIT_GPUS,
    tags = ["no-oneapi"],
    tools = [
        "//xla/tools:hlo-opt",
        "@llvm-project//llvm:FileCheck",
    ],
)

cc_binary(
    name = "xla-opt",
    srcs = ["xla-opt.cc"],
    deps = [
        "//xla/backends/gpu/codegen/emitters/transforms:passes",
        "//xla/backends/gpu/codegen/tensor_ir/transforms:passes",
        "//xla/backends/gpu/codegen/triton:compilation_pipeline",
        "//xla/backends/gpu/codegen/triton/ir:triton_xla",
        "//xla/backends/gpu/codegen/triton/transforms:passes",
        "//xla/codegen/emitters/ir:xla",
        "//xla/codegen/emitters/transforms:passes",
        "//xla/codegen/xtile/ir:xtile",
        "//xla/codegen/xtile/ir/transforms:passes",
        "//xla/mlir_hlo",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/stream_executor/rocm:rocm_compute_capability",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:AllExtensions",
        "@llvm-project//mlir:BuiltinToLLVMIRTranslation",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:FuncExtensions",
        "@llvm-project//mlir:LLVMIRTransforms",
        "@llvm-project//mlir:LLVMToLLVMIRTranslation",
        "@llvm-project//mlir:MemRefDialect",
        "@llvm-project//mlir:MlirOptLib",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:RegisterAllExtensions",  # buildcleaner: keep
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:TensorDialect",
        "@stablehlo//:stablehlo_ops",
        "@tensor_ir//:NVTensorIRDialect",
        "@triton//:AllPassesAndDialects",
        "@triton//third_party/amd:TestAMDAnalysis",  # buildcleaner: keep
    ],
)

xla_test(
    name = "kernel_launch_test",
    srcs = ["kernel_launch_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        "//xla:error_spec",
        "//xla/tests:hlo_pjrt_interpreter_reference_mixin",
        "//xla/tests:hlo_pjrt_test_base",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "mock_custom_call_test",
    srcs = ["mock_custom_call_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        "//xla:xla_proto_cc",
        "//xla/tests:hlo_pjrt_test_base",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "in_place_op_test",
    srcs = ["in_place_op_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        "//xla:debug_options_flags",
        "//xla:xla_proto_cc",
        "//xla/tests:hlo_pjrt_interpreter_reference_mixin",
        "//xla/tests:hlo_pjrt_test_base",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "dynamic_shared_memory_test",
    srcs = ["dynamic_shared_memory_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    tags = ["no-oneapi"],
    deps = [
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:launch_dim",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/gpu:gpu_init",
        "//xla/stream_executor/gpu:gpu_test_kernels",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "tensor_float_32_global_var_test",
    srcs = ["tensor_float_32_global_var_test.cc"],
    backends = [
        "a100",
        "b200",
        AMD_GPU_ANY_BACKEND,
    ] + if_oss([
        NVIDIA_GPU_ANY_BACKEND,
    ]),
    deps = [
        "//xla:error_spec",
        "//xla:xla_proto_cc",
        "//xla/tests:hlo_pjrt_interpreter_reference_mixin",
        "//xla/tests:hlo_pjrt_test_base",
        "//xla/tsl/platform:test",
        "@com_google_googletest//:gtest_main",
        "@tsl//tsl/platform:tensor_float_32_utils",
    ],
)

xla_test(
    name = "gpu_cub_sort_test",
    size = "medium",
    srcs = ["gpu_cub_sort_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    shard_count = 15,
    tags = ["nodebug"],
    deps = [
        ":hlo_pjrt_gpu_test_base",
        "//xla:bit_cast",
        "//xla:error_spec",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:shape_util",
        "//xla:types",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla/backends/gpu/hlo/transforms:sort_rewriter",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/tests:hlo_interpreter_reference_mixin",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@eigen_archive//:eigen3",
    ],
)

xla_test(
    name = "gpu_fused_mha_test",
    srcs = ["gpu_fused_mha_test.cc"],
    backend_tags = {
        # TODO(b/445172709): Re-enable once fixed.
        "b200": ["broken"],
        # TODO(b/445172709): Re-enable once fixed.
        "h100": ["broken"],
    },
    backends = [
        "a100",
        "h100",
        "b200",
        AMD_GPU_ANY_BACKEND,
    ],
    shard_count = 2,
    deps = [
        ":hlo_pjrt_gpu_test_base",
        "//xla:array4d",
        "//xla:error_spec",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:shape_util",
        "//xla:types",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/hlo/testlib:test_helpers",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/tests:hlo_pjrt_interpreter_reference_mixin",
        "//xla/tsl/lib/core:status_test_util",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

# This library is here to be reused by tests.
cc_library(
    name = "simple_optimization_test",
    testonly = True,
    srcs = ["simple_optimization_test.cc"],
    deps = [
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/tests:hlo_pjrt_test_base",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_for_library",
    ],
    alwayslink = True,  # This library registers test cases at static initialization time.
)

# This shows that tests can load an autotune cache.
#
# If the GPU used for running the test is different from the one in the cache, then the cache will
# be loaded, but not used.
xla_test(
    name = "load_autotune_results_using_execpath_test",
    srcs = [],
    backends = GPU_DEFAULT_BACKENDS,
    # Data dependency must be declared for the cache.
    data = ["test_autotune_cache.textproto"],
    env = {"XLA_FLAGS": "--xla_load_autotune_cache_from=" +
                        "$(execpath test_autotune_cache.textproto)"},
    deps = [
        ":simple_optimization_test",
        "//xla/tests:xla_internal_test_main",
    ],
)

# This shows that tests can load an autotune cache using the TEST_WORKSPACE prefix.
#
# This also works from the command line, by specifying this arguments:
# --test_env=XLA_FLAGS=--xla_load_autotune_cache_from=TEST_WORKSPACE/my/package/autotune_results_test.textproto.
#
# If the GPU used for running the test is different from the one in the cache, then the cache will
# be loaded, but not used.
xla_test(
    name = "load_autotune_results_from_test_workspace_test",
    srcs = [],
    backends = GPU_DEFAULT_BACKENDS,
    # Data dependency must be declared for the cache.
    data = ["test_autotune_cache.textproto"],
    env = {"XLA_FLAGS": "--xla_load_autotune_cache_from=TEST_WORKSPACE/" +
                        package_name() +
                        "/test_autotune_cache.textproto"},
    deps = [
        ":simple_optimization_test",
        "//xla/tests:xla_internal_test_main",
    ],
)

# This shows that tests can dump an autotune cache into their output directory.
#
# This also works from the command line, by specifying these arguments:
# --test_env=XLA_FLAGS=--xla_dump_autotune_cache_to=TEST_UNDECLARED_OUTPUTS_DIR/autotune_cache.textproto
# --test_sharding_strategy=disabled
xla_test(
    name = "dump_autotune_results_to_test_outputs_test",
    srcs = [],
    backends = GPU_DEFAULT_BACKENDS,
    env = {"XLA_FLAGS": "--xla_dump_autotune_cache_to=" +
                        "TEST_UNDECLARED_OUTPUTS_DIR/autotune_cache.textproto"},
    # Sharding must be disabled to correctly dump the autotune cache for all test.
    shard_count = 1,
    deps = [
        ":simple_optimization_test",
        "//xla/tests:xla_internal_test_main",
    ],
)

xla_test(
    name = "gpu_int4_test",
    srcs = ["gpu_int4_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":gpu_pjrt_codegen_test",
        "//xla/tests:hlo_pjrt_interpreter_reference_mixin",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "simplify_fp_conversions_test",
    srcs = ["simplify_fp_conversions_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":hlo_pjrt_gpu_test_base",
        "//xla:xla_proto_cc",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "nop_custom_call_test",
    srcs = ["nop_custom_call_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        "//xla:literal",
        "//xla:literal_util",
        "//xla/tests:hlo_pjrt_test_base",
        "//xla/tests:literal_test_util",
        "//xla/tsl/platform:test",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "ptx_kernel_test",
    srcs = ["ptx_kernel_test.cc"],
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = ["cuda-only"],
    deps = [
        "//xla:literal",
        "//xla/tests:hlo_pjrt_test_base",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "collective_ops_e2e_test_base",
    testonly = True,
    srcs = ["collective_ops_e2e_test_base.cc"],
    hdrs = ["collective_ops_e2e_test_base.h"],
    deps = [
        ":hlo_pjrt_gpu_test_base",
        "//xla:literal",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/core:backend_configs_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/pjrt:pjrt_client",
        "//xla/pjrt:pjrt_compiler",
        "//xla/pjrt/gpu:allocator_config",
        "//xla/pjrt/plugin/xla_gpu:xla_gpu_client_options",
        "//xla/pjrt/plugin/xla_gpu:xla_gpu_pjrt_client",
        "//xla/service:device_assignment",
        "//xla/service:hlo_module_config",
        "//xla/service:hlo_runner_interface",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_for_library",
        "@tsl//tsl/platform:path",
    ] + if_google([
        # In OSS this dependency is added automatically for xla_test targets. See
        # third_party/tensorflow/compiler/xla/xla.default.bzl.
        "//xla/tsl/framework:allocator",
    ]),
)

xla_test(
    name = "collective_ops_command_buffer_test",
    srcs = ["collective_ops_command_buffer_test.cc"],
    backend_tags = {gpu: [
        "multi_gpu",
    ] for gpu in GPU_BACKENDS},
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":collective_ops_e2e_test_base",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:xla_proto_cc",
        "//xla/service:hlo_module_config",
        "//xla/service:hlo_runner_interface",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream",
        "//xla/tests:literal_test_util",
        "//xla/tests:xla_internal_test_main",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:logging",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/platform:test",
        "//xla/tsl/testing:temporary_directory",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
        "@tsl//tsl/platform:path",
    ],
)

xla_test(
    name = "collective_pipeline_parallelism_test",
    srcs = ["collective_pipeline_parallelism_test.cc"],
    args = ["--xla_force_host_platform_device_count=4"],
    backend_tags = {gpu: [
        "multi_gpu",
    ] for gpu in GPU_BACKENDS},
    backends = GPU_DEFAULT_BACKENDS,
    use_legacy_runtime = True,
    deps = [
        "//xla:error_spec",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:xla_proto_cc",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/service:device_assignment",
        "//xla/service:hlo_module_config",
        "//xla/tests:literal_test_util",
        "//xla/tests:test_utils",
        "//xla/tests:xla_internal_test_main",
        "//xla/tests/restricted:hlo_test_base_legacy",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
    ],
)

xla_test(
    name = "nccl_group_execution_test",
    srcs = ["nccl_group_execution_test.cc"],
    backend_tags = {gpu: [
        "multi_gpu",
        "no_oss",
    ] for gpu in GPU_BACKENDS},
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        "//xla:literal",
        "//xla:literal_util",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/service:hlo_module_config",
        "//xla/tests:hlo_test_base",
        "//xla/tests:xla_internal_test_main",
        "//xla/tsl/platform:logging",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
    ],
)

xla_test(
    name = "collective_ops_e2e_test",
    srcs = ["collective_ops_e2e_test.cc"],
    backend_tags = {gpu: [
        "multi_gpu",
    ] for gpu in GPU_BACKENDS},
    backends = GPU_DEFAULT_BACKENDS,
    # TODO: Remove this workaround after the RCCL team fixes the WarpSpeed issue.
    env = {"RCCL_WARP_SPEED_AUTO": "0"},
    deps = [
        ":collective_ops_e2e_test_base",
        "//xla:array",
        "//xla:debug_options_flags",
        "//xla:error_spec",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:shape_util",
        "//xla:types",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/core:backend_configs_proto_cc",
        "//xla/backends/gpu/hlo/transforms/collectives:collective_domain",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/parser:hlo_parser",
        "//xla/hlo/testlib:pattern_matcher_gmock",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/hlo/utils:hlo_matchers",
        "//xla/service:hlo_module_config",
        "//xla/service:hlo_runner_interface",
        "//xla/service:pattern_matcher",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/tests:literal_test_util",
        "//xla/tests:test_utils",
        "//xla/tests:xla_internal_test_main",
        "//xla/tsl/platform:status_matchers",
        "//xla/tsl/platform:test",
        "//xla/tsl/util:command_line_flags",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/log:globals",
        "@com_google_absl//absl/log:log_entry",
        "@com_google_absl//absl/log:log_sink",
        "@com_google_absl//absl/log:log_sink_registry",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
    ],
)

cc_library(
    name = "collective_ops_ffi_kernels",
    testonly = True,
    hdrs = ["collective_ops_ffi_kernels.h"],
    deps = [
        "//xla:types",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:kernel",
    ],
)

cuda_library(
    name = "collective_ops_ffi_kernels_cuda",
    testonly = True,
    srcs = ["collective_ops_ffi_kernels.cu.cc"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":collective_ops_ffi_kernels",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor/cuda:cuda_platform_id",
        "//xla/stream_executor/gpu:gpu_kernel_registry",
        "//xla/tsl/cuda:nccl",
        "@com_google_absl//absl/base",
    ],
    alwayslink = True,  # static kernel registration
)

xla_test(
    name = "collective_ops_ffi_kernels_test",
    srcs = ["collective_ops_ffi_kernels_test.cc"],
    backend_tags = {gpu: [
        "multi_gpu",
    ] for gpu in NVIDIA_GPU_BACKENDS},
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = [
        "cuda-only",
    ],
    deps = [
        ":collective_ops_ffi_kernels",
        "//xla:future",
        "//xla/backends/gpu/collectives:gpu_clique_key",
        "//xla/backends/gpu/collectives:gpu_collectives",
        "//xla/backends/gpu/collectives:gpu_collectives_plugin",
        "//xla/backends/gpu/collectives:gpu_communicator",
        "//xla/core/collectives",
        "//xla/core/collectives:clique_id",
        "//xla/core/collectives:rank_id",
        "//xla/runtime:device_id",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:launch_dim",
        "//xla/stream_executor:memory_allocation",
        "//xla/stream_executor:memory_allocator",
        "//xla/stream_executor:memory_space",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/cuda:cuda_platform",
        "//xla/stream_executor/gpu:gpu_kernel_registry",
        "//xla/tsl/concurrency:executor",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest_main",
    ] + if_cuda_is_configured([
        ":collective_ops_ffi_kernels_cuda",
    ]),
)

xla_test(
    name = "collective_ops_ffi_test",
    srcs = ["collective_ops_ffi_test.cc"] + if_cuda_is_configured(
        ["collective_ops_ffi_communicator_cuda.cc"],
        ["collective_ops_ffi_communicator_default.cc"],
    ),
    backend_tags = {gpu: [
        "multi_gpu",
    ] for gpu in GPU_BACKENDS} | {
        "gb200": ["broken"],
        "gb300": ["broken"],
        "vr_nvl72": [
            # TODO(b/586216016): re-enable when fixed.
            "broken",
            "multi_gpu",
        ],
    },
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":collective_ops_e2e_test_base",
        ":collective_ops_ffi_kernels",
        "//xla:future",
        "//xla:literal",
        "//xla:status_macros",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/collectives:gpu_clique_key",
        "//xla/backends/gpu/collectives:gpu_cliques",
        "//xla/backends/gpu/collectives:gpu_collectives",
        "//xla/backends/gpu/collectives:gpu_communicator",
        "//xla/backends/gpu/ffi",
        "//xla/backends/gpu/runtime:collective_clique_requests",
        "//xla/backends/gpu/runtime:collective_cliques",
        "//xla/backends/gpu/runtime:collective_execution",
        "//xla/backends/gpu/runtime:collective_memory",
        "//xla/backends/gpu/runtime:collective_memory_requests",
        "//xla/backends/gpu/runtime:collective_params",
        "//xla/core/collectives:communicator",
        "//xla/core/collectives:rank_id",
        "//xla/core/collectives:reduction_kind",
        "//xla/core/collectives:symmetric_memory",
        "//xla/ffi",
        "//xla/ffi:collectives_ffi",
        "//xla/ffi:ffi_interop",
        "//xla/ffi/api:c_api",
        "//xla/ffi/api:collectives_api",
        "//xla/runtime:device_id",
        "//xla/service:hlo_module_config",
        "//xla/service:rendezvous",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:launch_dim",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/gpu:gpu_kernel_registry",
        "//xla/tests:literal_test_util",
        "//xla/tests:xla_internal_test_main",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
    ] + if_cuda_is_configured([
        ":collective_ops_ffi_kernels_cuda",
        "@com_google_absl//absl/base",
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_nccl//:nccl",
    ]),
)

xla_test(
    name = "collective_ops_sharded_unsharded_e2e_test",
    srcs = ["collective_ops_sharded_unsharded_e2e_test.cc"],
    backend_tags = {gpu: [
        "multi_gpu",
    ] for gpu in GPU_BACKENDS},
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":collective_ops_e2e_test_base",
        "//xla:error_spec",
        "//xla:literal",
        "//xla:shape_util",
        "//xla:types",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/core:backend_configs_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/parser:hlo_parser",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/service:hlo_module_config",
        "//xla/tests:literal_test_util",
        "//xla/tests:test_utils",
        "//xla/tests:xla_internal_test_main",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
        "@tsl//tsl/platform:regexp",
    ],
)

cc_library(
    name = "ragged_all_to_all_test_utils",
    testonly = True,
    srcs = ["ragged_all_to_all_test_utils.cc"],
    hdrs = ["ragged_all_to_all_test_utils.h"],
    deps = [
        "//xla:array",
        "@com_google_absl//absl/types:span",
    ],
)

xla_test(
    name = "ragged_all_to_all_e2e_test",
    srcs = ["ragged_all_to_all_e2e_test.cc"],
    backend_tags = {gpu: [
        "multi_gpu",
        # Run the test on Ampere or newer.
        "requires-gpu-sm80",
    ] for gpu in NVIDIA_GPU_BACKENDS} | {
        gpu: ["multi_gpu"]
        for gpu in AMD_GPU_DEFAULT_BACKENDS + INTEL_GPU_DEFAULT_BACKENDS
    },
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":collective_ops_e2e_test_base",
        ":ragged_all_to_all_test_utils",
        "//xla:array",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:types",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/hlo/transforms/collectives:collective_ops_utils",
        "//xla/hlo/ir:hlo",
        "//xla/service:hlo_module_config",
        "//xla/tests:literal_test_util",
        "//xla/tests:xla_internal_test_main",
        "//xla/tsl/lib/core:status_test_util",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

xla_test(
    name = "replicated_io_feed_test",
    srcs = ["replicated_io_feed_test.cc"],
    backend_tags = {gpu: [
        "multi_gpu",
    ] for gpu in GPU_BACKENDS},
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        "//xla:literal",
        "//xla:literal_util",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:test",
        "//xla/hlo/testlib:test_helpers",
        "//xla/service:device_assignment",
        "//xla/service:hlo_runner_interface",
        "//xla/tests:hlo_pjrt_test_base",
        "//xla/tests:literal_test_util",
        "//xla/tests:xla_internal_test_main",
        "//xla/tsl/platform:logging",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest",
    ],
)

xla_test(
    name = "matmul_test",
    srcs = ["matmul_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":hlo_pjrt_gpu_test_base",
        "//xla:error_spec",
        "//xla:xla_proto_cc",
        "//xla/hlo/testlib:test",
        "//xla/tests:hlo_pjrt_interpreter_reference_mixin",
        "//xla/tests:xla_internal_test_main",
    ],
)

xla_test(
    name = "multioutput_fusion_test",
    srcs = ["multioutput_fusion_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        "//xla:error_spec",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/stream_executor:device_description_proto_cc",
        "//xla/tests:hlo_pjrt_interpreter_reference_mixin",
        "//xla/tests:hlo_pjrt_test_base",
        "//xla/tests:literal_test_util",
        "//xla/tests:pjrt_client_registry",
        "//xla/tests:xla_internal_test_main",  # fixdeps: keep
        "//xla/tests:xla_test_backend_predicates",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
        "@com_google_protobuf//:protobuf",
    ],
)

xla_test(
    name = "all_reduce_e2e_test",
    srcs = ["all_reduce_e2e_test.cc"],
    backend_tags = {gpu: [
        "multi_gpu",
    ] for gpu in GPU_BACKENDS},
    backends = GPU_DEFAULT_BACKENDS,
    shard_count = 3,
    deps = [
        ":collective_ops_e2e_test_base",
        "//xla:array",
        "//xla:error_spec",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:shape_util",
        "//xla:types",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/core:backend_configs_proto_cc",
        "//xla/backends/gpu/runtime:all_reduce",
        "//xla/core/collectives:reduction_kind",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/service:collective_ops_utils",
        "//xla/stream_executor/gpu:all_reduce_kernel",
        "//xla/tests:literal_test_util",
        "//xla/tsl/platform:test",
        "//xla/tsl/testing:temporary_directory",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "all_gather_e2e_test",
    srcs = ["all_gather_e2e_test.cc"],
    backend_tags = {gpu: [
        "multi_gpu",
    ] for gpu in GPU_BACKENDS},
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":collective_ops_e2e_test_base",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/core:backend_configs_proto_cc",
        "//xla/backends/gpu/runtime:all_gather",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/service:platform_util",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:stream_executor_h",
        "//xla/tests:literal_test_util",
        "//xla/tsl/platform:test",
        "//xla/tsl/testing:temporary_directory",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "reduce_scatter_e2e_test",
    srcs = ["reduce_scatter_e2e_test.cc"],
    args = ["--heap_check="],
    backend_tags = {gpu: [
        "multi_gpu",
    ] for gpu in GPU_BACKENDS},
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":collective_ops_e2e_test_base",
        "//xla:array2d",
        "//xla:array3d",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:shape_util",
        "//xla:types",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/core:backend_configs_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/tests:literal_test_util",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "multi_process_gpu_test_base",
    testonly = True,
    srcs = ["multi_process_gpu_test_base.cc"],
    hdrs = ["multi_process_gpu_test_base.h"],
    deps = [
        "//xla/pjrt:pjrt_client",
        "//xla/pjrt/distributed",
        "//xla/pjrt/distributed:client",
        "//xla/pjrt/distributed:key_value_store_interface",
        "//xla/pjrt/gpu:allocator_config",
        "//xla/pjrt/plugin/xla_gpu:xla_gpu_client_options",
        "//xla/pjrt/plugin/xla_gpu:xla_gpu_pjrt_client",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_for_library",
    ],
)

cc_library(
    name = "multi_process_gpu_test_main",
    testonly = True,
    srcs = ["multi_process_gpu_test_main.cc"],
    deps = [
        ":multi_process_gpu_test_base",
        "//xla:debug_options_flags",
        "//xla/pjrt/distributed",
        "//xla/pjrt/distributed:service",
        "//xla/service:platform_util",
        "//xla/stream_executor:platform",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:subprocess",
        "//xla/tsl/platform:test",
        "//xla/tsl/util:command_line_flags",
        "@com_google_absl//absl/base:log_severity",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/log:globals",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_for_library",
        "@tsl//tsl/platform:path",
    ],
    alwayslink = True,
)

xla_test(
    name = "all_gather_e2e_multiprocess_test",
    srcs = ["all_gather_e2e_multiprocess_test.cc"],
    backend_tags = {gpu: [
        "multi_gpu",
    ] for gpu in GPU_BACKENDS},
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":multi_process_gpu_test_base",
        ":multi_process_gpu_test_main",
        "//xla:debug_options_flags",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/core:backend_configs_proto_cc",
        "//xla/hlo/builder:xla_computation",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/parser:hlo_parser",
        "//xla/pjrt:pjrt_client",
        "//xla/pjrt:pjrt_compiler",
        "//xla/pjrt:pjrt_executable",
        "//xla/service:device_assignment",
        "//xla/service:platform_util",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/tests:literal_test_util",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest",
    ],
)

xla_test(
    name = "all_to_all_e2e_test",
    srcs = ["all_to_all_e2e_test.cc"],
    backend_tags = {gpu: [
        "multi_gpu",
    ] for gpu in GPU_BACKENDS},
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":collective_ops_e2e_test_base",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/core:backend_configs_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/tests:literal_test_util",
        "//xla/tsl/platform:test",
        "//xla/tsl/testing:temporary_directory",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "all_to_all_e2e_multiprocess_test",
    srcs = ["all_to_all_e2e_multiprocess_test.cc"],
    backend_tags = {gpu: [
        "multi_gpu",
    ] for gpu in GPU_BACKENDS},
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":multi_process_gpu_test_base",
        ":multi_process_gpu_test_main",
        "//xla:debug_options_flags",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/core:backend_configs_proto_cc",
        "//xla/hlo/builder:xla_computation",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/parser:hlo_parser",
        "//xla/pjrt:pjrt_client",
        "//xla/pjrt:pjrt_compiler",
        "//xla/pjrt:pjrt_executable",
        "//xla/service:device_assignment",
        "//xla/service:platform_util",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/tests:literal_test_util",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest",
    ],
)

xla_test(
    name = "all_reduce_multi_process_e2e_test",
    srcs = ["all_reduce_multi_process_e2e_test.cc"],
    backend_tags = {gpu: [
        "multi_gpu",
    ] for gpu in GPU_BACKENDS},
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":multi_process_gpu_test_base",
        ":multi_process_gpu_test_main",
        "//xla:debug_options_flags",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/core:backend_configs_proto_cc",
        "//xla/hlo/builder:xla_computation",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/parser:hlo_parser",
        "//xla/pjrt:pjrt_client",
        "//xla/pjrt:pjrt_compiler",
        "//xla/pjrt:pjrt_executable",
        "//xla/service:device_assignment",
        "//xla/service:platform_util",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/tests:literal_test_util",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest",
    ],
)

xla_cc_test(
    name = "host_cross_compilation_test",
    srcs = ["host_cross_compilation_test.cc"],
    tags = [
        "gpu",
        "no-oneapi",
    ],
    deps = [
        "//xla:xla_data_proto_cc",
        "//xla/backends/cpu:target_machine_options",
        "//xla/backends/gpu/codegen:gpu_kernel_spec_proto_cc",
        "//xla/backends/gpu/codegen/kernels:custom_kernel_proto_cc",
        "//xla/backends/gpu/executable:gpu_executable_proto_cc",
        "//xla/backends/gpu/ffi",
        "//xla/backends/gpu/libraries/cub:cub_sort_test_utils",
        "//xla/backends/gpu/runtime:thunk_proto_cc",
        "//xla/backends/gpu/target_config",
        "//xla/ffi",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/service:compiled_module",
        "//xla/service:compiler",
        "//xla/service:gpu_plugin",
        "//xla/service:gpu_topology",
        "//xla/service:hlo_module_config",
        "//xla/service:platform_util",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:device_description_proto_cc",
        "//xla/stream_executor:platform_id",
        "//xla/stream_executor/cuda:compiled_cuda_architectures",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/util/split_proto:split_proto_reader",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
        "@riegeli//riegeli/bytes:string_reader",
    ] + if_cuda_is_configured([
        "//xla/stream_executor/cuda:all_runtime",  # buildcleaner: keep
    ]) + if_rocm_is_configured([
        "//xla/stream_executor/rocm:all_runtime",  # buildcleaner: keep
    ]),
)

xla_test(
    name = "command_buffer_profiling_test",
    srcs = ["command_buffer_profiling_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/runtime:command_buffer_thunk",
        "//xla/backends/gpu/runtime:gpu_executable",
        "//xla/backends/gpu/runtime:thunk",
        "//xla/backends/gpu/target_config",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/service:compiled_module",
        "//xla/service:compiler",
        "//xla/service:executable",
        "//xla/service:gpu_topology",
        "//xla/service:platform_util",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:stream_executor_h",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "p2p_ops_e2e_test",
    srcs = ["p2p_ops_e2e_test.cc"],
    backend_tags = {gpu: [
        "multi_gpu",
    ] for gpu in GPU_BACKENDS},
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":collective_ops_e2e_test_base",
        "//xla:literal",
        "//xla/service:hlo_module_config",
        "//xla/tests:literal_test_util",
        "//xla/tests:xla_internal_test_main",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest",
    ],
)

xla_test(
    name = "command_buffer_temp_buffer_shift_test",
    srcs = ["command_buffer_temp_buffer_shift_test.cc"],
    backend_tags = {gpu: [
        "multi_gpu",
    ] for gpu in GPU_BACKENDS},
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":collective_ops_e2e_test_base",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:shape_layout",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/pjrt:pjrt_client",
        "//xla/service:hlo_module_config",
        "//xla/service:hlo_runner",
        "//xla/service:hlo_runner_interface",
        "//xla/tests:xla_internal_test_main",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest",
    ],
)

xla_test(
    name = "gpu_offloading_test",
    srcs = ["gpu_offloading_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":hlo_pjrt_gpu_test_base",
        "//xla:autotune_results_proto_cc",
        "//xla:error_spec",
        "//xla:shape_util",
        "//xla:util",
        "//xla/backends/gpu/core:backend_configs_proto_cc",
        "//xla/backends/gpu/hlo/transforms:stream_attribute_annotator",
        "//xla/hlo/analysis:alias_info",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/transforms/simplifiers:hlo_memory_scheduler",
        "//xla/hlo/transforms/simplifiers:hlo_rematerialization",
        "//xla/hlo/utils:hlo_matchers",
        "//xla/service:buffer_value",
        "//xla/service:hlo_cost_analysis",
        "//xla/service:platform_util",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/tests:hlo_pjrt_interpreter_reference_mixin",
        "//xla/tests:xla_internal_test_main",
        "//xla/tsl/lib/core:status_test_util",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest",
        "@tsl//tsl/platform:statusor",
    ],
)

xla_test(
    name = "determinism_test",
    srcs = ["determinism_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    deps = [
        ":hlo_pjrt_gpu_test_base",
        "//xla:literal",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/core/autotuner:autotuner_cache",
        "//xla/core/autotuner:backends_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:filecheck",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:mock_stream_executor",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/tests:literal_test_util",
        "//xla/tests:test_utils",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "dot_algorithm_support_test",
    srcs = ["dot_algorithm_support_test.cc"],
    backends = [
        "v100",
        "a100",
        "h100",
        "b200",
        AMD_GPU_ANY_BACKEND,
    ],
    tags = ["no_mac"],
    deps = [
        ":hlo_pjrt_gpu_test_base",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/service:algorithm_util",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/tests:xla_internal_test_main",  # fixdeps: keep
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_googletest//:gtest",
    ],
)

xla_test(
    name = "float_support_test",
    srcs = ["float_support_test.cc"],
    backends = [
        "a100",
        "h100",
        "b200",
        AMD_GPU_ANY_BACKEND,
    ],
    deps = [
        ":hlo_pjrt_gpu_test_base",
        "//xla:error_spec",
        "//xla:xla_proto_cc",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/tests:hlo_pjrt_interpreter_reference_mixin",
        "//xla/tests:xla_internal_test_main",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest",
    ],
)

xla_test(
    name = "custom_call_test",
    srcs = ["custom_call_test.cc"],
    backends = GPU_DEFAULT_BACKENDS,
    tags = [
        # TODO(intel-tf): Remove it when macro substitutions for SYCL are available in xla/stream_executor/sycl/*.
        "no-oneapi",
    ],
    deps = [
        "//xla:array",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla/backends/gpu/ffi",
        "//xla/ffi",
        "//xla/ffi:execution_context",
        "//xla/ffi:ffi_api",
        "//xla/ffi:invoke",
        "//xla/hlo/builder:xla_builder",
        "//xla/hlo/builder/lib:constants",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/parser:hlo_parser",
        "//xla/service:custom_call_status",
        "//xla/service:custom_call_target_registry",
        "//xla/service:hlo_module_config",
        "//xla/service:hlo_proto_cc",
        "//xla/service:hlo_runner_interface",
        "//xla/service:platform_util",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:scratch_allocator",
        "//xla/stream_executor:stream",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/tests:client_library_test_runner_mixin",
        "//xla/tests:hlo_pjrt_interpreter_reference_mixin",
        "//xla/tests:hlo_pjrt_test_base",
        "//xla/tsl/lib/core:status_test_util",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)
