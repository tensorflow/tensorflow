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

load("@bazel_skylib//rules:build_test.bzl", "build_test")
load("@local_config_cuda//cuda:build_defs.bzl", "if_cuda")
load("@local_config_rocm//rocm:build_defs.bzl", "if_rocm")
load("//xla:xla.default.bzl", "xla_cc_binary")
load(
    "//xla/tests:build_defs.bzl",
    "AMD_GPU_ANY_BACKEND",
    "GPU_BACKENDS",
    "GPU_DEFAULT_BACKENDS",
    "NVIDIA_GPU_ANY_BACKEND",
    "NVIDIA_GPU_BACKENDS",
    "xla_py_test",
    "xla_test",
)
load("//xla/tsl:tsl.bzl", "if_cuda_or_rocm", "if_google", "if_oss")
load("//xla/tsl:tsl.default.bzl", "tsl_pybind_extension")
load("//xla/tsl/platform:build_config_root.bzl", "tf_exec_properties", "tf_gpu_tests_tags")
load("//xla/tsl/platform:rules_cc.bzl", "cc_library")

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = ["//xla:internal"],
    licenses = ["notice"],
)

build_test(
    name = "hlo_runner_main_build_test",
    tags = [
        "cpu",
        "gpu",  # TODO(ddunleavy): this configuration of tags will only build on GPU in OSS.
    ],
    targets = [
        ":hlo_runner_main",
    ],
)

cc_library(
    name = "profiler_interface",
    hdrs = ["profiler_interface.h"],
    deps = [
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "hlo_runner_main_lib",
    testonly = True,
    srcs = ["hlo_runner_main.cc"],
    compatible_with = None,
    tags = ["no_mac"],
    deps = [
        ":create_client",
        ":functional_hlo_runner",
        "//xla:debug_options_flags",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/pjrt/gpu:allocator_config",
        "//xla/pjrt/plugin/xla_gpu:xla_gpu_client_options",
        "//xla/service:cpu_plugin",
        "//xla/service:hlo_module_util",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/util:command_line_flags",
        "//xla/tsl/util:fixed_option_set_flag",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@tsl//tsl/platform:path",
        "@tsl//tsl/platform:platform_port",
    ] + if_cuda_or_rocm([
        "//xla/service:gpu_plugin",
        "//xla/backends/profiler/gpu:device_tracer",
    ]) + if_cuda([
        "//xla/stream_executor:cuda_platform",  # buildcleaner: keep
        "//xla/backends/profiler/gpu:cupti_tracer",  # buildcleaner: keep
    ] + if_google(
        [
            "//third_party/py/jax/jaxlib/cuda:cuda_gpu_kernels",  # fixdeps: keep
        ],
    )) + if_rocm([
        "//xla/stream_executor:rocm_platform",  # buildcleaner: keep
    ]),
    alwayslink = True,
)

xla_cc_binary(
    name = "hlo_runner_main",
    testonly = True,
    tags = [
        "no_mac",
    ],
    deps = [
        ":hlo_runner_main_lib",
    ],
)

xla_cc_binary(
    name = "hlo_runner_main_gpu",
    testonly = True,
    tags = [
        "gpu",
        "no_mac",
    ] + tf_gpu_tests_tags(),
    deps = [
        ":hlo_runner_main_lib",
        "//xla/service:gpu_plugin",
    ] + if_cuda([
        "//xla/stream_executor:cuda_platform",
    ]) + if_rocm([
        "//xla/stream_executor:rocm_platform",
    ]) + if_google([
        "//third_party/py/jax/jaxlib/cuda:cuda_gpu_kernels",  # fixdeps: keep
    ]),
)

cc_library(
    name = "create_client",
    srcs = ["create_client.cc"],
    hdrs = ["create_client.h"],
    deps = [
        "//xla:status_macros",
        "//xla:xla_proto_cc",
        "//xla/pjrt:pjrt_client",
        "//xla/pjrt:pjrt_compiler",
        "//xla/pjrt/distributed",
        "//xla/pjrt/distributed:client",
        "//xla/pjrt/distributed:key_value_store_interface",
        "//xla/pjrt/distributed:service",
        "//xla/pjrt/plugin/xla_cpu:cpu_client_options",
        "//xla/pjrt/plugin/xla_cpu:xla_cpu_pjrt_client",
        "//xla/pjrt/plugin/xla_gpu:xla_gpu_client_options",
        "//xla/pjrt/plugin/xla_gpu:xla_gpu_pjrt_client",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@tsl//tsl/platform:status",
        "@tsl//tsl/platform:statusor",
    ],
)

cc_library(
    name = "hlo_input_output_format",
    srcs = ["hlo_input_output_format.cc"],
    hdrs = ["hlo_input_output_format.h"],
    visibility = [
        "//devtools/ml/mlcompass:__subpackages__",
        "//xla:internal",
    ],
    deps = [
        "//xla/tsl/util:fixed_option_set_flag",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "hlo_runner_profiler",
    srcs = ["hlo_runner_profiler.cc"],
    hdrs = ["hlo_runner_profiler.h"],
    deps = [
        ":profiler_interface",
        "//xla/pjrt/distributed:key_value_store_interface",
        "//xla/tsl/platform:env",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/time",
        "@tsl//tsl/profiler/lib:profiler_factory_impl",
        "@tsl//tsl/profiler/lib:profiler_passes",
        "@tsl//tsl/profiler/lib:profiler_session",
        "@tsl//tsl/profiler/lib:profiler_session_impl",
        "@tsl//tsl/profiler/protobuf:xplane_proto_cc",
    ],
)

cc_library(
    name = "functional_hlo_runner",
    srcs = ["functional_hlo_runner.cc"],
    hdrs = ["functional_hlo_runner.h"],
    deps = [
        ":hlo_input_output_format",
        ":hlo_runner_profiler",
        ":profiler_interface",
        "//xla:debug_options_flags",
        "//xla:future",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:shape_layout",
        "//xla:shape_util",
        "//xla:status_macros",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/backends/profiler:profiler_backends",  # To register the Host Tracers for GPU Plugin.
        "//xla/backends/profiler/plugin:plugin_tracer",  # To register the GPU Tracers with the GPU Plugin.
        "//xla/client:executable_build_options",
        "//xla/hlo/builder:xla_computation",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/parser:hlo_parser",
        "//xla/hlo/pass:hlo_pass_pipeline",
        "//xla/hlo/transforms:while_loop_trip_count_annotator",
        "//xla/hlo/translate:stablehlo",
        "//xla/hlo/translate/hlo_to_mhlo:translate",
        "//xla/pjrt:compiled_memory_stats",
        "//xla/pjrt:host_memory_spaces",
        "//xla/pjrt:maybe_owning_mlir_module",
        "//xla/pjrt:mlir_to_hlo",
        "//xla/pjrt:pjrt_client",
        "//xla/pjrt:pjrt_compiler",
        "//xla/pjrt:pjrt_executable",
        "//xla/pjrt:pjrt_layout",
        "//xla/pjrt/distributed:key_value_store_interface",
        "//xla/runtime:device_id",
        "//xla/runtime/large_hlo_snapshot_serialization:serialization",
        "//xla/service:computation_layout",
        "//xla/service:device_assignment",
        "//xla/service:hlo_module_config",
        "//xla/service:hlo_module_util",
        "//xla/service:hlo_proto_cc",
        "//xla/service:slow_operation_alarm",
        "//xla/tests:test_utils",
        "//xla/tools:hlo_control_flow_flattening",
        "//xla/tsl/platform:env",
        "//xla/tsl/util:fixed_option_set_flag",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/random",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@llvm-project//mlir:FuncExtensions",
        "@llvm-project//mlir:IR",
        "@tsl//tsl/profiler/lib:traceme",
        "@tsl//tsl/profiler/lib:traceme_encode",
    ],
)

filegroup(
    name = "hlo_files",
    srcs = glob(["data/**"]),
)

xla_test(
    name = "functional_hlo_runner_test",
    srcs = ["functional_hlo_runner_test.cc"],
    backend_tags = {gpu: [
        "multi_gpu",
        "nomsan",
    ] for gpu in GPU_BACKENDS} | {
        "h100": [
            "full",
            "multi_gpu",
            "no_oss",
            "nomsan",
        ],
    } | if_oss(
        {
            NVIDIA_GPU_ANY_BACKEND: [
                "broken",
                "no_oss",
            ],
        },
        {},
    ),
    backends = ["cpu"] + GPU_DEFAULT_BACKENDS,
    data = [":hlo_files"],
    shard_count = 4,
    tags = ["no_mac"],
    deps = [
        ":create_client",
        ":functional_hlo_runner",
        ":hlo_input_output_format",
        ":hlo_runner_profiler",
        ":profiler_interface",
        "//xla:debug_options_flags",
        "//xla:future",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:shape_layout",
        "//xla:shape_util",
        "//xla:status_macros",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/client:executable_build_options",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:filecheck",
        "//xla/pjrt:compiled_memory_stats",
        "//xla/pjrt:host_memory_spaces",
        "//xla/pjrt:maybe_owning_mlir_module",
        "//xla/pjrt:mlir_to_hlo",
        "//xla/pjrt:mock_pjrt_client",
        "//xla/pjrt:pjrt_client",
        "//xla/pjrt:pjrt_compiler",
        "//xla/pjrt:pjrt_device_description",
        "//xla/pjrt:pjrt_executable",
        "//xla/pjrt:scoped_async_tracking_event",
        "//xla/pjrt/distributed:in_memory_key_value_store",
        "//xla/pjrt/distributed:key_value_store_interface",
        "//xla/pjrt/gpu:allocator_config",
        "//xla/pjrt/plugin/xla_gpu:xla_gpu_client_options",
        "//xla/runtime:chip_id",
        "//xla/runtime:device_id",
        "//xla/runtime/large_hlo_snapshot_serialization:serialization",
        "//xla/service:computation_layout",
        "//xla/service:device_assignment",
        "//xla/service:hlo_proto_cc",
        "//xla/service:platform_util",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/tests:test_utils",
        "//xla/tests:xla_test_backend_predicates",
        "//xla/tsl/lib/core:status_test_util",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/platform:subprocess",
        "//xla/tsl/platform:test",
        "//xla/tsl/profiler/utils:group_events",
        "//xla/tsl/testing:temporary_directory",
        "//xla/tsl/util:command_line_flags",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
        "@llvm-project//mlir:IR",
        "@tsl//tsl/platform",
        "@tsl//tsl/platform:path",
        "@tsl//tsl/platform:protobuf",
        "@tsl//tsl/profiler/protobuf:xplane_proto_cc",
    ] + if_cuda([
        "//xla/tsl/cuda:nvml",  # buildcleaner: keep
    ]),
)

cc_library(
    name = "simple_multipass_tracer_for_test",
    testonly = True,
    srcs = ["simple_multipass_tracer_for_test.cc"],
    hdrs = ["simple_multipass_tracer_for_test.h"],
    deps = [
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@tsl//tsl/profiler/lib:multi_pass_profiler_controller",
        "@tsl//tsl/profiler/lib:profiler_collection",
        "@tsl//tsl/profiler/lib:profiler_factory",
        "@tsl//tsl/profiler/lib:profiler_interface",
        "@tsl//tsl/profiler/protobuf:profiler_options_proto_cc",
        "@tsl//tsl/profiler/protobuf:xplane_proto_cc",
    ],
)

xla_test(
    name = "multipass_functional_hlo_runner_test",
    srcs = ["multipass_functional_hlo_runner_test.cc"],
    backend_args = if_google(
        {gpu: ["--heap_check="] for gpu in NVIDIA_GPU_BACKENDS},
        {},
    ),
    backend_tags = {gpu: [
        "nomsan",
        "requires-gpu-sm80-only",
    ] for gpu in NVIDIA_GPU_BACKENDS} | {
        AMD_GPU_ANY_BACKEND: [
            "broken",
            "no_oss",
        ],
    } | if_oss(
        {
            NVIDIA_GPU_ANY_BACKEND: [
                "broken",
                "no_oss",
            ],
        },
        {},
    ),
    backends = ["cpu"] + GPU_DEFAULT_BACKENDS,
    data = [":hlo_files"],
    tags = [
        "no_mac",
    ],
    deps = [
        ":create_client",
        ":functional_hlo_runner",
        ":hlo_input_output_format",
        ":hlo_runner_profiler",
        ":simple_multipass_tracer_for_test",
        "//xla/pjrt:pjrt_client",
        "//xla/pjrt/distributed:in_memory_key_value_store",
        "//xla/tests:xla_test_backend_predicates",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest",
        "@tsl//tsl/platform:path",
        "@tsl//tsl/profiler/lib:profiler_factory",
        "@tsl//tsl/profiler/protobuf:xplane_proto_cc",
    ],
)

tsl_pybind_extension(
    name = "py_hlo_multihost_runner",
    srcs = ["python_hlo_runner.cc"],
    deps = [
        ":create_client",
        ":functional_hlo_runner",
        ":hlo_input_output_format",
        "//xla:debug_options_flags",
        "//xla:xla_data_proto_cc",
        "//xla/ffi",
        "//xla/ffi:ffi_api",
        "//xla/ffi/api:c_api",
        "//xla/pjrt:status_casters",
        "//xla/pjrt/gpu:allocator_config",
        "//xla/pjrt/plugin/xla_gpu:xla_gpu_client_options",
        "//xla/python:logging",
        "//xla/service:cpu_plugin",
        "//xla/service:custom_call_target_registry",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/status:status_macros",
        "@nanobind",
    ] + if_cuda_or_rocm([
        "//xla/service:gpu_plugin",
        "//xla/backends/profiler/gpu:device_tracer",
    ]) + if_cuda([
        "//xla/stream_executor:cuda_platform",
        "//xla/backends/profiler/gpu:cupti_tracer",
    ] + if_google(
        [
            "//third_party/py/jax/jaxlib/cuda:cuda_gpu_kernels",  # fixdeps: keep
        ],
    )) + if_rocm([
        "//xla/stream_executor:rocm_platform",
    ]),
)

xla_py_test(
    name = "python_hlo_runner_test",
    srcs = ["python_hlo_runner_test.py"],
    # copybara:uncomment_begin(google-only)
    # backends = [
    # "v100",
    # "a100",
    # "h100",
    # "b200",
    # "gb200",
    # ],
    # copybara:uncomment_end
    data = [
        ":hlo_files",
    ],
    tags = [
        "gpu",
        # Transformer engine takes a long time to compile. Disabling it for CI tests.
        "no_oss",
    ],
    deps = [
        ":py_hlo_multihost_runner",
        "@absl_py//absl/testing:absltest",
        "@transformer_engine//:transformer_engine_jax",  # buildcleaner: keep
    ],
)

tsl_pybind_extension(
    name = "python_hlo_runner_ffi_test_lib",
    testonly = True,
    srcs = ["python_hlo_runner_ffi_test_lib.cc"],
    deps = [
        "//xla/ffi/api:ffi",
        "//xla/ffi/api:record_ffi",
        "@nanobind",
    ],
)

_FFI_TEST_DEPS = [
    ":py_hlo_multihost_runner",
    ":python_hlo_runner_ffi_test_lib",
    "@absl_py//absl/flags",
    "@absl_py//absl/testing:absltest",
    "@absl_py//absl/testing:parameterized",
]

xla_py_test(
    name = "python_hlo_runner_ffi_test",
    srcs = ["python_hlo_runner_ffi_test.py"],
    tags = ["cpu"],
    deps = _FFI_TEST_DEPS,
)

xla_py_test(
    name = "python_hlo_runner_ffi_gpu_test",
    srcs = ["python_hlo_runner_ffi_test.py"],
    args = ["--device=gpu"],
    env = {"XLA_FLAGS": "--xla_gpu_graph_min_graph_size=1 --xla_gpu_enable_command_buffer=CUSTOM_CALL"},
    exec_properties = tf_exec_properties({"tags": tf_gpu_tests_tags()}),
    main = "python_hlo_runner_ffi_test.py",
    tags = ["no-oneapi"] + tf_gpu_tests_tags(),
    deps = _FFI_TEST_DEPS,
)
