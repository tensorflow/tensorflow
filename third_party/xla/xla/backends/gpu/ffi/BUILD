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
load(
    "//xla:xla.default.bzl",
    "xla_cc_binary",
)
load("//xla/tests:build_defs.bzl", "xla_test")
load("//xla/tsl:tsl.default.bzl", "get_compatible_with_portable")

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

cc_library(
    name = "ffi",
    hdrs = ["ffi.h"],
    compatible_with = get_compatible_with_portable(),
    visibility = ["//visibility:public"],
    deps = [
        "//xla/backends/cpu:target_machine_options",
        "//xla/backends/gpu/runtime:collective_clique_requests",
        "//xla/backends/gpu/runtime:collective_cliques",
        "//xla/backends/gpu/runtime:collective_memory",
        "//xla/backends/gpu/runtime:collective_memory_requests",
        "//xla/backends/gpu/runtime:collective_params",
        "//xla/backends/gpu/runtime:command_buffer_requests",
        "//xla/ffi",
        "//xla/ffi/api:c_api",
        "//xla/ffi/api:c_api_internal",
        "//xla/stream_executor:device_address_allocator",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:scratch_allocator",
        "//xla/stream_executor:stream",
        "@com_google_absl//absl/base:core_headers",
    ],
)

cc_library(
    name = "ffi_collectives",
    srcs = ["ffi_collectives.cc"],
    hdrs = ["ffi_collectives.h"],
    visibility = ["//visibility:public"],
    deps = [
        "//xla:status_macros",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla/backends/gpu/collectives:gpu_clique_key",
        "//xla/backends/gpu/collectives:gpu_communicator",
        "//xla/backends/gpu/runtime:collective_clique_requests",
        "//xla/backends/gpu/runtime:collective_cliques",
        "//xla/backends/gpu/runtime:collective_execution",
        "//xla/backends/gpu/runtime:collective_memory",
        "//xla/backends/gpu/runtime:collective_memory_requests",
        "//xla/backends/gpu/runtime:collective_params",
        "//xla/core/collectives:rank_id",
        "//xla/core/collectives:symmetric_memory",
        "//xla/ffi:ffi_interop",
        "//xla/ffi/api:c_api",
        "//xla/runtime:device_id",
        "//xla/service:collective_ops_utils",
        "//xla/stream_executor:device_address",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "xla_ffi_aot_custom_call",
    testonly = True,
    srcs = ["xla_ffi_aot_custom_call.cc"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":ffi",
        "//xla:status_macros",
        "//xla/ffi",
        "//xla/ffi:type_registry",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:kernel",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor:launch_dim",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor:typed_kernel_factory",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/stream_executor/cuda:cudart_kernel_registry",
        "//xla/stream_executor/cuda:simple_kernel_cuda",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
    alwayslink = True,
)

xla_cc_binary(
    name = "xla_ffi_aot_custom_call_compile_main",
    testonly = True,
    srcs = ["xla_ffi_aot_custom_call_compile_main.cc"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":xla_ffi_aot_custom_call",
        "//xla/backends/gpu:nvptx_compiler",
        "//xla/backends/gpu:nvptx_compiler_impl",  # buildcleaner: keep
        "//xla/backends/gpu/target_config",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/parser:hlo_parser",
        "//xla/pjrt:pjrt_compiler",
        "//xla/service:compiled_module",
        "//xla/service:compiler",
        "//xla/service:gpu_topology",
        "//xla/stream_executor/cuda:all_runtime",
        "//xla/stream_executor/cuda:cuda_platform",
        "//xla/stream_executor/cuda:cuda_platform_id",
        "//xla/stream_executor/cuda:gpu_test_kernels_cuda",
        "//xla/tsl/platform:env",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@tsl//tsl/platform:platform_port",
    ],
)

[
    genrule(
        name = "compile_xla_ffi_aot_custom_call_executable_" + target,
        testonly = True,
        outs = ["xla_ffi_aot_custom_call_executable_" + target],
        cmd = "$(execpath :xla_ffi_aot_custom_call_compile_main) $@ " + target,
        tags = [
            "cuda-only",
            "depends-on-libcuda-in-compilation",
            "gpu",
            "manual",
        ],
        tools = [":xla_ffi_aot_custom_call_compile_main"],
    )
    for target in [
        "b200",
        "h100",
    ]
]

[
    xla_test(
        name = "xla_ffi_aot_custom_call_" + target + "_test",
        srcs = ["xla_ffi_aot_custom_call_test.cc"],
        backends = [target],
        data = [":compile_xla_ffi_aot_custom_call_executable_" + target],
        tags = [
            "cuda-only",
            "depends-on-libcuda-in-compilation",
        ],
        deps = [
            ":xla_ffi_aot_custom_call",
            "//xla:executable_run_options",
            "//xla:literal",
            "//xla:literal_util",
            "//xla/service:compiled_module",
            "//xla/service:compiler",
            "//xla/service:executable",
            "//xla/service:service_executable_run_options",
            "//xla/service:shaped_buffer",
            "//xla/service:transfer_manager",
            "//xla/stream_executor:platform",
            "//xla/stream_executor:platform_manager",
            "//xla/stream_executor:stream_executor_address_allocator",
            "//xla/stream_executor:stream_executor_h",
            "//xla/stream_executor/cuda:cuda_platform_id",
            "//xla/tsl/platform:env",
            "//xla/tsl/platform:resource_loader",
            "//xla/tsl/platform:test",
            "@com_google_absl//absl/strings",
            "@com_google_absl//absl/types:span",
            "@com_google_googletest//:gtest_main",
        ],
    )
    for target in [
        "b200",
        "h100",
    ]
]

cc_library(
    name = "ffi_attributes_from_backend_config",
    srcs = ["ffi_attributes_from_backend_config.cc"],
    hdrs = ["ffi_attributes_from_backend_config.h"],
    deps = [
        "//xla:status_macros",
        "//xla/backends/gpu/core:backend_configs_proto_cc",
        "//xla/ffi:attribute_map",
        "//xla/ffi:attributes",
        "//xla/hlo/ir:hlo",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@llvm-project//mlir:AsmParser",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
    ],
)
