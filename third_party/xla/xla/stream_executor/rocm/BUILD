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

"""ROCm-platform specific StreamExecutor support code."""

load(
    "@config_rocm_hipcc//rocm:build_defs.bzl",
    "rocm_library",
)
load(
    "@local_config_rocm//rocm:build_defs.bzl",
    "rocm_version_number",
)
load("//xla:xla.default.bzl", "xla_cc_test")
load("//xla/backends/gpu/libraries/cub:build_defs.bzl", "get_cub_sort_kernel_types")
load(
    "//xla/stream_executor:build_defs.bzl",
    "stream_executor_friends",
)
load("//xla/tests:build_defs.bzl", "AMD_GPU_DEFAULT_BACKENDS", "xla_test")
load(
    "//xla/tsl:tsl.bzl",
    "internal_visibility",
)
load("//xla/tsl/platform:build_config.bzl", "tf_proto_library")
load("//xla/tsl/platform:build_config_root.bzl", "if_static")
load("//xla/tsl/platform:rules_cc.bzl", "cc_library")

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = internal_visibility([":friends"]),
    licenses = ["notice"],
)

package_group(
    name = "friends",
    packages = stream_executor_friends(),
)

tf_proto_library(
    name = "rocm_compute_capability_proto",
    srcs = ["rocm_compute_capability.proto"],
)

cc_library(
    name = "rocm_compute_capability",
    hdrs = ["rocm_compute_capability.h"],
    deps = [
        ":rocm_compute_capability_proto_cc",
        "@com_google_absl//absl/strings",
    ],
)

cc_library(
    name = "rocm_core_info_table",
    srcs = ["rocm_core_info_table.cc"],
    hdrs = ["rocm_core_info_table.h"],
    deps = [
        ":rocm_compute_capability",
        "//xla/stream_executor/gpu:dtype_core_info",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/strings:string_view",
    ],
)

xla_cc_test(
    name = "rocm_core_info_table_test",
    srcs = ["rocm_core_info_table_test.cc"],
    deps = [
        ":rocm_compute_capability",
        "//xla:xla_data_proto_cc",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:gpu_device_info_for_tests",
        "//xla/stream_executor/gpu:core_info",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_cc_test(
    name = "rocm_compute_capability_test",
    srcs = ["rocm_compute_capability_test.cc"],
    deps = [
        ":rocm_compute_capability",
        ":rocm_compute_capability_proto_cc",
        "//xla/tsl/util/proto:proto_matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "rocm_context",
    hdrs = ["rocm_context.h"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":rocm_status",
        "//xla/stream_executor/gpu:context",
        "//xla/stream_executor/gpu:scoped_activate_context",
        "//xla/tsl/platform:errors",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@local_config_rocm//rocm:rocm_headers",
    ],
)

cc_library(
    name = "rocm_event",
    srcs = ["rocm_event.cc"],
    hdrs = ["rocm_event.h"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":rocm_status",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:event",
        "//xla/stream_executor:stream_executor_h",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@local_config_rocm//rocm:hip",  # buildcleaner: keep
        "@local_config_rocm//rocm:rocm_headers",
    ],
)

xla_test(
    name = "rocm_event_test",
    srcs = ["rocm_event_test.cc"],
    backends = AMD_GPU_DEFAULT_BACKENDS,
    tags = ["rocm-only"],
    deps = [
        ":rocm_event",
        ":rocm_executor",
        ":rocm_platform_id",
        ":rocm_stream",
        "//xla/stream_executor:event",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream_executor_h",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/status:status_matchers",  # build_cleaner: keep
        "@com_google_googletest//:gtest_main",
        "@local_config_rocm//rocm:rocm_headers",
    ],
)

cc_library(
    name = "rocm_executor",
    srcs = ["rocm_executor.cc"],
    hdrs = ["rocm_executor.h"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":rocm_command_buffer",
        ":rocm_compute_capability",
        ":rocm_context",
        ":rocm_event",
        ":rocm_kernel",
        ":rocm_memory_bandwidth",
        ":rocm_pcie_bandwidth",
        ":rocm_platform_id",
        ":rocm_status",
        ":rocm_stream",
        ":rocm_timer",
        ":rocm_version_parser",
        ":rocm_xgmi_topology",
        "//xla:util",
        "//xla/backends/gpu/collectives:gpu_collectives",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:blas",
        "//xla/stream_executor:command_buffer",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:dnn",
        "//xla/stream_executor:event",
        "//xla/stream_executor:event_based_timer",
        "//xla/stream_executor:fft",
        "//xla/stream_executor:generic_memory_allocation",
        "//xla/stream_executor:generic_memory_allocator",
        "//xla/stream_executor:kernel",
        "//xla/stream_executor:kernel_args",
        "//xla/stream_executor:kernel_args_packing_spec",
        "//xla/stream_executor:kernel_metadata",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor:launch_dim",
        "//xla/stream_executor:memory_allocation",
        "//xla/stream_executor:memory_allocator",
        "//xla/stream_executor:module_spec",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:plugin_registry",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/gpu:context",
        "//xla/stream_executor/gpu:core_info",
        "//xla/stream_executor/gpu:gpu_executor_header",
        "//xla/stream_executor/gpu:scoped_activate_context",
        "//xla/stream_executor/platform:initialize",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:logging",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/synchronization",
        "@local_config_rocm//rocm:hip",  # buildcleaner: keep
        "@local_config_rocm//rocm:rocm_headers",
    ],
    alwayslink = True,
)

xla_test(
    name = "rocm_executor_test",
    srcs = ["rocm_executor_test.cc"],
    backends = AMD_GPU_DEFAULT_BACKENDS,
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":rocm_executor",
        ":rocm_platform_id",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:kernel",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor:memory_allocation",
        "//xla/stream_executor:memory_allocator",
        "//xla/stream_executor:memory_space",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/gpu:gpu_test_kernels",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",  # build_cleaner: keep
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "rocm_kernel",
    srcs = ["rocm_kernel.cc"],
    hdrs = ["rocm_kernel.h"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":rocm_status",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:kernel",
        "//xla/stream_executor:kernel_metadata",
        "//xla/stream_executor:launch_dim",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:logging",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@local_config_rocm//rocm:hip",  # buildcleaner: keep
        "@local_config_rocm//rocm:rocm_headers",
    ],
)

xla_test(
    name = "rocm_kernel_test",
    srcs = ["rocm_kernel_test.cc"],
    backends = AMD_GPU_DEFAULT_BACKENDS,
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":rocm_platform_id",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:kernel",
        "//xla/stream_executor:kernel_args",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor:launch_dim",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/gpu:gpu_test_kernels",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/status:status_matchers",  # build_cleaner: keep
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "rocm_platform",
    srcs = ["rocm_platform.cc"],
    hdrs = ["rocm_platform.h"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":rocm_diagnostics",
        ":rocm_executor",
        ":rocm_platform_id",
        ":rocm_runtime_abi_version",
        ":rocm_status",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:executor_cache",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/abi:runtime_abi_version",
        "//xla/stream_executor/platform:initialize",
        "//xla/tsl/platform:errors",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@local_config_rocm//rocm:hip",  # buildcleaner: keep
        "@local_config_rocm//rocm:rocm_headers",
    ],
    alwayslink = True,  # Registers itself with the PlatformManager.
)

xla_test(
    name = "rocm_platform_test",
    srcs = ["rocm_platform_test.cc"],
    backends = AMD_GPU_DEFAULT_BACKENDS,
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":rocm_platform",  # buildcleaner: keep
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream_executor_h",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",  # buildcleaner: keep
    ],
)

cc_library(
    name = "rocm_runtime_abi_version",
    srcs = ["rocm_runtime_abi_version.cc"],
    hdrs = ["rocm_runtime_abi_version.h"],
    deps = [
        ":rocm_platform_id",
        "//xla/stream_executor:platform_id",
        "//xla/stream_executor/abi:executable_abi_version",
        "//xla/stream_executor/abi:executable_abi_version_proto_cc",
        "//xla/stream_executor/abi:runtime_abi_version",
        "//xla/stream_executor/abi:runtime_abi_version_proto_cc",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

xla_cc_test(
    name = "rocm_runtime_abi_version_test",
    srcs = ["rocm_runtime_abi_version_test.cc"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":rocm_runtime_abi_version",
        "//xla/stream_executor/abi:executable_abi_version",
        "//xla/stream_executor/abi:executable_abi_version_proto_cc",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "rocm_platform_id",
    srcs = ["rocm_platform_id.cc"],
    hdrs = ["rocm_platform_id.h"],
    deps = ["//xla/stream_executor:platform_id"],
)

# The SMI library XLA queries devices with. RCCL links librocm_smi64 below
# ROCm 7.13 and libamd_smi from 7.13 on, and XLA follows the same boundary so
# that only one SMI library is ever present in the process: libamd_smi embeds a
# copy of rocm_smi and the two export hundreds of identical amd::smi:: and
# rsmi_ symbols, so loading both lets the dynamic loader interpose ABI
# incompatible definitions.
# See RCCL change: https://github.com/ROCm/rocm-systems/commit/244047310e
_USE_AMD_SMI = rocm_version_number() >= 71300

alias(
    name = "smi",
    actual = "@local_config_rocm//rocm:amdsmi" if _USE_AMD_SMI else "@local_config_rocm//rocm:rocm_smi",
)

# Backend implementing the SMI queries declared in smi_util.h. Exactly one
# is compiled in, matching the library :smi resolves to.
_SMI_BACKEND_SRCS = ["smi_util_amd_smi.cc"] if _USE_AMD_SMI else ["smi_util_rocm_smi.cc"]

# Keeps the label of the backend not compiled in resolvable, for tools that
# query changed files, such as build_tools/ci/run_clang_tidy.sh.
exports_files(
    [
        "smi_util_amd_smi.cc",
        "smi_util_rocm_smi.cc",
    ],
    visibility = ["//visibility:private"],
)

cc_library(
    name = "smi_util",
    srcs = ["smi_util.cc"] + _SMI_BACKEND_SRCS,
    hdrs = ["smi_util.h"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":smi",
        "//xla/tsl/platform:logging",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/synchronization",
        "@local_config_rocm//rocm:rocm_headers",
    ],
)

cc_library(
    name = "rocm_pcie_bandwidth",
    srcs = ["rocm_pcie_bandwidth.cc"],
    hdrs = ["rocm_pcie_bandwidth.h"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":smi_util",
        "//xla/tsl/platform:logging",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
    ],
)

cc_library(
    name = "rocm_memory_bandwidth",
    srcs = ["rocm_memory_bandwidth.cc"],
    hdrs = ["rocm_memory_bandwidth.h"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":rocm_compute_capability",
        ":smi_util",
        "//xla/tsl/platform:logging",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
    ],
)

cc_library(
    name = "rocm_xgmi_topology",
    srcs = ["rocm_xgmi_topology.cc"],
    hdrs = ["rocm_xgmi_topology.h"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":smi_util",
        "//xla/tsl/platform:logging",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
    ],
)

xla_cc_test(
    name = "rocm_xgmi_topology_test",
    srcs = ["rocm_xgmi_topology_test.cc"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":rocm_xgmi_topology",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "rocblas_if_static",
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = if_static([
        "@local_config_rocm//rocm:rocblas",
    ]),
)

cc_library(
    name = "rocblas_plugin",
    srcs = ["rocm_blas.cc"],
    hdrs = ["rocm_blas.h"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":hipblas_lt_header",
        ":rocblas_if_static",  # buildcleaner: keep
        ":rocm_blas_helper",
        ":rocm_complex_converters",
        ":rocm_executor",
        ":rocm_platform_id",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:blas",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:engine_options",
        "//xla/stream_executor:event_based_timer",
        "//xla/stream_executor:plugin_registry",
        "//xla/stream_executor:scratch_allocator",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/gpu:gpu_blas_lt",
        "//xla/stream_executor/gpu:gpu_helpers_header",
        "//xla/stream_executor/platform:initialize",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:logging",
        "//xla/tsl/platform:macros",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/util:determinism",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@eigen_archive//:eigen3",
        "@local_config_rocm//rocm:rocm_headers",
    ],
    alwayslink = True,
)

cc_library(
    name = "hipfft_if_static",
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = if_static([
        "@local_config_rocm//rocm:hipfft",
    ]),
)

cc_library(
    name = "hipfft_plugin",
    srcs = ["rocm_fft.cc"],
    hdrs = ["rocm_fft.h"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":hipfft_if_static",  # buildcleaner: keep
        ":rocm_complex_converters",
        ":rocm_platform_id",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:fft",
        "//xla/stream_executor:plugin_registry",
        "//xla/stream_executor:scratch_allocator",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/gpu:gpu_helpers_header",
        "//xla/stream_executor/platform:initialize",
        "//xla/tsl/platform:logging",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@local_config_rocm//rocm:rocm_headers",
    ],
    alwayslink = True,
)

cc_library(
    name = "miopen_if_static",
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = if_static([
        "@local_config_rocm//rocm:miopen",
    ]),
)

cc_library(
    name = "miopen_plugin",
    srcs = ["rocm_dnn.cc"],
    hdrs = ["rocm_dnn.h"],
    copts = [
        # STREAM_EXECUTOR_CUDNN_WRAP would fail on Clang with the default
        # setting of template depth 256
        "-ftemplate-depth-512",
    ],
    local_defines = [
        "MIOPEN_BETA_API=1",
    ],
    tags = [
        "gpu",
        "rocm-only",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":miopen_if_static",  # build_cleaner: keep
        ":rocm_executor",
        ":rocm_platform_id",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:device_address_allocator",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:dnn",
        "//xla/stream_executor:engine_options",
        "//xla/stream_executor:event_based_timer",
        "//xla/stream_executor:plugin_registry",
        "//xla/stream_executor:scratch_allocator",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/platform:initialize",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:logging",
        "//xla/tsl/platform:macros",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/protobuf:dnn_proto_cc",
        "//xla/tsl/util:determinism",
        "//xla/tsl/util:determinism_for_kernels",
        "//xla/tsl/util:env_var",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@eigen_archive//:eigen3",
        "@local_config_rocm//rocm:rocm_headers",
        "@tsl//tsl/platform:hash",
    ],
    alwayslink = True,
)

cc_library(
    name = "hipsolver_wrapper",
    hdrs = ["hipsolver_wrapper.h"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = if_static([
        "@local_config_rocm//rocm:hipsolver",
    ]) + [
        ":rocm_executor",
        "@local_config_rocm//rocm:rocm_headers",
    ],
    alwayslink = True,
)

cc_library(
    name = "hipsparse_wrapper",
    srcs = ["hipsparse_wrapper.h"],
    hdrs = ["hipsparse_wrapper.h"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = if_static([
        "@local_config_rocm//rocm:hipsparse",
    ]) + [
        ":rocm_executor",
        "@local_config_rocm//rocm:rocm_headers",
    ],
    alwayslink = True,
)

cc_library(
    name = "rocblas_wrapper",
    hdrs = ["rocblas_wrapper.h"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":rocblas_if_static",  # buildcleaner: keep
        ":rocm_executor",
        "//xla/tsl/util:determinism_for_kernels",
        "@local_config_rocm//rocm:rocm_headers",
    ],
    alwayslink = True,
)

cc_library(
    name = "rocsolver_wrapper",
    srcs = ["rocsolver_wrapper.h"],
    hdrs = ["rocsolver_wrapper.h"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = if_static([
        "@local_config_rocm//rocm:rocsolver",
    ]) + [
        ":rocm_executor",
        "@local_config_rocm//rocm:rocm_headers",
    ],
    alwayslink = True,
)

cc_library(
    name = "hipblaslt_if_static",
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = if_static([
        "@local_config_rocm//rocm:hipblaslt",
    ]),
)

cc_library(
    name = "amdhipblaslt_plugin",
    srcs = ["hip_blas_lt.cc"],
    hdrs = [
        "hip_blas_lt.h",
        "hip_blas_utils.h",
    ],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":hip_blas_lt_helper",
        ":hip_blas_utils",
        ":hipblas_lt_header",
        ":hipblaslt_if_static",  # buildcleaner: keep
        ":rocblas_plugin",
        ":rocm_executor",
        "//xla:shape_util",
        "//xla:status_macros",
        "//xla:types",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:blas",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:event_based_timer",
        "//xla/stream_executor:memory_allocation",
        "//xla/stream_executor:scratch_allocator",
        "//xla/stream_executor:stream",
        "//xla/stream_executor/gpu:gpu_blas_lt",
        "//xla/stream_executor/gpu:gpu_helpers_header",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/util:env_var",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@local_config_rocm//rocm:hipblaslt",  # buildcleaner: keep
        "@local_config_rocm//rocm:rocm_headers",
    ],
    alwayslink = True,
)

xla_test(
    name = "rocm_blas_lt_test",
    srcs = ["rocm_blas_lt_test.cc"],
    backends = AMD_GPU_DEFAULT_BACKENDS,
    tags = ["rocm-only"],
    deps = [
        ":amdhipblaslt_plugin",  # buildcleaner: keep
        ":rocblas_plugin",  # buildcleaner: keep
        ":rocm_platform",  # buildcleaner: keep
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla/stream_executor:blas",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:device_address_handle",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/gpu:gpu_blas_lt",
        "//xla/tsl/platform:env",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest_main",  # buildcleaner: keep
    ],
)

cc_library(
    name = "hipblas_lt_header",
    hdrs = [
        "hip_blas_lt.h",
        "hip_blas_utils.h",
    ],
    tags = [
        "gpu",
        "rocm-only",
    ],
    visibility = ["//visibility:public"],
    deps = [
        "//xla:types",
        "//xla/stream_executor:blas",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:stream",
        "//xla/stream_executor/gpu:gpu_blas_lt",
        "//xla/tsl/platform:errors",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/synchronization",
        "@local_config_rocm//rocm:rocm_headers",
    ],
)

cc_library(
    name = "hip_blas_utils",
    srcs = ["hip_blas_utils.cc"],
    hdrs = ["hip_blas_utils.h"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":hipblas_lt_header",
        ":rocblas_plugin",
        "//xla/stream_executor:blas",
        "//xla/tsl/platform:errors",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@local_config_rocm//rocm:rocm_headers",
    ],
    alwayslink = 1,
)

cc_library(
    name = "roctracer_wrapper",
    srcs = ["roctracer_wrapper.h"],
    hdrs = ["roctracer_wrapper.h"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        "@local_config_rocm//rocm:rocm_headers",
        "@local_config_rocm//rocm:rocprofiler_sdk",  # buildcleaner: keep
    ],
    alwayslink = True,
)

rocm_library(
    name = "rocm_blas_helper",
    srcs = ["rocm_blas_helper.cu.cc"],
    hdrs = ["rocm_blas_helper.h"],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        "@local_config_rocm//rocm:rocm_headers",
    ],
)

rocm_library(
    name = "hip_blas_lt_helper",
    srcs = ["hip_blas_lt_helper.cu.cc"],
    hdrs = ["hip_blas_lt_helper.h"],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        "//xla/stream_executor:device_address",
        "//xla/stream_executor/gpu:gpu_blas_lt",
        "@com_google_absl//absl/log",
        "@local_config_rocm//rocm:rocm_headers",
    ],
)

cc_library(
    name = "rocm_complex_converters",
    hdrs = ["rocm_complex_converters.h"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        "@com_google_absl//absl/log:check",
        "@local_config_rocm//rocm:rocm_headers",
    ],
)

cc_library(
    name = "all_runtime",
    tags = [
        "gpu",
        "rocm-only",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":all_reduce_kernel_rocm",
        ":amdhipblaslt_plugin",
        ":buffer_comparator_kernel_rocm",
        ":buffer_debug_float_check_kernel_rocm",
        ":buffer_debug_xor_checksum_kernel_rocm",
        ":collective_signal_rocm",
        ":cub_scan_kernel_rocm",
        ":cub_sort_kernel_rocm",
        ":hipfft_plugin",
        ":make_batch_pointers_kernel_rocm",
        ":miopen_plugin",
        ":multi_gpu_barrier_kernel_rocm",
        ":ragged_all_to_all_kernel_rocm",
        ":redzone_allocator_kernel_rocm",
        ":repeat_buffer_kernel_rocm",
        ":rocblas_plugin",
        ":rocm_platform",
        ":topk_kernel_rocm",
    ],
    alwayslink = 1,
)

cc_library(
    name = "stream_executor_rocm",
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        "@local_config_rocm//rocm:rocm_rpath",
    ] + if_static(
        [":all_runtime"],
    ),
)

cc_library(
    name = "rocm_version_parser",
    srcs = ["rocm_version_parser.cc"],
    hdrs = ["rocm_version_parser.h"],
    deps = [
        "//xla/stream_executor:semantic_version",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
    ],
)

xla_cc_test(
    name = "rocm_version_parser_test",
    srcs = ["rocm_version_parser_test.cc"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":rocm_version_parser",
        "//xla/stream_executor:semantic_version",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
        "@local_config_rocm//rocm:rocm_headers",
    ],
)

cc_library(
    name = "rocm_diagnostics",
    srcs = ["rocm_diagnostics.cc"],
    hdrs = ["rocm_diagnostics.h"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":rocm_status",
        ":rocm_version_parser",
        "//xla/stream_executor:semantic_version",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status:statusor",
        "@local_config_rocm//rocm:hip",  # buildcleaner: keep
        "@local_config_rocm//rocm:rocm_headers",
        "@tsl//tsl/platform:platform_port",
    ],
)

xla_test(
    name = "rocm_diagnostics_test",
    srcs = ["rocm_diagnostics_test.cc"],
    backends = AMD_GPU_DEFAULT_BACKENDS,
    tags = ["rocm-only"],
    deps = [
        ":rocm_diagnostics",
        ":rocm_platform",  # buildcleaner: keep
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "@com_google_absl//absl/debugging:leak_check",
        "@com_google_googletest//:gtest_main",  # buildcleaner: keep
    ],
)

cc_library(
    name = "rocm_stream",
    srcs = ["rocm_stream.cc"],
    hdrs = ["rocm_stream.h"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":rocm_event",
        ":rocm_kernel",
        ":rocm_status",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:event",
        "//xla/stream_executor:event_based_timer",
        "//xla/stream_executor:kernel",
        "//xla/stream_executor:launch_dim",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_common",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@local_config_rocm//rocm:hip",  # buildcleaner: keep
        "@local_config_rocm//rocm:rocm_headers",
    ],
)

xla_test(
    name = "rocm_stream_test",
    srcs = ["rocm_stream_test.cc"],
    backends = AMD_GPU_DEFAULT_BACKENDS,
    tags = ["rocm-only"],
    deps = [
        ":rocm_compute_capability",
        ":rocm_event",
        ":rocm_executor",
        ":rocm_platform_id",
        ":rocm_stream",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:kernel",
        "//xla/stream_executor:launch_dim",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor/gpu:gpu_test_kernels",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",  # build_cleaner: keep
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

rocm_library(
    name = "delay_kernel_rocm",
    srcs = ["delay_kernel_rocm.cu.cc"],
    hdrs = ["delay_kernel.h"],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    visibility = internal_visibility([
        "//xla/stream_executor:__subpackages__",
    ]),
    deps = [
        ":rocm_status",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:generic_memory_allocation",
        "//xla/stream_executor:launch_dim",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor:typed_kernel_factory",
        "//xla/stream_executor/gpu:gpu_semaphore",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@local_config_rocm//rocm:hip",  # buildcleaner: keep
        "@local_config_rocm//rocm:rocm_headers",
    ],
)

xla_test(
    name = "delay_kernel_test",
    srcs = ["delay_kernel_test.cc"],
    backends = AMD_GPU_DEFAULT_BACKENDS,
    tags = ["rocm-only"],
    deps = [
        ":delay_kernel_rocm",  # buildcleaner: keep
        ":rocm_event",
        ":rocm_executor",
        ":rocm_platform_id",
        "//xla/stream_executor:event",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/gpu:gpu_semaphore",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "rocm_timer",
    srcs = ["rocm_timer.cc"],
    hdrs = ["rocm_timer.h"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":delay_kernel_rocm",
        ":rocm_event",
        ":rocm_status",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:event_based_timer",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/gpu:gpu_semaphore",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/time",
        "@local_config_rocm//rocm:hip",  # buildcleaner: keep
        "@local_config_rocm//rocm:rocm_headers",
    ],
)

xla_test(
    name = "rocm_timer_test",
    srcs = ["rocm_timer_test.cc"],
    backends = AMD_GPU_DEFAULT_BACKENDS,
    tags = ["rocm-only"],
    deps = [
        ":rocm_executor",
        ":rocm_platform_id",
        ":rocm_timer",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:kernel",
        "//xla/stream_executor:launch_dim",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream",
        "//xla/stream_executor/gpu:gpu_test_kernels",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",  # build_cleaner: keep
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "rocm_status",
    srcs = ["rocm_status.cc"],
    hdrs = ["rocm_status.h"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@local_config_rocm//rocm:rocm_headers",
    ],
)

xla_cc_test(
    name = "rocm_status_test",
    srcs = ["rocm_status_test.cc"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":rocm_status",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
        "@local_config_rocm//rocm:rocm_headers",
    ],
)

cc_library(
    name = "rocm_command_buffer",
    srcs = [
        "rocm_command_buffer.cc",
    ],
    hdrs = ["rocm_command_buffer.h"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":rocm_kernel",
        ":rocm_status",
        "//xla/stream_executor:bit_pattern",
        "//xla/stream_executor:command_buffer",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:kernel",
        "//xla/stream_executor:kernel_args",
        "//xla/stream_executor:launch_dim",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/gpu:gpu_command_buffer",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@local_config_rocm//rocm:hip",  # buildcleaner: keep
        "@local_config_rocm//rocm:rocm_headers",
        "@tsl//tsl/platform:casts",
    ],
)

rocm_library(
    name = "buffer_comparator_kernel_rocm",
    srcs = [
        "buffer_comparator_kernel_rocm.cu.cc",
        "//xla/stream_executor/gpu:buffer_comparator_kernel_lib.cu.h",
    ],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":rocm_platform_id",
        "//xla:shape_util",
        "//xla:types",
        "//xla:xla_data_proto_cc",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor:platform",
        "//xla/stream_executor/gpu:buffer_comparator_kernel",
        "//xla/stream_executor/gpu:gpu_kernel_registry",
        "//xla/stream_executor/platform:initialize",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@local_config_rocm//rocm:rocm_headers",  # buildcleaner: keep (hip headers needed by hipcc in OSS ROCm builds)
    ],
    alwayslink = 1,
)

rocm_library(
    name = "make_batch_pointers_kernel_rocm",
    srcs = ["make_batch_pointers_kernel_rocm.cu.cc"],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":rocm_platform_id",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor/gpu:gpu_kernel_registry",
        "//xla/stream_executor/gpu:make_batch_pointers_kernel",
        "@com_google_absl//absl/base",
        "@local_config_rocm//rocm:rocm_headers",  # buildcleaner: keep (hip headers needed by hipcc in OSS ROCm builds)
    ],
    alwayslink = 1,
)

rocm_library(
    name = "ragged_all_to_all_kernel_rocm",
    srcs = [
        "ragged_all_to_all_kernel_rocm.cc",
        "//xla/stream_executor/gpu:ragged_all_to_all_kernel_lib.cu.h",
    ],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":rocm_platform_id",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor/gpu:gpu_kernel_registry",
        "//xla/stream_executor/gpu:ragged_all_to_all_kernel",
        "@com_google_absl//absl/base",
        "@local_config_rocm//rocm:rocm_headers",  # buildcleaner: keep (hip headers needed by hipcc in OSS ROCm builds)
    ],
    alwayslink = 1,
)

# CUB sort kernel header
cc_library(
    name = "cub_sort_kernel_rocm_header",
    hdrs = ["cub_sort_kernel_rocm.h"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        "@local_config_rocm//rocm:rocm_headers",
    ],
)

# CUB sort kernel implementation (hipCUB/rocPRIM) - compiled with hipcc
[rocm_library(
    name = "cub_sort_kernel_rocm_type_{}".format(typename),
    srcs = ["cub_sort_kernel_rocm_impl.cu.cc"],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    local_defines = ["CUB_TYPE_" + typename.upper()],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":cub_sort_kernel_rocm_header",
        "@local_config_rocm//rocm:rocm_headers",
        "@local_config_rocm//rocm:rocprim",
    ],
    alwayslink = 1,
) for typename in get_cub_sort_kernel_types()]

# CUB sort kernel FFI registration - compiled with regular C++ compiler
cc_library(
    name = "cub_sort_kernel_rocm",
    srcs = ["cub_sort_kernel_rocm.cc"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":cub_sort_kernel_rocm_header",
        ":rocm_status",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla/backends/gpu/ffi",
        "//xla/backends/gpu/libraries/cub:cub_support_utils",
        "//xla/ffi",
        "//xla/ffi:ffi_api",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@local_config_rocm//rocm:rocm_headers",
    ] + [
        ":cub_sort_kernel_rocm_type_{}".format(typename)
        for typename in get_cub_sort_kernel_types()
    ],
    alwayslink = 1,
)

xla_test(
    name = "cub_sort_kernel_rocm_test",
    srcs = ["cub_sort_kernel_rocm_test.cc"],
    backends = AMD_GPU_DEFAULT_BACKENDS,
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = ["rocm-only"],
    deps = [
        ":cub_sort_kernel_rocm",
        ":cub_sort_kernel_rocm_header",
        ":rocm_status",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
        "@local_config_rocm//rocm:rocm_headers",
    ],
)

# CUB scan kernel implementation (hipCUB/rocPRIM) - compiled with hipcc
rocm_library(
    name = "cub_scan_kernel_rocm_impl",
    srcs = [
        "cub_scan_kernel_rocm.h",
        "cub_scan_kernel_rocm_impl.cu.cc",
    ],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":rocm_status",
        "//xla:xla_data_proto_cc",
        "//xla/tsl/platform:errors",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@local_config_rocm//rocm:rocm_headers",
    ],
)

# CUB scan kernel FFI registration - compiled with regular C++ compiler
cc_library(
    name = "cub_scan_kernel_rocm",
    srcs = ["cub_scan_kernel_rocm.cc"],
    hdrs = ["cub_scan_kernel_rocm.h"],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":cub_scan_kernel_rocm_impl",
        "//xla:xla_data_proto_cc",
        "//xla/backends/gpu/ffi",
        "//xla/backends/gpu/libraries/cub:cub_support_utils",
        "//xla/ffi",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@local_config_rocm//rocm:rocm_headers",
    ],
    alwayslink = 1,
)

xla_test(
    name = "cub_scan_kernel_rocm_test",
    srcs = ["cub_scan_kernel_rocm_test.cc"],
    backends = AMD_GPU_DEFAULT_BACKENDS,
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = ["rocm-only"],
    deps = [
        ":cub_scan_kernel_rocm",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/tsl/lib/core:status_test_util",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",  # build_cleaner: keep
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
        "@local_config_rocm//rocm:rocm_headers",
    ],
)

rocm_library(
    name = "topk_kernel_rocm",
    srcs = [
        "topk_kernel_rocm_bfloat16.cu.cc",
        "topk_kernel_rocm_common.cu.h",
        "topk_kernel_rocm_float.cu.cc",
    ],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":rocm_platform_id",
        "//xla:types",
        "//xla/stream_executor:kernel_symbol_registry",
        "//xla/stream_executor/gpu:gpu_kernel_registry",
        "//xla/stream_executor/gpu:topk_kernel",
        "//xla/tsl/lib/math:math_util",
        "@com_google_absl//absl/base",
        "@local_config_rocm//rocm:rocm_headers",  # buildcleaner: keep (hip headers needed by hipcc in OSS ROCm builds)
    ],
    alwayslink = 1,
)

rocm_library(
    name = "repeat_buffer_kernel_rocm",
    srcs = [
        "repeat_buffer_kernel_rocm.cc",
        "//xla/stream_executor/gpu:repeat_buffer_kernel.cu.h",
    ],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":rocm_platform_id",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor/gpu:gpu_kernel_registry",
        "//xla/stream_executor/gpu:repeat_buffer_kernel",
        "@local_config_rocm//rocm:rocm_headers",  # buildcleaner: keep (hip headers needed by hipcc in OSS ROCm builds)
    ],
    alwayslink = 1,
)

rocm_library(
    name = "redzone_allocator_kernel_rocm",
    srcs = [
        "redzone_allocator_kernel_rocm.cu.cc",
        "//xla/stream_executor/gpu:redzone_allocator_kernel_lib.cu.h",
    ],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":rocm_platform_id",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor/gpu:gpu_kernel_registry",
        "//xla/stream_executor/gpu:redzone_allocator_kernel",
        "@local_config_rocm//rocm:rocm_headers",  # buildcleaner: keep (hip headers needed by hipcc in OSS ROCm builds)
    ],
    alwayslink = 1,
)

rocm_library(
    name = "gpu_test_kernels_rocm",
    testonly = 1,
    srcs = [
        "gpu_test_kernels_rocm.cu.cc",
        "//xla/stream_executor/gpu:gpu_test_kernels_lib.cu.h",
    ],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    linkstatic = True,
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":rocm_platform_id",
        "//xla/stream_executor:kernel_args_packing_spec",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor/gpu:gpu_kernel_registry",
        "//xla/stream_executor/gpu:gpu_test_kernel_traits",
        "@local_config_rocm//rocm:rocm_headers",  # buildcleaner: keep (hip headers needed by hipcc in OSS ROCm builds)
    ],
    alwayslink = 1,
)

rocm_library(
    name = "collective_signal_rocm",
    hdrs = [
        "collective_signal_rocm.cu.h",
        "//xla/stream_executor/gpu:collective_signal.cu.h",
        "@local_config_rocm//rocm:rocm_headers",
    ],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    alwayslink = 1,
)

rocm_library(
    name = "multi_gpu_barrier_kernel_rocm",
    srcs = [
        "multi_gpu_barrier_kernel_rocm.cu.cc",
        "//xla/stream_executor/gpu:multi_gpu_barrier_kernel.cu.h",
    ],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "gpu",
        "nofixdeps",
        "rocm-only",
    ],
    deps = [
        ":collective_signal_rocm",
        ":rocm_platform_id",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor/gpu:gpu_kernel_registry",
        "//xla/stream_executor/gpu:multi_gpu_barrier_kernel",
        "@com_google_absl//absl/base",
        "@local_config_rocm//rocm:rocm_headers",
    ],
    alwayslink = 1,
)

rocm_library(
    name = "all_reduce_kernel_rocm",
    srcs = [
        "all_reduce_kernel_rocm.cc",
        "//xla/stream_executor/gpu:all_reduce_kernel_lib.cu.h",
    ],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":collective_signal_rocm",
        ":rocm_platform_id",
        "//xla:types",
        "//xla/service:collective_ops_utils",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor/gpu:all_reduce_kernel",
        "//xla/stream_executor/gpu:gpu_kernel_registry",
        "@com_google_absl//absl/base",
        "@local_config_rocm//rocm:rocm_headers",
    ],
    alwayslink = 1,
)

xla_cc_test(
    name = "rocm_vmm_exportable_handles_test",
    srcs = ["rocm_vmm_exportable_handles_test.cc"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":amdhipblaslt_plugin",
        ":rocm_device_address_vmm_allocator",
        ":rocm_platform",
        ":rocm_raw_memory_allocation",
        ":rocm_status",
        ":rocm_vmm_allocator",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:device_address_allocator",
        "//xla/stream_executor:device_address_vmm_allocator",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:memory_allocation",
        "//xla/stream_executor:memory_space",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
        "@local_config_rocm//rocm:hip",  # buildcleaner: keep
        "@local_config_rocm//rocm:rocm_headers",
    ],
)

cc_library(
    name = "rocm_raw_memory_allocation",
    srcs = ["rocm_raw_memory_allocation.cc"],
    hdrs = ["rocm_raw_memory_allocation.h"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":rocm_status",
        ":rocm_vmm_allocator",
        "//xla:util",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:memory_allocation",
        "//xla/stream_executor:stream_executor_h",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@local_config_rocm//rocm:hip",  # buildcleaner: keep
        "@local_config_rocm//rocm:rocm_headers",
    ],
)

xla_test(
    name = "rocm_raw_memory_allocation_test",
    srcs = ["rocm_raw_memory_allocation_test.cc"],
    backends = AMD_GPU_DEFAULT_BACKENDS,
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":rocm_platform",
        ":rocm_raw_memory_allocation",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream_executor_h",
        "//xla/tsl/lib/core:status_test_util",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/status:status_matchers",  # build_cleaner: keep
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "rocm_memory_reservation",
    srcs = ["rocm_memory_reservation.cc"],
    hdrs = ["rocm_memory_reservation.h"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":rocm_raw_memory_allocation",
        ":rocm_status",
        ":rocm_vmm_allocator",
        "//xla:util",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:memory_allocation",
        "//xla/stream_executor:memory_reservation",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:stream_executor_h",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@local_config_rocm//rocm:hip",  # buildcleaner: keep
        "@local_config_rocm//rocm:rocm_headers",
    ],
)

xla_test(
    name = "rocm_memory_reservation_test",
    srcs = ["rocm_memory_reservation_test.cc"],
    backends = AMD_GPU_DEFAULT_BACKENDS,
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":amdhipblaslt_plugin",
        ":rocm_memory_reservation",
        ":rocm_platform",
        ":rocm_raw_memory_allocation",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:memory_allocation",
        "//xla/stream_executor:memory_reservation",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/tsl/lib/core:status_test_util",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",  # build_cleaner: keep
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "rocm_vmm_allocator",
    srcs = ["rocm_vmm_allocator.cc"],
    hdrs = ["rocm_vmm_allocator.h"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":rocm_status",
        "//xla:util",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:memory_allocation",
        "//xla/stream_executor:memory_allocator",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor:stream_executor_h",
        "//xla/tsl/util:env_var",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@local_config_rocm//rocm:hip",  # buildcleaner: keep
        "@local_config_rocm//rocm:rocm_headers",
    ],
)

cc_library(
    name = "rocm_device_address_vmm_allocator",
    srcs = ["rocm_device_address_vmm_allocator.cc"],
    hdrs = ["rocm_device_address_vmm_allocator.h"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":rocm_memory_reservation",
        ":rocm_raw_memory_allocation",
        ":rocm_status",
        ":rocm_vmm_allocator",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:device_address_allocator",
        "//xla/stream_executor:device_address_vmm_allocator",
        "//xla/stream_executor:memory_allocation",
        "//xla/stream_executor:memory_reservation",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/types:span",
        "@local_config_rocm//rocm:hip",  # buildcleaner: keep
        "@local_config_rocm//rocm:rocm_headers",
    ],
)

xla_cc_test(
    name = "rocm_vmm_allocator_test",
    srcs = ["rocm_vmm_allocator_test.cc"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":rocm_platform",
        ":rocm_vmm_allocator",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:memory_allocation",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/tsl/platform:env",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_cc_test(
    name = "rocm_device_address_vmm_allocator_test",
    srcs = ["rocm_device_address_vmm_allocator_test.cc"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":amdhipblaslt_plugin",
        ":rocm_device_address_vmm_allocator",
        ":rocm_platform",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:device_address_vmm_allocator",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",  # build_cleaner: keep
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

rocm_library(
    name = "buffer_debug_float_check_kernel_rocm",
    srcs = [
        "buffer_debug_float_check_kernel_rocm.cu.cc",
        "//xla/stream_executor/gpu:buffer_debug_float_check_kernel_lib.cu.h.inc",
    ],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":rocm_platform",
        ":rocm_platform_id",
        "//xla:util",
        "//xla/backends/gpu/runtime:buffer_debug_log_structs",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor/gpu:buffer_debug_float_check_kernel",
        "//xla/stream_executor/gpu:gpu_kernel_registry",
        "@com_google_absl//absl/base",
        "@local_config_rocm//rocm:rocm_headers",
    ],
    alwayslink = True,
)

rocm_library(
    name = "buffer_debug_xor_checksum_kernel_rocm",
    srcs = [
        "buffer_debug_xor_checksum_kernel_rocm.cu.cc",
        "//xla/stream_executor/gpu:buffer_debug_xor_checksum_kernel_lib.cu.h.inc",
    ],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":rocm_platform",
        ":rocm_platform_id",
        "//xla/backends/gpu/runtime:buffer_debug_log_structs",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor/gpu:buffer_debug_xor_checksum_kernel",
        "//xla/stream_executor/gpu:gpu_kernel_registry",
        "@com_google_absl//absl/base",
        "@local_config_rocm//rocm:rocm_headers",
    ],
    alwayslink = True,
)
