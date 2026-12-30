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

# Description:
#   SYCL-platform specific StreamExecutor support code.

load(
    "@local_config_sycl//sycl:build_defs.bzl",
    "if_sycl_is_configured",
    "sycl_library",
)
load("//xla:xla.default.bzl", "xla_cc_test")
load(
    "//xla/stream_executor:build_defs.bzl",
    "stream_executor_friends",
)
load("//xla/tests:build_defs.bzl", "INTEL_GPU_DEFAULT_BACKENDS", "xla_test")
load("//xla/tsl:tsl.bzl", "if_oss", "internal_visibility", "tsl_copts")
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

cc_library(
    name = "sycl_platform_id",
    srcs = ["sycl_platform_id.cc"],
    hdrs = ["sycl_platform_id.h"],
    deps = ["//xla/stream_executor:platform_id"],
)

sycl_library(
    name = "sycl_platform",
    srcs = ["sycl_platform.cc"],
    hdrs = ["sycl_platform.h"],
    tags = [
        "gpu",
        "oneapi-only",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":sycl_executor",
        ":sycl_platform_id",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:executor_cache",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/platform:initialize",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
    ],
    alwayslink = True,  # Registers itself with the PlatformManager.
)

xla_test(
    name = "sycl_platform_test",
    srcs = ["sycl_platform_test.cc"],
    backends = INTEL_GPU_DEFAULT_BACKENDS,
    tags = [
        "gpu",
        "oneapi-only",
    ],
    deps = [
        ":sycl_platform",
        ":sycl_platform_id",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "all_runtime",
    copts = tsl_copts(),
    visibility = ["//visibility:public"],
    deps = if_sycl_is_configured([
        ":cub_sort_kernel_sycl",
        ":make_batch_pointers_kernel_sycl",
        ":sycl_platform",
        ":sycl_blas_lt_plugin",
        ":sycl_dnn",
        ":sycl_fft",
    ]),
    alwayslink = 1,
)

cc_library(
    name = "sycl_rpath",
    linkopts = if_oss(["-Wl,-rpath,../local_config_sycl/sycl/sycl/lib"]),
)

cc_library(
    name = "stream_executor_sycl",
    tags = [
        "gpu",
        "oneapi-only",
    ],
    deps = [
        ":sycl_rpath",
    ] + if_static([":all_runtime"]),
)

cc_library(
    name = "sycl_status",
    srcs = ["sycl_status.cc"],
    hdrs = ["sycl_status.h"],
    deps = [
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

tf_proto_library(
    name = "oneapi_compute_capability_proto",
    srcs = ["oneapi_compute_capability.proto"],
    make_default_target_header_only = True,
)

cc_library(
    name = "oneapi_compute_capability",
    srcs = ["oneapi_compute_capability.cc"],
    hdrs = ["oneapi_compute_capability.h"],
    deps = [
        ":oneapi_compute_capability_proto_cc",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

xla_test(
    name = "oneapi_compute_capability_test",
    srcs = ["oneapi_compute_capability_test.cc"],
    backends = INTEL_GPU_DEFAULT_BACKENDS,
    tags = [
        "gpu",
        "oneapi-only",
    ],
    deps = [
        ":oneapi_compute_capability",
        ":oneapi_compute_capability_proto_cc",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_cc_test(
    name = "sycl_status_test",
    srcs = ["sycl_status_test.cc"],
    deps = [
        ":sycl_status",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

sycl_library(
    name = "sycl_stream",
    srcs = ["sycl_stream.cc"],
    hdrs = ["sycl_stream.h"],
    tags = [
        "gpu",
        "oneapi-only",
    ],
    deps = [
        ":sycl_context",
        ":sycl_event",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:event",
        "//xla/stream_executor:event_based_timer",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_common",
        "//xla/tsl/platform:logging",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
    ],
)

xla_test(
    name = "sycl_stream_test",
    srcs = ["sycl_stream_test.cc"],
    backends = INTEL_GPU_DEFAULT_BACKENDS,
    tags = [
        "gpu",
        "oneapi-only",
    ],
    deps = [
        ":sycl_event",
        ":sycl_executor",
        ":sycl_platform_id",
        ":sycl_stream",
        "//xla/backends/gpu/runtime:custom_kernel_thunk",
        "//xla/backends/gpu/runtime:gpu_executable",
        "//xla/backends/gpu/runtime:thunk_executor",
        "//xla/backends/gpu/tests:hlo_pjrt_gpu_test_base",
        "//xla/hlo/parser:hlo_parser",
        "//xla/service:compiler",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:typed_kernel_factory",
        "//xla/tsl/platform:status_matchers",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",  # build_cleaner: keep
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "sycl_solver_context",
    srcs = ["sycl_solver_context.cc"],
    hdrs = ["sycl_solver_context.h"],
    tags = ["gpu"],
    deps = [
        ":sycl_platform_id",
        "//xla:xla_data_proto_cc",
        "//xla/stream_executor:gpu_solver_context",
        "//xla/stream_executor:stream",
        "//xla/stream_executor/platform:platform_object_registry",
        "//xla/tsl/platform:logging",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
    ],
    alwayslink = 1,
)

sycl_library(
    name = "sycl_kernel",
    srcs = ["sycl_kernel.cc"],
    hdrs = ["sycl_kernel.h"],
    tags = [
        "gpu",
        "oneapi-only",
    ],
    deps = [
        "//xla/stream_executor:kernel",
        "//xla/stream_executor:kernel_metadata",
        "//xla/stream_executor:launch_dim",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/tsl/platform:logging",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
    ],
)

sycl_library(
    name = "sycl_executor",
    srcs = ["sycl_executor.cc"],
    hdrs = ["sycl_executor.h"],
    tags = [
        "gpu",
        "oneapi-only",
    ],
    deps = [
        ":sycl_context",
        ":sycl_device_description",
        ":sycl_event",
        ":sycl_gpu_runtime",
        ":sycl_kernel",
        ":sycl_platform_id",
        ":sycl_stream",
        ":sycl_timer",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:device_memory",
        "//xla/stream_executor:dnn",
        "//xla/stream_executor:fft",
        "//xla/stream_executor:generic_memory_allocation",
        "//xla/stream_executor:generic_memory_allocator",
        "//xla/stream_executor:kernel",
        "//xla/stream_executor:kernel_args",
        "//xla/stream_executor:kernel_args_packing_spec",
        "//xla/stream_executor:memory_space",
        "//xla/stream_executor:module_spec",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:plugin_registry",
        "//xla/stream_executor:scratch_allocator",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/gpu:gpu_executor_header",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/base",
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
        "@com_google_absl//absl/synchronization",
    ],
)

xla_test(
    name = "sycl_executor_test",
    srcs = ["sycl_executor_test.cc"],
    backends = INTEL_GPU_DEFAULT_BACKENDS,
    tags = [
        "gpu",
        "oneapi-only",
    ],
    deps = [
        ":sycl_executor",
        ":sycl_platform_id",
        "//xla:debug_options_flags",
        "//xla/backends/gpu:intel_gpu_compiler",
        "//xla/backends/gpu/runtime:custom_kernel_thunk",
        "//xla/backends/gpu/runtime:gpu_executable",
        "//xla/backends/gpu/runtime:thunk_executor",
        "//xla/backends/gpu/tests:hlo_pjrt_gpu_test_base",
        "//xla/hlo/parser:hlo_parser",
        "//xla/service:compiler",
        "//xla/service:executable",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor:platform_manager",
        "//xla/tsl/platform:status_matchers",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/status:status_matchers",  # build_cleaner: keep
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

sycl_library(
    name = "sycl_event",
    srcs = ["sycl_event.cc"],
    hdrs = ["sycl_event.h"],
    tags = [
        "gpu",
        "oneapi-only",
    ],
    deps = [
        "//xla/stream_executor:event",
        "//xla/stream_executor:stream_executor_h",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/status:statusor",
    ],
)

xla_test(
    name = "sycl_event_test",
    srcs = ["sycl_event_test.cc"],
    backends = INTEL_GPU_DEFAULT_BACKENDS,
    tags = [
        "gpu",
        "oneapi-only",
    ],
    deps = [
        ":sycl_event",
        ":sycl_platform_id",
        "//xla/stream_executor:platform_manager",
        "@com_google_googletest//:gtest_main",
    ],
)

sycl_library(
    name = "sycl_timer",
    srcs = ["sycl_timer.cc"],
    hdrs = ["sycl_timer.h"],
    tags = [
        "gpu",
        "oneapi-only",
    ],
    deps = [
        ":sycl_event",
        ":sycl_gpu_runtime",
        "//xla/stream_executor:event_based_timer",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/time",
    ],
)

xla_test(
    name = "sycl_timer_test",
    srcs = ["sycl_timer_test.cc"],
    backends = INTEL_GPU_DEFAULT_BACKENDS,
    tags = [
        "gpu",
        "oneapi-only",
    ],
    deps = [
        ":sycl_executor",
        ":sycl_platform_id",
        ":sycl_timer",
        "//xla/backends/gpu/runtime:custom_kernel_thunk",
        "//xla/backends/gpu/runtime:gpu_executable",
        "//xla/backends/gpu/runtime:thunk_executor",
        "//xla/backends/gpu/tests:hlo_pjrt_gpu_test_base",
        "//xla/hlo/parser:hlo_parser",
        "//xla/service:compiler",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:typed_kernel_factory",
        "@com_google_absl//absl/status:status_matchers",  # build_cleaner: keep
        "@com_google_googletest//:gtest_main",
    ],
)

sycl_library(
    name = "sycl_gpu_runtime",
    srcs = ["sycl_gpu_runtime.cc"],
    hdrs = ["sycl_gpu_runtime.h"],
    tags = [
        "gpu",
        "oneapi-only",
    ],
    deps = [
        ":sycl_status",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
    ],
)

xla_test(
    name = "sycl_gpu_runtime_test",
    srcs = ["sycl_gpu_runtime_test.cc"],
    backends = INTEL_GPU_DEFAULT_BACKENDS,
    tags = [
        "gpu",
        "oneapi-only",
    ],
    deps = [
        ":sycl_gpu_runtime",
        "//xla/tsl/lib/core:status_test_util",
        "//xla/tsl/platform:errors",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",  # build_cleaner: keep
        "@com_google_googletest//:gtest_main",
    ],
)

sycl_library(
    name = "sycl_context",
    srcs = ["sycl_context.cc"],
    hdrs = ["sycl_context.h"],
    tags = [
        "gpu",
        "oneapi-only",
    ],
    deps = [
        ":sycl_gpu_runtime",
        "//xla/stream_executor/gpu:context",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
    ],
)

xla_test(
    name = "sycl_context_test",
    srcs = ["sycl_context_test.cc"],
    backends = INTEL_GPU_DEFAULT_BACKENDS,
    tags = [
        "gpu",
        "oneapi-only",
    ],
    deps = [
        ":sycl_context",
        ":sycl_platform_id",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream_executor_h",
        "@com_google_googletest//:gtest_main",
    ],
)

sycl_library(
    name = "sycl_device_description",
    srcs = ["sycl_device_description.cc"],
    hdrs = ["sycl_device_description.h"],
    tags = [
        "gpu",
        "oneapi-only",
    ],
    deps = [
        ":oneapi_compute_capability",
        ":sycl_dnn",
        ":sycl_gpu_runtime",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:dnn",
        "//xla/stream_executor/gpu:read_numa_node",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@tsl//tsl/platform:numbers",
        "@tsl//tsl/platform:platform_port",
    ],
)

xla_test(
    name = "sycl_device_description_test",
    srcs = ["sycl_device_description_test.cc"],
    backends = INTEL_GPU_DEFAULT_BACKENDS,
    tags = [
        "gpu",
        "oneapi-only",
    ],
    deps = [
        ":sycl_device_description",
        "//xla/stream_executor:device_description",
        "//xla/tsl/platform:logging",
        "@com_google_googletest//:gtest_main",
    ],
)

sycl_library(
    name = "make_batch_pointers_kernel_sycl",
    srcs = ["make_batch_pointers_kernel_sycl.cc"],
    tags = [
        "gpu",
        "oneapi-only",
    ],
    deps = [
        ":sycl_platform_id",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor/gpu:gpu_kernel_registry",
        "//xla/stream_executor/gpu:make_batch_pointers_kernel",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
    alwayslink = 1,
)

sycl_library(
    name = "sycl_blas_lt_plugin",
    srcs = ["sycl_blas_lt.cc"],
    hdrs = ["sycl_blas_lt.h"],
    tags = [
        "gpu",
        "oneapi-only",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":onemkl_blas_h",
        ":onemkl_util_headers",
        ":sycl_matmul_utils",
        ":sycl_platform_id",
        "//xla/backends/gpu/libraries/cublas:gemm_config",
        "//xla/stream_executor:blas",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:plugin_registry",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/gpu:gpu_blas_lt",
        "//xla/stream_executor/gpu:gpu_helpers_header",
        "//xla/stream_executor/platform:initialize",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@local_config_sycl//sycl:sycl_headers",
    ],
    alwayslink = True,
)

xla_test(
    name = "sycl_blas_test",
    srcs = ["sycl_blas_test.cc"],
    backends = INTEL_GPU_DEFAULT_BACKENDS,
    tags = [
        "gpu",
        "oneapi-only",
    ],
    deps = [
        ":sycl_blas_lt_plugin",
        ":sycl_platform",
        ":sycl_platform_id",
        "//xla/stream_executor:blas",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

sycl_library(
    name = "onemkl_util_headers",
    hdrs = ["onemkl_util.h"],
    tags = [
        "gpu",
        "oneapi-only",
    ],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

sycl_library(
    name = "onemkl_blas_h",
    hdrs = ["onemkl_blas.h"],
    tags = [
        "gpu",
        "oneapi-only",
    ],
    deps = [
        ":onemkl_util_headers",
        "//xla/backends/gpu/libraries/cublas:gemm_config",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/gpu:gpu_blas_lt",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@local_config_sycl//sycl:sycl_headers",
    ],
)

xla_test(
    name = "onemkl_util_test",
    srcs = ["onemkl_util_test.cc"],
    backends = INTEL_GPU_DEFAULT_BACKENDS,
    tags = [
        "gpu",
        "oneapi-only",
    ],
    deps = [
        ":onemkl_util_headers",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
        "@local_config_sycl//sycl:sycl_headers",
    ],
)

sycl_library(
    name = "onednn_util",
    srcs = ["onednn_util.cc"],
    hdrs = ["onednn_util.h"],
    tags = [
        "gpu",
        "oneapi-only",
    ],
    deps = [
        ":sycl_gpu_runtime",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla/tsl/mkl:onednn",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:logging",
        "//xla/tsl/protobuf:dnn_proto_cc",
        "//xla/tsl/util:env_var",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@local_config_sycl//sycl:sycl_headers",
        "@tsl//tsl/platform:str_util",
    ],
)

sycl_library(
    name = "sycl_dnn",
    srcs = ["sycl_dnn.cc"],
    hdrs = ["sycl_dnn.h"],
    compatible_with = [],
    tags = [
        "gpu",
        "oneapi-only",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":sycl_conv_utils",
        ":sycl_platform_id",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:dnn",
        "//xla/stream_executor:plugin_registry",
        "//xla/stream_executor:scratch_allocator",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/platform:initialize",
        "//xla/tsl/mkl:onednn",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
    ],
    alwayslink = True,
)

sycl_library(
    name = "sycl_fft",
    srcs = ["sycl_fft.cc"],
    hdrs = ["sycl_fft.h"],
    tags = [
        "gpu",
        "oneapi-only",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":onemkl_util_headers",
        ":sycl_platform_id",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:fft",
        "//xla/stream_executor:plugin_registry",
        "//xla/stream_executor:scratch_allocator",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/gpu:gpu_helpers_header",
        "//xla/stream_executor/platform:initialize",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
    alwayslink = True,
)

sycl_library(
    name = "sycl_matmul_utils",
    srcs = ["sycl_matmul_utils.cc"],
    hdrs = ["sycl_matmul_utils.h"],
    tags = [
        "gpu",
        "oneapi-only",
    ],
    deps = [
        ":onednn_util",
        "//xla:xla_data_proto_cc",
        "//xla/backends/gpu/libraries/cublas:gemm_config",
        "//xla/stream_executor:device_address",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
    ],
)

xla_test(
    name = "fft_sycl_test",
    srcs = ["fft_sycl_test.cc"],
    backends = INTEL_GPU_DEFAULT_BACKENDS,
    tags = [
        "gpu",
        "oneapi-only",
    ],
    deps = [
        "//xla:error_spec",
        "//xla/tests:hlo_interpreter_reference_mixin",
        "//xla/tests:hlo_test_base",
        "//xla/tests:xla_internal_test_main",
        "@com_google_googletest//:gtest",
    ],
)

xla_test(
    name = "gemm_sycl_test",
    srcs = ["gemm_sycl_test.cc"],
    backends = INTEL_GPU_DEFAULT_BACKENDS,
    tags = [
        "gpu",
        "oneapi-only",
    ],
    deps = [
        "//xla:error_spec",
        "//xla/stream_executor:blas",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/gpu:gpu_blas_lt",
        "//xla/tests:hlo_pjrt_interpreter_reference_mixin",
        "//xla/tests:hlo_test_base",
        "//xla/tests:xla_internal_test_main",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest",
    ],
)

sycl_library(
    name = "sycl_conv_utils",
    srcs = ["sycl_conv_utils.cc"],
    hdrs = ["sycl_conv_utils.h"],
    compatible_with = [],
    tags = [
        "gpu",
        "oneapi-only",
    ],
    deps = [
        ":onednn_util",
        ":sycl_gpu_runtime",
        "//xla:shape_util",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:dnn",
        "//xla/stream_executor:stream",
        "//xla/tsl/mkl:onednn",
        "//xla/tsl/protobuf:dnn_proto_cc",
        "//xla/tsl/util:env_var",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
    ],
)

sycl_library(
    name = "cub_sort_kernel_sycl_impl",
    srcs = ["cub_sort_kernel_sycl_impl.dp.cpp"],
    hdrs = ["cub_sort_kernel_sycl.h"],
    # Enables oneDPL's bfloat16 radix sort, which older DPC++ compilers do not
    # turn on by default.
    # TODO(intel-tf): Remove once we require DPC++ 2026.0 or newer.
    copts = ["-DSYCL_EXT_ONEAPI_BFLOAT16=1"],
    tags = [
        "gpu",
        "oneapi-only",
    ],
    deps = [
        "//xla:status_macros",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@onedpl",
    ],
    alwayslink = 1,
)

sycl_library(
    name = "cub_sort_kernel_sycl",
    srcs = ["cub_sort_kernel_sycl.cc"],
    hdrs = ["cub_sort_kernel_sycl.h"],
    tags = [
        "gpu",
        "oneapi-only",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":cub_sort_kernel_sycl_impl",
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
    ],
    alwayslink = True,
)

xla_test(
    name = "sycl_conv_utils_test",
    srcs = ["sycl_conv_utils_test.cc"],
    backends = INTEL_GPU_DEFAULT_BACKENDS,
    tags = [
        "gpu",
        "oneapi-only",
    ],
    deps = [
        ":sycl_conv_utils",
        ":sycl_platform_id",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:dnn",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/tsl/protobuf:dnn_proto_cc",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "conv_sycl_test",
    srcs = ["conv_sycl_test.cc"],
    backends = INTEL_GPU_DEFAULT_BACKENDS,
    tags = [
        "gpu",
        "oneapi-only",
    ],
    deps = [
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla/tests:hlo_interpreter_reference_mixin",
        "//xla/tests:hlo_test_base",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)
