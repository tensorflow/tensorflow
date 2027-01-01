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

load("@bazel_skylib//rules:common_settings.bzl", "bool_flag")
load("@local_config_cuda//cuda:build_defs.bzl", "cuda_library")
load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load(
    "//xla:xla.default.bzl",
    "xla_cc_test",
)
load(
    "//xla/backends/gpu/libraries/cub:build_defs.bzl",
    "get_cub_sort_kernel_types",
)
load(
    "//xla/stream_executor:build_defs.bzl",
    "stream_executor_friends",
    "tf_additional_cuda_platform_deps",
    "tf_additional_cudnn_plugin_copts",
)
load(
    "//xla/tests:build_defs.bzl",
    "NVIDIA_GPU_ANY_BACKEND",
    "NVIDIA_GPU_BACKENDS",
    "NVIDIA_GPU_DEFAULT_BACKENDS",
    "xla_test",
)
load(
    "//xla/tsl:tsl.bzl",
    "if_google",
    "if_nccl",
    "if_windows",
    "internal_visibility",
    "tsl_copts",
)
load(
    "//xla/tsl:tsl.default.bzl",
    "if_cuda_tools",
)
load("//xla/tsl/platform:build_config.bzl", "tf_proto_library")
load(
    "//xla/tsl/platform:build_config_root.bzl",
    "if_static",
)
load(
    "//xla/tsl/platform:rules_cc.bzl",
    "cc_library",
)
load(
    "//xla/tsl/platform/default:cuda_build_defs.bzl",
    "cuda_gpu_architectures",
    "if_cuda_is_configured",
    "if_cuda_newer_than",
)
load(
    ":build_defs.bzl",
    "embeddable_cuda_library",
    "generate_compiled_cuda_architectures_header",
)

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = internal_visibility([":friends"]),
    licenses = ["notice"],
)

package_group(
    name = "friends",
    packages = stream_executor_friends(),
)

bool_flag(
    name = "enable_libnvptxcompiler_support",
    build_setting_default = if_google(
        True,
        oss_value = False,
    ),
)

config_setting(
    name = "libnvptxcompiler_support_enabled",
    flag_values = {
        ":enable_libnvptxcompiler_support": "True",
    },
)

cc_library(
    name = "cuda_platform_id",
    srcs = ["cuda_platform_id.cc"],
    hdrs = ["cuda_platform_id.h"],
    deps = ["//xla/stream_executor:platform_id"],
)

cc_library(
    name = "cuda_platform",
    srcs = ["cuda_platform.cc"],
    hdrs = ["cuda_platform.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":cuda_diagnostics",
        ":cuda_executor",
        ":cuda_executor_lib",
        ":cuda_platform_id",
        ":cuda_runtime_abi_version",
        ":cuda_runtime_abi_version_registration",  # buildcleaner: keep
        ":cuda_status",
        ":cuda_version_parser",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:executor_cache",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/abi:runtime_abi_version",
        "//xla/stream_executor/platform:initialize",
        "//xla/tsl/cuda:nvml",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:status",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/synchronization",
        "@local_config_cuda//cuda:cub_headers",
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudnn_header",
        "@tsl//tsl/platform:errors",
        "@tsl//tsl/platform:status",
        "@tsl//tsl/platform:statusor",
    ] + tf_additional_cuda_platform_deps(),
    alwayslink = True,  # Registers itself with the PlatformManager.
)

cc_library(
    name = "cuda_diagnostics",
    srcs = ["cuda_diagnostics.cc"],
    hdrs = ["cuda_diagnostics.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        "//xla/tsl/platform:env",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@tsl//tsl/platform",
        "@tsl//tsl/platform:platform_port",
    ],
)

xla_test(
    name = "cuda_diagnostics_test",
    srcs = ["cuda_diagnostics_test.cc"],
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = ["cuda-only"],
    deps = [
        ":cuda_diagnostics",
        ":cuda_platform",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "@com_google_absl//absl/debugging:leak_check",
        "@com_google_absl//absl/log:check",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
        "@tsl//tsl/platform:statusor",
        "@tsl//tsl/platform:test",
    ],
)

cc_library(
    name = "cuda_context",
    srcs = ["cuda_context.cc"],
    hdrs = ["cuda_context.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_status",
        "//xla/stream_executor/gpu:context",
        "//xla/stream_executor/gpu:context_map",
        "//xla/stream_executor/gpu:scoped_activate_context",
        "//xla/tsl/platform:errors",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

cc_library(
    name = "cuda_status",
    srcs = ["cuda_status.cc"],
    hdrs = ["cuda_status.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

cc_library(
    name = "green_context",
    srcs = ["green_context.cc"],
    hdrs = ["green_context.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_status",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

cc_library(
    name = "locality_domain",
    srcs = ["locality_domain.cc"],
    hdrs = ["locality_domain.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_status",
        ":green_context",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

xla_test(
    name = "green_context_test",
    srcs = ["green_context_test.cc"],
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = ["cuda-only"],
    deps = [
        ":cuda_executor",
        ":cuda_platform_id",
        ":green_context",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:launch_dim",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/gpu:gpu_test_kernels",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "locality_domain_test",
    srcs = ["locality_domain_test.cc"],
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = ["cuda-only"],
    deps = [
        ":cuda_executor",
        ":cuda_platform_id",
        ":cuda_stream",
        ":green_context",
        ":locality_domain",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:command_buffer",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:launch_dim",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor:trace_command_buffer_factory",
        "//xla/stream_executor/gpu:gpu_test_kernels",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

xla_test(
    name = "cuda_driver_test",
    srcs = ["cuda_driver_test.cc"],
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = [
        "cuda-only",
    ],
    deps = [
        ":cuda_diagnostics",
        ":cuda_status",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_googletest//:gtest_main",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

cc_library(
    name = "cublas_lt_header",
    hdrs = [
        "cuda_blas_lt.h",
        "cuda_blas_utils.h",
    ],
    tags = [
        "cuda-only",
        "gpu",
    ],
    visibility = ["//visibility:public"],
    deps = [
        "//xla:types",
        "//xla/stream_executor:blas",
        "//xla/stream_executor:scratch_allocator",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/gpu:blas_lt_matmul_algorithm",
        "//xla/stream_executor/gpu:gpu_blas_lt",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/synchronization",
        "@local_config_cuda//cuda:cuda_headers",
        "@tsl//tsl/platform:errors",
    ],
)

cc_library(
    name = "cublas_plugin",
    srcs = [
        "cuda_blas.cc",
        "cuda_blas_lt.cc",
    ],
    hdrs = [
        "cuda_blas.h",
        "cuda_blas_lt.h",
    ],
    tags = [
        "cuda-only",
        "gpu",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":cublas_lt_matmul_algorithm",
        ":cuda_blas_utils",
        ":cuda_compute_capability",
        ":cuda_helpers",
        ":cuda_platform_id",
        "//xla:shape_util",
        "//xla:status_macros",
        "//xla:types",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:blas",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:engine_options",
        "//xla/stream_executor:event_based_timer",
        "//xla/stream_executor:plugin_registry",
        "//xla/stream_executor:scratch_allocator",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/gpu:blas_lt_matmul_algorithm",
        "//xla/stream_executor/gpu:gpu_blas_lt",
        "//xla/stream_executor/gpu:gpu_helpers_header",
        "//xla/stream_executor/platform:initialize",
        "//xla/tsl/cuda:cublas",
        "//xla/tsl/cuda:cublas_lt",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:logging",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/protobuf:dnn_proto_cc",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@eigen_archive//:eigen3",
        "@local_config_cuda//cuda:cuda_headers",
        "@tsl//tsl/platform:tensor_float_32_hdr_lib",
    ] + if_static([
        "@tsl//tsl/platform:tensor_float_32_utils",
    ]),
    alwayslink = True,
)

cc_library(
    name = "cuda_blas_utils",
    srcs = ["cuda_blas_utils.cc"],
    hdrs = ["cuda_blas_utils.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        "//xla/stream_executor:blas",
        "//xla/tsl/cuda:cublas",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@local_config_cuda//cuda:cuda_headers",
        "@tsl//tsl/platform:errors",
    ],
)

cc_library(
    name = "cufft_plugin",
    srcs = ["cuda_fft.cc"],
    hdrs = ["cuda_fft.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":cuda_helpers",
        ":cuda_platform_id",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:fft",
        "//xla/stream_executor:plugin_registry",
        "//xla/stream_executor:scratch_allocator",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/gpu:gpu_helpers_header",
        "//xla/stream_executor/platform:initialize",
        "//xla/tsl/cuda:cufft",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@local_config_cuda//cuda:cuda_headers",
    ],
    alwayslink = True,
)

cuda_library(
    name = "delay_kernel_cuda",
    srcs = [
        "delay_kernel_cuda.cu.cc",
    ],
    hdrs = ["delay_kernel.h"],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    visibility = internal_visibility([
        "//xla/stream_executor:__subpackages__",
    ]),
    deps = [
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor:typed_kernel_factory",
        "//xla/stream_executor/gpu:gpu_semaphore",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
    ],
)

cuda_library(
    name = "buffer_debug_xor_checksum_kernel_cuda",
    srcs = [
        "buffer_debug_xor_checksum_kernel_cuda.cu.cc",
        "//xla/stream_executor/gpu:buffer_debug_xor_checksum_kernel_lib.cu.h.inc",
    ],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_platform",
        ":cuda_platform_id",
        "//xla/backends/gpu/runtime:buffer_debug_log_structs",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor/gpu:buffer_debug_xor_checksum_kernel",
        "//xla/stream_executor/gpu:gpu_kernel_registry",
        "@com_google_absl//absl/base",
        "@local_config_cuda//cuda:cuda_headers",
    ],
    alwayslink = True,
)

cuda_library(
    name = "buffer_debug_float_check_kernel_cuda",
    srcs = [
        "buffer_debug_float_check_kernel_cuda.cu.cc",
        "//xla/stream_executor/gpu:buffer_debug_float_check_kernel_lib.cu.h.inc",
    ],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_platform",
        ":cuda_platform_id",
        "//xla:util",
        "//xla/backends/gpu/runtime:buffer_debug_log_structs",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor/gpu:buffer_debug_float_check_kernel",
        "//xla/stream_executor/gpu:gpu_kernel_registry",
        "@com_google_absl//absl/base",
        "@eigen_archive//:eigen3",
        "@local_config_cuda//cuda:cuda_headers",
    ],
    alwayslink = True,
)

cc_library(
    name = "cudnn_plugin",
    srcs = ["cuda_dnn.cc"],
    hdrs = ["cuda_dnn.h"],
    copts = tf_additional_cudnn_plugin_copts(),
    tags = [
        "cuda-only",
        "gpu",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":cuda_compute_capability",
        ":cuda_device_allocator",
        ":cuda_diagnostics",
        ":cuda_platform_id",
        ":cuda_status",
        ":cudnn_api_wrappers",
        ":cudnn_frontend_helpers",
        ":cudnn_sdpa_score_mod",
        "//xla:status_macros",
        "//xla/backends/gpu/target_config:cudnn_device_props",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:data_type",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:dnn",
        "//xla/stream_executor:engine_options",
        "//xla/stream_executor:event_based_timer",
        "//xla/stream_executor:plugin_registry",
        "//xla/stream_executor:scratch_allocator",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/gpu:scoped_activate_context",
        "//xla/stream_executor/platform:initialize",
        "//xla/tsl/cuda:cudnn",
        "//xla/tsl/cuda:nvrtc",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/protobuf:dnn_proto_cc",
        "//xla/tsl/util:env_var",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/cleanup",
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
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@cudnn_frontend_archive//:cudnn_frontend",
        "@eigen_archive//:eigen3",
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudnn_header",  # build_cleaner: keep
        "@tsl//tsl/platform:tensor_float_32_hdr_lib",
        "@tsl//tsl/platform:tensor_float_32_utils",
    ],
    alwayslink = True,
)

cc_library(
    name = "cudnn_api_wrappers",
    srcs = ["cudnn_api_wrappers.cc"],
    hdrs = ["cudnn_api_wrappers.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        "//xla/stream_executor:semantic_version",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudnn_header",
    ],
)

xla_cc_test(
    name = "cudnn_api_wrappers_test",
    srcs = ["cudnn_api_wrappers_test.cc"],
    tags = [
        "cuda-only",
        "gpu",
    ] + if_google([
        "not_run:arm",  # TODO(hebecker): Remove this once we have a cuDNN build for AArch64.
    ]),
    deps = [
        ":cuda_platform_id",
        ":cudnn_api_wrappers",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:semantic_version",
        "//xla/tsl/cuda:cudnn",  # build_cleaner: keep
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "cudnn_sdpa_score_mod",
    srcs = ["cudnn_sdpa_score_mod.cc"],
    hdrs = ["cudnn_sdpa_score_mod.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        "//xla:xla_data_proto_cc",
        "//xla/backends/gpu/libraries/cudnn:cudnn_support_utils",
        "//xla/hlo/ir:hlo",
        "//xla/stream_executor:dnn",
        "//xla/tsl/protobuf:dnn_proto_cc",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@cudnn_frontend_archive//:cudnn_frontend",
    ],
)

xla_cc_test(
    name = "cudnn_sdpa_score_mod_test",
    srcs = ["cudnn_sdpa_score_mod_test.cc"],
    tags = [
        "cuda-only",
        "gpu",
    ] + if_google([
        "not_run:arm",  # TODO(b/339136501): Remove this once we have a cuDNN build for AArch64.
    ]),
    deps = [
        ":cudnn_sdpa_score_mod",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/parser:hlo_parser",
        "//xla/tsl/cuda:cudart",  # build_cleaner: keep
        "//xla/tsl/cuda:cudnn",  # build_cleaner: keep
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
        "@cudnn_frontend_archive//:cudnn_frontend",
        "@jsoncpp_git//:jsoncpp",
        "@tsl//tsl/platform:test",
    ],
)

cc_library(
    name = "cuda_kernel",
    srcs = ["cuda_kernel.cc"],
    hdrs = ["cuda_kernel.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_status",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:event",
        "//xla/stream_executor:kernel",
        "//xla/stream_executor:kernel_args",
        "//xla/stream_executor:kernel_metadata",
        "//xla/stream_executor:launch_dim",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@local_config_cuda//cuda:cuda_headers",
        "@tsl//tsl/profiler/lib:traceme",
        "@tsl//tsl/profiler/lib:traceme_encode",
    ],
)

cuda_library(
    name = "cuda_kernel_test_kernels",
    testonly = True,
    srcs = ["cuda_kernel_test_kernels.cu.cc"],
    hdrs = ["cuda_kernel_test_kernels.h"],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        "//xla/stream_executor:kernel_spec",
    ],
)

xla_test(
    name = "cuda_kernel_test",
    srcs = ["cuda_kernel_test.cc"],
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = ["cuda-only"],
    deps = [
        ":cuda_kernel_test_kernels",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:event",
        "//xla/stream_executor:kernel",
        "//xla/stream_executor:kernel_args",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor:launch_dim",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/gpu:gpu_test_kernels",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/platform:test_benchmark",
        "//xla/tsl/platform:test_main",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",  # build_cleaner: keep
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

tf_proto_library(
    name = "cublas_lt_matmul_algorithm_proto",
    srcs = ["cublas_lt_matmul_algorithm.proto"],
)

cc_library(
    name = "cublas_lt_matmul_algorithm",
    srcs = ["cublas_lt_matmul_algorithm.cc"],
    hdrs = ["cublas_lt_matmul_algorithm.h"],
    deps = [
        ":cublas_lt_matmul_algorithm_proto_cc",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
    ],
)

xla_cc_test(
    name = "cublas_lt_matmul_algorithm_test",
    srcs = ["cublas_lt_matmul_algorithm_test.cc"],
    deps = [
        ":cublas_lt_matmul_algorithm",
        ":cublas_lt_matmul_algorithm_proto_cc",
        "//xla/tsl/util/proto:proto_matchers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_cc_test(
    name = "cuda_blas_lt_cpu_test",
    srcs = ["cuda_blas_lt_cpu_test.cc"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cublas_plugin",
        "//xla:xla_data_proto_cc",
        "//xla/stream_executor:blas",
        "//xla/stream_executor/gpu:gpu_blas_lt",
        "@com_google_googletest//:gtest_main",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

xla_test(
    name = "cuda_blas_test",
    srcs = ["cuda_blas_test.cc"],
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = ["cuda-only"],
    deps = [
        ":cublas_plugin",
        ":cuda_platform",
        "//xla/stream_executor:blas",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "cuda_blas_lt_test",
    srcs = ["cuda_blas_lt_test.cc"],
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = ["cuda-only"],
    deps = [
        ":cublas_lt_matmul_algorithm",
        ":cublas_lt_matmul_algorithm_proto_cc",
        ":cublas_plugin",
        ":cuda_platform",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla/stream_executor:blas",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/gpu:blas_lt_matmul_algorithm",
        "//xla/stream_executor/gpu:blas_lt_matmul_algorithm_proto_cc",
        "//xla/stream_executor/gpu:gpu_blas_lt",
        "//xla/tsl/util/proto:proto_matchers",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

embeddable_cuda_library(
    name = "command_buffer_kernels",
    srcs = [
        "command_buffer_kernels.cu.cc",
    ],
    hdrs = ["command_buffer_kernels.h"],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    register_with_cudart = False,
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cudart_kernel_registry",
        "//xla/stream_executor:kernel_spec",
        "@com_google_absl//absl/status:statusor",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

xla_test(
    name = "command_buffer_kernels_test",
    srcs = ["command_buffer_kernels_test.cc"],
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = ["cuda-only"],
    deps = [
        ":command_buffer_kernels",
        ":cuda_executor",
        ":cuda_kernel",
        ":cuda_platform",
        ":cuda_platform_id",
        ":cuda_status",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:kernel",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor:launch_dim",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor:typed_kernel_factory",
        "//xla/stream_executor/gpu:gpu_test_kernels",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest_main",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

cc_library(
    name = "cuda_helpers",
    hdrs = ["cuda_helpers.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        "@com_google_absl//absl/log:check",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

cc_library(
    name = "cuda_event",
    srcs = ["cuda_event.cc"],
    hdrs = ["cuda_event.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_status",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:event",
        "//xla/stream_executor:stream_executor_h",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@local_config_cuda//cuda:cuda_headers",
        "@tsl//tsl/platform:errors",
        "@tsl//tsl/platform:statusor",
    ],
)

cc_library(
    name = "cuda_raw_memory_allocation",
    srcs = ["cuda_raw_memory_allocation.cc"],
    hdrs = ["cuda_raw_memory_allocation.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_device_allocator",
        ":cuda_status",
        "//xla:util",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:memory_allocation",
        "//xla/stream_executor:stream_executor_h",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

cc_library(
    name = "cuda_memory_reservation",
    srcs = ["cuda_memory_reservation.cc"],
    hdrs = ["cuda_memory_reservation.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_device_allocator",
        ":cuda_raw_memory_allocation",
        ":cuda_status",
        "//xla:util",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:memory_allocation",
        "//xla/stream_executor:memory_reservation",
        "//xla/stream_executor:stream_executor_h",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

xla_test(
    name = "cuda_event_test",
    srcs = ["cuda_event_test.cc"],
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = ["cuda-only"],
    deps = [
        ":cuda_event",
        ":cuda_executor",
        ":cuda_platform_id",
        ":cuda_stream",
        "//xla/stream_executor:event",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream_executor_h",
        "//xla/tsl/lib/core:status_test_util",
        "@com_google_absl//absl/status:status_matchers",  # build_cleaner: keep
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
        "@local_config_cuda//cuda:cuda_headers",
        "@tsl//tsl/platform:statusor",
        "@tsl//tsl/platform:test",
    ],
)

xla_test(
    name = "cuda_raw_memory_allocation_test",
    srcs = ["cuda_raw_memory_allocation_test.cc"],
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = ["cuda-only"],
    deps = [
        ":cuda_device_allocator",
        ":cuda_platform_id",
        ":cuda_raw_memory_allocation",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream_executor_h",
        "//xla/tsl/lib/core:status_test_util",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",  # build_cleaner: keep
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

xla_test(
    name = "cuda_memory_reservation_test",
    srcs = ["cuda_memory_reservation_test.cc"],
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = ["cuda-only"],
    deps = [
        ":cuda_device_allocator",
        ":cuda_memory_reservation",
        ":cuda_platform_id",
        ":cuda_raw_memory_allocation",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:memory_allocation",
        "//xla/stream_executor:memory_reservation",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream_executor_h",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",  # build_cleaner: keep
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

xla_test(
    name = "cuda_memory_reservation_multigpu_test",
    srcs = ["cuda_memory_reservation_multigpu_test.cc"],
    backend_tags = {gpu: ["multi_gpu"] for gpu in NVIDIA_GPU_BACKENDS},
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = ["cuda-only"],
    deps = [
        ":cuda_memory_reservation",
        ":cuda_platform_id",
        ":cuda_raw_memory_allocation",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream_executor_h",
        "//xla/tsl/lib/core:status_test_util",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
        "@local_config_cuda//cuda:cuda_headers",
        "@tsl//tsl/platform:statusor",
        "@tsl//tsl/platform:test",
    ],
)

cc_library(
    name = "cuda_device_address_vmm_allocator",
    srcs = ["cuda_device_address_vmm_allocator.cc"],
    hdrs = ["cuda_device_address_vmm_allocator.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_device_allocator",
        ":cuda_memory_reservation",
        ":cuda_raw_memory_allocation",
        ":cuda_status",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:device_address_allocator",
        "//xla/stream_executor:device_address_vmm_allocator",
        "//xla/stream_executor:memory_allocation",
        "//xla/stream_executor:memory_reservation",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/types:span",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

xla_cc_test(
    name = "cuda_device_address_vmm_allocator_test",
    srcs = ["cuda_device_address_vmm_allocator_test.cc"],
    tags = [
        "cuda-only",
        "gpu",
        "nomsan",
        "requires-gpu-sm90",
    ],
    deps = [
        ":cuda_device_address_vmm_allocator",
        ":cuda_memory_reservation",
        ":cuda_platform",
        "//xla/service:device_assignment",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:device_address_vmm_allocator",
        "//xla/stream_executor:memory_allocation",
        "//xla/stream_executor:memory_space",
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

# This target serves to expose a single variable to all other kinds of
# targets and should stay minimal (no dependencies).
cc_library(
    name = "ptx_compiler_support",
    srcs = ["ptx_compiler_support.cc"],
    hdrs = ["ptx_compiler_support.h"],
    local_defines = select({
        ":libnvptxcompiler_support_enabled": [
            "LIBNVPTXCOMPILER_SUPPORT=true",
        ],
        "//conditions:default": [
            "LIBNVPTXCOMPILER_SUPPORT=false",
        ],
    }),
    visibility = internal_visibility([
        "//third_party/py/jax:__subpackages__",
        ":friends",
    ]),
)

cc_library(
    name = "ptx_compiler_helpers",
    srcs = ["ptx_compiler_helpers.cc"],
    hdrs = ["ptx_compiler_helpers.h"],
    deps = [
        ":cuda_compute_capability",
        "//xla/stream_executor:kernel_stats",
        "//xla/stream_executor:semantic_version",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_googlesource_code_re2//:re2",
    ],
)

xla_cc_test(
    name = "ptx_compiler_helpers_test",
    srcs = ["ptx_compiler_helpers_test.cc"],
    deps = [
        ":ptx_compiler_helpers",
        "//xla/stream_executor:kernel_stats",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "ptx_compiler_stub",
    srcs = [
        "ptx_compiler.h",
        "ptx_compiler_stub.cc",
    ],
    deps = [
        ":compilation_provider",
        ":cuda_compute_capability",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor/gpu:gpu_asm_opts",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "ptx_compiler_impl",
    srcs = [
        "ptx_compiler.h",
        "ptx_compiler_impl.cc",
    ],
    tags = [
        "cuda-only",
        "gpu",
        "manual",
    ],
    deps = [
        ":compilation_provider",
        ":cuda_compute_capability",
        ":ptx_compiler_helpers",
        "//xla/stream_executor:kernel_stats",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor/gpu:gpu_asm_opts",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/debugging:leak_check",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:vlog_is_on",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:nvptxcompiler",
    ],
    alwayslink = 1,
)

cc_library(
    name = "ptx_compiler",
    hdrs = ["ptx_compiler.h"],
    deps = select({
        ":libnvptxcompiler_support_enabled": [":ptx_compiler_impl"],
        "//conditions:default": [":ptx_compiler_stub"],
    }) + [
        ":compilation_provider",
        ":cuda_compute_capability",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor/gpu:gpu_asm_opts",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
    ],
)

xla_test(
    name = "cuda_platform_test",
    srcs = ["cuda_platform_test.cc"],
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = ["cuda-only"],
    deps = [
        ":cuda_platform",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log:check",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
        "@local_config_cuda//cuda:cuda_headers",
        "@tsl//tsl/platform:statusor",
        "@tsl//tsl/platform:test",
    ],
)

xla_cc_test(
    name = "ptx_compiler_test",
    srcs = ["ptx_compiler_test.cc"],
    tags = [
        "cuda-only",
        "gpu",
        "nomsan",
    ],
    deps = [
        ":compilation_provider",
        ":cuda_compute_capability",
        ":ptx_compiler",
        ":ptx_compiler_support",
        "//xla/stream_executor:kernel_stats",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor/gpu:gpu_asm_opts",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",  # build_cleaner: keep
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "cuda_device_allocator",
    srcs = ["cuda_device_allocator.cc"],
    hdrs = ["cuda_device_allocator.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_status",
        ":locality_domain",
        "//xla:util",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:memory_allocation",
        "//xla/stream_executor:memory_allocator",
        "//xla/stream_executor:stream_executor_h",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

xla_test(
    name = "cuda_device_allocator_test",
    srcs = ["cuda_device_allocator_test.cc"],
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = ["cuda-only"],
    deps = [
        ":cuda_device_allocator",
        ":cuda_platform",
        ":cuda_status",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:command_buffer",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:memory_allocation",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor:trace_command_buffer_factory",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

cc_library(
    name = "cuda_host_allocator",
    srcs = ["cuda_host_allocator.cc"],
    hdrs = ["cuda_host_allocator.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_status",
        "//xla:util",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:memory_allocation",
        "//xla/stream_executor:memory_allocator",
        "//xla/stream_executor:stream_executor_h",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@local_config_cuda//cuda:cuda_headers",
        "@tsl//tsl/platform:numbers",
        "@tsl//tsl/platform:platform_port",
    ],
)

xla_test(
    name = "cuda_host_allocator_test",
    srcs = ["cuda_host_allocator_test.cc"],
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = ["cuda-only"],
    deps = [
        ":cuda_device_allocator",
        ":cuda_host_allocator",
        ":cuda_platform",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:memory_allocation",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@tsl//tsl/platform:platform_port",
    ],
)

cc_library(
    name = "cuda_unified_allocator",
    srcs = ["cuda_unified_allocator.cc"],
    hdrs = ["cuda_unified_allocator.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_status",
        "//xla:util",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:memory_allocation",
        "//xla/stream_executor:memory_allocator",
        "//xla/stream_executor:stream_executor_h",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@local_config_cuda//cuda:cuda_headers",
        "@tsl//tsl/platform:numbers",
    ],
)

xla_test(
    name = "cuda_unified_allocator_test",
    srcs = ["cuda_unified_allocator_test.cc"],
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = ["cuda-only"],
    deps = [
        ":cuda_device_allocator",
        ":cuda_platform",
        ":cuda_unified_allocator",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:memory_allocation",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "cuda_device_allocator_multigpu_test",
    srcs = ["cuda_device_allocator_multigpu_test.cc"],
    backend_tags = {gpu: [
        "multi_gpu",
    ] for gpu in NVIDIA_GPU_BACKENDS} | {
        "h100": [
            "full",
            "multi_gpu",
        ],
        "gb200": ["broken"],
        "gb300": ["broken"],
    },
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = ["cuda-only"],
    deps = [
        ":cuda_compute_capability",
        ":cuda_device_allocator",
        ":cuda_executor",
        ":cuda_platform",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:memory_allocation",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/gpu:gpu_init",
        "@com_google_absl//absl/base:log_severity",
        "@com_google_absl//absl/log:scoped_mock_log",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "nvjitlink_support",
    srcs = ["nvjitlink_support.cc"],
    hdrs = ["nvjitlink_support.h"],
)

cc_library(
    name = "nvjitlink",
    srcs = ["nvjitlink.cc"],
    hdrs = [
        "nvjitlink.h",
    ],
    local_defines = [
        # By default, nvJitLink.h defines static inline wrappers that forward to
        # versioned __nvJitLink*_<major>_<minor> symbols. Defining
        # NVJITLINK_NO_INLINE makes nvjitlink.cc call the unversioned
        # nvJitLink* symbols directly so it is compatible with nvjitlink_stub.
        "NVJITLINK_NO_INLINE",
    ],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":compilation_provider",
        ":cuda_compute_capability",
        ":ptx_compiler_helpers",
        "//xla/stream_executor:kernel_stats",
        "//xla/stream_executor/gpu:gpu_asm_opts",
        "//xla/tsl/cuda:nvjitlink",  # buildcleaner: keep
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/debugging:leak_check",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/log:vlog_is_on",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

xla_cc_test(
    name = "nvjitlink_test",
    srcs = ["nvjitlink_test.cc"],
    args = if_google([
        # nvjitlink allocates memory and only keeps a pointer past the usual offset of 1024 bytes;
        # so we need to increase the max pointer offset. -1 means no limit.
        # This is only relevant for Google's HeapLeakChecker. The newer Leak sanitizer doesn't
        # have this issue.
        "--heap_check_max_pointer_offset=-1",
    ]),
    # The test fails with msan/tsan since its introduction.
    tags = [
        "cuda-only",
        "gpu",
        "nomsan",
        "notsan",
    ],
    deps = [
        ":compilation_provider",
        ":cuda_compute_capability",
        ":nvjitlink",
        ":nvjitlink_support",
        "//xla/stream_executor:kernel_stats",
        "//xla/stream_executor/gpu:gpu_asm_opts",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "nvjitlink_known_issues",
    srcs = ["nvjitlink_known_issues.cc"],
    hdrs = ["nvjitlink_known_issues.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":nvjitlink",
        "@com_google_absl//absl/status:statusor",
    ],
)

xla_cc_test(
    name = "nvjitlink_known_issues_test",
    srcs = ["nvjitlink_known_issues_test.cc"],
    # LibNvJitLink is a binary-only library. Therefore is not compatible with msan/tsan.
    tags = [
        "cuda-only",
        "gpu",
        "nomsan",
        "notsan",
    ],
    deps = [
        ":nvjitlink",
        ":nvjitlink_known_issues",
        ":nvjitlink_support",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "cuda_asm_compiler",
    srcs = ["cuda_asm_compiler.cc"],
    hdrs = ["cuda_asm_compiler.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    visibility = internal_visibility([
        "//third_party/py/jax:__subpackages__",
        "//tensorflow/compiler/mlir/tools/kernel_gen:__subpackages__",
        "//xla/service/gpu:__subpackages__",
        "//xla/stream_executor:__subpackages__",
        "//tensorflow/core/kernels:__subpackages__",
    ]),
    deps = [
        ":cubin_or_ptx_image",
        ":cuda_compute_capability",
        ":cuda_executor",  # buildcleaner: keep
        ":ptx_compiler",
        ":ptx_compiler_support",
        ":subprocess_compilation",
        "//xla/stream_executor/gpu:gpu_asm_opts",
        "//xla/tsl/platform:logging",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@tsl//tsl/platform:path",
    ],
)

cc_library(
    name = "cuda_core_info_table",
    srcs = ["cuda_core_info_table.cc"],
    hdrs = ["cuda_core_info_table.h"],
    deps = [
        ":cuda_compute_capability",
        "//xla/stream_executor/gpu:dtype_core_info",
        "@com_google_absl//absl/base:no_destructor",
    ],
)

xla_cc_test(
    name = "cuda_core_info_table_test",
    srcs = ["cuda_core_info_table_test.cc"],
    deps = [
        ":cuda_compute_capability",
        "//xla:xla_data_proto_cc",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:gpu_device_info_for_tests",
        "//xla/stream_executor/gpu:core_info",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "cuda_executor",
    hdrs = ["cuda_executor.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_context",
        ":cuda_device_allocator",
        ":cuda_host_allocator",
        ":cuda_kernel",
        ":green_context",
        ":host_callback_registry",
        ":locality_domain",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:blas",
        "//xla/stream_executor:command_buffer",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:dnn",
        "//xla/stream_executor:event",
        "//xla/stream_executor:event_based_timer",
        "//xla/stream_executor:fft",
        "//xla/stream_executor:kernel",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor:memory_allocation",
        "//xla/stream_executor:memory_allocator",
        "//xla/stream_executor:memory_reservation",
        "//xla/stream_executor:memory_space",
        "//xla/stream_executor:module_spec",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor:tensor_map",
        "//xla/stream_executor/gpu:dma_buf",
        "//xla/stream_executor/gpu:gpu_executor_header",
        "//xla/stream_executor/gpu:multicast_memory",
        "//xla/stream_executor/gpu:tma_metadata",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

cc_library(
    name = "cuda_executor_lib",
    srcs = ["cuda_executor.cc"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_command_buffer",
        ":cuda_compute_capability",
        ":cuda_context",
        ":cuda_device_allocator",
        ":cuda_event",
        ":cuda_executor",
        ":cuda_host_allocator",
        ":cuda_kernel",
        ":cuda_memory_reservation",
        ":cuda_platform_id",
        ":cuda_raw_memory_allocation",
        ":cuda_status",
        ":cuda_stream",
        ":cuda_timer",
        ":cuda_unified_allocator",
        ":cuda_version_parser",
        ":cudnn_api_wrappers",
        ":green_context",
        ":host_callback_registry",
        ":locality_domain",
        ":tma_util",
        "//xla:debug_options_flags",
        "//xla:util",
        "//xla/backends/gpu/collectives:gpu_collectives",
        "//xla/core/collectives",
        "//xla/core/collectives:collectives_registry",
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
        "//xla/stream_executor:memory_reservation",
        "//xla/stream_executor:memory_space",
        "//xla/stream_executor:module_spec",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:plugin_registry",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor:tensor_map",
        "//xla/stream_executor/gpu:context",
        "//xla/stream_executor/gpu:core_info",
        "//xla/stream_executor/gpu:dma_buf",
        "//xla/stream_executor/gpu:gpu_executor_header",
        "//xla/stream_executor/gpu:multicast_memory",
        "//xla/stream_executor/gpu:read_numa_node",
        "//xla/stream_executor/gpu:scoped_activate_context",
        "//xla/stream_executor/gpu:tma_metadata",
        "//xla/tsl/cuda",  # buildcleaner: keep
        "//xla/tsl/cuda:cudart",  # buildcleaner: keep
        "//xla/tsl/cuda:nvml",  # buildcleaner: keep
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:logging",
        "//xla/tsl/platform:macros",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/util:env_var",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@local_config_cuda//cuda:cub_headers",
        "@local_config_cuda//cuda:cuda_headers",
        "@tsl//tsl/platform:casts",
        "@tsl//tsl/platform:numbers",
        "@tsl//tsl/platform:platform_port",
    ],
    alwayslink = True,
)

xla_test(
    name = "cuda_executor_test",
    srcs = ["cuda_executor_test.cc"],
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    # Tests registering host memory in the primary contexts. The default, a
    # shared context, is tested by cuda_executor_shared_context_test.
    env = {"XLA_CUDA_REGISTER_HOST_MEMORY_IN_SHARED_CONTEXT": "0"},
    tags = ["cuda-only"],
    deps = [
        ":cuda_compute_capability",
        ":cuda_executor",
        ":cuda_kernel",
        ":cuda_platform",
        ":cuda_platform_id",
        "//xla:debug_options_flags",
        "//xla:xla_proto_cc",
        "//xla/stream_executor:activate_context",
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
        "//xla/stream_executor/gpu:dma_buf",
        "//xla/stream_executor/gpu:gpu_executor_header",
        "//xla/stream_executor/gpu:gpu_test_kernels",
        "//xla/tsl/cuda",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/util:command_line_flags",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",  # build_cleaner: keep
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

xla_test(
    name = "cuda_executor_shared_context_test",
    srcs = ["cuda_executor_shared_context_test.cc"],
    backend_tags = {gpu: ["multi_gpu"] for gpu in NVIDIA_GPU_BACKENDS},
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = [
        "cuda-only",
        "no_oss",
    ],
    deps = [
        ":cuda_executor",
        ":cuda_platform",
        ":cuda_status",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/tsl/platform:env",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_main",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

cuda_library(
    name = "cuda_executor_multigpu_test_kernels",
    srcs = ["cuda_executor_multigpu_test_kernels.cu.cc"],
    hdrs = ["cuda_executor_multigpu_test_kernels.h"],
    tags = ["cuda-only"],
    deps = [
        ":cuda_status",
        "//xla/tsl/platform:errors",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@local_config_cuda//cuda:cuda_runtime",
    ],
)

xla_test(
    name = "cuda_executor_multigpu_test",
    srcs = ["cuda_executor_multigpu_test.cc"],
    backend_tags = {gpu: [
        "multi_gpu",
    ] for gpu in NVIDIA_GPU_BACKENDS} | {
        "h100": [
            "full",
            "multi_gpu",
        ],
        "gb200": ["broken"],
        "gb300": ["broken"],
        "vr_nvl72": [
            # TODO(b/586216016): re-enable when fixed.
            "broken",
            "multi_gpu",
        ],
    },
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = ["cuda-only"],
    deps = [
        ":cuda_executor",
        ":cuda_executor_multigpu_test_kernels",
        ":cuda_platform",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:memory_space",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/gpu:gpu_init",
        "//xla/stream_executor/gpu:multicast_memory",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "all_runtime",
    copts = tsl_copts(),
    tags = [
        "cuda-only",
        "gpu",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":all_reduce_kernel_cuda",
        ":buffer_comparator_kernel_cuda",
        ":buffer_debug_float_check_kernel_cuda",
        ":buffer_debug_xor_checksum_kernel_cuda",
        ":collective_signal_cuda",
        ":cub_scan_kernel_cuda",
        ":cub_sort_kernel_cuda",
        ":cublas_plugin",
        ":cuda_platform",
        ":cudnn_plugin",
        ":cufft_plugin",
        ":make_batch_pointers_kernel_cuda",
        ":redzone_allocator_kernel_cuda",
        ":repeat_buffer_kernel_cuda",
        ":topk_kernel_cuda",
        "//xla/tsl/cuda:cusparse",
        "//xla/tsl/cuda:tensorrt_rpath",
    ] + if_nccl([
        ":multi_gpu_barrier_kernel_cuda",
        ":ragged_all_to_all_device_kernel_cuda",
        ":ragged_all_to_all_kernel_cuda",
        "//xla/tsl/cuda:nccl",
    ]),
    alwayslink = 1,
)

# OSX framework for device driver access
cc_library(
    name = "IOKit",
    linkopts = ["-frameworFk IOKit"],
)

cc_library(
    name = "stream_executor_cuda",
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_platform_id",
        "//xla/stream_executor:dnn",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:scratch_allocator",
        "//xla/stream_executor/host:host_platform_id",
        "//xla/stream_executor/rocm:rocm_platform_id",
    ] + if_google(
        select({
            # copybara:uncomment_begin(different config setting in OSS)
            # "//tools/cc_target_os:gce": [],
            # copybara:uncomment_end
            "//conditions:default": [
                ":cuda_platform",
            ],
        }),
        [
            "//xla/tsl/cuda:cudart",
        ] + select({
            "//xla/tsl:macos": ["IOKit"],
            "//conditions:default": [],
        }),
    ),
)

cc_library(
    name = "cudnn_frontend_helpers",
    srcs = ["cudnn_frontend_helpers.cc"],
    hdrs = ["cudnn_frontend_helpers.h"],
)

cc_library(
    name = "ptx_compilation_method",
    hdrs = ["ptx_compilation_method.h"],
    deps = ["@com_google_absl//absl/strings"],
)

cc_library(
    name = "ptx_linking_method",
    hdrs = ["ptx_linking_method.h"],
    deps = ["@com_google_absl//absl/strings"],
)

cc_library(
    name = "cuda_version_parser",
    srcs = ["cuda_version_parser.cc"],
    hdrs = ["cuda_version_parser.h"],
    deps = [
        "//xla/stream_executor:semantic_version",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
    ],
)

xla_cc_test(
    name = "cuda_version_parser_test",
    srcs = ["cuda_version_parser_test.cc"],
    deps = [
        ":cuda_version_parser",
        "//xla/stream_executor:semantic_version",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "cuda_stream",
    srcs = ["cuda_stream.cc"],
    hdrs = ["cuda_stream.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_context",
        ":cuda_device_allocator",
        ":cuda_event",
        ":cuda_executor",
        ":cuda_status",
        ":green_context",
        ":host_callback_registry",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:event",
        "//xla/stream_executor:event_based_timer",
        "//xla/stream_executor:launch_dim",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_common",
        "//xla/tsl/util:env_var",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/log:vlog_is_on",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@local_config_cuda//cuda:cuda_headers",
        "@tsl//tsl/profiler/lib:nvtx_utils",
        "@tsl//tsl/profiler/lib:traceme",
        "@tsl//tsl/profiler/lib:traceme_encode",
    ],
)

xla_test(
    name = "cuda_stream_test",
    srcs = ["cuda_stream_test.cc"],
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = ["cuda-only"],
    deps = [
        ":cuda_event",
        ":cuda_executor",
        ":cuda_platform_id",
        ":cuda_status",
        ":cuda_stream",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:event",
        "//xla/stream_executor:kernel",
        "//xla/stream_executor:launch_dim",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/gpu:gpu_test_kernels",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",  # build_cleaner: keep
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

xla_test(
    name = "cuda_stream_multigpu_test",
    srcs = ["cuda_stream_multigpu_test.cc"],
    backend_tags = {gpu: ["multi_gpu"] for gpu in NVIDIA_GPU_BACKENDS},
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = ["cuda-only"],
    deps = [
        ":cuda_executor",
        ":cuda_platform_id",
        ":cuda_status",
        ":cuda_stream",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream_executor_h",
        "//xla/tsl/platform:env",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

xla_test(
    name = "cuda_stream_error_test",
    srcs = ["cuda_stream_error_test.cc"],
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    # TODO(b/512853069): Remove when fixed.
    env = {"XLA_CUDA_HOST_CALLBACK_SPINWAIT": "1"},
    # Stream error tests poison the entire process, so we need to run them in a separate
    # process.
    shard_count = 2,
    tags = ["cuda-only"],
    deps = [
        ":cuda_executor",
        ":cuda_platform_id",
        ":cuda_stream",
        "//xla/backends/gpu/core:launch_dimensions",
        "//xla/backends/gpu/runtime:stream_executor_util",
        "//xla/stream_executor:kernel",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream_executor_h",
        "//xla/tsl/concurrency:future",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "cuda_timer",
    srcs = [
        "cuda_timer.cc",
    ],
    hdrs = ["cuda_timer.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_event",
        ":cuda_status",
        ":delay_kernel_cuda",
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
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

xla_test(
    name = "cuda_timer_test",
    srcs = ["cuda_timer_test.cc"],
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = ["cuda-only"],
    deps = [
        ":cuda_platform_id",
        ":cuda_timer",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:kernel",
        "//xla/stream_executor:launch_dim",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream",
        "//xla/stream_executor/gpu:gpu_test_kernels",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",  # build_cleaner: keep
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "cuda_user_object",
    hdrs = ["cuda_user_object.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_status",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

# The telemetry sources call graph and node ID APIs that only CUDA 13.2+
# headers declare. With older headers, the stubs keep the libraries linkable;
# they are never reached because `SupportsNodeAnnotations()` is false.
cc_library(
    name = "cuda_command_buffer_telemetry",
    srcs = if_cuda_newer_than(
        "13_2",
        ["cuda_command_buffer_telemetry.cc"],
        ["cuda_command_buffer_telemetry_stub.cc"],
    ),
    hdrs = ["cuda_command_buffer_telemetry.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        "//xla/stream_executor/cuda:cuda_graph_annotation_registry",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

cc_library(
    name = "cuda_command_buffer_telemetry_pre_13_4",
    srcs = if_cuda_newer_than(
        "13_2",
        ["cuda_command_buffer_telemetry_pre_13_4.cc"],
        ["cuda_command_buffer_telemetry_pre_13_4_stub.cc"],
    ),
    hdrs = ["cuda_command_buffer_telemetry_pre_13_4.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_command_buffer_telemetry",
        "//xla/stream_executor/cuda:cuda_graph_annotation_registry",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

cc_library(
    name = "cuda_command_buffer",
    srcs = [
        "cuda_command_buffer.cc",
    ] + if_cuda_newer_than(
        "12_9",
        ["cuda_command_buffer_12_9.cc"],
    ),
    hdrs = [
        "cuda_command_buffer.h",
    ],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":command_buffer_kernels",
        ":cuda_command_buffer_telemetry",
        ":cuda_command_buffer_telemetry_pre_13_4",
        ":cuda_context",
        ":cuda_kernel",
        ":cuda_status",
        ":cuda_stream",
        ":cuda_user_object",
        "//xla:util",
        "//xla/stream_executor:bit_pattern",
        "//xla/stream_executor:command_buffer",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:dnn",
        "//xla/stream_executor:kernel",
        "//xla/stream_executor:kernel_args",
        "//xla/stream_executor:launch_dim",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor:typed_kernel_factory",
        "//xla/stream_executor/cuda:cuda_graph_annotation_registry",
        "//xla/stream_executor/gpu:gpu_command_buffer",
        "//xla/stream_executor/gpu:scoped_command_buffer_annotation",
        "//xla/tsl/platform:env",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/debugging:leak_check",
        "@com_google_absl//absl/functional:any_invocable",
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
        "@local_config_cuda//cuda:cuda_headers",
        "@tsl//tsl/platform:path",
    ],
)

xla_test(
    name = "cuda_command_buffer_test",
    srcs = ["cuda_command_buffer_test.cc"],
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = ["cuda-only"],
    deps = [
        ":command_buffer_kernels",
        ":cuda_command_buffer",
        ":cuda_compute_capability",
        ":cudnn_plugin",
        "//xla/service:platform_util",
        "//xla/stream_executor:command_buffer",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:dnn",
        "//xla/stream_executor:engine_options",
        "//xla/stream_executor:kernel",
        "//xla/stream_executor:kernel_args",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor:launch_dim",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor:trace_command_buffer_factory",
        "//xla/stream_executor/gpu:gpu_command_buffer",
        "//xla/stream_executor/gpu:gpu_test_kernels",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/protobuf:dnn_proto_cc",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/log:log_entry",
        "@com_google_absl//absl/log:log_sink",
        "@com_google_absl//absl/log:log_sink_registry",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",  # build_cleaner: keep
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@cudnn_frontend_archive//:cudnn_frontend",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

cc_library(
    name = "cuda_command_buffer_telemetry_test_util",
    testonly = True,
    srcs = ["cuda_command_buffer_telemetry_test_util.cc"],
    hdrs = ["cuda_command_buffer_telemetry_test_util.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_command_buffer_telemetry",
        ":cuda_status",
        "//xla/service:platform_util",
        "//xla/stream_executor:command_buffer",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:kernel",
        "//xla/stream_executor:kernel_args",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor:launch_dim",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/cuda:cuda_graph_annotation_registry",
        "//xla/stream_executor/gpu:gpu_command_buffer",
        "//xla/stream_executor/gpu:gpu_test_kernels",
        "//xla/stream_executor/gpu:scoped_command_buffer_annotation",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_for_library",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

xla_test(
    name = "cuda_command_buffer_telemetry_test",
    srcs = ["cuda_command_buffer_telemetry_test.cc"],
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = ["cuda-only"],
    deps = [
        ":cuda_command_buffer_telemetry_test_util",
        "//xla/stream_executor:command_buffer",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:kernel_args",
        "//xla/stream_executor:launch_dim",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor:trace_command_buffer_factory",
        "//xla/stream_executor/cuda:cuda_graph_annotation_registry",
        "//xla/stream_executor/gpu:scoped_command_buffer_annotation",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",  # build_cleaner: keep
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "cuda_command_buffer_telemetry_pre_13_4_test",
    srcs = ["cuda_command_buffer_telemetry_pre_13_4_test.cc"],
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = ["cuda-only"],
    deps = [
        ":cuda_command_buffer",
        ":cuda_command_buffer_telemetry",
        ":cuda_command_buffer_telemetry_pre_13_4",
        ":cuda_command_buffer_telemetry_test_util",
        "//xla/stream_executor:command_buffer",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/cuda:cuda_graph_annotation_registry",
        "//xla/stream_executor/gpu:scoped_command_buffer_annotation",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",  # build_cleaner: keep
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

xla_test(
    name = "cudnn_flash_attention_test",
    srcs = ["cudnn_flash_attention_test.cc"],
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = ["cuda-only"],
    deps = [
        ":cuda_compute_capability",
        ":cudnn_plugin",
        "//xla/service:platform_util",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:dnn",
        "//xla/stream_executor:engine_options",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream_executor_h",
        "//xla/tsl/protobuf:dnn_proto_cc",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "cubin_or_ptx_image",
    hdrs = ["cubin_or_ptx_image.h"],
    deps = [":cuda_compute_capability"],
)

tf_proto_library(
    name = "compileiq_db_proto",
    srcs = ["compileiq_db.proto"],
    visibility = ["//visibility:private"],
)

cc_library(
    name = "subprocess_compilation",
    srcs = ["subprocess_compilation.cc"],
    hdrs = ["subprocess_compilation.h"],
    data = if_google(
        google_value = [
            "@local_config_cuda//cuda:runtime_fatbinary",
            "@local_config_cuda//cuda:runtime_nvlink",
            "@local_config_cuda//cuda:runtime_ptxas",
        ],
        oss_value = if_cuda_tools(
            [
                "@local_config_cuda//cuda:runtime_fatbinary",
                "@local_config_cuda//cuda:runtime_nvlink",
                "@local_config_cuda//cuda:runtime_ptxas",
            ],
        ),
    ),
    local_defines = if_windows(["PLATFORM_WINDOWS"]),
    tags = [
        "cuda-only",
        "gpu",
    ],
    visibility = internal_visibility([
        "//third_party/py/jax:__subpackages__",
        ":friends",
    ]),
    deps = [
        ":compilation_provider",
        ":cubin_or_ptx_image",
        ":cuda_compute_capability",
        ":ptx_compiler_helpers",
        "//xla:status_macros",
        "//xla:util",
        "//xla/stream_executor:kernel_stats",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor/gpu:gpu_asm_opts",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/platform:subprocess",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@tsl//tsl/platform:cuda_root_path",
        "@tsl//tsl/platform:path",
        "@tsl//tsl/platform:regexp",
    ],
)

# Build each mock CUDA tool directly at bin/<tool> rather than symlinking a
# single binary to a different runfiles depth, so Bazel computes matching
# $ORIGIN RPATHs and stages dynamic runtime dependencies (e.g. libc++).
cc_binary(
    name = "bin/ptxas",
    testonly = True,
    srcs = ["dummy_cuda_binary.cc"],
    deps = ["@com_google_absl//absl/strings"],
)

cc_binary(
    name = "bin/nvlink",
    testonly = True,
    srcs = ["dummy_cuda_binary.cc"],
    deps = ["@com_google_absl//absl/strings"],
)

cc_binary(
    name = "bin/fatbinary",
    testonly = True,
    srcs = ["dummy_cuda_binary.cc"],
    deps = ["@com_google_absl//absl/strings"],
)

cc_binary(
    name = "bin/nvdisasm",
    testonly = True,
    srcs = ["dummy_cuda_binary.cc"],
    deps = ["@com_google_absl//absl/strings"],
)

xla_cc_test(
    name = "subprocess_compilation_no_fakes_test",
    srcs = ["subprocess_compilation_no_fakes_test.cc"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cubin_or_ptx_image",
        ":cuda_compute_capability",
        ":subprocess_compilation",
        "//xla/stream_executor/gpu:gpu_asm_opts",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/status:status_matchers",  # build_cleaner: keep
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
        "@tsl//tsl/platform:path",
    ],
)

xla_cc_test(
    name = "subprocess_compilation_test",
    srcs = ["subprocess_compilation_test.cc"],
    data = [
        ":bin/fatbinary",
        ":bin/nvdisasm",
        ":bin/nvlink",
        ":bin/ptxas",
    ],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":subprocess_compilation",
        "//xla/stream_executor:semantic_version",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",  # build_cleaner: keep
        "@com_google_googletest//:gtest_main",
        "@tsl//tsl/platform:path",
    ],
)

cc_library(
    name = "compilation_options",
    hdrs = ["compilation_options.h"],
    visibility = internal_visibility([
        "//third_party/py/jax:__subpackages__",
        ":friends",
    ]),
    deps = [
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
    ],
)

xla_cc_test(
    name = "compilation_options_test",
    srcs = ["compilation_options_test.cc"],
    deps = [
        ":compilation_options",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "compilation_provider",
    hdrs = ["compilation_provider.h"],
    visibility = internal_visibility([
        "//third_party/py/jax:__subpackages__",
        ":friends",
    ]),
    deps = [
        ":compilation_options",
        ":cuda_compute_capability",
        "//xla/stream_executor:kernel_stats",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "mock_compilation_provider",
    testonly = True,
    hdrs = ["mock_compilation_provider.h"],
    deps = [
        ":compilation_options",
        ":compilation_provider",
        "//xla/stream_executor:device_description",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_for_library",
    ],
)

cc_library(
    name = "subprocess_compilation_provider",
    srcs = ["subprocess_compilation_provider.cc"],
    hdrs = ["subprocess_compilation_provider.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":compilation_options",
        ":compilation_provider",
        ":cuda_compute_capability",
        ":ptx_compiler_helpers",
        ":subprocess_compilation",
        "//xla/stream_executor/gpu:gpu_asm_opts",
        "//xla/tsl/platform:subprocess",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@tsl//tsl/platform:path",
    ],
)

xla_cc_test(
    name = "subprocess_compilation_provider_test",
    srcs = ["subprocess_compilation_provider_test.cc"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":compilation_options",
        ":cuda_compute_capability",
        ":subprocess_compilation_provider",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

# compilation_provider_test is split into two targets since only a subset of the tests need a GPU to run.
cc_library(
    name = "compilation_provider_test_lib",
    testonly = True,
    srcs = ["compilation_provider_test.cc"],
    hdrs = ["compilation_provider_test.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":compilation_options",
        ":compilation_provider",
        ":composite_compilation_provider",
        ":cuda_compute_capability",
        ":cuda_platform",  # buildcleaner: keep
        ":cuda_platform_id",
        ":driver_compilation_provider",
        ":nvjitlink_compilation_provider",
        ":nvjitlink_support",
        ":nvptxcompiler_compilation_provider",
        ":ptx_compiler",
        ":ptx_compiler_support",
        ":subprocess_compilation",
        ":subprocess_compilation_provider",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:semantic_version",
        "//xla/tsl/platform:env",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",  # build_cleaner: keep
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_googletest//:gtest_main",
        "@tsl//tsl/platform:path",
    ],
    alwayslink = True,  # Contains test cases instantiated in the cc_test targets.
)

xla_cc_test(
    name = "compilation_provider_test_without_gpu",
    srcs = ["compilation_provider_test_without_gpu.cc"],
    args = if_google([
        # nvjitlink allocates memory and only keeps a pointer past the usual offset of 1024 bytes;
        # so we need to increase the max pointer offset. -1 means no limit.
        # This is only relevant for Google's HeapLeakChecker. The newer Leak sanitizer doesn't
        # have this issue.
        "--heap_check_max_pointer_offset=-1",
    ]),
    tags = [
        "cuda-only",
        "gpu",
        "nomsan",
    ],
    deps = [
        ":compilation_provider_test_lib",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_cc_test(
    name = "compilation_provider_test_with_gpu",
    srcs = ["compilation_provider_test_with_gpu.cc"],
    tags = [
        "cuda-only",
        "gpu",
        "nomsan",
        "notsan",
        "requires-gpu-sm90",
    ],
    deps = [
        ":compilation_provider_test_lib",
        "@com_google_googletest//:gtest_main",
    ],
)

test_suite(
    name = "compilation_provider_test",
    tags = [
        "cuda-only",
        "gpu",
    ],
    tests = [
        ":compilation_provider_test_with_gpu",
        ":compilation_provider_test_without_gpu",
    ],
)

cc_library(
    name = "nvjitlink_compilation_provider",
    srcs = ["nvjitlink_compilation_provider.cc"],
    hdrs = ["nvjitlink_compilation_provider.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":compilation_options",
        ":compilation_provider",
        ":cuda_compute_capability",
        ":nvjitlink",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor/gpu:gpu_asm_opts",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "nvptxcompiler_compilation_provider",
    srcs = ["nvptxcompiler_compilation_provider.cc"],
    hdrs = ["nvptxcompiler_compilation_provider.h"],
    deps = [
        ":compilation_options",
        ":compilation_provider",
        ":compileiq_db_proto_cc",
        ":cuda_compute_capability",
        ":ptx_compiler",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor/gpu:gpu_asm_opts",
        "//xla/tsl/platform:env",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "composite_compilation_provider",
    srcs = ["composite_compilation_provider.cc"],
    hdrs = ["composite_compilation_provider.h"],
    deps = [
        ":compilation_options",
        ":compilation_provider",
        ":cuda_compute_capability",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
    ],
)

xla_cc_test(
    name = "composite_compilation_provider_test",
    srcs = ["composite_compilation_provider_test.cc"],
    deps = [
        ":compilation_options",
        ":compilation_provider",
        ":composite_compilation_provider",
        ":mock_compilation_provider",
        "//xla/stream_executor:device_description",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",  # build_cleaner: keep
        "@com_google_googletest//:gtest_main",
        "@tsl//tsl/platform:statusor",
        "@tsl//tsl/platform:test",
    ],
)

cc_library(
    name = "driver_compilation_provider",
    srcs = ["driver_compilation_provider.cc"],
    hdrs = ["driver_compilation_provider.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":compilation_options",
        ":compilation_provider",
        ":cuda_compute_capability",
        ":cuda_status",
        ":ptx_compiler_helpers",
        "//xla/stream_executor:activate_context",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor:stream_executor_h",
        "//xla/tsl/cuda",  # buildcleaner: keep
        "//xla/tsl/platform:errors",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/log:vlog_is_on",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

cc_library(
    name = "defer_relocatable_compilation_compilation_provider",
    srcs = ["defer_relocatable_compilation_compilation_provider.cc"],
    hdrs = ["defer_relocatable_compilation_compilation_provider.h"],
    deps = [
        ":compilation_options",
        ":compilation_provider",
        ":cuda_compute_capability",
        "//xla/stream_executor:device_description",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

xla_cc_test(
    name = "defer_relocatable_compilation_compilation_provider_test",
    srcs = ["defer_relocatable_compilation_compilation_provider_test.cc"],
    deps = [
        ":compilation_options",
        ":compilation_provider",
        ":cuda_compute_capability",
        ":defer_relocatable_compilation_compilation_provider",
        ":mock_compilation_provider",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",  # build_cleaner: keep
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "compilation_provider_options",
    srcs = ["compilation_provider_options.cc"],
    hdrs = ["compilation_provider_options.h"],
    visibility = internal_visibility([
        "//third_party/py/jax:__subpackages__",
        ":friends",
    ]),
    deps = [
        "//xla:xla_proto_cc",
        "//xla/stream_executor:stream_executor_h",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/strings:str_format",
    ],
)

xla_cc_test(
    name = "compilation_provider_options_test",
    srcs = ["compilation_provider_options_test.cc"],
    deps = [
        ":compilation_provider_options",
        "//xla:debug_options_flags",
        "//xla:xla_proto_cc",
        "@com_google_absl//absl/hash:hash_testing",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "assemble_compilation_provider",
    srcs = ["assemble_compilation_provider.cc"],
    hdrs = ["assemble_compilation_provider.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    visibility = internal_visibility([
        "//third_party/py/jax:__subpackages__",
        ":friends",
    ]),
    deps = [
        ":compilation_provider",
        ":compilation_provider_options",
        ":composite_compilation_provider",
        ":defer_relocatable_compilation_compilation_provider",
        ":driver_compilation_provider",
        ":nvjitlink",
        ":nvjitlink_compilation_provider",
        ":nvjitlink_known_issues",
        ":nvjitlink_support",
        ":nvptxcompiler_compilation_provider",
        ":ptx_compiler_support",
        ":subprocess_compilation",
        ":subprocess_compilation_provider",
        "//xla:xla_proto_cc",
        "//xla/stream_executor:semantic_version",
        "//xla/tsl/platform:errors",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

xla_cc_test(
    name = "assemble_compilation_provider_test",
    srcs = ["assemble_compilation_provider_test.cc"],
    data = [
        ":bin/nvlink",
        ":bin/ptxas",
    ],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":assemble_compilation_provider",
        ":compilation_provider",
        ":compilation_provider_options",
        ":cuda_platform",
        ":nvjitlink_support",
        ":ptx_compiler_support",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",  # build_cleaner: keep
        "@com_google_googletest//:gtest_main",
        "@tsl//tsl/platform",
        "@tsl//tsl/platform:cuda_root_path",
        "@tsl//tsl/platform:path",
    ],
)

cc_library(
    name = "tma_util",
    srcs = ["tma_util.cc"],
    hdrs = ["tma_util.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        "//xla/stream_executor/gpu:tma_metadata",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

xla_cc_test(
    name = "tma_util_test",
    srcs = ["tma_util_test.cc"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":tma_util",
        "//xla/stream_executor/gpu:tma_metadata",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

cc_library(
    name = "cuda_compute_capability",
    srcs = ["cuda_compute_capability.cc"],
    hdrs = ["cuda_compute_capability.h"],
    visibility = internal_visibility([
        "//third_party/py/jax:__subpackages__",
        ":friends",
    ]),
    deps = [
        ":cuda_compute_capability_proto_cc",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
    ],
)

tf_proto_library(
    name = "cuda_compute_capability_proto",
    srcs = ["cuda_compute_capability.proto"],
    make_default_target_header_only = True,
)

xla_cc_test(
    name = "cuda_compute_capability_test",
    srcs = ["cuda_compute_capability_test.cc"],
    deps = [
        ":cuda_compute_capability",
        ":cuda_compute_capability_proto_cc",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/hash:hash_testing",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",  # build_cleaner: keep
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

generate_compiled_cuda_architectures_header(
    name = "compiled_cuda_architectures_data_h",
    out = "compiled_cuda_architectures_data.h",
    archs = cuda_gpu_architectures(),
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    cuda_enabled = if_cuda_is_configured(
        True,
        no_cuda = False,
    ),
)

cc_library(
    name = "compiled_cuda_architectures_data",
    hdrs = ["compiled_cuda_architectures_data.h"],
    visibility = ["//visibility:private"],
)

cc_library(
    name = "compiled_cuda_architectures",
    srcs = ["compiled_cuda_architectures.cc"],
    hdrs = ["compiled_cuda_architectures.h"],
    deps = [
        ":compiled_cuda_architectures_data",
        ":cuda_compute_capability",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

xla_cc_test(
    name = "compiled_cuda_architectures_test",
    srcs = ["compiled_cuda_architectures_test.cc"],
    local_defines = if_cuda_is_configured(
        ["XLA_TEST_EXPECT_CUDA_ARCHITECTURES=1"],
        no_cuda = ["XLA_TEST_EXPECT_CUDA_ARCHITECTURES=0"],
    ),
    deps = [
        ":compiled_cuda_architectures",
        ":cuda_compute_capability",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cuda_library(
    name = "buffer_comparator_kernel_cuda",
    srcs = [
        "buffer_comparator_kernel_cuda.cu.cc",
        "//xla/stream_executor/gpu:buffer_comparator_kernel_lib.cu.h",
    ],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_platform_id",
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
        "@local_config_cuda//cuda:cuda_headers",
    ],
    alwayslink = 1,
)

cuda_library(
    name = "make_batch_pointers_kernel_cuda",
    srcs = ["make_batch_pointers_kernel_cuda.cu.cc"],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_platform_id",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor/gpu:gpu_kernel_registry",
        "//xla/stream_executor/gpu:make_batch_pointers_kernel",
        "@com_google_absl//absl/base",
    ],
    alwayslink = 1,
)

cuda_library(
    name = "ragged_all_to_all_device_kernel_cuda",
    srcs = [
        "ragged_all_to_all_device_kernel_cuda.cc",
        "//xla/stream_executor/gpu:ragged_all_to_all_device_kernel_lib.cu.h",
    ],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_platform_id",
        "//xla/stream_executor/gpu:gpu_kernel_registry",
        "//xla/stream_executor/gpu:ragged_all_to_all_device_kernel",
        "//xla/tsl/cuda:nccl",
        "@com_google_absl//absl/base",
    ],
    alwayslink = 1,
)

cuda_library(
    name = "ragged_all_to_all_kernel_cuda",
    srcs = [
        "ragged_all_to_all_kernel_cuda.cc",
        "//xla/stream_executor/gpu:ragged_all_to_all_kernel_lib.cu.h",
    ],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_platform_id",
        "//xla/stream_executor/gpu:gpu_kernel_registry",
        "//xla/stream_executor/gpu:ragged_all_to_all_kernel",
        "//xla/tsl/cuda:nccl",
        "@com_google_absl//absl/base",
    ],
    alwayslink = 1,
)

cuda_library(
    name = "collective_signal_cuda",
    hdrs = [
        "collective_signal_cuda.cu.h",
        "//xla/stream_executor/gpu:collective_signal.cu.h",
    ],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        "@local_config_cuda//cuda:cuda_headers",
    ],
    alwayslink = 1,
)

cuda_library(
    name = "multi_gpu_barrier_kernel_cuda",
    srcs = [
        "multi_gpu_barrier_kernel_cuda.cu.cc",
        "//xla/stream_executor/gpu:multi_gpu_barrier_kernel.cu.h",
    ],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":collective_signal_cuda",
        ":cuda_platform_id",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor/gpu:gpu_kernel_registry",
        "//xla/stream_executor/gpu:multi_gpu_barrier_kernel",
        "//xla/tsl/cuda:nccl",
        "@com_google_absl//absl/base",
    ],
    alwayslink = 1,
)

xla_test(
    name = "multi_gpu_barrier_test",
    srcs = ["multi_gpu_barrier_test.cc"],
    backend_tags = {gpu: [
        "multi_gpu",
    ] for gpu in NVIDIA_GPU_BACKENDS},
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = ["cuda-only"],
    deps = [
        ":cuda_platform_id",
        ":multi_gpu_barrier_kernel_cuda",
        "//xla/backends/gpu/collectives:nccl_symmetric_memory",
        "//xla/core/collectives:symmetric_memory",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:kernel",
        "//xla/stream_executor:launch_dim",
        "//xla/stream_executor:memory_allocation",
        "//xla/stream_executor:memory_allocator",
        "//xla/stream_executor:memory_space",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream",
        "//xla/stream_executor/gpu:gpu_kernel_registry",
        "//xla/stream_executor/gpu:multi_gpu_barrier_kernel",
        "//xla/tsl/concurrency:executor",
        "//xla/tsl/concurrency:future",
        "//xla/tsl/cuda:nccl",
        "//xla/tsl/platform:env",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

cuda_library(
    name = "all_reduce_kernel_cuda",
    srcs = [
        "all_reduce_kernel_cuda.cc",
        "//xla/stream_executor/gpu:all_reduce_kernel_lib.cu.h",
    ],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":collective_signal_cuda",
        ":cuda_platform_id",
        "//xla:types",
        "//xla/service:collective_ops_utils",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor/gpu:all_reduce_kernel",
        "//xla/stream_executor/gpu:gpu_kernel_registry",
        "@com_google_absl//absl/base",
        "@local_config_cuda//cuda:cuda_headers",
    ],
    alwayslink = 1,
)

# NVCC from CUDA 12.4 and below doesn't get along with Abseil which gets
# transitively included via the XLA FFI headers. That's why we split
# the logic into 2 targets - the `*_impl_*` target which contains the CUDA
# C++ code and the non-impl target which contains the FFI handle registration.
# This can be merged into a single compilation unit when we don't care about
# compiling with NVCC below version 12.4.1 anymore.
[cuda_library(
    name = "cub_sort_kernel_cuda_type_{}".format(typename),
    srcs = [
        "cub_sort_kernel_cuda.h",
        "cub_sort_kernel_cuda_impl.cu.cc",
    ],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    local_defines = ["CUB_TYPE_" + typename.upper()],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        "@local_config_cuda//cuda:cub_headers",
        "@local_config_cuda//cuda:cuda_headers",
    ],
) for typename in get_cub_sort_kernel_types()]

cc_library(
    name = "cub_sort_kernel_cuda",
    srcs = ["cub_sort_kernel_cuda.cc"],
    hdrs = ["cub_sort_kernel_cuda.h"],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_status",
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
        "@local_config_cuda//cuda:cuda_headers",
    ] + [
        ":cub_sort_kernel_cuda_type_{}".format(typename)
        for typename in get_cub_sort_kernel_types()
    ],
    alwayslink = 1,
)

xla_test(
    name = "cub_sort_kernel_cuda_test",
    srcs = ["cub_sort_kernel_cuda_test.cc"],
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cub_sort_kernel_cuda",
        ":cuda_platform",
        ":cuda_status",
        "//xla:xla_data_proto_cc",
        "//xla/backends/gpu/libraries/cub:cub_support_utils",
        "//xla/ffi",
        "//xla/ffi:call_frame",
        "//xla/ffi:ffi_registry",
        "//xla/ffi:invoke",
        "//xla/ffi/api:c_api",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_googletest//:gtest_main",
    ],
)

cuda_library(
    name = "cub_scan_kernel_cuda_impl",
    srcs = [
        "cub_scan_kernel_cuda.h",
        "cub_scan_kernel_cuda_impl.cu.cc",
    ],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_status",
        "//xla:xla_data_proto_cc",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@local_config_cuda//cuda:cub_headers",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

cc_library(
    name = "cub_scan_kernel_cuda",
    srcs = ["cub_scan_kernel_cuda.cc"],
    hdrs = ["cub_scan_kernel_cuda.h"],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cub_scan_kernel_cuda_impl",
        "//xla:xla_data_proto_cc",
        "//xla/backends/gpu/ffi",
        "//xla/backends/gpu/libraries/cub:cub_support_utils",
        "//xla/ffi",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@local_config_cuda//cuda:cuda_headers",
    ],
    alwayslink = 1,
)

xla_test(
    name = "cub_scan_kernel_cuda_test",
    srcs = ["cub_scan_kernel_cuda_test.cc"],
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cub_scan_kernel_cuda",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_address_allocator",
        "//xla/stream_executor:stream_executor_h",
        "//xla/tsl/lib/core:status_test_util",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",  # build_cleaner: keep
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

cuda_library(
    name = "topk_kernel_cuda",
    srcs = [
        "topk_kernel_cuda_bfloat16.cu.cc",
        "topk_kernel_cuda_common.cu.h",
        "topk_kernel_cuda_float.cu.cc",
    ],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_platform_id",
        "//xla:types",
        "//xla/stream_executor:kernel_symbol_registry",
        "//xla/stream_executor/gpu:gpu_kernel_registry",
        "//xla/stream_executor/gpu:topk_kernel",
        "@com_google_absl//absl/base",
    ],
    alwayslink = 1,
)

cuda_library(
    name = "repeat_buffer_kernel_cuda",
    srcs = [
        "repeat_buffer_kernel_cuda.cc",
        "//xla/stream_executor/gpu:repeat_buffer_kernel.cu.h",
    ],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_platform_id",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor/gpu:gpu_kernel_registry",
        "//xla/stream_executor/gpu:repeat_buffer_kernel",
        "@com_google_absl//absl/base",
    ],
    alwayslink = 1,
)

cuda_library(
    name = "redzone_allocator_kernel_cuda",
    srcs = [
        "redzone_allocator_kernel_cuda.cu.cc",
        "//xla/stream_executor/gpu:redzone_allocator_kernel_lib.cu.h",
    ],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_platform_id",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor/gpu:gpu_kernel_registry",
        "//xla/stream_executor/gpu:redzone_allocator_kernel",
        "@com_google_absl//absl/base",
    ],
    alwayslink = 1,
)

cuda_library(
    name = "gpu_test_kernels_cuda",
    testonly = 1,
    srcs = [
        "gpu_test_kernels_cuda.cu.cc",
        "//xla/stream_executor/gpu:gpu_test_kernels_lib.cu.h",
    ],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    linkstatic = True,
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_platform_id",
        "//xla/stream_executor:kernel_args_packing_spec",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor/gpu:gpu_kernel_registry",
        "//xla/stream_executor/gpu:gpu_test_kernel_traits",
        "@com_google_absl//absl/base",
    ],
    alwayslink = 1,
)

tf_proto_library(
    name = "cuda_runtime_abi_version_proto",
    srcs = ["cuda_runtime_abi_version.proto"],
)

cc_library(
    name = "cuda_runtime_abi_version",
    srcs = ["cuda_runtime_abi_version.cc"],
    hdrs = ["cuda_runtime_abi_version.h"],
    deps = [
        ":cuda_platform_id",
        ":cuda_runtime_abi_version_proto_cc",
        "//xla/stream_executor:platform_id",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor/abi:executable_abi_version",
        "//xla/stream_executor/abi:executable_abi_version_proto_cc",
        "//xla/stream_executor/abi:runtime_abi_version",
        "//xla/stream_executor/abi:runtime_abi_version_proto_cc",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

xla_cc_test(
    name = "cuda_runtime_abi_version_test",
    srcs = ["cuda_runtime_abi_version_test.cc"],
    deps = [
        ":cuda_runtime_abi_version",
        ":cuda_runtime_abi_version_proto_cc",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor/abi:executable_abi_version",
        "//xla/stream_executor/abi:executable_abi_version_proto_cc",
        "//xla/stream_executor/abi:runtime_abi_version_proto_cc",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "cuda_runtime_abi_version_registration",
    srcs = ["cuda_runtime_abi_version_registration.cc"],
    deps = [
        ":cuda_platform_id",
        ":cuda_runtime_abi_version",
        "//xla/stream_executor/abi:runtime_abi_version_manager",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/strings:string_view",
    ],
    alwayslink = 1,
)

cc_library(
    name = "host_callback_registry",
    srcs = ["host_callback_registry.cc"],
    hdrs = ["host_callback_registry.h"],
    deps = [
        "//xla/tsl/platform:env",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@tsl//tsl/profiler/lib:traceme",
    ],
)

xla_cc_test(
    name = "host_callback_registry_test",
    srcs = ["host_callback_registry_test.cc"],
    deps = [
        ":host_callback_registry",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:test_benchmark",
        "//xla/tsl/platform:test_main",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest",
    ],
)

cc_library(
    name = "cudart_kernel_registry_internal",
    srcs = ["cudart_kernel_registry_internal.cc"],
    hdrs = ["cudart_kernel_registry_internal.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    visibility = ["//visibility:private"],
    deps = [
        ":cuda_compute_capability",
        ":cuda_elf_utils",
        "//xla/tsl/util:maybe_owning_span",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:node_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
    ],
)

xla_cc_test(
    name = "cudart_kernel_registry_internal_test",
    srcs = ["cudart_kernel_registry_internal_test.cc"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_compute_capability",
        ":cuda_fatbin",
        ":cudart_kernel_registry_internal",
        "//xla/tsl/platform:env",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@net_zstd//:zstd",
    ],
)

cc_library(
    name = "cudart_kernel_registry",
    srcs = ["cudart_kernel_registry.cc"],
    hdrs = ["cudart_kernel_registry.h"],
    linkstatic = 1,
    tags = [
        "cuda-only",
        "gpu",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":cuda_compute_capability",
        ":cuda_elf_utils",
        ":cudart_kernel_registry_internal",
        "//xla/stream_executor:kernel_spec",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "cuda_fatbin",
    hdrs = ["cuda_fatbin.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
)

cc_library(
    name = "cuda_elf_utils",
    srcs = ["cuda_elf_utils.cc"],
    hdrs = ["cuda_elf_utils.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_compute_capability",
        ":cuda_fatbin",
        "//xla/tsl/platform:lz4",
        "//xla/tsl/util:maybe_owning_span",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@net_zstd//:zstd",
    ],
)

xla_cc_test(
    name = "cuda_elf_utils_test",
    srcs = ["cuda_elf_utils_test.cc"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_compute_capability",
        ":cuda_elf_utils",
        ":cuda_fatbin",
        "//xla/tsl/platform:lz4",
        "//xla/tsl/util:maybe_owning_span",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@net_zstd//:zstd",
    ],
)

embeddable_cuda_library(
    name = "simple_kernel_cuda",
    testonly = 1,
    srcs = ["simple_kernel_cuda.cu.cc"],
    hdrs = ["simple_kernel_cuda.h"],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_status",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:stream",
        "@com_google_absl//absl/status",
        "@local_config_cuda//cuda:cuda_headers",
    ],
    alwayslink = 1,
)

embeddable_cuda_library(
    name = "simple_kernel_no_cudart_cuda",
    testonly = 1,
    srcs = ["simple_kernel_no_cudart_cuda.cu.cc"],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    register_with_cudart = False,
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cuda_status",
        ":simple_kernel_cuda",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:stream",
        "//xla/tsl/cuda:cudart",
        "@com_google_absl//absl/status",
        "@local_config_cuda//cuda:cuda_headers",
    ],
    alwayslink = 1,
)

xla_test(
    name = "cudart_kernel_registry_test",
    srcs = ["cudart_kernel_registry_test.cc"],
    backends = [NVIDIA_GPU_ANY_BACKEND],
    tags = [
        "cuda-only",
    ],
    deps = [
        ":cuda_compute_capability",
        ":cuda_elf_utils",
        ":cuda_platform",
        ":cudart_kernel_registry",
        ":simple_kernel_cuda",
        ":simple_kernel_no_cudart_cuda",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:kernel",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor:launch_dim",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor:typed_kernel_factory",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

cc_library(
    name = "cuda_graph_annotation_registry",
    srcs = ["cuda_graph_annotation_registry.cc"],
    hdrs = ["cuda_graph_annotation_registry.h"],
    deps = [
        "//xla/stream_executor:semantic_version",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
    ],
)

xla_cc_test(
    name = "cuda_graph_annotation_registry_test",
    srcs = ["cuda_graph_annotation_registry_test.cc"],
    deps = [
        ":cuda_graph_annotation_registry",
        "//xla/stream_executor:semantic_version",
        "//xla/tsl/platform:env",
        "@com_google_absl//absl/base:log_severity",
        "@com_google_absl//absl/log:scoped_mock_log",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "bfc_allocator_multigpu_test",
    timeout = "moderate",
    srcs = ["bfc_allocator_multigpu_test.cc"],
    backend_tags = {gpu: ["multi_gpu"] for gpu in NVIDIA_GPU_BACKENDS},
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = ["cuda-only"],
    deps = [
        ":cuda_platform_id",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/gpu:gpu_executor_header",
        "//xla/stream_executor/integrations:device_mem_allocator",
        "//xla/tsl/cuda:nccl",
        "//xla/tsl/framework:bfc_allocator",
        "//xla/tsl/framework:device_id",
        "//xla/tsl/platform:env",
        "@com_google_googletest//:gtest_main",
        "@local_config_cuda//cuda:cuda_headers",
    ] + if_google(["//xla/tsl/framework:allocator"]),
)

xla_test(
    name = "bfc_allocator_test",
    srcs = ["bfc_allocator_test.cc"],
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = ["cuda-only"],
    deps = [
        ":cuda_platform_id",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/integrations:device_mem_allocator",
        "//xla/tsl/framework:bfc_allocator",
        "//xla/tsl/framework:device_id",
        "@com_google_googletest//:gtest_main",
        "@local_config_cuda//cuda:cuda_headers",
    ] + if_google(["//xla/tsl/framework:allocator"]),
)
