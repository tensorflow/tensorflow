# Copyright 2026 The OpenXLA Authors.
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
load("@local_config_rocm//rocm:build_defs.bzl", "if_rocm_is_configured")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@xla//third_party/rules_python/python:py_binary.bzl", "py_binary")
load("@xla//third_party/rules_python/python:py_library.bzl", "py_library")
load("@xla//third_party/rules_python/python:py_test.bzl", "py_test")
load(
    "//xla:xla.default.bzl",
    "xla_cc_binary",
    "xla_cc_test",
)
load("//xla/tsl/platform:build_config.bzl", "tf_proto_library")
load(
    "//xla/tsl/platform/default:cuda_build_defs.bzl",
    "if_cuda_is_configured",
)

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = ["//xla:internal"],
    licenses = ["notice"],
)

tf_proto_library(
    name = "config_estimates_proto",
    srcs = ["config_estimates.proto"],
    deps = [
        "//xla/core/autotuner:backend_config_proto",
        "//xla/core/autotuner:backends_proto",
        "@com_google_protobuf//:duration_proto",
    ],
)

cc_library(
    name = "get_backend_estimates_lib",
    srcs = ["get_backend_estimates.cc"],
    hdrs = ["get_backend_estimates.h"],
    tags = ["gpu"],
    deps = [
        ":config_estimates_proto_cc",
        "//xla:autotune_cache_proto_cc",
        "//xla:status_macros",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu:gpu_compiler",
        "//xla/backends/gpu/codegen/emitters:mlir_kernel_emitter",
        "//xla/backends/gpu/hlo/transforms:config_assigner_pass",
        "//xla/backends/gpu/target_config",
        "//xla/core:mlir_context_pool",
        "//xla/core/autotuner:autotune_fingerprint",
        "//xla/core/autotuner:autotuning_proto_cc",
        "//xla/core/autotuner:backend_config_proto_cc",
        "//xla/core/autotuner:backends_proto_cc",
        "//xla/core/autotuner:codegen_backend",
        "//xla/hlo/analysis:alias_info",
        "//xla/hlo/analysis/indexing:symbolic_map",
        "//xla/hlo/ir:hlo",
        "//xla/service:compiler",
        "//xla/service:platform_util",
        "//xla/stream_executor:platform",
        "//xla/tsl/platform:env",
        "//xla/tsl/util/proto:proto_utils",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@llvm-project//mlir:IR",
        "@tsl//tsl/platform:protobuf",
    ] + if_cuda_is_configured([
        "//xla/backends/gpu:nvptx_compiler",  # buildcleaner: keep
        "//xla/stream_executor:cuda_platform",  # buildcleaner: keep
    ]) + if_rocm_is_configured([
        "//xla/backends/gpu:amdgpu_compiler",  # buildcleaner: keep
        "//xla/stream_executor:rocm_platform",  # buildcleaner: keep
    ]),
)

xla_cc_binary(
    name = "get_backend_estimates",
    srcs = ["get_backend_estimates_main.cc"],
    tags = ["gpu"],
    deps = [
        ":config_estimates_proto_cc",
        ":get_backend_estimates_lib",
        "//xla:debug_options_flags",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/target_config",
        "//xla/core/autotuner:autotuning_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/tools:hlo_module_loader",
        "//xla/tsl/platform:env",
        "//xla/tsl/util:command_line_flags",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@tsl//tsl/platform:platform_port",
        "@tsl//tsl/platform:protobuf",
    ],
)

build_test(
    name = "get_backend_estimates_build_test",
    tags = ["gpu"],
    targets = [":get_backend_estimates"],
)

xla_cc_test(
    name = "get_backend_estimates_test",
    srcs = ["get_backend_estimates_test.cc"],
    # Needs GPU build configuration for NVPTX/AMDGPU compiler and CUDA/ROCm deps.
    tags = [
        "gpu",
        "nomsan",  # Pulls in precompiled NVIDIA libraries which cause false positives in MSan.
    ],
    deps = [
        ":config_estimates_proto_cc",
        ":get_backend_estimates_lib",
        "//xla:debug_options_flags",
        "//xla/backends/gpu/target_config",
        "//xla/core/autotuner:autotune_fingerprint",
        "//xla/core/autotuner:autotuning_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/parser:hlo_parser",
        "//xla/service:platform_util",
        "//xla/stream_executor:device_description_proto_cc",
        "//xla/tsl/platform:env",
        "//xla/tsl/testing:temporary_directory",
        "//xla/tsl/util/proto:parse_text_proto",
        "//xla/tsl/util/proto:proto_matchers",
        "//xla/tsl/util/proto:proto_utils",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_main",
        "@tsl//tsl/platform:path",
    ],
)

py_library(
    name = "model_eval_lib",
    srcs = ["model_eval.py"],
    strict_deps = True,
    type_checking = True,
    deps = [
        ":config_estimates_proto_py_proto",
        "//xla/core/autotuner:autotuning_proto_py_proto",
        "//xla/core/autotuner:backends_proto_py_proto",
        "@absl_py//absl:app",
        "@absl_py//absl/flags",
        "@com_google_protobuf//:protobuf_python",
    ],
)

py_binary(
    name = "model_eval",
    srcs = ["model_eval.py"],
    data = [":get_backend_estimates"],
    main = "model_eval.py",
    strict_deps = True,
    tags = ["gpu"],
    type_checking = True,
    deps = [":model_eval_lib"],
)

py_test(
    name = "model_eval_test",
    srcs = ["model_eval_test.py"],
    strict_deps = True,
    type_checking = True,
    deps = [
        ":config_estimates_proto_py_proto",
        ":model_eval_lib",
        "//xla/core/autotuner:autotuning_proto_py_proto",
        "//xla/core/autotuner:backend_config_proto_py_proto",
        "//xla/core/autotuner:backends_proto_py_proto",
        "@absl_py//absl:app",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:flagsaver",
        "@absl_py//absl/testing:parameterized",
        "@com_google_protobuf//:protobuf_python",
    ],
)
