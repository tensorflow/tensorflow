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
load("@xla//third_party/rules_python/python:py_binary.bzl", "py_binary")
load("@xla//third_party/rules_python/python:py_library.bzl", "py_library")
load("@xla//third_party/rules_python/python:py_test.bzl", "py_test")
load("//xla:xla.default.bzl", "xla_cc_binary")
load(
    "//xla/tsl/platform/default:cuda_build_defs.bzl",
    "if_cuda_is_configured",
)

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    licenses = ["notice"],
)

package_group(
    name = "codegen_tests",
    packages = [
        "//xla/backends/gpu/codegen/...",
        "//xla/codegen/emitters/tests",
    ],
)

cc_library(
    name = "test_lib",
    testonly = 1,
    srcs = ["test_lib.cc"],
    hdrs = ["test_lib.h"],
    visibility = [":codegen_tests"],
    deps = [
        "//xla:status_macros",
        "//xla/backends/gpu/codegen:fusions",
        "//xla/backends/gpu/codegen/emitters:mlir_kernel_emitter",
        "//xla/backends/gpu/hlo/analysis:hlo_fusion_analysis",
        "//xla/hlo/ir:hlo",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:gpu_device_info_for_tests",
        "@com_google_absl//absl/status:statusor",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:VectorDialect",
    ],
)

xla_cc_binary(
    name = "gpu_fusion_to_mlir",
    testonly = 1,
    srcs = ["fusion_to_mlir.cc"],
    # We want to use this tool for lit tests. Due to hermetic cuda, we need to
    # set linkopts in such a way that dynamic libraries are found, which are
    # symlinked from the lit_lib directory.
    linkopts = ["-Wl,-rpath,$$ORIGIN/../lit_lib"],
    visibility = [":codegen_tests"],
    deps = [
        ":test_lib",
        "//xla/codegen/emitters:kernel_arguments",
        "//xla/codegen/emitters:symbolic_expr_context_mlir",
        "//xla/codegen/tools:test_lib",
        "//xla/hlo/analysis:symbolic_map",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@llvm-project//llvm:Support",
        "@tsl//tsl/platform:platform_port",
    ],
)

xla_cc_binary(
    name = "fusion_to_tensorir",
    testonly = 1,
    srcs = ["fusion_to_tensorir.cc"],
    linkopts = ["-Wl,-rpath,$$ORIGIN/../lit_lib"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    visibility = [":codegen_tests"],
    deps = [
        "//xla/backends/gpu/codegen/tensor_ir:hlo_to_tensor_ir",
        "//xla/backends/gpu/codegen/tensor_ir:support",
        "//xla/hlo/ir:hlo",
        "//xla/service/llvm_ir:llvm_util",
        "//xla/tools:hlo_module_loader",
        "@com_google_absl//absl/status:statusor",
        "@cuda_tile//:CudaTileDialect",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:MlirTranslateMain",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:TranslateLib",
        "@tensor_ir//:NVTensorIRCompilerOptions",
        "@tensor_ir//:NVTensorIRCudaTilePipelines",
        "@tensor_ir//:NVTensorIRDialect",
    ],
)

xla_cc_binary(
    name = "gpu_test_correctness",
    testonly = 1,
    srcs = ["gpu_test_correctness.cc"],
    # We want to use this tool for lit tests. Due to hermetic cuda, we need to
    # set linkopts in such a way that dynamic libraries are found, which are
    # symlinked from the lit_lib directory.
    linkopts = ["-Wl,-rpath,$$ORIGIN/../lit_lib"],
    visibility = [":codegen_tests"],
    deps = [
        ":test_lib",
        "//xla:debug_options_flags",
        "//xla:error_spec",
        "//xla:shape_util",
        "//xla/backends/gpu/hlo/analysis:hlo_fusion_analysis",
        "//xla/codegen/emitters:symbolic_expr_context_mlir",
        "//xla/codegen/tools:test_lib",
        "//xla/hlo/analysis:indexing_analysis",
        "//xla/hlo/analysis:indexing_test_utils",
        "//xla/hlo/analysis:symbolic_map",
        "//xla/service:gpu_plugin",
        "//xla/tests:hlo_pjrt_interpreter_reference_mixin",
        "//xla/tests:hlo_pjrt_test_base",
        "//xla/tests:pjrt_gpu_client_registry",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
        "@llvm-project//llvm:Support",
    ] + if_cuda_is_configured([
        "//xla/stream_executor/cuda:all_runtime",
    ]) + if_rocm_is_configured([
        "//xla/stream_executor/rocm:all_runtime",
    ]) + if_sycl_is_configured([
        "//xla/stream_executor/sycl:all_runtime",
    ]),
)

xla_cc_binary(
    name = "fusion_wrapper",
    testonly = 1,
    srcs = ["fusion_wrapper.cc"],
    visibility = ["//visibility:private"],
    deps = [
        "//xla/codegen/tools:test_lib",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@llvm-project//llvm:Support",
        "@tsl//tsl/platform:platform_port",
    ],
)

py_binary(
    name = "ncu_rep",
    srcs = ["ncu_rep.py"],
    strict_deps = True,
    type_checking = False,
    deps = [
        ":ncu_rep_lib",
        "@absl_py//absl:app",
        "@absl_py//absl/flags",
    ],
)

py_library(
    name = "ncu_rep_lib",
    srcs = ["ncu_rep_lib.py"],
    strict_deps = True,
    type_checking = False,
    deps = ["@absl_py//absl:app"],
)

py_test(
    name = "ncu_rep_test",
    srcs = ["ncu_rep_test.py"],
    strict_deps = True,
    type_checking = False,
    deps = [
        ":ncu_rep_lib",
        "@absl_py//absl/testing:absltest",
    ],
)
