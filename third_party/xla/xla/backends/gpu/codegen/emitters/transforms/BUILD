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

load("@llvm-project//mlir:tblgen.bzl", "gentbl_cc_library")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("//xla:xla.default.bzl", "xla_cc_test")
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

gentbl_cc_library(
    name = "passes_inc_gen",
    tbl_outs = {"passes.h.inc": [
        "-gen-pass-decls",
        "-name=GpuFusionTransforms",
    ]},
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "passes.td",
    visibility = ["//visibility:private"],
    deps = ["@llvm-project//mlir:PassBaseTdFiles"],
)

cc_library(
    name = "nontemporal_hint_targets",
    srcs = ["nontemporal_hint_targets.cc"],
    hdrs = ["nontemporal_hint_targets.h"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        "//xla/stream_executor:device_description",
        "//xla/stream_executor/rocm:rocm_compute_capability",
    ],
)

xla_cc_test(
    name = "nontemporal_hint_targets_test",
    srcs = ["nontemporal_hint_targets_test.cc"],
    deps = [
        ":nontemporal_hint_targets",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor/rocm:rocm_compute_capability",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "passes",
    srcs = [
        "convert_float_amd.cc",
        "convert_float_nvidia.cc",
        "convert_index_type.cc",
        "flatten_tensors.cc",
        "insert_pdl_ops.cc",
        "lower_pdl_ops.cc",
        "lower_shuffle_reduce.cc",
        "lower_tensors.cc",
        "lower_xla_shared.cc",
        "optimize_loops.cc",
        "peel_loops.cc",
        "promote_shuffle_to_dpp.cc",
        "recover_exp2.cc",
        "simplify_arith.cc",
        "vectorize_loads_stores.cc",
        "virtualize_sub_kernel.cc",
    ],
    hdrs = ["passes.h"],
    deps = [
        ":nontemporal_hint_targets",
        ":passes_inc_gen",
        "//xla:frontend_attributes",
        "//xla:util",
        "//xla/backends/gpu/codegen/emitters/ir:xla_gpu",
        "//xla/backends/gpu/hlo/analysis:gpu_fusible",
        "//xla/codegen/emitters/ir:xla",
        "//xla/codegen/emitters/transforms:atomic_rmw_utils",
        "//xla/codegen/emitters/transforms:flatten_tensors_common",
        "//xla/codegen/emitters/transforms:lower_tensors_common",
        "//xla/codegen/emitters/transforms:simplify_arith_pass",
        "//xla/hlo/analysis:indexing_analysis",
        "//xla/hlo/analysis:symbolic_map",
        "//xla/hlo/analysis/indexing:symbolic_map",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:device_description_proto_cc",
        "//xla/stream_executor:gpu_compute_capability",
        "//xla/stream_executor:gpu_compute_capability_proto_cc",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/stream_executor/rocm:rocm_compute_capability",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/numeric:bits",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_protobuf//:protobuf",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:AMDGPUDialect",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:ComplexDialect",
        "@llvm-project//mlir:ControlFlowDialect",
        "@llvm-project//mlir:DataLayoutInterfaces",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:FunctionInterfaces",
        "@llvm-project//mlir:GPUDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:LLVMDialect",
        "@llvm-project//mlir:MathDialect",
        "@llvm-project//mlir:MathTransforms",
        "@llvm-project//mlir:NVVMDialect",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:ROCDLDialect",
        "@llvm-project//mlir:SCFDialect",
        "@llvm-project//mlir:SCFUtils",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:TensorDialect",
        "@llvm-project//mlir:TransformUtils",
        "@llvm-project//mlir:VectorDialect",
    ],
)

gentbl_cc_library(
    name = "lower_to_llvm_inc_gen",
    compatible_with = get_compatible_with_portable(),
    tbl_outs = {"lower_to_llvm.h.inc": [
        "-gen-pass-decls",
        "-name=GpuLowerToLLVM",
    ]},
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "lower_to_llvm.td",
    visibility = ["//visibility:private"],
    deps = ["@llvm-project//mlir:PassBaseTdFiles"],
)

cc_library(
    name = "lower_to_llvm_pass",
    srcs = ["lower_to_llvm.cc"],
    hdrs = ["lower_to_llvm.h"],
    deps = [
        ":lower_to_llvm_inc_gen",
        "//xla/codegen/emitters/transforms:lower_to_llvm_common",
        "//xla/stream_executor:gpu_compute_capability",
        "//xla/stream_executor:gpu_compute_capability_proto_cc",
        "//xla/stream_executor/rocm:rocm_compute_capability",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_protobuf//:protobuf",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:AMDGPUDialect",
        "@llvm-project//mlir:AMDGPUToROCDL",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:GPUToLLVMSPVTransforms",
        "@llvm-project//mlir:GPUToNVVMTransforms",
        "@llvm-project//mlir:GPUToROCDLTransforms",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:LLVMCommonConversion",
        "@llvm-project//mlir:LLVMDialect",
        "@llvm-project//mlir:MathDialect",
        "@llvm-project//mlir:NVVMDialect",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:ROCDLDialect",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:TransformUtils",
    ],
)
