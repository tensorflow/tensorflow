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
load("//xla:xla.default.bzl", "xla_cc_test")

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
    name = "gpu_pipeline",
    srcs = ["gpu_pipeline.cc"],
    hdrs = ["gpu_pipeline.h"],
    deps = [
        "//xla:xla_proto_cc",
        "//xla/hlo/analysis:hlo_dataflow_analysis",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/pass:hlo_pass_context",
        "//xla/hlo/pass:hlo_pass_options",
        "//xla/hlo/pass:hlo_pipeline_editor",
        "//xla/hlo/pass:hlo_pipeline_proto_cc",
        "//xla/hlo/transforms/simplifiers:algebraic_simplifier",
        "//xla/hlo/transforms/simplifiers:while_loop_constant_sinking",
        "//xla/service:gpu_topology",
        "//xla/service:hlo_module_config",
        "//xla/stream_executor:device_description",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
    ],
)

# Links the HloPassRegistry registrations of the passes in
# GetDefaultCompilationPipeline. gpu_pipeline_test checks that the list is
# complete.
cc_library(
    name = "gpu_pipeline_passes",
    deps = [
        "//xla/backends/gpu/hlo/transforms:algebraic_simplifier",
        "//xla/backends/gpu/hlo/transforms:composite_rewriter",
        "//xla/backends/gpu/hlo/transforms:cudnn_custom_call_converter",
        "//xla/backends/gpu/hlo/transforms:erase_xla_late_frontend_attributes",
        "//xla/core/host_offloading:hlo_host_device_type_call_wrapper",
        "//xla/hlo/transforms:call_inliner",
        "//xla/hlo/transforms:convert_memory_placement_to_internal_annotations",
        "//xla/hlo/transforms:nullary_function_wrap_inliner",
        "//xla/hlo/transforms:sharding_propagation",
        "//xla/hlo/transforms:sharding_remover",
        "//xla/hlo/transforms:topk_rewriter",
        "//xla/hlo/transforms/collectives:collective_permute_cse",
        "//xla/hlo/transforms/expanders:gather_expander",
        "//xla/hlo/transforms/expanders:scatter_expander",
        "//xla/hlo/transforms/simplifiers:conditional_canonicalizer",
        "//xla/hlo/transforms/simplifiers:conditional_simplifier",
        "//xla/hlo/transforms/simplifiers:flatten_call_graph",
        "//xla/hlo/transforms/simplifiers:hlo_constant_folding",
        "//xla/hlo/transforms/simplifiers:hlo_constant_splitter",
        "//xla/hlo/transforms/simplifiers:hlo_dce",
        "//xla/hlo/transforms/simplifiers:recognize_reduce_window",
        "//xla/hlo/transforms/simplifiers:reshape_mover",
        "//xla/hlo/transforms/simplifiers:sort_simplifier",
        "//xla/hlo/transforms/simplifiers:tuple_simplifier",
        "//xla/hlo/transforms/simplifiers:while_loop_constant_sinking",
        "//xla/hlo/transforms/simplifiers:while_loop_simplifier",
        "//xla/hlo/transforms/simplifiers:zero_sized_hlo_elimination",
        "//xla/service/spmd:collective_permute_motion",
        "//xla/service/spmd:spmd_partitioner",
        "//xla/service/spmd/shardy:shardy_manual_computation_inliner",
        "//xla/service/spmd/shardy:shardy_xla_pass",
    ],
)

xla_cc_test(
    name = "gpu_pipeline_test",
    srcs = ["gpu_pipeline_test.cc"],
    deps = [
        ":gpu_pipeline",
        ":gpu_pipeline_passes",  # keep -- buildcleaner: keep: links HloPassRegistry factories
        "//xla:shape_util",
        "//xla:status_macros",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/core/host_offloading:hlo_host_device_type_call_wrapper",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/pass:hlo_pass_context",
        "//xla/hlo/pass:hlo_pass_options",
        "//xla/hlo/pass:hlo_pass_pipeline",
        "//xla/hlo/pass:hlo_pass_registry",
        "//xla/hlo/pass:hlo_pipeline_builder",
        "//xla/hlo/pass:hlo_pipeline_proto_cc",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/hlo/testlib:pattern_matcher_gmock",
        "//xla/hlo/transforms/simplifiers:algebraic_simplifier",
        "//xla/hlo/transforms/simplifiers:while_loop_constant_sinking",
        "//xla/service:gpu_topology",
        "//xla/service:hlo_module_config",
        "//xla/service:pattern_matcher",
        "//xla/service/spmd/shardy:constants",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:gpu_device_info_for_tests",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)
