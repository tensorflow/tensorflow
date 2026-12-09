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

load("//xla:xla.default.bzl", "xla_cc_test")
load("//xla/megascale:package_groups.bzl", "megascale_package_groups")
load("//xla/tsl:tsl.bzl", "internal_visibility")
load("//xla/tsl:tsl.default.bzl", "get_compatible_with_libtpu_portable")
load("//xla/tsl/platform:rules_cc.bzl", "cc_library")

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = internal_visibility([":internal"]),
    licenses = ["notice"],
)

megascale_package_groups()

cc_library(
    name = "megascale_c_api_client",
    srcs = ["megascale_c_api_client.cc"],
    hdrs = ["megascale_c_api_client.h"],
    compatible_with = get_compatible_with_libtpu_portable(),
    deps = [
        ":c_api_megascale_error_aggregator",
        ":megascale_types",
        "//xla:future",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla/backends/cpu/collectives:cpu_collectives",
        "//xla/core/collectives:clique_id",
        "//xla/core/collectives:clique_key",
        "//xla/core/collectives:communicator",
        "//xla/core/collectives:rank_id",
        "//xla/core/collectives:reduction_kind",
        "//xla/megascale:addresses_proto_cc",
        "//xla/megascale:dcn_topology_proto_cc",
        "//xla/megascale:megascale_runtime_error_overlay_proto_cc",
        "//xla/pjrt:pjrt_api",
        "//xla/pjrt:pjrt_compiler",
        "//xla/pjrt:pjrt_executable",
        "//xla/pjrt/c:pjrt_c_api_collectives_extension_hdrs",
        "//xla/pjrt/c:pjrt_c_api_hdrs",
        "//xla/pjrt/c:pjrt_c_api_helpers",
        "//xla/pjrt/c:pjrt_c_api_megascale_extension_hdrs",
        "//xla/pjrt/c:pjrt_c_api_multi_slice_extension_hdrs",
        "//xla/pjrt/c:pjrt_c_api_status_utils",
        "//xla/pjrt/c_api_client:pjrt_c_api_client",
        "//xla/pjrt/c_api_client:pjrt_c_api_multi_slice_config",
        "//xla/pjrt/plugin:plugin_names",
        "//xla/service:collective_rendezvous",
        "//xla/stream_executor:device_address",
        "//xla/tsl/concurrency:ref_count",
        "//xla/tsl/platform:logging",
        "//xla/tsl/platform:macros",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/util:no_cfi_call",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@tsl//tsl/platform:casts",
    ],
)

cc_library(
    name = "c_api_megascale_error_aggregator",
    srcs = ["c_api_megascale_error_aggregator.cc"],
    hdrs = ["c_api_megascale_error_aggregator.h"],
    compatible_with = get_compatible_with_libtpu_portable(),
    deps = [
        "//xla/megascale:megascale_runtime_error_overlay_proto_cc",
        "//xla/pjrt/c:pjrt_c_api_hdrs",
        "//xla/pjrt/c:pjrt_c_api_megascale_extension_hdrs",
        "//xla/pjrt/c:pjrt_c_api_status_utils",
        "//xla/tsl/util:no_cfi_call",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "megascale_types",
    srcs = ["megascale_types.cc"],
    hdrs = ["megascale_types.h"],
    visibility = internal_visibility([
        ":internal",
        "//pathways:__subpackages__",
        "//xla/pjrt/c_api_client:__subpackages__",
    ]),
    deps = [
        "//xla/megascale:addresses_proto_cc",
        "//xla/megascale:dcn_topology_proto_cc",
        "//xla/pjrt:pjrt_api",
        "//xla/pjrt/c:pjrt_c_api_hdrs",
        "//xla/pjrt/c:pjrt_c_api_helpers",
        "//xla/pjrt/c:pjrt_c_api_megascale_extension_hdrs",
        "//xla/pjrt/c:pjrt_c_api_status_utils",
        "//xla/pjrt/plugin:plugin_names",
        "//xla/tsl/platform:logging",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/util:no_cfi_call",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/time",
    ],
)

xla_cc_test(
    name = "megascale_c_api_client_test",
    srcs = ["megascale_c_api_client_test.cc"],
    compatible_with = get_compatible_with_libtpu_portable(),
    tags = ["no_oss"],
    deps = [
        ":megascale_c_api_client",
        "//xla/megascale:addresses_proto_cc",
        "//xla/megascale:dcn_topology_proto_cc",
        "//xla/megascale:megascale_runtime_error_overlay_proto_cc",
        "//xla/pjrt:pjrt_api",
        "//xla/pjrt:pjrt_executable",
        "//xla/pjrt/c:pjrt_c_api_hdrs",
        "//xla/pjrt/c:pjrt_c_api_helpers",
        "//xla/pjrt/c:pjrt_c_api_megascale_extension_hdrs",
        "//xla/pjrt/c:pjrt_c_api_multi_slice_internal_types",
        "//xla/pjrt/plugin:plugin_names",
        "//xla/pjrt/plugin/xla_tpu:tpu_static_registration",
        "//xla/pjrt/plugin/xla_tpu:xla_tpu_pjrt_client",
        "//xla/tsl/concurrency:ref_count",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_main",
    ],
)
