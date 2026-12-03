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
    "//xla:xla.default.bzl",
    "xla_cc_test",
)
load(
    "//xla/tests:build_defs.bzl",
    "GPU_BACKENDS",
    "GPU_DEFAULT_BACKENDS",
    "xla_test",
)
load(
    "//xla/tsl:tsl.bzl",
    "if_google",
)
load("//xla/tsl/platform:rules_cc.bzl", "cc_library")

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "pjrt_c_api_cross_host_transfer_extension",
    srcs = ["pjrt_c_api_cross_host_transfers_extension.cc"],
    hdrs = ["pjrt_c_api_cross_host_transfers_extension.h"],
    deps = [
        "//xla:future",
        "//xla:shape_util",
        "//xla/pjrt:pjrt_client",
        "//xla/pjrt:pjrt_common",
        "//xla/pjrt/c:pjrt_c_api_hdrs",
        "//xla/pjrt/c:pjrt_c_api_helpers",
        "//xla/pjrt/c:pjrt_c_api_status_utils",
        "//xla/pjrt/c:pjrt_c_api_wrapper_impl",
        "//xla/runtime:device_id",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

xla_cc_test(
    name = "pjrt_c_api_cross_host_transfers_extension_test",
    srcs = ["pjrt_c_api_cross_host_transfers_extension_test.cc"],
    deps = [
        ":pjrt_c_api_cross_host_transfer_extension",
        "//xla:future",
        "//xla:literal_util",
        "//xla/pjrt:pjrt_client",
        "//xla/pjrt/c:pjrt_c_api_hdrs",
        "//xla/pjrt/c:pjrt_c_api_wrapper_impl",
        "//xla/pjrt/plugin/xla_cpu:cpu_client_options",
        "//xla/pjrt/plugin/xla_cpu:xla_cpu_pjrt_client",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "pjrt_c_api_cross_host_transfers_extension_gpu_test",
    srcs = ["pjrt_c_api_cross_host_transfers_extension_gpu_test.cc"],
    backend_env = {
        gpu: {
            # Due to b/590583645.
            "XLA_FLAGS": "--xla_gpu_memory_fraction_policy=0.1",
        }
        for gpu in [
            "gb300",
            "vr_nvl72",
        ]
    },
    backend_tags = {gpu: [
        "multi_gpu",
        "no_oss",
    ] for gpu in GPU_BACKENDS} | {"h100": [
        "full",
        "multi_gpu",
        "no_oss",
    ]},
    backends = GPU_DEFAULT_BACKENDS,
    tags = if_google([
        "config-cuda-only",
    ]),
    deps = [
        ":pjrt_c_api_cross_host_transfer_extension",
        "//xla:future",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla/backends/gpu/tests:multi_process_gpu_test_base",
        "//xla/backends/gpu/tests:multi_process_gpu_test_main",
        "//xla/client:client_library",
        "//xla/pjrt:pjrt_client",
        "//xla/pjrt:pjrt_common",
        "//xla/pjrt/c:pjrt_c_api_gpu",
        "//xla/pjrt/c:pjrt_c_api_hdrs",
        "//xla/pjrt/c:pjrt_c_api_helpers",
        "//xla/pjrt/c:pjrt_c_api_status_utils",
        "//xla/pjrt/c:pjrt_c_api_wrapper_impl",
        "//xla/tests:literal_test_util",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
    ],
)
