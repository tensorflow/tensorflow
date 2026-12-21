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
load(
    "//xla/tests:build_defs.bzl",
    "AMD_GPU_ANY_BACKEND",
    "INTEL_GPU_ANY_BACKEND",
    "xla_test",
)
load("//xla/tsl:tsl.bzl", "if_google", "internal_visibility")
load("//xla/tsl:tsl.default.bzl", "get_compatible_with_portable")
load("//xla/tsl/util:cc_embed_data.bzl", "cc_embed_data")

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = [
        "//xla:__subpackages__",
    ],
    licenses = ["notice"],
)

filegroup(
    name = "all_gpu_specs",
    data = glob(["specs/*.txtpb"]),
)

exports_files(glob([
    "specs/*.txtpb",
]))

cc_embed_data(
    name = "embed_gpu_specs",
    srcs = glob(["specs/*.txtpb"]),
    outs = [
        "embed_gpu_specs.cc",
        "embed_gpu_specs.h",
    ],
    compatible_with = get_compatible_with_portable() + if_google(["//buildenv/target:libtpu"]),
    embedopts = ["--namespace=xla::gpu"],
    flatten = True,
)

cc_library(
    name = "target_config",
    srcs = ["target_config.cc"],
    hdrs = ["target_config.h"],
    compatible_with = get_compatible_with_portable() + if_google(["//buildenv/target:libtpu"]),
    deps = [
        ":embed_gpu_specs",
        "//xla:status_macros",
        "//xla:xla_proto_cc",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:device_description_proto_cc",
        "//xla/stream_executor:dnn",
        "//xla/stream_executor:gpu_compute_capability",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor:target_gpu_compute_capability",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/stream_executor/cuda:cuda_compute_capability_proto_cc",
        "//xla/stream_executor/rocm:rocm_compute_capability",
        "//xla/stream_executor/sycl:oneapi_compute_capability",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_protobuf//:protobuf",
    ],
)

xla_cc_test(
    name = "target_config_test",
    srcs = ["target_config_test.cc"],
    deps = [
        ":target_config",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:device_description_proto_cc",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor:target_gpu_compute_capability",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/stream_executor/cuda:cuda_compute_capability_proto_cc",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:status_matchers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
        "@com_google_protobuf//:protobuf",
        "@tsl//tsl/platform:path",
    ],
)

cc_library(
    name = "cudnn_device_props_json",
    srcs = ["cudnn_device_props_json.cc"],
    hdrs = ["cudnn_device_props_json.h"],
    compatible_with = get_compatible_with_portable() + if_google(["//buildenv/target:libtpu"]),
    deps = [
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:dnn",
        "@com_google_absl//absl/strings:str_format",
    ],
)

xla_cc_test(
    name = "cudnn_device_props_json_test",
    srcs = ["cudnn_device_props_json_test.cc"],
    deps = [
        ":cudnn_device_props_json",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:device_description_proto_cc",
        "@com_google_googletest//:gtest_main",
        "@jsoncpp_git//:jsoncpp",
    ],
)

cc_library(
    name = "cudnn_device_props",
    srcs = ["cudnn_device_props.cc"],
    hdrs = ["cudnn_device_props.h"],
    compatible_with = get_compatible_with_portable(),
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cudnn_device_props_json",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor/cuda:cudnn_frontend_helpers",
        "@com_google_absl//absl/status:statusor",
        "@cudnn_frontend_archive//:cudnn_frontend",
    ],
)

cc_library(
    name = "cudnn_device_props_test_util",
    testonly = True,
    srcs = ["cudnn_device_props_test_util.cc"],
    hdrs = ["cudnn_device_props_test_util.h"],
    compatible_with = get_compatible_with_portable(),
    tags = [
        "cuda-only",
        "gpu",
    ],
    visibility = internal_visibility([
        "//xla:friends",
    ]),
    deps = [
        ":cudnn_device_props",
        "//xla/stream_executor:device_description",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_for_library",
        "@cudnn_frontend_archive//:cudnn_frontend",
        "@jsoncpp_git//:jsoncpp",
    ],
)

xla_test(
    name = "cudnn_device_props_test",
    srcs = ["cudnn_device_props_test.cc"],
    backend_tags = {
        "h100": ["full"],
        "b200": ["full"],
        "gb200": ["full"],
        "gb300": ["full"],
    },
    backends = [
        "p100",
        "v100",
        "a100",
        "h100",
        "b200",
        "gb200",
        "gb300",
    ],
    tags = ["cuda-only"],
    deps = [
        ":cudnn_device_props",
        ":cudnn_device_props_test_util",
        ":target_config",
        "//xla/service:platform_util",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:device_description_proto_cc",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream_executor_h",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
        "@cudnn_frontend_archive//:cudnn_frontend",
        "@jsoncpp_git//:jsoncpp",
    ],
)

cc_library(
    name = "gpu_topology_utils",
    srcs = ["gpu_topology_utils.cc"],
    hdrs = ["gpu_topology_utils.h"],
    compatible_with = get_compatible_with_portable() + if_google(["//buildenv/target:libtpu"]),
    visibility = internal_visibility([
        "//xla/pjrt/gpu:legacy_gpu_topology_users",
        ":__subpackages__",
    ]),
    deps = [
        ":target_config",
        "//xla/service:gpu_topology",
        "//xla/service:gpu_topology_proto_cc",
        "//xla/stream_executor:device_description",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
    ],
)

xla_cc_test(
    name = "gpu_topology_utils_test",
    srcs = ["gpu_topology_utils_test.cc"],
    deps = [
        ":gpu_topology_utils",
        ":target_config",
        "//xla/service:gpu_topology",
        "//xla/service:gpu_topology_proto_cc",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor/cuda:cuda_compute_capability_proto_cc",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "embedded_target_config_test",
    srcs = ["embedded_target_config_test.cc"],
    backend_tags = {
        "h100": ["full"],
        "b200": ["full"],
        "gb200": ["full"],
        "gb300": ["full"],
        # TODO(b/568743647): Re-enable when fixed.
        "vr_nvl72": [
            "broken",
            "full",
        ],
    },
    backends = [
        "p100",
        "v100",
        "a100",
        "h100",
        "b200",
        "gb200",
        "gb300",
        "vr_nvl72",
        AMD_GPU_ANY_BACKEND,
        INTEL_GPU_ANY_BACKEND,
    ],
    data = [":all_gpu_specs"],
    tags = [
        # TODO(intel-tf): Implement device description for oneAPI and enable this test.
        "no-oneapi",
    ],
    deps = [
        "//xla/service:platform_util",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:device_description_proto_cc",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream_executor_h",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
        "@tsl//tsl/platform",
        "@tsl//tsl/platform:path",
        "@tsl//tsl/platform:protobuf",
    ],
)
