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
load("//xla:xla.default.bzl", "xla_cc_test")
load("//xla/tsl:tsl.bzl", "if_google")
load("//xla/tsl:tsl.default.bzl", "get_compatible_with_libtpu_portable")
load("//xla/tsl/platform:rules_cc.bzl", "cc_library")

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = ["//visibility:public"],
    licenses = ["notice"],
)

# Forces `:xla_tpu_pjrt_client` to link `:tpu_dynamic_registration` (loading a
# PJRT plugin from `TPU_LIBRARY_PATH`) instead of `:tpu_static_registration` in
# builds where static registration is the default.
bool_flag(
    name = "force_tpu_dynamic_registration",
    build_setting_default = False,
)

config_setting(
    name = "use_tpu_dynamic_registration",
    flag_values = {":force_tpu_dynamic_registration": "True"},
    visibility = ["//visibility:private"],
)

cc_library(
    name = "xla_tpu_pjrt_client",
    srcs = [
        "xla_tpu_pjrt_client.cc",
    ],
    hdrs = ["xla_tpu_pjrt_client.h"],
    compatible_with = get_compatible_with_libtpu_portable(),
    deps = [
        "//xla/pjrt:pjrt_client",
        "//xla/pjrt:pjrt_common",
        "//xla/pjrt/c_api_client:pjrt_c_api_client",
        "//xla/pjrt/distributed:key_value_store_interface",
        "//xla/pjrt/plugin:plugin_names",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status:statusor",
    ] + if_google(
        select({
            ":use_tpu_dynamic_registration": [":tpu_dynamic_registration"],
            "//conditions:default": [":tpu_static_registration"],
        }),
        [":tpu_dynamic_registration"],
    ),
)

cc_library(
    name = "tpu_static_registration",
    srcs = ["tpu_static_registration.cc"],
    compatible_with = get_compatible_with_libtpu_portable(),
    deps = [
        "//xla/pjrt/c:pjrt_c_api_tpu_internal",
        "//xla/pjrt/plugin:plugin_names",
        "//xla/pjrt/plugin:static_registration",
    ],
    alwayslink = True,
)

cc_library(
    name = "tpu_compile_only_static_registration",
    srcs = ["tpu_static_registration.cc"],
    compatible_with = get_compatible_with_libtpu_portable(),
    deps = [
        "//xla/pjrt/c:pjrt_c_api_tpu_internal",
        "//xla/pjrt/plugin:plugin_names",
        "//xla/pjrt/plugin:static_registration",
    ],
    alwayslink = True,
)

cc_library(
    name = "tpu_compile_only_no_tf_static_registration",
    srcs = ["tpu_static_registration.cc"],
    compatible_with = get_compatible_with_libtpu_portable(),
    deps = [
        "//xla/pjrt/c:pjrt_c_api_tpu_internal",
        "//xla/pjrt/plugin:plugin_names",
        "//xla/pjrt/plugin:static_registration",
    ],
    alwayslink = True,
)

cc_library(
    name = "tpu_dynamic_registration",
    srcs = ["tpu_dynamic_registration.cc"],
    compatible_with = get_compatible_with_libtpu_portable(),
    deps = [
        "//xla/pjrt/plugin:dynamic_registration",
        "//xla/pjrt/plugin:plugin_names",
    ],
    alwayslink = True,
)

xla_cc_test(
    name = "xla_tpu_pjrt_client_test",
    srcs = ["xla_tpu_pjrt_client_test.cc"],
    tags = ["no_oss"],
    deps = [
        ":tpu_static_registration",
        ":xla_tpu_pjrt_client",
        "//xla/pjrt:pjrt_common",
        "//xla/tests:xla_internal_test_main",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_googletest//:gtest",
    ],
)
