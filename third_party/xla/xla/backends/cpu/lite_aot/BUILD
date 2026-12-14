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

load("//xla/tsl/platform:rules_cc.bzl", "cc_library")

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = ["//visibility:public"],
    licenses = ["notice"],
)

cc_library(
    name = "xla_aot_function",
    srcs = ["xla_aot_function_orc.cc"],
    hdrs = ["xla_aot_function.h"],
    deps = [
        ":xla_aot_function_no_orc",
        "//xla:literal",
        "//xla/backends/cpu/nanort:nanort_executable",
        "//xla/service:executable",
        "//xla/service/cpu:executable_proto_cc",
        "//xla/service/cpu:function_library_loader",
        "//xla/service/cpu:orc_function_library_loader",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
    ],
)

# `xla_aot_function` without LLVM/ORC. Callers pass an explicit
# `FunctionLibraryLoader` (such as `LoadFunctionLibraryWithSharedObject`) to
# `XlaAotFunction::Create`.
cc_library(
    name = "xla_aot_function_no_orc",
    srcs = ["xla_aot_function.cc"],
    hdrs = ["xla_aot_function.h"],
    deps = [
        "//xla:literal",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla/backends/cpu/nanort:nanort_executable",
        "//xla/service:executable",
        "//xla/service/cpu:executable_proto_cc",
        "//xla/service/cpu:function_library_loader",
        "//xla/tsl/concurrency:async_value",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@tsl//tsl/platform:path",
    ],
)
