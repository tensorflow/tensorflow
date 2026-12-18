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
load(
    "//xla:xla.default.bzl",
    "xla_cc_test",
)
load(
    "//xla/tsl:tsl.bzl",
    "internal_visibility",
)
load(
    "//xla/tsl/platform:build_config.bzl",
    "tf_proto_library",
)

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = ["//xla:__subpackages__"],
    licenses = ["notice"],
)

tf_proto_library(
    name = "split_proto",
    srcs = ["split_proto.proto"],
    visibility = internal_visibility([
        # This proto is an implementation detail of the split proto format,
        # it should onlt be used packages implementing the split proto format for their payloads.
        "//learning/brain/research/pjrt:__subpackages__",
        "//xla/tools/split_proto:__subpackages__",
    ]),
)

tf_proto_library(
    name = "human_readable_aot_executable_proto",
    srcs = ["human_readable_aot_executable.proto"],
    deps = [
        "//xla/backends/gpu/executable:gpu_executable_proto",
        "//xla/pjrt/proto:compile_options_proto",
        "//xla/service/cpu:executable_proto",
    ],
)

cc_library(
    name = "split_proto_reader",
    srcs = ["split_proto_reader.cc"],
    hdrs = ["split_proto_reader.h"],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    visibility = internal_visibility([
        "//learning/brain/research/pjrt:__subpackages__",
        "//xla:__subpackages__",
        "//xla:friends",
    ]),
    deps = [
        ":split_proto_cc",
        "//xla/tsl/platform:errors",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_protobuf//:protobuf",
        "@riegeli//riegeli/base:any",
        "@riegeli//riegeli/base:chain",
        "@riegeli//riegeli/bytes:reader",
        "@riegeli//riegeli/messages:parse_message",
        "@riegeli//riegeli/records:record_position",
        "@riegeli//riegeli/records:record_reader",
    ],
)

xla_cc_test(
    name = "split_proto_reader_test",
    srcs = ["split_proto_reader_test.cc"],
    deps = [
        ":split_proto_cc",
        ":split_proto_reader",
        "//xla/backends/gpu/executable:gpu_executable_proto_cc",
        "//xla/tsl/util/proto:parse_text_proto",
        "//xla/tsl/util/proto:proto_matchers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
        "@riegeli//riegeli/bytes:string_reader",
        "@riegeli//riegeli/bytes:string_writer",
        "@riegeli//riegeli/records:record_reader",
        "@riegeli//riegeli/records:record_writer",
    ],
)

cc_library(
    name = "split_executable_and_options_writer",
    srcs = ["split_executable_and_options_writer.cc"],
    hdrs = ["split_executable_and_options_writer.h"],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    deps = [
        ":split_proto_cc",
        ":split_proto_riegeli_options",
        ":split_proto_write_record",
        "//xla/pjrt/proto:compile_options_proto_cc",
        "//xla/tsl/platform:errors",
        "@com_google_absl//absl/status",
        "@com_google_protobuf//:field_mask_util",
        "@com_google_protobuf//:protobuf_lite",
        "@riegeli//riegeli/bytes:writer",
        "@riegeli//riegeli/records:record_writer",
    ],
)

xla_cc_test(
    name = "split_executable_and_options_writer_test",
    srcs = ["split_executable_and_options_writer_test.cc"],
    deps = [
        ":split_executable_and_options_writer",
        ":split_proto_reader",
        "//xla/pjrt/proto:compile_options_proto_cc",
        "//xla/tsl/util/proto:parse_text_proto",
        "//xla/tsl/util/proto:proto_matchers",
        "@com_google_googletest//:gtest_main",
        "@riegeli//riegeli/bytes:string_reader",
        "@riegeli//riegeli/bytes:string_writer",
    ],
)

cc_library(
    name = "split_gpu_executable_writer",
    srcs = ["split_gpu_executable_writer.cc"],
    hdrs = ["split_gpu_executable_writer.h"],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    deps = [
        ":split_proto_cc",
        ":split_proto_riegeli_options",
        ":split_proto_write_record",
        "//xla:sort_json",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/executable:gpu_executable_proto_cc",
        "//xla/backends/gpu/runtime:thunk_proto_cc",
        "//xla/service:hlo_proto_cc",
        "//xla/service:hlo_proto_util",
        "//xla/tsl/platform:errors",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_protobuf//:protobuf",
        "@riegeli//riegeli/bytes:writer",
        "@riegeli//riegeli/records:record_writer",
        "@tsl//tsl/platform:protobuf",
    ],
)

xla_cc_test(
    name = "split_gpu_executable_writer_test",
    srcs = ["split_gpu_executable_writer_test.cc"],
    deps = [
        ":split_gpu_executable_writer",
        ":split_proto_cc",
        ":split_proto_reader",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/executable:gpu_executable_proto_cc",
        "//xla/backends/gpu/runtime:thunk_proto_cc",
        "//xla/service:hlo_proto_cc",
        "//xla/tsl/util/proto:parse_text_proto",
        "//xla/tsl/util/proto:proto_matchers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
        "@riegeli//riegeli/base:initializer",
        "@riegeli//riegeli/bytes:string_reader",
        "@riegeli//riegeli/bytes:string_writer",
        "@riegeli//riegeli/records:record_reader",
    ],
)

cc_library(
    name = "proto_field_size_utils",
    srcs = ["proto_field_size_utils.cc"],
    hdrs = ["proto_field_size_utils.h"],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    visibility = [
        "//visibility:private",
    ],
    deps = [
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_protobuf//:protobuf",
        "@tsl//tsl/platform:protobuf",
    ],
)

xla_cc_test(
    name = "proto_field_size_utils_test",
    srcs = ["proto_field_size_utils_test.cc"],
    deps = [
        ":proto_field_size_utils",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/executable:gpu_executable_proto_cc",
        "//xla/service:hlo_proto_cc",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings:cord",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "split_proto_write_record",
    srcs = ["split_proto_write_record.cc"],
    hdrs = ["split_proto_write_record.h"],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    visibility = internal_visibility([
        "//learning/brain/research/pjrt:__subpackages__",
        "//visibility:private",
    ]),
    deps = [
        ":proto_field_size_utils",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings:string_view",
        "@riegeli//riegeli/messages:serialize_message",
        "@riegeli//riegeli/records:record_writer",
    ],
)

xla_cc_test(
    name = "split_proto_write_record_test",
    srcs = ["split_proto_write_record_test.cc"],
    deps = [
        ":split_proto_write_record",
        "//xla/backends/gpu/executable:gpu_executable_proto_cc",
        "//xla/pjrt/proto:compile_options_proto_cc",
        "//xla/tsl/util/proto:parse_text_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
        "@riegeli//riegeli/bytes:string_writer",
        "@riegeli//riegeli/records:record_writer",
    ],
)

cc_library(
    name = "split_proto_riegeli_options",
    hdrs = ["split_proto_riegeli_options.h"],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    visibility = internal_visibility([
        "//learning/brain/research/pjrt:__subpackages__",
        "//visibility:private",
    ]),
    deps = ["@riegeli//riegeli/records:record_writer"],
)

cc_library(
    name = "split_hlo_writer",
    srcs = ["split_hlo_writer.cc"],
    hdrs = ["split_hlo_writer.h"],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    deps = [
        ":split_proto_cc",
        ":split_proto_riegeli_options",
        ":split_proto_write_record",
        "//xla/service:hlo_proto_cc",
        "//xla/tsl/platform:errors",
        "@com_google_absl//absl/status",
        "@com_google_protobuf//:field_mask_util",
        "@com_google_protobuf//:protobuf_lite",
        "@riegeli//riegeli/bytes:writer",
        "@riegeli//riegeli/records:record_writer",
    ],
)

xla_cc_test(
    name = "split_hlo_writer_test",
    srcs = ["split_hlo_writer_test.cc"],
    deps = [
        ":split_hlo_writer",
        ":split_proto_reader",
        "//xla/service:hlo_proto_cc",
        "//xla/tsl/util/proto:parse_text_proto",
        "//xla/tsl/util/proto:proto_matchers",
        "@com_google_googletest//:gtest_main",
        "@riegeli//riegeli/bytes:string_reader",
        "@riegeli//riegeli/bytes:string_writer",
    ],
)
