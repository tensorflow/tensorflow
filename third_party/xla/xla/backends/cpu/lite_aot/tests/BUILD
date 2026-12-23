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
load("//xla/service:xla_compile.bzl", "xla_aot_compile_cpu")
load("//xla/tsl:tsl.bzl", "check_deps")
load("//xla/tsl/platform:rules_cc.bzl", "cc_library")

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = ["//visibility:public"],
    licenses = ["notice"],
)

exports_files(glob(["hlos/**"]))

exports_files(glob(["*.textproto"]))

xla_aot_compile_cpu(
    name = "add_aot",
    module = ":hlos/add.hlo",
)

xla_aot_compile_cpu(
    name = "dot_aot",
    module = ":hlos/dot.hlo",
)

xla_aot_compile_cpu(
    name = "multiple_outputs_aot",
    module = ":hlos/multiple_outputs.hlo",
)

xla_aot_compile_cpu(
    name = "math_aot",
    module = ":hlos/math.hlo",
)

# Same modules with a linked shared object (`SharedObjectProto`) in addition to
# the object files.
[
    xla_aot_compile_cpu(
        name = hlo + "_so_aot",
        module = ":hlos/" + hlo + ".hlo",
        tags = [
            "no_mac",
            "no_windows",
        ],
        target_compatible_with = select({
            "//xla/tsl:linux_aarch64": [],
            "//xla/tsl:linux_x86_64": [],
            "//conditions:default": ["@platforms//os:none"],
        }),
        xla_flags = "--xla_cpu_aot_emit_shared_object=true",
    )
    for hlo in [
        "add",
        "dot",
        "math",
        "multiple_outputs",
    ]
]

cc_library(
    name = "aot_test_util",
    testonly = True,
    srcs = ["aot_test_util.cc"],
    hdrs = ["aot_test_util.h"],
    deps = [
        "//xla/service/cpu:executable_proto_cc",
        "//xla/tsl/platform:env",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@tsl//tsl/platform",
        "@tsl//tsl/platform:path",
    ],
)

# Used to test that libraries can handle loading the aot files.
# This test is here mostly as an example of how one might want to use the generated files.
cc_library(
    name = "add_aot_example_lib",
    testonly = True,
    srcs = ["add_aot_example_lib.cc"],
    hdrs = ["add_aot_example_lib.h"],
    data = [
        ":add_aot",
    ],
    deps = [
        "//xla:xla_data_proto_cc",
        "//xla/backends/cpu/lite_aot:xla_aot_function",
        "//xla/service/cpu:executable_proto_cc",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@tsl//tsl/platform",
        "@tsl//tsl/platform:path",
    ],
)

xla_cc_test(
    name = "xla_aot_function_test",
    srcs = ["xla_aot_function_test.cc"],
    data = [
        ":add_aot",
        ":dot_aot",
        ":multiple_outputs_aot",
    ] + select({
        "//xla/tsl:linux_aarch64": [
            ":add_so_aot",
            ":dot_so_aot",
            ":multiple_outputs_so_aot",
        ],
        "//xla/tsl:linux_x86_64": [
            ":add_so_aot",
            ":dot_so_aot",
            ":multiple_outputs_so_aot",
        ],
        "//conditions:default": [],
    }),
    tags = [
        "not_run:arm",
    ],
    deps = [
        ":add_aot_example_lib",
        ":aot_test_util",
        "//xla:xla_data_proto_cc",
        "//xla/backends/cpu:alignment",
        "//xla/backends/cpu/lite_aot:xla_aot_function",
        "//xla/backends/cpu/runtime:shared_object_function_library",
        "//xla/backends/cpu/runtime/thunk_serdes:dot_thunk_serdes",  # buildcleaner: keep
        "//xla/service/cpu:executable_proto_cc",
        "//xla/service/cpu:shared_object_function_library_loader",
        "@com_google_absl//absl/base:config",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
        "@tsl//tsl/platform",
    ],
)

xla_cc_test(
    name = "xla_aot_function_shared_object_test",
    srcs = ["xla_aot_function_shared_object_test.cc"],
    data = [
        ":add_aot",
        ":add_so_aot",
        ":dot_aot",
        ":dot_so_aot",
        ":math_aot",
        ":math_so_aot",
        ":multiple_outputs_aot",
        ":multiple_outputs_so_aot",
    ],
    tags = [
        "no_mac",
        "no_windows",
        "not_run:arm",
    ],
    target_compatible_with = select({
        "//xla/tsl:linux_aarch64": [],
        "//xla/tsl:linux_x86_64": [],
        "//conditions:default": ["@platforms//os:none"],
    }),
    deps = [
        ":aot_test_util",
        "//xla/backends/cpu:alignment",
        "//xla/backends/cpu/lite_aot:xla_aot_function",
        "//xla/backends/cpu/runtime/thunk_serdes:dot_thunk_serdes",  # buildcleaner: keep
        "//xla/service/cpu:executable_proto_cc",
        "//xla/service/cpu:function_library_loader",
        "//xla/service/cpu:orc_function_library_loader",
        "//xla/service/cpu:shared_object_function_library_loader",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

# `xla_aot_function_no_orc` and `shared_object_function_library_loader` must
# not link ORC or LLVM JIT/codegen libraries.
check_deps(
    name = "xla_aot_function_no_orc_check_deps",
    disallowed_deps = [
        "@llvm-project//llvm:CodeGen",
        "@llvm-project//llvm:ExecutionEngine",
        "@llvm-project//llvm:JITLink",
        "@llvm-project//llvm:OrcJIT",
        "//xla/service/cpu:orc_function_library_loader",
    ],
    deps = [
        "//xla/backends/cpu/lite_aot:xla_aot_function_no_orc",
        "//xla/service/cpu:shared_object_function_library_loader",
    ],
)

xla_cc_test(
    name = "xla_aot_function_no_orc_test",
    srcs = ["xla_aot_function_no_orc_test.cc"],
    data = [
        ":add_aot",
        ":add_so_aot",
        ":dot_aot",
        ":dot_so_aot",
        ":hlos/add.hlo",
        ":hlos/dot.hlo",
        ":hlos/math.hlo",
        ":hlos/multiple_outputs.hlo",
        ":math_aot",
        ":math_so_aot",
        ":multiple_outputs_aot",
        ":multiple_outputs_so_aot",
        ":xla_aot_function_no_orc_check_deps",
    ],
    tags = [
        "no_mac",
        "no_windows",
        "not_run:arm",
    ],
    target_compatible_with = select({
        "//xla/tsl:linux_aarch64": [],
        "//xla/tsl:linux_x86_64": [],
        "//conditions:default": ["@platforms//os:none"],
    }),
    deps = [
        ":aot_test_util",
        "//xla:error_spec",
        "//xla:literal",
        "//xla:shape_util",
        "//xla/backends/cpu/lite_aot:xla_aot_function_no_orc",
        "//xla/backends/cpu/nanort:nanort_executable",
        "//xla/backends/cpu/runtime/thunk_serdes:dot_thunk_serdes",  # build_cleaner: keep
        "//xla/hlo/evaluator:hlo_evaluator",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/parser:hlo_parser",
        "//xla/service/cpu:executable_proto_cc",
        "//xla/service/cpu:shared_object_function_library_loader",
        "//xla/tests:literal_test_util",
        "//xla/tests:test_utils",
        "//xla/tsl/platform:env",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)
