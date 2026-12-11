# Copyright 2026 The TensorFlow Authors. All Rights Reserved.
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

load("@xla//third_party/rules_python/python:py_binary.bzl", "py_binary")
load("@xla//third_party/rules_python/python:py_library.bzl", "py_library")
load("//tensorflow:tensorflow.bzl", "py_test")
load("//tensorflow:tensorflow.default.bzl", "cuda_py_strict_test")

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = ["//tensorflow:internal"],
    licenses = ["notice"],
)

py_library(
    name = "profile_analyzer_cli",
    srcs = ["profile_analyzer_cli.py"],
    strict_deps = True,
    type_checking = False,
    deps = [
        ":cli_shared",
        ":command_parser",
        ":debugger_cli_common",
        ":ui_factory",
        "//tensorflow/python/debug/lib:profiling",
        "//tensorflow/python/debug/lib:source_utils",
        "//third_party/py/numpy",
    ],
)

py_library(
    name = "base_ui",
    srcs = ["base_ui.py"],
    strict_deps = True,
    type_checking = False,
    deps = [
        ":cli_config",
        ":command_parser",
        ":debugger_cli_common",
    ],
)

py_library(
    name = "readline_ui",
    srcs = ["readline_ui.py"],
    strict_deps = True,
    type_checking = False,
    deps = [
        ":base_ui",
        ":debugger_cli_common",
    ],
)

py_library(
    name = "ui_factory",
    srcs = ["ui_factory.py"],
    strict_deps = True,
    type_checking = False,
    deps = [
        ":readline_ui",  # build_cleaner keep.
    ],
)

py_library(
    name = "command_parser",
    srcs = ["command_parser.py"],
    strict_deps = True,
    type_checking = False,
)

py_library(
    name = "tensor_format",
    srcs = ["tensor_format.py"],
    strict_deps = True,
    type_checking = False,
    deps = [
        ":debugger_cli_common",
        "//tensorflow/python/debug/lib:debug_data",
        "//third_party/py/numpy",
    ],
)

py_library(
    name = "cli_shared",
    srcs = ["cli_shared.py"],
    strict_deps = True,
    type_checking = False,
    deps = [
        ":command_parser",
        ":debugger_cli_common",
        ":tensor_format",
        "//tensorflow/python/debug/lib:common",
        "//tensorflow/python/framework:ops",
        "//tensorflow/python/framework:tensor",
        "//tensorflow/python/ops:variables",
        "//tensorflow/python/platform:gfile",
        "//third_party/py/numpy",
    ],
)

py_library(
    name = "evaluator",
    srcs = ["evaluator.py"],
    strict_deps = True,
    type_checking = False,
    deps = [
        "//tensorflow/python/debug/lib:debug_data",
        "//third_party/py/numpy",
    ],
)

py_library(
    name = "analyzer_cli",
    srcs = ["analyzer_cli.py"],
    strict_deps = True,
    type_checking = False,
    deps = [
        ":cli_config",
        ":cli_shared",
        ":command_parser",
        ":debugger_cli_common",
        ":evaluator",
        ":ui_factory",
        "//tensorflow/python/debug/lib:debug_graphs",
        "//tensorflow/python/debug/lib:source_utils",
    ],
)

py_library(
    name = "cli_config",
    srcs = ["cli_config.py"],
    strict_deps = True,
    type_checking = False,
    deps = [
        ":debugger_cli_common",
        "//tensorflow/python/platform:gfile",
    ],
)

py_library(
    name = "debugger_cli_common",
    srcs = ["debugger_cli_common.py"],
    strict_deps = True,
    type_checking = False,
    deps = [
        "//tensorflow/python/client:pywrap_tf_session",
        "//tensorflow/python/platform:gfile",
        "//third_party/py/numpy",
    ],
)

py_binary(
    name = "offline_analyzer",
    srcs = ["offline_analyzer.py"],
    strict_deps = True,
    type_checking = False,
    deps = [":offline_analyzer_lib"],
)

py_library(
    name = "offline_analyzer_lib",
    srcs = ["offline_analyzer.py"],
    strict_deps = True,
    type_checking = False,
    deps = [
        ":analyzer_cli",
        "//tensorflow/python/debug/lib:debug_data",
        "@absl_py//absl:app",
    ],
)

py_test(
    name = "readline_ui_test",
    size = "small",
    srcs = ["readline_ui_test.py"],
    strict_deps = True,
    tags = ["no_windows"],  # TODO(b/214427155)
    type_checking = False,
    deps = [
        ":cli_config",
        ":debugger_cli_common",
        ":readline_ui",
        ":ui_factory",
        "//tensorflow/python/framework:test_lib",
        "//tensorflow/python/lib/io:file_io",
        "//tensorflow/python/platform:gfile",
        "//tensorflow/python/platform:test",
    ],
)

py_test(
    name = "debugger_cli_common_test",
    size = "small",
    srcs = ["debugger_cli_common_test.py"],
    strict_deps = True,
    type_checking = False,
    deps = [
        ":debugger_cli_common",
        "//tensorflow/python/client:pywrap_tf_session",
        "//tensorflow/python/framework:test_lib",
        "//tensorflow/python/platform:gfile",
        "//tensorflow/python/platform:test",
        "//third_party/py/numpy",
    ],
)

py_test(
    name = "cli_config_test",
    size = "small",
    srcs = ["cli_config_test.py"],
    strict_deps = True,
    type_checking = False,
    deps = [
        ":cli_config",
        "//tensorflow/python/framework:test_lib",
        "//tensorflow/python/lib/io:file_io",
        "//tensorflow/python/platform:gfile",
        "//tensorflow/python/platform:test",
    ],
)

py_test(
    name = "command_parser_test",
    size = "small",
    srcs = ["command_parser_test.py"],
    strict_deps = True,
    type_checking = False,
    deps = [
        ":command_parser",
        "//tensorflow/python/framework:test_lib",
        "//tensorflow/python/platform:test",
    ],
)

py_test(
    name = "tensor_format_test",
    size = "small",
    srcs = ["tensor_format_test.py"],
    strict_deps = True,
    type_checking = False,
    deps = [
        ":cli_test_utils",
        ":tensor_format",
        "//tensorflow/core:protos_all_py",
        "//tensorflow/python/debug/lib:debug_data",
        "//tensorflow/python/framework:test_lib",
        "//tensorflow/python/platform:test",
        "//third_party/py/numpy",
    ],
)

py_test(
    name = "cli_shared_test",
    size = "small",
    srcs = ["cli_shared_test.py"],
    strict_deps = True,
    type_checking = False,
    deps = [
        ":cli_shared",
        ":debugger_cli_common",
        "//tensorflow/python/framework:constant_op",
        "//tensorflow/python/framework:errors",
        "//tensorflow/python/framework:for_generated_wrappers",
        "//tensorflow/python/framework:sparse_tensor",
        "//tensorflow/python/framework:test_lib",
        "//tensorflow/python/ops:variables",
        "//tensorflow/python/platform:test",
    ],
)

py_test(
    name = "evaluator_test",
    size = "small",
    srcs = [
        "evaluator_test.py",
    ],
    strict_deps = True,
    tags = ["no_windows"],  # TODO(b/184424727): Enable this test on Windows.
    type_checking = False,
    deps = [
        ":evaluator",
        "//tensorflow/python/debug/lib:debug_data",
        "//tensorflow/python/framework:test_lib",
        "//tensorflow/python/platform:client_testlib",
        "//third_party/py/numpy",
    ],
)

py_library(
    name = "cli_test_utils",
    srcs = ["cli_test_utils.py"],
    strict_deps = True,
    type_checking = False,
    deps = ["//third_party/py/numpy"],
)

cuda_py_strict_test(
    name = "analyzer_cli_test",
    size = "small",
    srcs = ["analyzer_cli_test.py"],
    tags = ["no_windows"],  # TODO: needs investigation on Windows
    xla_enable_strict_auto_jit = False,  # Node names are different with autojit
    deps = [
        ":analyzer_cli",
        ":cli_config",
        ":cli_shared",
        ":cli_test_utils",
        ":command_parser",
        ":debugger_cli_common",
        "//tensorflow/core:protos_all_py",
        "//tensorflow/python/client:session",
        "//tensorflow/python/debug/lib:debug_data",
        "//tensorflow/python/debug/lib:debug_utils",
        "//tensorflow/python/debug/lib:source_utils",
        "//tensorflow/python/framework:constant_op",
        "//tensorflow/python/framework:for_generated_wrappers",
        "//tensorflow/python/framework:test_lib",
        "//tensorflow/python/lib/io:file_io",
        "//tensorflow/python/ops:array_ops",
        "//tensorflow/python/ops:control_flow_ops",
        "//tensorflow/python/ops:math_ops",
        "//tensorflow/python/ops:variable_v1",
        "//tensorflow/python/ops:while_loop",
        "//tensorflow/python/platform:client_testlib",
        "//tensorflow/python/platform:test",
        "//tensorflow/python/util:tf_inspect",
        "//third_party/py/numpy",
    ],
)

py_test(
    name = "profile_analyzer_cli_test",
    size = "small",
    srcs = ["profile_analyzer_cli_test.py"],
    strict_deps = True,
    type_checking = False,
    deps = [
        ":debugger_cli_common",
        ":profile_analyzer_cli",
        "//tensorflow/core:protos_all_py",
        "//tensorflow/python/client:session",
        "//tensorflow/python/framework:constant_op",
        "//tensorflow/python/framework:for_generated_wrappers",
        "//tensorflow/python/framework:test_lib",
        "//tensorflow/python/ops:math_ops",
        "//tensorflow/python/ops:while_loop",
        "//tensorflow/python/platform:client_testlib",
        "//tensorflow/python/platform:test",
        "//tensorflow/python/util:tf_inspect",
    ],
)
