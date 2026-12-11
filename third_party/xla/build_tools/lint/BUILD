# Copyright 2023 The OpenXLA Authors.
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
# ============================================================================

load("@xla//third_party/rules_python/python:py_binary.bzl", "py_binary")
load("@xla//third_party/rules_python/python:py_library.bzl", "py_library")
load("@xla//third_party/rules_python/python:py_test.bzl", "py_test")

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    licenses = ["notice"],
)

py_library(
    name = "check_contents",
    srcs = ["check_contents.py"],
    type_checking = True,
    deps = [":diff_parser"],
)

py_library(
    name = "check_header_guards",
    srcs = ["check_header_guards.py"],
    type_checking = True,
)

py_library(
    name = "diff_parser",
    srcs = ["diff_parser.py"],
    type_checking = True,
    visibility = ["//visibility:public"],
)

py_library(
    name = "generate_compile_commands",
    srcs = ["generate_compile_commands.py"],
    type_checking = True,
)

py_test(
    name = "check_contents_test",
    srcs = ["check_contents_test.py"],
    data = [
        "testdata/bad_cc.diff",
        "testdata/important_cc.diff",
    ],
    type_checking = False,
    deps = [
        ":check_contents",
        ":diff_parser",
        "//build_tools:test_utils",
        "@absl_py//absl/testing:absltest",
    ],
)

py_test(
    name = "diff_parser_test",
    srcs = ["diff_parser_test.py"],
    data = [
        "testdata/bad_cc.diff",
        "testdata/crosstool.diff",
        "testdata/important_cc.diff",
    ],
    type_checking = False,
    deps = [
        ":diff_parser",
        "//build_tools:test_utils",
        "@absl_py//absl/testing:absltest",
    ],
)

py_test(
    name = "generate_compile_commands_test",
    srcs = ["generate_compile_commands_test.py"],
    type_checking = False,
    deps = [
        ":generate_compile_commands",
        "@absl_py//absl/testing:absltest",
    ],
)

py_test(
    name = "check_header_guards_test",
    srcs = ["check_header_guards_test.py"],
    type_checking = False,
    deps = [
        ":check_header_guards",
        "@absl_py//absl/testing:absltest",
    ],
)

py_binary(
    name = "tags",
    srcs = ["tags.py"],
    type_checking = True,
)

py_library(
    name = "check_dwyu",
    srcs = ["check_dwyu.py"],
    type_checking = True,
)

py_test(
    name = "check_dwyu_test",
    srcs = ["check_dwyu_test.py"],
    type_checking = False,
    deps = [
        ":check_dwyu",
    ],
)

py_library(
    name = "run_dwyu",
    srcs = ["run_dwyu.py"],
    type_checking = True,
)

py_test(
    name = "run_dwyu_test",
    srcs = ["run_dwyu_test.py"],
    data = ["//:.bant-macros"],  # copybara:comment_replace data = ["//third_party/xla:.bant-macros"],
    type_checking = False,
    deps = [
        ":check_dwyu",
        ":run_dwyu",
    ],
)
