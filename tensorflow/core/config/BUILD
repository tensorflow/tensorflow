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

load("@xla//third_party/rules_python/python:py_library.bzl", "py_library")
load("//tensorflow:tensorflow.bzl", "py_test", "tf_cc_test")
load("//tensorflow:tensorflow.default.bzl", "filegroup")
load("//tensorflow/core/platform:rules_cc.bzl", "cc_library")

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    licenses = ["notice"],
)

exports_files(
    ["flags_api_wrapper.cc"],
    visibility = ["//tensorflow:internal"],
)

cc_library(
    name = "flags_headers",
    textual_hdrs = [
        "flag_defs.h",
        "flags.h",
    ],
    visibility = ["//tensorflow:internal"],
    deps = [
        "//tensorflow/core/platform:stringpiece",
        "@com_google_absl//absl/strings:string_view",
    ],
)

filegroup(
    name = "flags_headers_filegroup",
    srcs = [
        "flag_defs.h",
        "flags.h",
    ],
    visibility = ["//visibility:private"],
)

filegroup(
    name = "mobile_srcs_only_runtime",
    srcs = [
        "flag_defs.cc",
        "flags.cc",
    ],
    visibility = ["//tensorflow:internal"],
)

filegroup(
    name = "mobile_hdrs_only_runtime",
    srcs = [
        "flag_defs.h",
        "flags.h",
    ],
    visibility = ["//tensorflow:internal"],
)

cc_library(
    name = "flag_defs",
    srcs = ["flag_defs.cc"],
    hdrs = ["flag_defs.h"],
    visibility = ["//tensorflow:internal"],
    deps = [
        ":flags",
    ],
)

cc_library(
    name = "flags",
    srcs = ["flags.cc"],
    hdrs = ["flags.h"],
    visibility = ["//tensorflow:internal"],
    deps = [
        "//tensorflow/core/platform:stringpiece",
        "//tensorflow/core/util:env_var",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

tf_cc_test(
    name = "flags_test",
    srcs = ["flags_test.cc"],
    deps = [
        ":flag_defs",
        ":flags",
        "//tensorflow/core:test",
        "//tensorflow/core:test_main",
    ],
)

py_library(
    name = "flags_py",
    srcs = ["flags.py"],
    type_checking = True,
    visibility = ["//tensorflow:internal"],
    deps = [
        "//tensorflow/python:flags_pybind",
        "//tensorflow/python:pywrap_tensorflow",
    ],
)

py_test(
    name = "flags_py_test",
    size = "small",
    srcs = ["flags_test.py"],
    main = "flags_test.py",
    strict_deps = True,
    deps = [
        ":flags_py",
        #internal proto upb dep
        "//tensorflow/python/platform:client_testlib",
    ],
)
