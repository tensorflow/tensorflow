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

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    licenses = ["notice"],
)

# Important: this is a leaf library. It may not have any new dependencies inside TF proper.
# The sole exception is tf_export, to allow exporting symbols into the public namespace.
py_library(
    name = "core",
    srcs = [
        "__init__.py",
        "core.py",
    ],
    type_checking = True,
    visibility = ["//tensorflow:__subpackages__"],
    deps = [
        ":doc_typealias",
        "//tensorflow/python:pywrap_tensorflow",
        "//tensorflow/python/util:tf_export",
        "//third_party/py/numpy",
        "@pypi//typing_extensions",
    ],
)

py_library(
    name = "data",
    srcs = ["data.py"],
    type_checking = True,
    visibility = [
        "//tensorflow:__subpackages__",
    ],
    deps = ["//tensorflow/python/util:tf_export"],
)

py_library(
    name = "distribute",
    srcs = ["distribute.py"],
    type_checking = True,
    visibility = [
        "//tensorflow:__subpackages__",
    ],
    deps = [
        "//tensorflow/python/util:tf_export",
        "//tensorflow/tools/docs:doc_controls",
    ],
)

py_library(
    name = "internal",
    srcs = ["internal.py"],
    type_checking = True,
    visibility = [
        "//tensorflow:__subpackages__",
    ],
)

py_library(
    name = "trace",
    srcs = ["trace.py"],
    type_checking = True,
    visibility = [
        "//tensorflow:__subpackages__",
    ],
    deps = [
        ":core",
        "//tensorflow/python/util:tf_export",
        "//tensorflow/tools/docs:doc_controls",
        "@pypi//typing_extensions",
    ],
)

py_library(
    name = "doc_typealias",
    srcs = [
        "doc_typealias.py",
    ],
    type_checking = True,
    visibility = [
        "//tensorflow:__subpackages__",
    ],
    deps = [],
)
