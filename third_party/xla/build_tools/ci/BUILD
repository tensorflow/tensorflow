# Copyright 2024 The OpenXLA Authors.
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

load("@bazel_skylib//rules:diff_test.bzl", "diff_test")
load("@bazel_skylib//rules:expand_template.bzl", "expand_template")

# copybara:comment_begin(oss-only)
load("@llvm_linux_x86_64//:version.bzl", _llvm_version = "VERSION")
load("@rules_ml_toolchain//cc/libcxx:libcxx_wrapper.bzl", "libcxx_wrapper")
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")
load("@xla//third_party/rules_python/python:py_binary.bzl", "py_binary")
load("@xla//third_party/rules_python/python:py_library.bzl", "py_library")
load("@xla//third_party/rules_python/python:py_test.bzl", "py_test")
load("//xla/tsl:tsl.bzl", "if_oss")

_LLVM_REPO_NAME = "llvm{}_linux_x86_64".format(_llvm_version)
# copybara:comment_end_and_uncomment_begin
# _LLVM_REPO_NAME = ""
# copybara:uncomment_end

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    licenses = ["notice"],
)

py_library(
    name = "change_detector",
    srcs = ["change_detector.py"],
    type_checking = True,
)

py_test(
    name = "change_detector_test",
    srcs = ["change_detector_test.py"],
    type_checking = False,
    deps = [
        ":change_detector",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_library(
    name = "bazel_diff",
    srcs = ["bazel_diff.py"],
    type_checking = True,
    deps = [
        ":change_detector",
    ],
)

py_test(
    name = "bazel_diff_test",
    srcs = ["bazel_diff_test.py"],
    type_checking = False,
    deps = [
        ":bazel_diff",
        ":change_detector",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_library(
    name = "bep_annotations",
    srcs = ["bep_annotations.py"],
    type_checking = True,
)

py_test(
    name = "bep_annotations_test",
    srcs = ["bep_annotations_test.py"],
    type_checking = False,
    deps = [
        ":bep_annotations",
        "@absl_py//absl/testing:absltest",
    ],
)

py_library(
    name = "build_lib",
    srcs = ["build.py"],
    type_checking = True,
    deps = [
        ":bazel_diff",
        ":bep_annotations",
        ":change_detector",
    ],
)

py_binary(
    name = "build",
    srcs = ["build.py"],
    type_checking = True,
    deps = [
        ":bazel_diff",
        ":bep_annotations",
        ":change_detector",
    ],
)

py_test(
    name = "build_test",
    srcs = ["build_test.py"],
    type_checking = False,
    deps = [
        ":bep_annotations",
        ":build_lib",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_library(
    name = "clang_tidy_diff_lib",
    srcs = ["clang_tidy_diff.py"],
    type_checking = True,
    deps = [
        "//build_tools/lint:diff_parser",
    ],
)

py_binary(
    name = "clang_tidy_diff",
    srcs = ["clang_tidy_diff.py"],
    data = if_oss([
        ":clang_apply_replacements_bin",
    ]),
    main = "clang_tidy_diff.py",
    tags = ["manual"],
    type_checking = True,
    deps = [
        ":clang_tidy_diff_lib",
    ],
)

py_test(
    name = "clang_tidy_diff_test",
    srcs = ["clang_tidy_diff_test.py"],
    type_checking = False,
    deps = [
        ":clang_tidy_diff_lib",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

genrule(
    name = "generated_build_commands",
    outs = ["generated_commands.txt"],
    cmd = "$(execpath //build_tools/ci:build) --dump_commands > $(OUTS)",
    tags = ["not_run:arm"],
    tools = [":build"],
)

diff_test(
    name = "build_command_golden_test",
    failure_message = """Regenerate with `PYTHONDONTWRITEBYTECODE=1 python3 build.py --dump_commands > golden_commands.txt`.""",
    file1 = "golden_commands.txt",
    file2 = ":generated_build_commands",
    tags = ["not_run:arm"],
)

# copybara:comment_begin(oss-only)
sh_binary(
    name = "parallel_gpu_execute_bin",
    srcs = ["parallel_gpu_execute.sh"],
)

libcxx_wrapper(
    name = "parallel_gpu_execute",
    run_under = ":parallel_gpu_execute_bin",
    tags = [],
    visibility = ["//visibility:public"],
)
# copybara:comment_end_and_uncomment_begin
# sh_binary(
# name = "parallel_gpu_execute",
# srcs = ["parallel_gpu_execute.sh"],
# )
# copybara:uncomment_end

# TODO: When upstream rules expose clang-tidy use that instead of explicitly creating one.
expand_template(
    name = "generate_wrapper_script",
    out = "clang_tidy_wrapper.sh",
    substitutions = {
        "%LLVM_REPO_NAME%": _LLVM_REPO_NAME,
    },
    template = "clang_tidy_wrapper.sh.tpl",
)

sh_binary(
    name = "clang_tidy_bin",
    srcs = [":generate_wrapper_script"],
    data = [
        # This not for g3. Only for running clang-tidy on CI/locally for OSS workflows.
        "@{}//:all".format(_LLVM_REPO_NAME),  # buildifier: disable=platform-specific-binaries
    ],
    tags = [
        "manual",  # This binary only runs via explicit targeting.
        "notap",  # Not for g3.
    ],
    visibility = ["//visibility:public"],
)

expand_template(
    name = "generate_apply_replacements_wrapper_script",
    out = "clang_apply_replacements_wrapper.sh",
    substitutions = {
        "%LLVM_REPO_NAME%": _LLVM_REPO_NAME,
    },
    template = "clang_apply_replacements_wrapper.sh.tpl",
)

sh_binary(
    name = "clang_apply_replacements_bin",
    srcs = [":generate_apply_replacements_wrapper_script"],
    data = [
        # This not for g3. Only for running clang-tidy on CI/locally for OSS workflows.
        "@{}//:all".format(_LLVM_REPO_NAME),  # buildifier: disable=platform-specific-binaries
    ],
    tags = [
        "manual",  # This binary only runs via explicit targeting.
        "notap",  # Not for g3.
    ],
    visibility = ["//visibility:public"],
)

sh_binary(
    name = "run_clang_tidy",
    srcs = ["run_clang_tidy.sh"],
)

# copybara:comment_begin(oss-only)
sh_binary(
    name = "asan_wrapper_bin",
    srcs = ["asan_wrapper.sh"],
    data = [
        "@{}//:bin/llvm-symbolizer".format(_LLVM_REPO_NAME),  # buildifier: disable=platform-specific-binaries
        "@{}//:distro_libs".format(_LLVM_REPO_NAME),  # buildifier: disable=platform-specific-binaries
        "@{}//:rt_asan".format(_LLVM_REPO_NAME),  # buildifier: disable=platform-specific-binaries
    ],
    tags = [
        "manual",
        "notap",
    ],
)

libcxx_wrapper(
    name = "asan_wrapper",
    run_under = ":asan_wrapper_bin",
    tags = [
        "manual",
        "notap",
    ],
    visibility = ["//visibility:public"],
)
# copybara:comment_end_and_uncomment_begin
# sh_binary(
# name = "asan_wrapper",
# srcs = ["asan_wrapper.sh"],
# tags = [
# "manual",
# "notap",
# ],
# visibility = ["//visibility:public"],
# )
# copybara:uncomment_end

sh_binary(
    name = "run_asan",
    srcs = ["run_asan.sh"],
)
