load("@xla//third_party/rules_python/python:py_binary.bzl", "py_binary")
load("@xla//third_party/rules_python/python:py_library.bzl", "py_library")
load("@xla//third_party/rules_python/python:py_test.bzl", "py_test")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/tensorflow:license"],
    default_visibility = ["//visibility:public"],
    licenses = ["notice"],
)

exports_files(
    ["LICENSE"],
    visibility = ["//visibility:public"],
)

py_library(
    name = "gen_ocl_kernel_sources_lib",
    srcs = ["gen_ocl_kernel_sources.py"],
    type_checking = True,
    visibility = ["//visibility:private"],
)

py_binary(
    name = "gen_ocl_kernel_sources",
    srcs = ["gen_ocl_kernel_sources.py"],
    type_checking = True,
    visibility = [
        "@onednn_async//:__subpackages__",
    ],
)

py_test(
    name = "gen_ocl_kernel_sources_test",
    srcs = ["gen_ocl_kernel_sources_test.py"],
    type_checking = True,
    deps = [
        ":gen_ocl_kernel_sources_lib",
        "//third_party/py/absl/testing:absltest",
        "//third_party/py/absl/testing:parameterized",
    ],
)
