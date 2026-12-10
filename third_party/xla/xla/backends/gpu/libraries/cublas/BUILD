# Description:
#   cuBLAS support utilities for XLA:GPU.

load("//xla/tsl:tsl.bzl", "internal_visibility")
load("//xla/tsl:tsl.default.bzl", "get_compatible_with_portable")
load("//xla/tsl/platform:rules_cc.bzl", "cc_library")

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = internal_visibility(["//xla:friends"]),
    licenses = ["notice"],
)

cc_library(
    name = "cublas_support_utils",
    srcs = ["cublas_support_utils.cc"],
    hdrs = ["cublas_support_utils.h"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        "//xla/hlo/ir:hlo",
        "//xla/service/gpu:backend_configs_cc",
        "@com_google_absl//absl/strings:string_view",
    ],
)
