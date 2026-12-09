load("@rules_cc//cc:cc_library.bzl", "cc_library")

package(default_visibility = ["//visibility:public"])

licenses(["notice"])

exports_files(["lib/LICENSE"])

cc_library(
    name = "lz4",
    srcs = ["lib/lz4.c"],
    hdrs = ["lib/lz4.h"],
    defines = [
        # For legacy WORKSPACE static builds, prevent LZ4 from overriding global
        # `-fvisibility=hidden` (Bzlmod builds use the BCR `lz4` BUILD.bazel
        # directly).
        "LZ4LIB_VISIBILITY=",
    ],
    includes = ["lib"],
    strip_include_prefix = "lib",
)
