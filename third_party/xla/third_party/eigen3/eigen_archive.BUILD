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

# Description:
#   Eigen is a C++ template library for linear algebra: vectors,
#   matrices, and related algorithms.
# This is the BUILD file used for the @eigen_archive external repository.

load("@rules_cc//cc:cc_library.bzl", "cc_library")

licenses([
    "reciprocal",  # MPL2
    "notice",  # Portions BSD
])

exports_files(["COPYING.MPL2"])

ALL_FILES_WITH_EXTENSIONS = glob(["**/*.*"])

# Top-level headers, excluding anything in one of the  ../src/.. directories.
EIGEN_HEADERS = glob(
    [
        "Eigen/*",
        "contrib/Eigen/*",
        "contrib/Eigen/CXX11/*",
        "unsupported/Eigen/*",
        "unsupported/Eigen/CXX11/*",
    ],
    exclude = [
        "**/src/**",
    ] + ALL_FILES_WITH_EXTENSIONS,
)

# Internal eigen headers.
EIGEN_SOURCES = glob(
    [
        "Eigen/**/src/**/*.h",
        "Eigen/**/src/**/*.inc",
        "contrib/Eigen/**/src/**/*.h",
        "contrib/Eigen/**/src/**/*.inc",
        "unsupported/Eigen/**/src/**/*.h",
        "unsupported/Eigen/**/src/**/*.inc",
    ],
)

cc_library(
    name = "eigen3",
    srcs = EIGEN_SOURCES,
    hdrs = EIGEN_HEADERS,
    defines = [
        "EIGEN_MAX_ALIGN_BYTES=64",
        "EIGEN_ALLOW_UNALIGNED_SCALARS",  # TODO(b/296071640): Remove when underlying bugs are fixed.
        "EIGEN_USE_AVX512_GEMM_KERNELS=0",  # TODO(b/238649163): Remove this once no longer necessary.
    ],
    includes = [
        ".",  # Third-party libraries include eigen relative to its root.
        "./mkl_include",  # For using MKL backend for Eigen when available.
    ],
    visibility = ["//visibility:public"],
)

filegroup(
    name = "eigen_header_files",
    srcs = EIGEN_HEADERS,
    visibility = ["//visibility:public"],
)

filegroup(
    name = "eigen_source_files",
    srcs = EIGEN_SOURCES,
    visibility = ["//visibility:public"],
)

# ==============================================================================
# Eigen BLAS Library (:blas)
# ==============================================================================

EIGEN_BLAS_SRCS = glob(
    [
        "blas/*.cpp",
        "blas/*.h",
    ],
    exclude = ["blas/blas.h"],
)

cc_library(
    name = "blas",
    srcs = EIGEN_BLAS_SRCS,
    hdrs = ["blas/blas.h"],
    copts = select({
        "@platforms//os:windows": [],
        "//conditions:default": ["-O3"],
    }),
    includes = [
        "blas",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":eigen3",
    ],
)

cc_library(
    name = "blas_64",
    srcs = EIGEN_BLAS_SRCS,
    hdrs = ["blas/blas.h"],
    copts = select({
        "@platforms//os:windows": [],
        "//conditions:default": ["-O3"],
    }),
    defines = [
        "EIGEN_64BIT_BLAS",
        "BLAS_FUNC_SUFFIX=_64_",
    ],
    includes = [
        "blas",
    ],
    local_defines = [
        "EIGEN_BLAS_FUNC_SUFFIX=_64_",
        "cdotc_=cdotc_64_",
        "cdotu_=cdotu_64_",
        "zdotc_=zdotc_64_",
        "zdotu_=zdotu_64_",
        "cdotcw_=cdotcw_64_",
        "cdotuw_=cdotuw_64_",
        "zdotcw_=zdotcw_64_",
        "zdotuw_=zdotuw_64_",
        "lsame_=lsame_64_",
        "xerbla_=xerbla_64_",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":eigen3",
    ],
)

alias(
    name = "single",
    actual = ":blas",
    visibility = ["//visibility:public"],
)

alias(
    name = "double",
    actual = ":blas",
    visibility = ["//visibility:public"],
)

alias(
    name = "complex",
    actual = ":blas",
    visibility = ["//visibility:public"],
)

alias(
    name = "complex16",
    actual = ":blas",
    visibility = ["//visibility:public"],
)
