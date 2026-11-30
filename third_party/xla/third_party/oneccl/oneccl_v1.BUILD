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

load("@bazel_skylib//rules:expand_template.bzl", "expand_template")
load("@local_config_sycl//sycl:build_defs.bzl", "sycl_library")
load("@rules_cc//cc:cc_import.bzl", "cc_import")
load("@rules_cc//cc:cc_library.bzl", "cc_library")

_CMAKE_COMMON_LIST = {
    "#cmakedefine CCL_PRODUCT_STATUS": "#define CCL_PRODUCT_STATUS",
    "#cmakedefine CCL_PRODUCT_BUILD_DATE": "#define CCL_PRODUCT_BUILD_DATE",
    "#cmakedefine CCL_PRODUCT_FULL": "#define CCL_PRODUCT_FULL",
    "@CCL_MAJOR_VERSION@": "2022",
    "@CCL_MINOR_VERSION@": "1",
    "@CCL_UPDATE_VERSION@": "0",
    "@CCL_PRODUCT_STATUS@": "Gold",
    "@CCL_PRODUCT_BUILD_DATE@": "2026-05-13",
    "@CCL_PRODUCT_FULL@": "release",
}

expand_template(
    name = "oneccl_config_h",
    out = "include/oneapi/ccl/config.h",
    substitutions = _CMAKE_COMMON_LIST,
    template = "include/oneapi/ccl/config.h.in",
)

cc_import(
    name = "mpi",
    hdrs = glob(["deps/mpi/include/**/*.h"]),
    shared_library = "deps/mpi/lib/libmpi.so.12",
    visibility = ["//visibility:public"],
)

# oneCCL 2022.2.0 defaults to the OFI transport (CCL_ATL_TRANSPORT=ofi)
# and no longer falls back on MPI when libfabric cannot be loaded. oneCCL
# dopen() libfabric.so.1 at runtime. Therefore, use cc_import instead of
# cc_library for ofi.
cc_import(
    name = "ofi",
    hdrs = glob(["deps/ofi/include/**/*.h"]),
    shared_library = "deps/ofi/lib/libfabric.so.1",
    visibility = ["//visibility:public"],
)

# Separate C library for PMI C files (without -fsycl)
cc_library(
    name = "pmi_c_files",
    srcs = [
        "src/atl/util/pm/pmi_rt/pmi/simple_pmi.c",
        "src/atl/util/pm/pmi_rt/pmi/simple_pmiutil.c",
    ],
    hdrs = glob([
        "src/atl/util/pm/pmi_rt/pmi/*.h",
    ]),
    copts = [
        "-Wall",
        "-Wextra",
        "-Wno-unused-parameter",
        "-D_GNU_SOURCE",
        "-Wno-register",
    ],
    includes = [
        "src/atl/util/pm/pmi_rt/pmi",
    ],
)

cc_library(
    name = "level_zero",
    hdrs = glob([
        "deps/level_zero/**/*.h",
    ]),
    includes = [
        "deps/level_zero/include",
    ],
)

cc_library(
    name = "pmix",
    hdrs = glob([
        "deps/pmix/include/**/*.h",
    ]),
    includes = [
        "deps/pmix/include",
    ],
)

cc_library(
    name = "umf",
    hdrs = glob([
        "deps/umf/include/**/*.h",
    ]),
    includes = [
        "deps/umf/include",
    ],
)

sycl_library(
    name = "oneccl_v1",
    srcs = glob([
        "src/proxy/proxy.cpp",
        "src/proxy/proxy_func.cpp",
        "src/proxy/proxy_staging.cpp",
        "src/proxy/host_initiated/cmd_persistent_kernel.cpp",
        "src/atl/*.cpp",
        "src/atl/mpi/*.cpp",
        "src/atl/ofi/*.cpp",
        "src/atl/util/pm/pmi_resizable_rt/**/*.cpp",
        "src/atl/util/pm/pmi_rt/pmi_simple.cpp",
        "src/occp/inc/*.cpp",
        "src/occp/infra/*.cpp",
        "src/occp/occp/*.cpp",
        "src/occp/protocol/*.cpp",
        "src/coll/**/*.cpp",
        "src/comm/*.cpp",
        "src/common/**/*.cpp",
        "src/comp/**/*.cpp",
        "src/exec/**/*.cpp",
        "src/fusion/fusion.cpp",
        "src/hwloc/hwloc_wrapper.cpp",
        "src/native_device_api/sycl/export.cpp",
        "src/parallelizer/parallelizer.cpp",
        "src/sched/**/*.cpp",
        "src/topology/*.cpp",
        "src/unordered_coll/unordered_coll.cpp",
        "src/*.cpp",
        "src/umf/ipc.cpp",
    ]),
    hdrs = glob([
        "include/**/*.h",
        "include/**/*.hpp",
        "src/**/*.h",
        "src/**/*.hpp",
        "src/**/*.list",
        "src/atl/util/pm/pmi_rt/pmi_rt.c",
    ]) + [":oneccl_config_h"],
    copts = [
        "-Wall",
        "-Wextra",
        "-Wno-unused-parameter",
        "-fvisibility=internal",
        "-Wno-implicit-fallthrough",
        "-Wformat",
        "-Wformat-security",
        "-fstack-protector",
    ],
    defines = [
        "CCL_C_COMPILER=\\\"Clang\\\"",
        "CCL_CXX_COMPILER=\\\"Clang\\\"",
        "CCL_ENABLE_MPI",
        "CCL_ENABLE_OFI_HMEM",
        "CCL_ENABLE_PMIX",
        "CCL_ENABLE_STUB_BACKEND",
        "CCL_ENABLE_SYCL_INTEROP_EVENT",
        "CCL_ENABLE_UMF",
        "CCL_SYCL_ENABLE_ARCB",
        "CCL_SYCL_VEC_SUPPORT_BF16",
        "CCL_SYCL_VEC_SUPPORT_FP16",
        "_FORTIFY_SOURCE=2",
        "_GNU_SOURCE",
    ],
    includes = [
        "deps/level_zero/include",
        "deps/mpi/include",
        "deps/ofi/include",
        "deps/pmix/include",
        "deps/umf/include",
        "include",
        "src",
        "src/atl",
        "src/occp/inc",
        "src/occp/infra",
        "src/occp/protocol",
    ],
    linkopts = [
        "-ldl",
        "-lpthread",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":level_zero",
        ":mpi",
        ":ofi",
        ":pmi_c_files",
        ":pmix",
        ":umf",
        "@hwloc",
    ],
    alwayslink = True,
)
