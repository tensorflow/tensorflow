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

# NVIDIA NCCL 2
# A package of optimized primitives for collective multi-GPU communication.

load("@bazel_skylib//rules:expand_template.bzl", "expand_template")
load("@bazel_skylib//rules:write_file.bzl", "write_file")
load(
    "@local_config_cuda//cuda:build_defs.bzl",
    "cuda_library",
)
load(
    "@local_config_nccl//:build_defs.bzl",
    "cuda_rdc_library",
)
load(
    "@local_config_nccl//:generated_names.bzl",
    "GENERATED_SOURCES",
)
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_python//python:defs.bzl", "py_binary")

licenses(["notice"])

exports_files(["LICENSE.txt"])

NCCL_MAJOR = 2

NCCL_MINOR = 32

NCCL_PATCH = 7

NCCL_VERSION = NCCL_MAJOR * 10000 + NCCL_MINOR * 100 + NCCL_PATCH  # e.g., 21605

expand_template(
    name = "nccl_header_version",
    out = "src/nccl.h",
    substitutions = {
        "${nccl:Major}": str(NCCL_MAJOR),
        "${nccl:Minor}": str(NCCL_MINOR),
        "${nccl:Patch}": str(NCCL_PATCH),
        "${nccl:Suffix}": "\"\"",
        "${nccl:Version}": str(NCCL_VERSION),
    },
    template = "src/nccl.h.in",
)

write_file(
    name = "nccl_git_version_header",
    out = "src/include/nccl_git_version.h",
    content = [
        "#define NCCL_GIT_BRANCH \"unknown\"",
        "#define NCCL_GIT_COMMIT_HASH \"unknown\"",
    ],
)

# This additional header allows us to determine the configured NCCL version
# without including the rest of NCCL.
write_file(
    name = "nccl_config_header",
    out = "nccl_config.h",
    content = [
        "#define TF_NCCL_VERSION \"{}\"".format(NCCL_MAJOR),
    ],
)

cc_library(
    name = "nccl_config",
    hdrs = ["nccl_config.h"],
    include_prefix = "third_party/nccl",
    visibility = ["//visibility:public"],
)

cc_library(
    name = "src_hdrs",
    hdrs = [
        "src/include/collectives.h",
        "src/nccl.h",
    ] + glob(
        [
            "src/**/*.cuh",
            "src/**/*.h",
        ],
        exclude = [
            "src/device/**",
            "src/include/**",
            "src/transport/net_ib/gdaki/doca-gpunetio/**",
        ],
    ),
    includes = ["src"],
    tags = [
        "cuda-only",
        "gpu",
    ],
)

cc_library(
    name = "include_hdrs",
    hdrs = glob([
        "src/device/symmetric/gin_scratch*.h",
        "src/include/**",
    ]) + ["src/include/nccl_git_version.h"],
    includes = ["src/include"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = ["@local_config_cuda//cuda:cuda_headers"],
)

cc_library(
    name = "plugin_hdrs",
    hdrs = glob(["src/include/plugin/**"]),
    strip_include_prefix = "src/include/plugin",
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = ["@local_config_cuda//cuda:cuda_headers"],
)

cc_library(
    name = "device_hdrs",
    hdrs = glob([
        "src/device/**/*.cuh",
        "src/device/**/*.h",
    ]),
    strip_include_prefix = "src/device",
    tags = [
        "cuda-only",
        "gpu",
    ],
)

cc_library(
    name = "doca_device_hdrs",
    hdrs = glob([
        "src/transport/net_ib/gdaki/doca-gpunetio/include/**/*.cuh",
        "src/transport/net_ib/gdaki/doca-gpunetio/include/**/*.h",
    ]),
    include_prefix = "doca_gpunetio",
    strip_include_prefix = "src/transport/net_ib/gdaki/doca-gpunetio/include",
    tags = [
        "cuda-only",
        "gpu",
    ],
)

cc_library(
    name = "gdaki",
    srcs = glob(["src/transport/net_ib/gdaki/doca-gpunetio/src/*.cpp"]),
    hdrs = glob([
        "src/transport/net_ib/gdaki/doca-gpunetio/**/*.h",
        "src/transport/net_ib/gdaki/doca-gpunetio/**/*.hpp",
    ]),
    includes = [
        "src/transport/net_ib/gdaki/doca-gpunetio/include",
        "src/transport/net_ib/gdaki/doca-gpunetio/src",
    ],
    linkopts = ["-ldl"],
    local_defines = [
        "DOCA_GPUNETIO_USE_CUDA_WRAPPER",
        "DOCA_VERBS_USE_NET_WRAPPER",
    ],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = ["@local_config_cuda//cuda:cuda_headers"],
)

py_binary(
    name = "generate",
    srcs = ["src/device/generate.py"],
    python_version = "PY3",
)

py_binary(
    name = "generate_general",
    srcs = ["src/device/general/generate.py"],
    main = "src/device/general/generate.py",
    python_version = "PY3",
)

py_binary(
    name = "generate_symmetric",
    srcs = ["src/device/symmetric/generate.py"],
    main = "src/device/symmetric/generate.py",
    python_version = "PY3",
)

genrule(
    name = "generated_srcs",
    srcs = [],
    outs = ["result.tar"],
    cmd = """
    mkdir -p src/device/generated
    $(location :generate) src/device/generated
    mkdir -p src/device/generated_general
    $(location :generate_general) src/device/generated_general
    mkdir -p src/device/generated_symmetric
    $(location :generate_symmetric) src/device/generated_symmetric
    # Retry the tar command three times to avoid flakiness.
    (r=3;while ! tar --warning=no-file-changed -cf $@ src ; do ((--r))||exit;sleep 1;done)
    """,
    tools = [
        ":generate",
        ":generate_general",
        ":generate_symmetric",
    ],
)

genrule(
    name = "generated_sources",
    srcs = ["generated_srcs"],
    outs = ["generated_names.bzl"],
    cmd = """
    echo '"List of sources generated by :generate_nccl_kernels"' > $@
    echo "GENERATED_SOURCES = [" >> $@
    tar --list -f $< | grep '.cc' |  sort | sed -e 's/\\(.*\\)/    "\\1",/' >> $@
    echo "]" >> $@
    """,
)

EXTRACT_CMD = """
    set -x
    OUTDIR=$$(mktemp -d)
    tar -C $$OUTDIR -xf $(location :generated_srcs)
    for outf in $(OUTS); do
      F=$$(echo $$outf | sed -e 's@.*/src/device/generated@@')
      mv $$OUTDIR/src/device/generated$$F $$outf
    done
"""

genrule(
    name = "generated_files",
    srcs = [":generated_srcs"],
    outs = GENERATED_SOURCES,
    cmd = EXTRACT_CMD,
)

genrule(
    name = "diag_p2p_cu_cc",
    srcs = ["src/diagnostics/device/p2p.cu"],
    outs = ["src/diagnostics/device/p2p.cu.cc"],
    cmd = "sed 's|#include \"../p2p.h\"|#include \"diagnostics/p2p.h\"|' $< > $@",
)

cuda_rdc_library(
    name = "device",
    srcs = [
        ":diag_p2p_cu_cc",
        ":generated_files",
    ] + glob(include = [
        "src/device/**/*.cu.cc",
    ]),
    local_defines = ["NCCL_OS_LINUX"] + select({
        "@local_config_cuda//cuda:using_clang": ["__CUDACC_EXTENDED_LAMBDA__"],
        "//conditions:default": [],
    }),
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":device_hdrs",
        ":doca_device_hdrs",
        ":include_hdrs",
        ":plugin_hdrs",
        ":src_hdrs",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

cc_library(
    name = "net",
    srcs = [
        "src/transport/coll_net.cc",
        "src/transport/net.cc",
    ],
    linkopts = ["-lrt"],
    local_defines = ["NCCL_OS_LINUX"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":include_hdrs",
        ":plugin_hdrs",
        ":src_hdrs",
    ],
)

cc_library(
    name = "nccl_via_stub",
    hdrs = ["src/nccl.h"],
    include_prefix = "third_party/nccl",
    strip_include_prefix = "src",
    tags = [
        "cuda-only",
        "gpu",
    ],
    visibility = ["//visibility:public"],
    deps = [
        "@local_config_cuda//cuda:cuda_headers",
        "@xla//xla/tsl/cuda:nccl",
    ],
)

cc_library(
    name = "nccl_headers",
    hdrs = ["src/nccl.h"],
    include_prefix = "third_party/nccl",
    strip_include_prefix = "src",
    tags = [
        "cuda-only",
        "gpu",
    ],
    visibility = ["//visibility:public"],
    deps = [
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

cc_library(
    name = "nccl",
    srcs = glob(
        include = [
            "src/**/*.cc",
            # Required for header inclusion checking, see below for details.
            "src/graph/*.h",
        ],
        # Exclude device-library code.
        exclude = [
            "src/device/**",
            "src/transport/coll_net.cc",
            "src/transport/net.cc",
            "src/enqueue/enqueue.cc",
            "src/init.cc",
            "src/os/linux_enhcompat.cc",
            "src/os/windows*.cc",
            "src/param/ncclparam.cc",
            # RAS is a health-checking system (starting from NCCL 2.24:
            # https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/ras.html
            # It's not reqired for NCCL to work.
            "src/ras/client.cc",
            "src/transport/net_ib_stub.cc",
            "src/transport/net_nd/**",
            "src/transport/net_socket_stub.cc",
        ],
    ) + [
        # Required for header inclusion checking (see
        # http://docs.bazel.build/versions/master/be/c-cpp.html#hdrs).
        # Files in src/ which #include "nccl.h" load it from there rather than
        # from the virtual includes directory.
        "src/include/collectives.h",
        "src/nccl.h",
    ],
    hdrs = ["src/nccl.h"],
    include_prefix = "third_party/nccl",
    linkopts = ["-lrt"],
    local_defines = ["NCCL_OS_LINUX"],
    strip_include_prefix = "src",
    tags = [
        "cuda-only",
        "gpu",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":device",
        ":enqueue",
        ":gdaki",
        ":include_hdrs",
        ":net",
        ":plugin_hdrs",
        ":src_hdrs",
    ],
)

alias(
    name = "enqueue",
    actual = select({
        "@local_config_cuda//cuda:using_clang": ":enqueue_clang",
        "@local_config_cuda//cuda:using_nvcc": ":enqueue_nvcc",
    }),
)

# Kernels and their names have special treatment in CUDA compilation.
# Specifically, the host-side kernel launch stub (host-side representation of
# the kernel) ends up having the name which does not match the actual kernel
# name. In order to correctly refer to the kernel the referring code must be
# compiled as CUDA. Both enqueue.cc and init.cc (ncclProgressCounterCaptureGpuTime)
# reference __global__ kernels directly.
cuda_library(
    name = "enqueue_clang",
    srcs = [
        "src/enqueue/enqueue.cc",
        "src/init.cc",
    ],
    hdrs = ["src/nccl.h"],
    copts = [
        "--cuda-host-only",
    ],
    include_prefix = "third_party/nccl",
    linkopts = ["-lrt"],
    # The following definition is needed to enable placeholder literals such as
    # PRIx64 defined at the inttypes.h since Tensorflow docker image uses
    # an old version of glibc.
    local_defines = [
        "__STDC_FORMAT_MACROS",
        "NCCL_OS_LINUX",
    ],
    strip_include_prefix = "src",
    tags = [
        "cuda-only",
        "gpu",
    ],
    target_compatible_with = select({
        "@local_config_cuda//cuda:using_clang": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    visibility = ["//visibility:public"],
    deps = [
        ":device",
        ":include_hdrs",
        ":plugin_hdrs",
        ":src_hdrs",
    ],
)

cc_library(
    name = "enqueue_nvcc",
    srcs = [
        "src/enqueue/enqueue.cc",
        "src/init.cc",
    ],
    hdrs = ["src/nccl.h"],
    include_prefix = "third_party/nccl",
    linkopts = ["-lrt"],
    local_defines = ["NCCL_OS_LINUX"],
    strip_include_prefix = "src",
    tags = [
        "cuda-only",
        "gpu",
    ],
    target_compatible_with = select({
        "@local_config_cuda//cuda:using_nvcc": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    visibility = ["//visibility:public"],
    deps = [
        ":device",
        ":include_hdrs",
        ":plugin_hdrs",
        ":src_hdrs",
    ],
)
