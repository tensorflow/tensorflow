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
load("@local_config_sycl//sycl:build_defs.bzl", "if_sycl", "if_sycl_build_is_configured", "sycl_library")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@xla//xla/tsl:tsl.bzl", "tf_openmp_copts")
load("@xla//xla/tsl/mkl:build_defs.bzl", "if_mkl", "if_mkl_ml", "if_mkldnn_openmp")
load("@xla//xla/tsl/mkl:build_defs_gpu.bzl", "convert_cl_to_cpp")

exports_files(["LICENSE"])

_CMAKE_COMMON_LIST = {
    "#cmakedefine DNNL_USE_RT_OBJECTS_IN_PRIMITIVE_CACHE": "#undef DNNL_USE_RT_OBJECTS_IN_PRIMITIVE_CACHE",
    "#cmakedefine DNNL_WITH_LEVEL_ZERO": "#undef DNNL_WITH_LEVEL_ZERO",
    "#cmakedefine DNNL_ENABLE_STACK_CHECKER": "#undef DNNL_ENABLE_STACK_CHECKER",
    "#cmakedefine ONEDNN_BUILD_GRAPH": "#define ONEDNN_BUILD_GRAPH",
    "#cmakedefine DNNL_EXPERIMENTAL_SPARSE": "#define DNNL_EXPERIMENTAL_SPARSE",
    "#cmakedefine DNNL_EXPERIMENTAL": "#undef DNNL_EXPERIMENTAL",
    "#cmakedefine01 DNNL_EXPERIMENTAL_GROUPED_MEMORY": "#undef DNNL_EXPERIMENTAL_GROUPED_MEMORY",
    "#cmakedefine DNNL_SAFE_RBP": "#undef DNNL_SAFE_RBP",
    "#cmakedefine01 BUILD_TRAINING": "#define BUILD_TRAINING 1",
    "#cmakedefine01 BUILD_INFERENCE": "#define BUILD_INFERENCE 0",
    "#cmakedefine01 BUILD_PRIMITIVE_ALL": "#define BUILD_PRIMITIVE_ALL 1",
    "#cmakedefine01 BUILD_BATCH_NORMALIZATION": "#define BUILD_BATCH_NORMALIZATION 0",
    "#cmakedefine01 BUILD_BINARY": "#define BUILD_BINARY 0",
    "#cmakedefine01 BUILD_CONCAT": "#define BUILD_CONCAT 0",
    "#cmakedefine01 BUILD_CONVOLUTION": "#define BUILD_CONVOLUTION 0",
    "#cmakedefine01 BUILD_DECONVOLUTION": "#define BUILD_DECONVOLUTION 0",
    "#cmakedefine01 BUILD_ELTWISE": "#define BUILD_ELTWISE 0",
    "#cmakedefine01 BUILD_GATED_MLP": "#define BUILD_GATED_MLP 0",
    "#cmakedefine01 BUILD_GEMM_KERNELS_ALL": "#define BUILD_GEMM_KERNELS_ALL 1",
    "#cmakedefine01 BUILD_GEMM_KERNELS_NONE": "#define BUILD_GEMM_KERNELS_NONE 0",
    "#cmakedefine01 BUILD_GEMM_SSE41": "#define BUILD_GEMM_SSE41 1",
    "#cmakedefine01 BUILD_GEMM_AVX2": "#define BUILD_GEMM_AVX2 1",
    "#cmakedefine01 BUILD_GEMM_AVX512": "#define BUILD_GEMM_AVX512 1",
    "#cmakedefine01 BUILD_GROUP_NORMALIZATION": "#define BUILD_GROUP_NORMALIZATION 1",
    "#cmakedefine01 BUILD_INNER_PRODUCT": "#define BUILD_INNER_PRODUCT 0",
    "#cmakedefine01 BUILD_LAYER_NORMALIZATION": "#define BUILD_LAYER_NORMALIZATION 0",
    "#cmakedefine01 BUILD_LRN": "#define BUILD_LRN 0",
    "#cmakedefine01 BUILD_MATMUL": "#define BUILD_MATMUL 0",
    "#cmakedefine01 BUILD_POOLING": "#define BUILD_POOLING 0",
    "#cmakedefine01 BUILD_PRELU": "#define BUILD_PRELU 0",
    "#cmakedefine01 BUILD_REDUCTION": "#define BUILD_REDUCTION 0",
    "#cmakedefine01 BUILD_REORDER": "#define BUILD_REORDER 0",
    "#cmakedefine01 BUILD_RESAMPLING": "#define BUILD_RESAMPLING 0",
    "#cmakedefine01 BUILD_RNN": "#define BUILD_RNN 0",
    "#cmakedefine01 BUILD_SHUFFLE": "#define BUILD_SHUFFLE 0",
    "#cmakedefine01 BUILD_SOFTMAX": "#define BUILD_SOFTMAX 0",
    "#cmakedefine01 BUILD_SUM": "#define BUILD_SUM 0",
    "#cmakedefine01 BUILD_PRIMITIVE_CPU_ISA_ALL": "#define BUILD_PRIMITIVE_CPU_ISA_ALL 1",
    "#cmakedefine01 BUILD_SSE41": "#define BUILD_SSE41 0",
    "#cmakedefine01 BUILD_AVX2": "#define BUILD_AVX2 0",
    "#cmakedefine01 BUILD_AVX512": "#define BUILD_AVX512 0",
    "#cmakedefine01 BUILD_AMX": "#define BUILD_AMX 0",
    "#cmakedefine01 BUILD_GEN9": "#define BUILD_GEN9 0",
    "#cmakedefine01 BUILD_GEN11": "#define BUILD_GEN11 0",
    "#cmakedefine01 BUILD_SDPA": "#define BUILD_SDPA 1",
    "#cmakedefine01 BUILD_XE2": "#define BUILD_XE2 0",
    "#cmakedefine01 BUILD_XE3P": "#define BUILD_XE3P 0",
    "#cmakedefine01 BUILD_XE3": "#define BUILD_XE3 0",
    "#cmakedefine01 BUILD_XELP": "#define BUILD_XELP 0",
    "#cmakedefine01 BUILD_XEHPG": "#define BUILD_XEHPG 0",
    "#cmakedefine01 BUILD_XEHPC": "#define BUILD_XEHPC 0",
    "#cmakedefine01 BUILD_XEHP": "#define BUILD_XEHP 0",
    # SYCL specific settings
    "#cmakedefine DNNL_SYCL_CUDA": "#undef DNNL_SYCL_CUDA",
    "#cmakedefine DNNL_SYCL_HIP": "#undef DNNL_SYCL_HIP",
    "#cmakedefine DNNL_GPU_RUNTIME DNNL_RUNTIME_${DNNL_GPU_RUNTIME}": if_sycl_build_is_configured("#define DNNL_GPU_RUNTIME DNNL_RUNTIME_SYCL", "#define DNNL_GPU_RUNTIME DNNL_RUNTIME_NONE"),
    "#cmakedefine DNNL_GPU_VENDOR DNNL_VENDOR_${DNNL_GPU_VENDOR}": if_sycl_build_is_configured("#define DNNL_GPU_VENDOR DNNL_VENDOR_INTEL", "#define DNNL_GPU_VENDOR DNNL_VENDOR_NONE"),
    "#cmakedefine DNNL_WITH_SYCL": if_sycl_build_is_configured("#define DNNL_WITH_SYCL", "#undef DNNL_WITH_SYCL"),
    "#cmakedefine DNNL_SYCL_GENERIC": "#undef DNNL_SYCL_GENERIC",
    "#cmakedefine DNNL_DISABLE_GPU_REF_KERNELS": "#undef DNNL_DISABLE_GPU_REF_KERNELS",
    "#cmakedefine DNNL_EXPERIMENTAL_SYCL_KERNEL_COMPILER": "#undef DNNL_EXPERIMENTAL_SYCL_KERNEL_COMPILER",
    "#cmakedefine01 BUILD_PRIMITIVE_GPU_ISA_ALL": if_sycl_build_is_configured("#define BUILD_PRIMITIVE_GPU_ISA_ALL 1", "#define BUILD_PRIMITIVE_GPU_ISA_ALL 0"),
}

_DNNL_RUNTIME_OMP = {
    "#cmakedefine DNNL_CPU_THREADING_RUNTIME DNNL_RUNTIME_${DNNL_CPU_THREADING_RUNTIME}": "#define DNNL_CPU_THREADING_RUNTIME DNNL_RUNTIME_OMP",
    "#cmakedefine DNNL_CPU_RUNTIME DNNL_RUNTIME_${DNNL_CPU_RUNTIME}": "#define DNNL_CPU_RUNTIME DNNL_RUNTIME_OMP",
}

_DNNL_RUNTIME_OMP.update(_CMAKE_COMMON_LIST)

_DNNL_RUNTIME_THREADPOOL = {
    "#cmakedefine DNNL_CPU_THREADING_RUNTIME DNNL_RUNTIME_${DNNL_CPU_THREADING_RUNTIME}": "#define DNNL_CPU_THREADING_RUNTIME DNNL_RUNTIME_THREADPOOL",
    "#cmakedefine DNNL_CPU_RUNTIME DNNL_RUNTIME_${DNNL_CPU_RUNTIME}": "#define DNNL_CPU_RUNTIME DNNL_RUNTIME_THREADPOOL",
}

_DNNL_RUNTIME_THREADPOOL.update(_CMAKE_COMMON_LIST)

expand_template(
    name = "dnnl_config_h",
    out = "include/oneapi/dnnl/dnnl_config.h",
    substitutions = select({
        "@xla//xla/tsl/mkl:build_with_mkldnn_openmp": _DNNL_RUNTIME_OMP,
        "//conditions:default": _DNNL_RUNTIME_THREADPOOL,
    }),
    template = "include/oneapi/dnnl/dnnl_config.h.in",
)

# The headers oneDNN embeds for OpenCL, as selected in src/gpu/intel/CMakeLists.txt.
# These globs and the one for .cl files must match what CMake selects. They are
# the only selection: the generator embeds exactly the files passed to it.
_OCL_HEADERS = glob(
    [
        "src/gpu/intel/**/*.h",
        "src/gpu/intel/**/*.hxx",
    ],
    # gemm/jit headers are C++, not OpenCL.
    exclude = ["src/gpu/intel/gemm/jit/**"],
)

convert_cl_to_cpp(
    name = "kernel_list_generator",
    src = "src/gpu/intel/ocl_kernel_list.cpp.in",
    cl_list = glob(["src/gpu/intel/**/*.cl"]),
    header_list = _OCL_HEADERS,
)

# Create the file dnnl_version.h with DNNL version numbers.
# Currently, the version numbers are hard coded here. If DNNL is upgraded then
# the version numbers have to be updated manually. The version numbers can be
# obtained from the PROJECT_VERSION settings in CMakeLists.txt. The variable is
# set to "version_major.version_minor.version_patch". The git hash version can
# be set to NA.
# TODO(agramesh1): Automatically get the version numbers from CMakeLists.txt.
expand_template(
    name = "dnnl_version_h",
    out = "include/oneapi/dnnl/dnnl_version.h",
    substitutions = {
        "@DNNL_VERSION_MAJOR@": "3",
        "@DNNL_VERSION_MINOR@": "14",
        "@DNNL_VERSION_PATCH@": "2",
        "@DNNL_VERSION_HASH@": "4db284662a37cf46401655b5ee99391d9de52c00",
    },
    template = "include/oneapi/dnnl/dnnl_version.h.in",
)

expand_template(
    name = "dnnl_version_hash_h",
    out = "include/oneapi/dnnl/dnnl_version_hash.h",
    substitutions = {
        "@DNNL_VERSION_HASH@": "4db284662a37cf46401655b5ee99391d9de52c00",
    },
    template = "include/oneapi/dnnl/dnnl_version_hash.h.in",
)

_COPTS_LIST = select({
    "@xla//xla/tsl:windows": [],
    "//conditions:default": ["-fexceptions"],
}) + [
    "-UUSE_MKL",
    "-UUSE_CBLAS",
    "-DDNNL_ENABLE_MAX_CPU_ISA",
    "-DDNNL_ENABLE_GRAPH_DUMP",
] + tf_openmp_copts()

_INCLUDES_LIST = [
    "include",
    "src",
    "src/common",
    "src/cpu/gemm",
    "src/graph",
    "third_party/ittnotify",
    "third_party/ittnotify/ittnotify",
    "third_party/spdlog",
    "third_party/xbyak",
] + if_sycl_build_is_configured(
    [
        "include/oneapi",
        "include/oneapi/dnnl",
        "src/gpu/intel/gemm/jit",
        "src/gpu/intel/gemm/jit/include",
        "src/gpu/intel/gemm/jit/include/gemmstone",
        "src/gpu/intel/jit/ngen",
        "src/gpu/intel/jit/config",
        "src/gpu/intel/microkernels",
        "third_party/ngen",
        "third_party/level_zero",
    ],
    # TODO(intel-tf): Use default value to eliminate empty list
    [],
)

_TEXTUAL_HDRS_LIST = glob([
    "include/**/*",
    "src/common/*.hpp",
    "src/cpu/*.hpp",
    "src/cpu/**/*.hpp",
    "src/cpu/jit_utils/**/*.hpp",
    "src/graph/interface/*.hpp",
    "src/graph/backend/*.hpp",
    "src/graph/backend/dnnl/*.hpp",
    "src/graph/backend/fake/*.hpp",
    "src/graph/backend/dnnl/executables/*.hpp",
    "src/graph/backend/dnnl/passes/*.hpp",
    "src/graph/backend/dnnl/patterns/*.hpp",
    "src/graph/backend/dnnl/kernels/*.hpp",
    "src/graph/utils/*.hpp",
    "src/graph/utils/pm/*.hpp",
    "third_party/**/*.h",
    "third_party/ittnotify/**/*.h",
] + if_sycl_build_is_configured(
    [
        "src/gpu/*.hpp",
        "src/gpu/generic/*.hpp",
        "src/gpu/intel/*.hpp",
        "src/gpu/intel/**/*.hpp",
        "src/gpu/intel/include/*.h",
        "src/gpu/intel/gemm/jit/include/gemmstone/*.hpp",
        "src/gpu/intel/gemm/jit/include/internal/*.hpp",
        "src/gpu/intel/gemm/jit/selector/db/*.db",
        "src/gpu/intel/jit/gemm/include/internal/*.hpp",
        "src/gpu/intel/jit/gemm/generator/*.hpp",
        "src/gpu/intel/jit/gemm/selector/*.hpp",
        "src/gpu/intel/jit/gemm/include/*.hpp",
        "src/gpu/intel/jit/gemm/generator/pieces/*.hpp",
        "src/gpu/intel/gemm/jit/include/internal/*.hxx",
        "src/gpu/intel/gemm/jit/generator/pieces/*.hpp",
        "src/gpu/intel/gemm/jit/generator/pieces/*.cxx",
        "src/xpu/*.hpp",
        "src/xpu/ocl/*.hpp",
        "src/xpu/ocl/capi/*.hpp",
        "src/xpu/sycl/*.hpp",
        "src/xpu/sycl/capi/*.hpp",
        "src/xpu/ze/*.hpp",
        "third_party/ngen/*.hpp",
        "third_party/ngen/**/*.hpp",
    ],
    [],
)) + [
    ":dnnl_config_h",
    ":dnnl_version_h",
    ":dnnl_version_hash_h",
]

# Large autogen files take too long time to compile with usual optimization
# flags. These files just generate binary kernels and are not the hot spots,
# so we factor them out to lower compiler optimizations in ":dnnl_autogen".
# Using -O1 to enable optimizations to reduce stack consumption. (With -O0,
# compiler doesn't clean up stack from temporary objects.)
cc_library(
    name = "onednn_autogen",
    srcs = glob(["src/cpu/x64/gemm/**/*_kern_autogen*.cpp"]),
    copts = [
        "-O1",
        "-U_FORTIFY_SOURCE",
    ] + _COPTS_LIST,
    includes = _INCLUDES_LIST,
    textual_hdrs = _TEXTUAL_HDRS_LIST,
    visibility = ["//visibility:public"],
)

alias(
    name = "mkl_dnn",
    actual = if_sycl_build_is_configured(":onednn_gpu_and_cpu", ":onednn_cpu"),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "onednn_cpu",
    # Builds oneDNN with CPU support only (no GPU kernels).
    # Used when SYCL is not configured. See :onednn_gpu_and_cpu for GPU variant.
    srcs = glob(
        [
            "src/common/*.cpp",
            "src/cpu/*.cpp",
            "src/cpu/**/*.cpp",
            "src/cpu/jit_utils/**/*.cpp",
            "src/cpu/x64/**/*.cpp",
            "src/graph/interface/*.cpp",
            "src/graph/backend/*.cpp",
            "src/graph/backend/dnnl/*.cpp",
            "src/graph/backend/fake/*.cpp",
            "src/graph/backend/dnnl/executables/*.cpp",
            "src/graph/backend/dnnl/passes/*.cpp",
            "src/graph/backend/dnnl/patterns/*.cpp",
            "src/graph/backend/dnnl/kernels/*.cpp",
            "src/graph/utils/*.cpp",
            "src/graph/utils/pm/*.cpp",
            "third_party/ittnotify/**/*.c",
        ],
        exclude = [
            "src/common/logging.cpp",  # Dead code; exports bundled spdlog/fmt symbols.
            "src/cpu/aarch64/**",
            "src/cpu/ppc64/**",
            "src/cpu/rv64/**",
            "src/cpu/x64/gemm/**/*_kern_autogen.cpp",
            "src/cpu/sycl/**",
        ],
    ),
    copts = _COPTS_LIST + [
        "-DDNNL_ENABLE_ITT_TASKS",  # Enable ITT for CPU
    ],
    includes = _INCLUDES_LIST,
    # TODO(penpornk): Use lrt_if_needed from tensorflow.bzl instead.
    linkopts = select({
        "@xla//xla/tsl:linux_aarch64": ["-lrt"],
        "@xla//xla/tsl:linux_x86_64": ["-lrt"],
        "@xla//xla/tsl:linux_ppc64le": ["-lrt"],
        "@xla//xla/tsl:linux_riscv64": ["-lrt"],
        "//conditions:default": [],
    }),
    textual_hdrs = _TEXTUAL_HDRS_LIST,
    visibility = ["//visibility:public"],
    deps = [":onednn_autogen"] + if_mkl_ml(
        ["@xla//xla/tsl/mkl:intel_binary_blob"],
        [],
    ),
)

sycl_library(
    name = "onednn_gpu_and_cpu",
    # Builds oneDNN with both CPU and GPU (Intel) support using SYCL runtime.
    srcs = glob(
        [
            "src/common/*.cpp",
            "src/cpu/*.cpp",
            "src/cpu/**/*.cpp",
            "src/common/ittnotify/*.c",
            "src/cpu/jit_utils/**/*.cpp",
            "src/cpu/x64/**/*.cpp",
            "src/graph/interface/*.cpp",
            "src/graph/backend/*.cpp",
            "src/graph/backend/dnnl/*.cpp",
            "src/graph/backend/fake/*.cpp",
            "src/graph/backend/dnnl/passes/*.cpp",
            "src/graph/backend/dnnl/patterns/*.cpp",
            "src/graph/backend/dnnl/kernels/*.cpp",
            "src/graph/backend/dnnl/executables/*.cpp",
            "src/graph/utils/*.cpp",
            "src/graph/utils/pm/*.cpp",
            "src/xpu/*.cpp",
            "src/xpu/sycl/*.cpp",
            "src/xpu/sycl/capi/*.cpp",
            "src/xpu/ocl/*.cpp",
            "src/xpu/ocl/capi/*.cpp",
            "src/xpu/ze/*.cpp",
            "src/gpu/*.cpp",
            "src/gpu/generic/*.cpp",
            "src/gpu/intel/*.cpp",
            "src/gpu/intel/**/*.cpp",
        ],
        exclude = [
            "src/common/logging.cpp",  # Dead code; exports bundled spdlog/fmt symbols.
            "src/cpu/aarch64/**",
            "src/cpu/ppc64/**",
            "src/cpu/rv64/**",
            "src/cpu/x64/gemm/**/*_kern_autogen.cpp",
            "src/cpu/sycl/**",
            "src/common/ittnotify/**",
            "src/gpu/amd/**",
            "src/gpu/intel/conv/jit/v2/planner/planner_main.cpp",
            "src/gpu/nvidia/**",
        ],
    ) + [
        ":kernel_list_generator",
    ],
    copts = _COPTS_LIST + [
        "-fno-operator-names",
        "-fsycl",
        "-DCL_TARGET_OPENCL_VERSION=300",
        "-DDNNL_ENABLE_JIT_PROFILING=0",  # disable profiling for Sycl build
        "-DDNNL_ENABLE_JIT_DUMP=0",
        "-DGEMMSTONE_BUILD_XE2",
        "-DGEMMSTONE_BUILD_XE3",
        "-DGEMMSTONE_BUILD_XE3P",
        "-DGEMMSTONE_BUILD_12P8",
        "-DGEMMSTONE_BUILD_12P7",
        "-DGEMMSTONE_BUILD_12HP",
        "-DGEMMSTONE_BUILD_12LP",
    ],
    includes = _INCLUDES_LIST,
    textual_hdrs = _TEXTUAL_HDRS_LIST,
    visibility = ["//visibility:public"],
    deps = [":onednn_autogen"],
)
