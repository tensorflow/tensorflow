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

load("@bazel_skylib//:bzl_library.bzl", "bzl_library")
load("@bazel_skylib//rules:common_settings.bzl", "string_flag")
load("@local_config_rocm//rocm:build_defs.bzl", "rocm_gpu_architectures", "rocm_info", "rocm_lib_import", "rocm_path")
load("@rules_cc//cc:cc_import.bzl", "cc_import")
load("@rules_cc//cc:cc_library.bzl", "cc_library")

licenses(["restricted"])  # MPL2, portions GPL v3, LGPL v3, BSD-like

package(default_visibility = ["//visibility:private"])

_ROCM = rocm_info()

string_flag(
    name = "rocm_path_type",
    build_setting_default = "system",
    values = [
        "hermetic",
        "multiple",
        "system",
        "link_only",
    ],
)

config_setting(
    name = "build_hermetic",
    flag_values = {
        ":rocm_path_type": "hermetic",
    },
)

config_setting(
    name = "multiple_rocm_paths",
    flag_values = {
        ":rocm_path_type": "multiple",
    },
)

config_setting(
    name = "link_only",
    flag_values = {
        ":rocm_path_type": "link_only",
    },
)

config_setting(
    name = "using_hipcc",
    values = {
        "define": "using_rocm_hipcc=true",
    },
)

cc_library(
    name = "config",
    hdrs = [
        "rocm_config/rocm_config.h",
    ],
    include_prefix = "rocm",
    strip_include_prefix = "rocm_config",
    tags = [
        "gpu",
        "rocm-only",
    ],
)

cc_library(
    name = "config_hermetic",
    hdrs = [
        "rocm_config_hermetic/rocm_config.h",
    ],
    include_prefix = "rocm",
    strip_include_prefix = "rocm_config_hermetic",
    tags = [
        "gpu",
        "rocm-only",
    ],
)

cc_library(
    name = "rocm_config",
    tags = [
        "gpu",
        "rocm-only",
    ],
    visibility = ["//visibility:public"],
    deps = select({
        ":build_hermetic": [
            ":config_hermetic",
        ],
        "//conditions:default": [
            "config",
        ],
    }),
)

# libhipcxx ships under include/hipccl as {amd,cuda,hip,nv}, but hipCUB and
# rocThrust include it unprefixed (<cuda/std/...>, <hip/std/...>), so it needs
# an include root of its own with hipccl/ stripped.
cc_library(
    name = "rocm_libhipcxx_includes",
    hdrs = glob(
        [rocm_path("include/hipccl/**")],
        allow_empty = True,
    ),
    strip_include_prefix = rocm_path("include/hipccl"),
    tags = [
        "gpu",
        "rocm-only",
    ],
)

# This target is required to
# add includes that are used by rocm headers themself
# through the virtual includes
# cleaner solution would be to adjust the xla code
# and remove include prefix that is used to include rocm headers.
cc_library(
    name = "rocm_headers_includes",
    hdrs = glob([
        rocm_path("include/**"),
    ]),
    strip_include_prefix = rocm_path("include"),
    deps = [
        ":rocm_libhipcxx_includes",
        "@xla//third_party/libdrm:drm_headers",
    ],
    tags = [
        "gpu",
        "rocm-only",
    ],
)

cc_library(
    name = "rocm_headers",
    hdrs = glob([
        rocm_path("include/**"),
        rocm_path("lib/llvm/lib/**/*.h"),
    ]),
    defines = ["MIOPEN_BETA_API=1"],
    include_prefix = "rocm",
    strip_include_prefix = rocm_path(),
    visibility = ["//visibility:public"],
    deps = [
        ":rocm_config",
        ":rocm_headers_includes",
    ],
    tags = [
        "gpu",
        "rocm-only",
    ],
)

_ROCM_STAGED_RPATHS = [
    "-Wl,-rpath,{}/lib".format(_ROCM.rocm_runfiles_path),
    "-Wl,-rpath,{}/lib".format(_ROCM.rocm_execroot_path),
]

# The original installations behind TF_ROCM_MULTIPLE_PATHS, which the staged
# tree only symlinks to. Empty unless that variable was set.
_ROCM_HOST_LIB_RPATHS = [
    "-Wl,-rpath={}".format(_ROCM.rocm_lib_paths),
] if _ROCM.rocm_lib_paths else []

cc_library(
    name = "rocm_rpath",
    linkopts = select({
        ":build_hermetic": _ROCM_STAGED_RPATHS,
        ":link_only": [],
        ":multiple_rocm_paths": _ROCM_STAGED_RPATHS + _ROCM_HOST_LIB_RPATHS,
        "//conditions:default": _ROCM_STAGED_RPATHS + ["-Wl,-rpath,/opt/rocm/lib"],
    }),
    visibility = ["//visibility:public"],
    tags = [
        "gpu",
        "rocm-only",
    ],
)

alias(
    name = "hip",
    actual = ":hip_runtime",
    visibility = ["//visibility:public"],
)

rocm_lib_import(
    name = "hip_runtime",
    data = glob(
        [
            rocm_path("lib/libamdhip64.so*"),
            rocm_path("lib/librocm_kpack.so*"),
        ],
    ),
    interface_library = rocm_path("lib/libamdhip64.so"),
    deps = [
        ":amd_comgr_libs",
        ":hiprtc_libs",
        ":hsa_rocr_libs",
        ":rocprofiler_register_libs",
        ":system_libs",
    ],
)

filegroup(
    name = "hsa_rocr_libs_data",
    srcs = glob([rocm_path("lib/libhsa-runtime64.so*")]),
    tags = [
        "gpu",
        "rocm-only",
    ],
)

cc_library(
    name = "hsa_rocr_libs",
    data = [":hsa_rocr_libs_data"],
    deps = [
        ":rocprofiler_register_libs",
        ":system_libs",
    ],
    tags = [
        "gpu",
        "rocm-only",
    ],
)

cc_library(
    name = "hiprtc_libs",
    data = glob(
        [
            rocm_path("lib/libhiprtc.so*"),
            rocm_path("lib/libhiprtc-builtins.so*"),
        ],
    ),
    deps = [
        ":amd_comgr_libs",
        ":hsa_rocr_libs",
    ],
    tags = [
        "gpu",
        "rocm-only",
    ],
)

cc_library(
    name = "amd_comgr_libs",
    data = glob(
        [
            rocm_path("lib/libamd_comgr_loader.so*"),
            rocm_path("lib/libamd_comgr.so*"),
            rocm_path("lib/llvm/lib/libLLVM.so*"),
            rocm_path("lib/llvm/lib/libclang-cpp.so*"),
        ],
    ),
    deps = [
        ":system_libs",
    ],
    tags = [
        "gpu",
        "rocm-only",
    ],
)

filegroup(
    name = "rocprofiler_register_libs_data",
    srcs = glob(
        [
            rocm_path("lib/librocprofiler-register.so*"),
        ],
    ),
    tags = [
        "gpu",
        "rocm-only",
    ],
)

cc_library(
    name = "rocprofiler_register_libs",
    data = [":rocprofiler_register_libs_data"],
    tags = [
        "gpu",
        "rocm-only",
    ],
)

rocm_lib_import(
    name = "rocblas",
    data = glob([
        rocm_path("lib/librocblas.so*"),
        rocm_path("lib/rocblas/library/*fallback.dat"),
    ]) + glob([
        pattern
        for arch in rocm_gpu_architectures()
        for pattern in [
            rocm_path("lib/rocblas/library/*{}*".format(arch)),
            rocm_path("lib/rocblas/library/{}/**/*".format(arch)),
            rocm_path(".kpack/blas_lib_{}.kpack".format(arch)),
        ]
    ]),
    interface_library = rocm_path("lib/librocblas.so"),
    deps = [
        ":hip_runtime_libs",
        ":hipblaslt_libs",
        ":roctx_libs",
    ],
)

rocm_lib_import(
    name = "hipfft",
    data = glob([rocm_path("lib/libhipfft.so*")]),
    interface_library = rocm_path("lib/libhipfft.so"),
    deps = [
        ":hip_runtime_libs",
        ":rocfft_libs",
    ],
)

cc_library(
    name = "rocfft_libs",
    data = glob([rocm_path("lib/librocfft.so*")]) + glob([
        rocm_path(".kpack/fft_lib_{}.kpack".format(arch))
        for arch in rocm_gpu_architectures()
    ]),
    deps = [
        ":hip_runtime_libs",
        ":hiprtc_libs",
    ],
    tags = [
        "gpu",
        "rocm-only",
    ],
)

rocm_lib_import(
    name = "hiprand",
    data = glob([rocm_path("lib/libhiprand.so*")]),
    interface_library = rocm_path("lib/libhiprand.so"),
    deps = [
        ":hip_runtime_libs",
        ":rocrand_libs",
    ],
)

cc_library(
    name = "rocrand_libs",
    data = glob([rocm_path("lib/librocrand.so*")]) + glob([
        rocm_path(".kpack/rand_lib_{}.kpack".format(arch))
        for arch in rocm_gpu_architectures()
    ]),
    deps = [
        ":hip_runtime_libs",
    ],
    tags = [
        "gpu",
        "rocm-only",
    ],
)

cc_library(
    name = "rocm_core_libs",
    data = glob([rocm_path("lib/librocm-core.so*")]),
    tags = [
        "gpu",
        "rocm-only",
    ],
)

rocm_lib_import(
    name = "miopen",
    data = glob([
        rocm_path("lib/libMIOpen.so*"),
        rocm_path("lib/libMIOpen_private.so*"),
    ]) + glob([
        rocm_path("share/miopen/db/{}*".format(arch))
        for arch in rocm_gpu_architectures()
    ]) + glob([
        rocm_path("lib/libMIOpenCKGroupedConv_{}.so".format(arch))
        for arch in rocm_gpu_architectures()
    ]) + glob([
        rocm_path(".kpack/miopen_lib_{}.kpack".format(arch))
        for arch in rocm_gpu_architectures()
    ]),
    interface_library = rocm_path("lib/libMIOpen.so"),
    deps = [
        ":amd_comgr_libs",
        ":hip_runtime_libs",
        ":hipblaslt_libs",
        ":hiprtc_libs",
        ":rocblas_libs",
        ":rocm_core_libs",
        ":roctx_libs",
        ":system_libs",
    ],
)

rocm_lib_import(
    name = "rccl",
    data = glob([rocm_path("lib/librccl.so*")]) + glob([
        rocm_path(".kpack/rccl_lib_{}.kpack".format(arch))
        for arch in rocm_gpu_architectures()
    ]),
    interface_library = rocm_path("lib/librccl.so"),
    deps = [
        ":amdsmi_libs",
        ":hip_runtime_libs",
        ":rocm_core_libs",
        ":rocm_smi_libs",
        ":rocprofiler_register_libs",
        ":roctx_libs",
    ],
)

# Both SMI libraries are exposed here; consumers pick one. They must not be
# mixed in a single process, see the :smi alias in
# xla/stream_executor/rocm/BUILD.
rocm_lib_import(
    name = "amdsmi",
    data = glob([rocm_path("lib/libamd_smi.so*")]),
    interface_library = rocm_path("lib/libamd_smi.so"),
    deps = [
        ":system_libs",
    ],
)

rocm_lib_import(
    name = "rocm_smi",
    data = glob([rocm_path("lib/librocm_smi64.so*")]),
    interface_library = rocm_path("lib/librocm_smi64.so"),
    deps = [],
)

cc_import(
    name = "hsakmt",
    static_library = rocm_path("lib/libhsakmt.a"),
    visibility = ["//visibility:public"],
    tags = [
        "gpu",
        "rocm-only",
    ],
)

rocm_lib_import(
    name = "hsa_runtime",
    data = [":hsa_rocr_libs_data"],
    interface_library = rocm_path("lib/libhsa-runtime64.so"),
    deps = [],
)

bzl_library(
    name = "build_defs_bzl",
    srcs = ["build_defs.bzl"],
    visibility = ["//visibility:public"],
)

cc_library(
    name = "rocprim",
    visibility = ["//visibility:public"],
    deps = [
        ":rocm_headers_includes",
    ],
    tags = [
        "gpu",
        "rocm-only",
    ],
)

rocm_lib_import(
    name = "hipsparse",
    data = glob([rocm_path("lib/libhipsparse.so*")]),
    interface_library = rocm_path("lib/libhipsparse.so"),
    deps = [
        ":hip_runtime_libs",
        ":rocsparse_libs",
    ],
)

cc_library(
    name = "rocsparse_libs",
    data = glob([rocm_path("lib/librocsparse.so*")]) + glob([
        pattern
        for arch in rocm_gpu_architectures()
        for pattern in (
            rocm_path(".kpack/blas_lib_{}.kpack".format(arch)),
            rocm_path(".kpack/sparse_lib_{}.kpack".format(arch)),
        )
    ]),
    deps = [
        ":hip_runtime_libs",
        ":rocblas_libs",
        ":roctx_libs",
    ],
    tags = [
        "gpu",
        "rocm-only",
    ],
)

cc_library(
    name = "roctx_libs",
    data = glob([
        rocm_path("lib/libroctx64.so*"),
    ]),
    tags = [
        "gpu",
        "rocm-only",
    ],
)

rocm_lib_import(
    name = "roctracer",
    data = glob([
        rocm_path("lib/libroctracer64.so*"),
    ]),
    interface_library = rocm_path("lib/libroctracer64.so"),
    deps = [
        ":hsa_rocr_libs",
    ],
)

rocm_lib_import(
    name = "rocprofiler_sdk",
    data = glob([
        rocm_path("lib/librocprofiler-sdk*.so*"),
        rocm_path("lib/libhsa-amd-aqlprofile64.so*"),
    ]),
    interface_library = rocm_path("lib/librocprofiler-sdk.so"),
    deps = [
        ":amd_comgr_libs",
        ":system_libs",
    ],
)

rocm_lib_import(
    name = "rocprofiler_sdk_roctx",
    data = glob([rocm_path("lib/librocprofiler-sdk-roctx.so*")]),
    interface_library = rocm_path("lib/librocprofiler-sdk-roctx.so"),
    # NEEDED librocprofiler-register.so, which the glob above does not match.
    # Without this a hermetic build stages the shim without it and fails at load.
    deps = [":rocprofiler_register_libs"],
)

rocm_lib_import(
    name = "rocsolver",
    data = glob([
        rocm_path("lib/librocsolver.so*"),
        rocm_path("lib/host-math/lib/*.so*"),
    ]) + glob([
        pattern
        for arch in rocm_gpu_architectures()
        for pattern in (
            rocm_path(".kpack/blas_lib_{}.kpack".format(arch)),
            rocm_path(".kpack/solver_lib_{}.kpack".format(arch)),
        )
    ]),
    interface_library = rocm_path("lib/librocsolver.so"),
    deps = [
        ":hip_runtime_libs",
        ":rocblas_libs",
    ],
)

rocm_lib_import(
    name = "hipsolver",
    data = glob([rocm_path("lib/libhipsolver.so*")]),
    interface_library = rocm_path("lib/libhipsolver.so"),
    deps = [
        ":hip_runtime_libs",
        ":rocblas_libs",
        ":rocsolver_libs",
        ":rocsparse_libs",
    ],
)

rocm_lib_import(
    name = "hipblas",
    data = glob([rocm_path("lib/libhipblas.so*")]),
    interface_library = rocm_path("lib/libhipblas.so"),
    deps = [
        ":rocblas_libs",
        ":rocsolver_libs",
    ],
)

rocm_lib_import(
    name = "hipblaslt",
    data = glob(
        [
            rocm_path("lib/libhipblaslt.so*"),
            rocm_path("lib/librocroller.so*"),
            rocm_path("lib/liborigami.so*"),
            rocm_path("lib/libtensilelite-host.so*"),
            # ROCm 10.2 only: libtensilelite-host needs libomp, which it finds
            # via $ORIGIN/llvm/lib.
            rocm_path("lib/llvm/lib/libomp.so*"),
        ],
    ) + glob([
        pattern
        for arch in rocm_gpu_architectures()
        for pattern in [
            rocm_path("lib/hipblaslt/library/*{}*".format(arch)),
            rocm_path("lib/hipblaslt/library/{}/**/*".format(arch)),
        ]
    ]) + glob(
        [rocm_path("lib/hipblaslt/library/*")],
        exclude = [
            rocm_path("lib/hipblaslt/library/*gfx*"),
        ],
    ),
    interface_library = rocm_path("lib/libhipblaslt.so"),
    deps = [
        ":hip_runtime_libs",
        ":roctx_libs",
    ],
)

filegroup(
    name = "system_libs_data",
    srcs = glob(
        [
            rocm_path("lib/rocm_sysdeps/lib/*.so*"),
            rocm_path("lib/rocm_sysdeps/share/**"),
        ],
        allow_empty = True,
        exclude = [
            rocm_path("lib/rocm_sysdeps/share/terminfo/**"),
        ],
    ),
    tags = [
        "gpu",
        "rocm-only",
    ],
)

# rocm_sysdeps only exists in TheRock-based ROCm distributions. ROCm's own
# libraries find it via their embedded RUNPATH; the rpath here is for binaries
# that link a sysdeps library directly (see :drm, :drm_amdgpu, :numa). As with
# /opt/rocm/lib in :rocm_rpath, the /opt/rocm entry lets binaries run outside
# runfiles against a local TheRock install; it is skipped on classic ROCm.
# Also rocm_path_type=multiple is not rooted at /opt/rocm, so that flag embeds the
# host directories from TF_ROCM_MULTIPLE_PATHS and TF_ROCM_SYSDEPS_PATHS
# instead of /opt/rocm/lib/rocm_sysdeps/lib.
cc_library(
    name = "system_libs",
    data = [":system_libs_data"],
    linkopts = select({
        ":link_only": [],
        ":build_hermetic": [
            "-Wl,-rpath,{}/lib/rocm_sysdeps/lib".format(_ROCM.rocm_runfiles_path),
        ],
        ":multiple_rocm_paths": [
            "-Wl,-rpath,{}/lib/rocm_sysdeps/lib".format(_ROCM.rocm_runfiles_path),
        ] + _ROCM_HOST_LIB_RPATHS,
        "//conditions:default": [
            "-Wl,-rpath,{}/lib/rocm_sysdeps/lib".format(_ROCM.rocm_runfiles_path),
            "-Wl,-rpath,/opt/rocm/lib/rocm_sysdeps/lib",
        ],
    }),
    tags = [
        "gpu",
        "rocm-only",
    ],
)

# System libraries needed by consumers like MORI's libhsakmt.a (drm/numa
# symbols), exposed as real link targets (not just runtime data). Link the
# copy under lib/rocm_sysdeps/lib when the glob finds it (TheRock 7.10+, or
# any older tree staged from TF_ROCM_SYSDEPS_PATHS). When that glob is empty,
# pass -ldrm / -ldrm_amdgpu / -lnuma through to the host linker.
_DRM_LIBS = glob(
    [rocm_path("lib/rocm_sysdeps/lib/libdrm.so")],
    allow_empty = True,
)
_DRM_AMDGPU_LIBS = glob(
    [rocm_path("lib/rocm_sysdeps/lib/libdrm_amdgpu.so")],
    allow_empty = True,
)
_NUMA_LIBS = glob(
    [rocm_path("lib/rocm_sysdeps/lib/libnuma.so")],
    allow_empty = True,
)

cc_library(
    name = "drm",
    srcs = _DRM_LIBS,
    data = [":system_libs_data"],
    linkopts = ["-ldrm"] if not _DRM_LIBS else [],
    visibility = ["//visibility:public"],
    deps = [":system_libs"],
    tags = [
        "gpu",
        "rocm-only",
    ],
)

cc_library(
    name = "drm_amdgpu",
    srcs = _DRM_AMDGPU_LIBS,
    data = [":system_libs_data"],
    linkopts = ["-ldrm_amdgpu"] if not _DRM_AMDGPU_LIBS else [],
    visibility = ["//visibility:public"],
    deps = [":system_libs"],
    tags = [
        "gpu",
        "rocm-only",
    ],
)

cc_library(
    name = "numa",
    srcs = _NUMA_LIBS,
    data = [":system_libs_data"],
    linkopts = ["-lnuma"] if not _NUMA_LIBS else [],
    visibility = ["//visibility:public"],
    deps = [":system_libs"],
    tags = [
        "gpu",
        "rocm-only",
    ],
)

sh_binary(
    name = "hipcc",
    srcs = ["%{rocm_root}/bin/hipcc"],
    visibility = ["//visibility:public"],
)

sh_binary(
    name = "llvm-link",
    srcs = ["%{rocm_root}/lib/llvm/bin/llvm-link"],
    visibility = ["//visibility:public"],
)

sh_binary(
    name = "opt",
    srcs = ["%{rocm_root}/lib/llvm/bin/opt"],
    visibility = ["//visibility:public"],
)

filegroup(
    name = "toolchain_data",
    srcs = glob(
        include = [
            rocm_path("bin/hipcc"),
            rocm_path("lib/llvm/bin/*"),
            rocm_path("lib/llvm/lib/clang/*/include/**"),
            rocm_path("lib/llvm/lib/clang/*/lib/**/*.bc"),
            rocm_path("lib/llvm/lib/clang/*/lib/**/*.a"),
            rocm_path("lib/llvm/lib/*.so*"),
            rocm_path("share/hip/version"),
            rocm_path("amdgcn/**"),
        ],
        allow_empty = True,
    ) + [":system_libs_data"],
    visibility = ["//visibility:public"],
    tags = [
        "gpu",
        "rocm-only",
    ],
)

filegroup(
    name = "rocminfo",
    srcs = [
        rocm_path("bin/rocminfo"),
    ] + [
        ":hsa_rocr_libs_data",
        ":rocprofiler_register_libs_data",
        ":system_libs_data",
    ],
    visibility = ["//visibility:public"],
    tags = [
        "gpu",
        "rocm-only",
    ],
)

platform(
    name = "linux_x64",
    constraint_values = [
        "@platforms//os:linux",
        "@platforms//cpu:x86_64",
        "@bazel_tools//tools/cpp:clang",
    ],
    exec_properties = {
        "container-image": "docker://{}".format(_ROCM.rocm_rbe_docker_image),
        "Pool": _ROCM.rocm_rbe_pool,
        "OSFamily": "Linux",
    },
)

platform(
    name = "linux_x64_bb",
    constraint_values = [
        "@platforms//os:linux",
        "@platforms//cpu:x86_64",
        "@bazel_tools//tools/cpp:clang",
    ],
    exec_properties = {
        "Pool": _ROCM.rocm_rbe_pool,
        "OSFamily": "Linux",
    },
)
