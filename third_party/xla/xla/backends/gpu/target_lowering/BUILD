load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@xla//third_party/rules_python/python:py_binary.bzl", "py_binary")
load("//xla:xla.default.bzl", "xla_cc_test")
load(
    "//xla/tests:build_defs.bzl",
    "NVIDIA_GPU_DEFAULT_BACKENDS",
    "xla_test",
)
load(
    "//xla/tsl:tsl.bzl",
    "if_google",
    "if_oss",
    "internal_visibility",
)

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = internal_visibility([":friends"]),
    licenses = ["notice"],
)

package_group(
    name = "friends",
    includes = ["//xla:friends"],
)

cc_library(
    name = "target_lowering",
    srcs = ["gpu_backend_lib.cc"],
    hdrs = ["gpu_backend_lib.h"],
    deps = [
        ":load_ir_module",
        ":utils",
        "//xla:util",
        "//xla:xla_proto_cc",
        "//xla/codegen:intrinsic_lib",
        "//xla/codegen/intrinsic",
        "//xla/codegen/intrinsic:intrinsic_compiler_lib",
        "//xla/service/llvm_ir:llvm_command_line_options",
        "//xla/service/llvm_ir:llvm_type_conversion_util",
        "//xla/service/llvm_ir:llvm_util",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:errors",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@llvm-project//llvm:Analysis",
        "@llvm-project//llvm:BitReader",
        "@llvm-project//llvm:BitWriter",
        "@llvm-project//llvm:CodeGen",
        "@llvm-project//llvm:Core",
        "@llvm-project//llvm:IPO",
        "@llvm-project//llvm:Linker",
        "@llvm-project//llvm:MC",
        "@llvm-project//llvm:ObjCARC",  # buildcleaner: keep
        "@llvm-project//llvm:Passes",
        "@llvm-project//llvm:Scalar",
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:Target",
        "@llvm-project//llvm:TargetParser",
        "@tsl//tsl/platform:path",
        "@tsl//tsl/profiler/lib:scoped_annotation",
    ],
)

cc_library(
    name = "target_constants",
    hdrs = ["target_constants.h"],
)

cc_library(
    name = "ptx_version_util",
    srcs = ["ptx_version_util.cc"],
    hdrs = ["ptx_version_util.h"],
    deps = ["//xla/stream_executor:semantic_version"],
)

cc_library(
    name = "nvptx_compilation_target",
    srcs = ["nvptx_compilation_target.cc"],
    hdrs = ["nvptx_compilation_target.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        "//xla:util",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@llvm-project//llvm:MC",
        "@llvm-project//llvm:NVPTXInfo",  # buildcleaner: keep
        "@llvm-project//llvm:NVPTXUtilsAndDesc",  # buildcleaner: keep
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:TargetParser",
    ],
)

cc_library(
    name = "nvptx_backend",
    srcs = ["nvptx_backend.cc"],
    hdrs = ["nvptx_backend.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":load_ir_module",
        ":nvptx_compilation_target",
        ":nvptx_libdevice_path",
        ":target_lowering",
        "//xla:util",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/core:metrics",
        "//xla/service/llvm_ir:llvm_command_line_options",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/tsl/platform:env",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@llvm-project//llvm:Analysis",
        "@llvm-project//llvm:BitReader",
        "@llvm-project//llvm:BitWriter",
        "@llvm-project//llvm:CodeGen",
        "@llvm-project//llvm:Core",
        "@llvm-project//llvm:IPO",
        "@llvm-project//llvm:Linker",
        "@llvm-project//llvm:NVPTXCodeGen",  # buildcleaner: keep
        "@llvm-project//llvm:ObjCARC",  # buildcleaner: keep
        "@llvm-project//llvm:Passes",
        "@llvm-project//llvm:Scalar",
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:Target",
        "@llvm-project//llvm:TargetParser",
        "@tsl//tsl/platform:path",
        "@tsl//tsl/profiler/lib:scoped_annotation",
        "@tsl//tsl/profiler/lib:traceme",
    ],
)

py_binary(
    name = "generate_amdgpu_device_lib_data_tool",
    srcs = ["generate_amdgpu_device_lib_data_tool.py"],
    strict_deps = True,
    type_checking = False,
)

genrule(
    name = "generate_amdgpu_device_lib_data",
    srcs = if_oss([
        "@rocm_device_libs//:ockl",
        "@rocm_device_libs//:ocml",
    ]),
    outs = ["amdgpu_device_lib_data.h"],
    cmd = "$(location {}) --llvm_link_bin $(location {}) $(SRCS) -o $@ --cpp_identifier=kAMDGPUDeviceLibData".format(
        ":generate_amdgpu_device_lib_data_tool",
        "@llvm-project//llvm:llvm-link",
    ),
    tags = if_google([
        # Embedding libdevice is not supported in the Google-internal build.
        "manual",
        "notap",
        "nobuilder",
    ]),
    tools = [
        ":generate_amdgpu_device_lib_data_tool",
        "@llvm-project//llvm:llvm-link",
    ],
)

cc_library(
    name = "amdgpu_device_lib_data",
    hdrs = [
        ":generate_amdgpu_device_lib_data",
    ],
    tags = if_google([
        # Embedding libdevice is not supported in the Google-internal build.
        "manual",
        "notap",
        "nobuilder",
    ]),
    deps = [
        "@llvm-project//llvm:Support",
    ],
)

cc_library(
    name = "amdgpu_backend",
    srcs = ["amdgpu_backend.cc"],
    hdrs = ["amdgpu_backend.h"],
    local_defines = if_oss([
        "HAS_SUPPORT_FOR_LLD_AS_A_LIBRARY=1",
        "HAS_SUPPORT_FOR_EMBEDDED_LIB_DEVICE=1",
    ]),
    tags = [
        "gpu",
        "nofixdeps",  # This target crashes build_cleaner ¯\_(ツ)_/¯
        "rocm-only",
    ],
    deps = [
        ":load_ir_module",
        ":target_lowering",
        "//xla:util",
        "//xla:xla_proto_cc",
        "//xla/service/llvm_ir:llvm_command_line_options",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:kernel_stats",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:sha256",
        "//xla/tsl/platform:status",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/util:env_var",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/synchronization",
        "@llvm-project//llvm:AMDGPUAsmParser",  # buildcleaner: keep
        "@llvm-project//llvm:Analysis",
        "@llvm-project//llvm:BinaryFormat",
        "@llvm-project//llvm:BitReader",
        "@llvm-project//llvm:BitWriter",
        "@llvm-project//llvm:CodeGen",
        "@llvm-project//llvm:Core",
        "@llvm-project//llvm:IPO",
        "@llvm-project//llvm:Linker",
        "@llvm-project//llvm:MC",
        "@llvm-project//llvm:ObjCARC",  # buildcleaner: keep
        "@llvm-project//llvm:Object",
        "@llvm-project//llvm:Passes",
        "@llvm-project//llvm:Scalar",
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:Target",
        "@llvm-project//llvm:TargetParser",
        "@tsl//tsl/platform:path",
        "@tsl//tsl/platform:random",
        "@tsl//tsl/profiler/lib:traceme",
    ] + if_oss([
        # keep sorted
        ":amdgpu_device_lib_data",
        "@llvm-project//lld:Common",
        "@llvm-project//lld:ELF",  # buildcleaner: keep
    ]),
)

cc_library(
    name = "load_ir_module",
    hdrs = ["load_ir_module.h"],
    deps = [
        "@com_google_absl//absl/strings:string_view",
    ] + if_google(
        ["//xla/backends/gpu/target_lowering/google:load_ir_module"],
        ["//xla/backends/gpu/target_lowering/default:load_ir_module"],
    ),
)

cc_library(
    name = "nvptx_libdevice_path",
    hdrs = ["nvptx_libdevice_path.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        "@com_google_absl//absl/strings:string_view",
    ] + if_google(
        ["//xla/backends/gpu/target_lowering/google:nvptx_libdevice_path"],
        ["//xla/backends/gpu/target_lowering/default:nvptx_libdevice_path"],
    ),
)

cc_library(
    name = "nvptx_utils",
    srcs = ["nvptx_utils.cc"],
    hdrs = ["nvptx_utils.h"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@tsl//tsl/platform:cuda_root_path",
    ],
)

cc_library(
    name = "utils",
    srcs = ["utils.cc"],
    hdrs = ["utils.h"],
    deps = [
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

xla_cc_test(
    name = "nvptx_compilation_target_test",
    size = "small",
    srcs = ["nvptx_compilation_target_test.cc"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":nvptx_compilation_target",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
        "@llvm-project//llvm:TargetParser",
    ],
)

xla_cc_test(
    name = "nvptx_backend_test",
    size = "small",
    srcs = ["nvptx_backend_test.cc"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":nvptx_backend",
        ":nvptx_compilation_target",
        ":ptx_version_util",
        "//xla:xla_proto_cc",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
        "@llvm-project//llvm:Core",
        "@llvm-project//llvm:TargetParser",
    ],
)

xla_cc_test(
    name = "amdgpu_bitcode_link_test",
    size = "small",
    srcs = ["amdgpu_bitcode_link_test.cc"],
    data = [
        "tests_data/amdgpu.ll",
    ],
    tags = if_google([
        # Embedded libdevice is required for this test, but not supported in the Google-internal build.
        "notap",
        "manual",
        "nobuilder",
    ]) + [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":amdgpu_backend",
        ":load_ir_module",
        "//xla:debug_options_flags",
        "//xla/tsl/platform:test",
        "@com_google_googletest//:gtest_main",
        "@llvm-project//llvm:ir_headers",
        "@tsl//tsl/platform:path",
    ],
)

xla_cc_test(
    name = "amdgpu_register_spilling_test",
    size = "small",
    srcs = ["amdgpu_register_spilling_test.cc"],
    data = [
        "tests_data/amdgpu_dynamic_stack.ll",
        "tests_data/amdgpu_no_spills.ll",
        "tests_data/amdgpu_sgpr_spills.ll",
        "tests_data/amdgpu_vgpr_spills.ll",
    ],
    tags = [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":amdgpu_backend",
        ":load_ir_module",
        "//xla:debug_options_flags",
        "//xla:xla_proto_cc",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:kernel_stats",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest_main",
        "@llvm-project//llvm:ir_headers",
        "@tsl//tsl/platform:path",
        "@tsl//tsl/platform:test",
    ],
)

xla_cc_test(
    name = "amdgpu_backend_test",
    size = "small",
    srcs = ["amdgpu_backend_test.cc"],
    data = [
        "tests_data/amdgpu_xla_loop_fusion.ll",
    ],
    tags = if_google([
        "notap",
        "manual",
        "nobuilder",
    ]) + [
        "gpu",
        "rocm-only",
    ],
    deps = [
        ":amdgpu_backend",
        ":load_ir_module",
        "//xla:debug_options_flags",
        "//xla:xla_proto_cc",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor/rocm:rocm_compute_capability",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
        "@llvm-project//llvm:Core",
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:TargetParser",
        "@tsl//tsl/platform:path",
    ],
)

xla_cc_test(
    name = "load_ir_module_test",
    size = "small",
    srcs = ["load_ir_module_test.cc"],
    data = ["tests_data/saxpy.ll"],
    deps = [
        ":load_ir_module",
        "//xla/tests:xla_internal_test_main",
        "//xla/tsl/platform:test",
        "@llvm-project//llvm:ir_headers",
        "@tsl//tsl/platform:path",
        "@tsl//tsl/platform:test",
    ],
)

xla_cc_test(
    name = "nvptx_utils_test",
    srcs = ["nvptx_utils_test.cc"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":nvptx_utils",
        "//xla/tests:xla_internal_test_main",
        "@com_google_googletest//:gtest",
        "@tsl//tsl/platform:test",
    ],
)

xla_cc_test(
    name = "utils_test",
    size = "small",
    srcs = ["utils_test.cc"],
    deps = [
        ":utils",
        "//xla/tests:xla_internal_test_main",
        "@tsl//tsl/platform:path",
        "@tsl//tsl/platform:test",
    ],
)

cc_library(
    name = "spirv_backend",
    srcs = [
        "spirv_backend.cc",
    ],
    hdrs = [
        "spirv_backend.h",
    ],
    tags = [
        "gpu",
        "oneapi-only",
    ] + if_google([
        # TODO(b/456585142): Currently we don't support building the SYCL backend.
        "notap",
        "nobuilder",
        "manual",
    ]),
    deps = [
        ":target_lowering",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/runtime:gpu_constants",
        "//xla/service/llvm_ir:llvm_command_line_options",
        "//xla/stream_executor:device_description",
        "//xla/tsl/platform:errors",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@llvm-project//llvm:Analysis",
        "@llvm-project//llvm:CodeGen",
        "@llvm-project//llvm:SPIRVUtilsAndDesc",
        "@llvm-project//llvm:Scalar",
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:Target",
        "@llvm-project//llvm:TransformUtils",
        "@llvm-project//llvm:ir_headers",
        "@tsl//tsl/platform:errors",
    ] + if_oss([
        "@llvm-project//llvm:SPIRVCodeGen",
    ]),
)

xla_cc_test(
    name = "spirv_backend_test",
    srcs = ["spirv_backend_test.cc"],
    tags = [
        "gpu",
        "oneapi-only",
    ] + if_google([
        "notap",
        "nobuilder",
        "manual",
    ]),
    deps = [
        ":spirv_backend",
        "//xla:xla_proto_cc",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor/sycl:oneapi_compute_capability",
        "//xla/tests:xla_internal_test_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest",
        "@llvm-project//llvm:AsmParser",
        "@llvm-project//llvm:Core",
        "@llvm-project//llvm:Support",
    ],
)

cc_library(
    name = "ptx_compile_options_from_debug_options",
    srcs = ["ptx_compile_options_from_debug_options.cc"],
    hdrs = ["ptx_compile_options_from_debug_options.h"],
    deps = [
        "//xla:xla_proto_cc",
        "//xla/stream_executor/cuda:compilation_options",
    ],
)

xla_cc_test(
    name = "ptx_compile_options_from_debug_options_test",
    srcs = ["ptx_compile_options_from_debug_options_test.cc"],
    deps = [
        ":ptx_compile_options_from_debug_options",
        "//xla:debug_options_flags",
        "//xla:xla_proto_cc",
        "//xla/stream_executor/cuda:compilation_options",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_test(
    name = "ptx_compilation_test",
    srcs = [
        "ptx_compilation_test.cc",
    ],
    backend_tags = {
        # TODO(b/445172709): Re-enable once fixed.
        "b200": ["broken"],
        "gb200": ["broken"],  # TODO(b/505574653): re-enable when fixed.
        "gb300": ["broken"],  # TODO(b/505574653): re-enable when fixed.
    },
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = [
        "cuda-only",
        "nomsan",  # Pulls in precompiled NVIDIA libraries which cause false positives in msan.
    ],
    use_legacy_runtime = True,
    deps = [
        "//xla:xla_proto_cc",
        "//xla/backends/gpu:nvptx_compiler_impl",
        "//xla/backends/gpu/runtime:gpu_executable",
        "//xla/hlo/ir:hlo",
        "//xla/service:executable",
        "//xla/service:hlo_module_config",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/stream_executor/cuda:nvjitlink_support",
        "//xla/stream_executor/cuda:ptx_compilation_method",
        "//xla/stream_executor/cuda:ptx_compiler_support",
        "//xla/stream_executor/cuda:ptx_linking_method",
        "//xla/tests:xla_internal_test_main",
        "//xla/tests/restricted:hlo_test_base_legacy",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
        "@llvm-project//llvm:Object",
        "@llvm-project//llvm:Support",
        "@tsl//tsl/platform:path",
    ],
)
