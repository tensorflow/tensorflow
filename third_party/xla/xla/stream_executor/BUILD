load("@bazel_skylib//:bzl_library.bzl", "bzl_library")
load("@local_config_cuda//cuda:build_defs.bzl", "if_cuda")
load("@local_config_rocm//rocm:build_defs.bzl", "if_rocm", "if_rocm_is_configured")
load("//xla:xla.default.bzl", "xla_cc_test")
load("//xla/stream_executor:build_defs.bzl", "if_cuda_or_rocm", "stream_executor_build_defs_bzl_deps", "stream_executor_friends", "stream_executor_internal")
load("//xla/tsl:tsl.bzl", "if_google", "if_oss", "internal_visibility")
load("//xla/tsl:tsl.default.bzl", "get_compatible_with_portable")
load("//xla/tsl/platform:build_config.bzl", "tf_proto_library")
load("//xla/tsl/platform:rules_cc.bzl", "cc_library")

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = internal_visibility([":friends"]),
    licenses = ["notice"],
)

# StreamExecutor clients that can depend on targets defined in stream_executor package.
package_group(
    name = "friends",
    packages = stream_executor_friends(),
)

# StreamExecutor platform-dependent implementations. We restrict visibility of all internal
# implementation interfaces to internal users (everything in `stream_executor::internal` namespace).
package_group(
    name = "internal",
    packages = stream_executor_internal(),
)

bzl_library(
    name = "build_defs_bzl",
    srcs = ["build_defs.bzl"],
    deps = stream_executor_build_defs_bzl_deps(),
)

#===--------------------------------------------------------------------------------------------===#
# StreamExecutor public libraries
#===--------------------------------------------------------------------------------------------===#

tf_proto_library(
    name = "gpu_compute_capability_proto",
    srcs = ["gpu_compute_capability.proto"],
    deps = [
        "//xla/stream_executor/cuda:cuda_compute_capability_proto",
        "//xla/stream_executor/rocm:rocm_compute_capability_proto",
        "//xla/stream_executor/sycl:oneapi_compute_capability_proto",
    ],
)

tf_proto_library(
    name = "device_description_proto",
    srcs = ["device_description.proto"],
    make_default_target_header_only = True,
    deps = [
        ":gpu_compute_capability_proto",
        "//xla:autotune_results_proto",
        "//xla/stream_executor/cuda:cuda_compute_capability_proto",
        "//xla/stream_executor/rocm:rocm_compute_capability_proto",
        "//xla/stream_executor/sycl:oneapi_compute_capability_proto",
    ],
)

cc_library(
    name = "activate_context",
    hdrs = ["activate_context.h"],
)

cc_library(
    name = "gpu_device_info_for_tests",
    # This is *not* a test library because it is used in a cc_binary which is used for testing but
    # test_only libraries are not allowed in cc_binaries.
    testonly = 0,
    srcs = ["gpu_device_info_for_tests.cc"],
    hdrs = ["gpu_device_info_for_tests.h"],
    compatible_with = get_compatible_with_portable(),
    local_defines = if_rocm_is_configured(["TENSORFLOW_USE_ROCM=1"]),
    deps = [
        ":device_description",
        ":semantic_version",
        "//xla:xla_data_proto_cc",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/stream_executor/gpu:core_info",
        "//xla/stream_executor/rocm:rocm_compute_capability",
    ],
)

cc_library(
    name = "gpu_compute_capability",
    srcs = ["gpu_compute_capability.cc"],
    hdrs = ["gpu_compute_capability.h"],
    visibility = internal_visibility([
        "//third_party/py/jax:__subpackages__",
        ":friends",
    ]),
    deps = [
        ":gpu_compute_capability_proto_cc",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/stream_executor/rocm:rocm_compute_capability",
        "//xla/stream_executor/sycl:oneapi_compute_capability",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
    ],
)

xla_cc_test(
    name = "gpu_compute_capability_test",
    srcs = ["gpu_compute_capability_test.cc"],
    deps = [
        ":gpu_compute_capability",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/stream_executor/rocm:rocm_compute_capability",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "target_gpu_compute_capability",
    srcs = ["target_gpu_compute_capability.cc"],
    hdrs = ["target_gpu_compute_capability.h"],
    visibility = internal_visibility([
        "//third_party/py/jax:__subpackages__",
        ":friends",
    ]),
    deps = [
        ":gpu_compute_capability",
        ":gpu_compute_capability_proto_cc",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/stream_executor/rocm:rocm_compute_capability",
        "//xla/stream_executor/sycl:oneapi_compute_capability",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
    ],
)

xla_cc_test(
    name = "target_gpu_compute_capability_test",
    srcs = ["target_gpu_compute_capability_test.cc"],
    deps = [
        ":gpu_compute_capability",
        ":gpu_compute_capability_proto_cc",
        ":target_gpu_compute_capability",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/stream_executor/rocm:rocm_compute_capability",
        "//xla/stream_executor/sycl:oneapi_compute_capability",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "device_description",
    srcs = ["device_description.cc"],
    hdrs = ["device_description.h"],
    visibility = internal_visibility([
        "//third_party/py/jax:__subpackages__",
        ":friends",
    ]),
    deps = [
        ":device_description_proto_cc",
        ":gpu_compute_capability",
        ":launch_dim",
        ":semantic_version",
        "//xla:xla_data_proto_cc",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/stream_executor/rocm:rocm_compute_capability",
        "//xla/stream_executor/sycl:oneapi_compute_capability",
        "//xla/tsl/lib/math:math_util",
        "//xla/tsl/util:sorted_range",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "device_address",
    hdrs = ["device_address.h"],
    deps = [
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/log:check",
    ],
)

xla_cc_test(
    name = "device_address_test",
    srcs = ["device_address_test.cc"],
    deps = [
        ":device_address",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "device_address_handle",
    srcs = ["device_address_handle.cc"],
    hdrs = ["device_address_handle.h"],
    visibility = internal_visibility([
        "//third_party/py/jax:__subpackages__",
        ":friends",
    ]),
    deps = [
        ":device_address",
        ":stream_executor_h",
    ],
)

xla_cc_test(
    name = "device_address_handle_test",
    srcs = ["device_address_handle_test.cc"],
    deps = [
        ":device_address",
        ":device_address_handle",
        ":mock_stream_executor",
        "//xla/tsl/platform:test",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "device_address_allocator",
    hdrs = ["device_address_allocator.h"],
    visibility = internal_visibility([
        "//third_party/py/jax:__subpackages__",
        ":friends",
    ]),
    deps = [
        ":device_address",
        ":platform",
        "//xla/tsl/platform:errors",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
    ],
)

cc_library(
    name = "device_memory",
    hdrs = ["device_memory.h"],
    deps = [
        ":device_address",
        ":tensor_map",
        "@com_google_absl//absl/base:core_headers",
    ],
)

cc_library(
    name = "device_memory_handle",
    hdrs = ["device_memory_handle.h"],
    deps = [
        ":device_address_handle",
        "@com_google_absl//absl/base:core_headers",
    ],
)

cc_library(
    name = "device_memory_allocator",
    hdrs = ["device_memory_allocator.h"],
    deps = [
        ":device_address_allocator",
        "@com_google_absl//absl/base:core_headers",
    ],
)

cc_library(
    name = "module_spec",
    hdrs = ["module_spec.h"],
    deps = [
        "//xla/tsl/platform:logging",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "scoped_module_handle",
    hdrs = ["scoped_module_handle.h"],
    deps = [
        ":module_spec",
        ":stream_executor_h",
        "@com_google_absl//absl/log:check",
    ],
)

cc_library(
    name = "gpu_solver_context",
    hdrs = ["gpu_solver_context.h"],
    deps = [
        ":blas",
        ":device_address",
        ":stream",
        "//xla:xla_data_proto_cc",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
    ],
)

cc_library(
    name = "stream_finder",
    srcs = ["stream_finder.cc"],
    hdrs = ["stream_finder.h"],
    deps = [
        ":platform",
        ":stream",
        ":stream_executor_h",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
    ],
)

cc_library(
    name = "mock_command_buffer",
    testonly = True,
    hdrs = ["mock_command_buffer.h"],
    deps = [
        ":bit_pattern",
        ":command_buffer",
        ":device_address",
        ":dnn",
        ":kernel",
        ":kernel_args",
        ":launch_dim",
        ":platform",
        ":stream",
        "//xla/hlo/testlib:test",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "mock_platform",
    testonly = True,
    hdrs = ["mock_platform.h"],
    deps = [
        ":device_description",
        ":platform",
        ":stream_executor_h",
        "//xla/hlo/testlib:test",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
    ],
)

cc_library(
    name = "mock_stream",
    testonly = True,
    hdrs = ["mock_stream.h"],
    deps = [
        ":device_address",
        ":device_description",
        ":event",
        ":event_based_timer",
        ":launch_dim",
        ":platform",
        ":stream",
        "//xla/hlo/testlib:test",
        "//xla/stream_executor/sycl:oneapi_compute_capability",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "mock_stream_executor",
    testonly = True,
    hdrs = ["mock_stream_executor.h"],
    deps = [
        ":activate_context",
        ":allocator_stats",
        ":blas",
        ":command_buffer",
        ":device_address",
        ":device_description",
        ":dnn",
        ":event",
        ":event_based_timer",
        ":fft",
        ":kernel",
        ":kernel_spec",
        ":memory_allocation",
        ":memory_allocator",
        ":memory_space",
        ":module_spec",
        ":platform",
        ":stream",
        ":stream_executor_h",
        "//xla/hlo/testlib:test",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
    ],
)

cc_library(
    name = "data_type",
    hdrs = ["data_type.h"],
    deps = [
        "//xla/tsl/protobuf:dnn_proto_cc",
        "@tsl//tsl/platform:ml_dtypes",
    ],
)

cc_library(
    name = "stream_executor_address_allocator",
    srcs = ["stream_executor_address_allocator.cc"],
    hdrs = ["stream_executor_address_allocator.h"],
    deps = [
        ":device_address",
        ":device_address_allocator",
        ":platform",
        ":stream",
        ":stream_executor_h",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@tsl//tsl/platform:numbers",
    ],
)

cc_library(
    name = "stream_executor_memory_allocator",
    hdrs = ["stream_executor_memory_allocator.h"],
    deps = [
        ":stream_executor_address_allocator",
        "@com_google_absl//absl/base:core_headers",
    ],
)

cc_library(
    name = "device_address_vmm_allocator",
    srcs = ["device_address_vmm_allocator.cc"],
    hdrs = ["device_address_vmm_allocator.h"],
    deps = [
        ":device_address",
        ":device_address_allocator",
        ":memory_allocation",
        ":memory_reservation",
        ":memory_space",
        ":platform",
        ":stream",
        ":stream_executor_h",
        "//xla/service:device_assignment",
        "//xla/stream_executor/gpu:locality_domain_memory",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
    ],
)

xla_cc_test(
    name = "device_address_vmm_allocator_test",
    srcs = ["device_address_vmm_allocator_test.cc"],
    deps = [
        ":device_address",
        ":device_address_allocator",
        ":device_address_vmm_allocator",
        ":memory_allocation",
        ":memory_reservation",
        ":memory_space",
        ":mock_platform",
        ":mock_stream",
        ":mock_stream_executor",
        ":platform",
        ":stream_executor_h",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

# Factory backends. Each implementation is free of platform `#if` macros; the
# right one is selected by the top-level `device_address_vmm_allocator_factory`
# dispatcher below (Stub / CUDA / ROCm), mirroring the //xla/pjrt:triton idiom.
cc_library(
    name = "device_address_vmm_allocator_factory_stub",
    srcs = ["device_address_vmm_allocator_factory_stub.cc"],
    tags = ["manual"],
    deps = [
        ":device_address_allocator",
        ":device_address_vmm_allocator",
        ":platform",
        ":stream",
        ":stream_executor_h",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "device_address_vmm_allocator_factory_cuda",
    srcs = ["device_address_vmm_allocator_factory_cuda.cc"],
    tags = [
        "cuda-only",
        "gpu",
        "manual",
    ],
    deps = [
        ":device_address_allocator",
        ":device_address_vmm_allocator",
        ":platform",
        ":stream",
        ":stream_executor_h",
        "//xla/stream_executor/cuda:cuda_device_address_vmm_allocator",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "device_address_vmm_allocator_factory_rocm",
    srcs = ["device_address_vmm_allocator_factory_rocm.cc"],
    tags = [
        "gpu",
        "manual",
        "rocm-only",
    ],
    deps = [
        ":device_address_allocator",
        ":device_address_vmm_allocator",
        ":platform",
        ":stream",
        ":stream_executor_h",
        "//xla/stream_executor/rocm:rocm_device_address_vmm_allocator",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "device_address_vmm_allocator_factory",
    deps = [
        ":device_address_vmm_allocator",
    ] + if_cuda_or_rocm(
        [],
        [":device_address_vmm_allocator_factory_stub"],
    ) + if_rocm(
        [":device_address_vmm_allocator_factory_rocm"],
    ) + if_cuda(
        [":device_address_vmm_allocator_factory_cuda"],
    ),
)

cc_library(
    name = "launch_dim",
    srcs = ["launch_dim.cc"],
    hdrs = ["launch_dim.h"],
    visibility = internal_visibility([
        ":friends",
        "//xla:native_custom_call_handler_allowlist",
    ]),
    deps = [
        ":launch_dim_proto_cc",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
    ],
)

tf_proto_library(
    name = "launch_dim_proto",
    srcs = ["launch_dim.proto"],
)

xla_cc_test(
    name = "launch_dim_test",
    srcs = ["launch_dim_test.cc"],
    deps = [
        ":launch_dim",
        ":launch_dim_proto_cc",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/util/proto:proto_matchers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
        "@com_google_protobuf//:protobuf",
    ],
)

cc_library(
    name = "memory_allocation",
    srcs = ["memory_allocation.cc"],
    hdrs = ["memory_allocation.h"],
    visibility = internal_visibility([
        ":friends",
        "//third_party/py/jax:__subpackages__",
    ]),
    deps = [
        ":device_address",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/strings:str_format",
    ],
)

cc_library(
    name = "memory_reservation",
    srcs = ["memory_reservation.cc"],
    hdrs = ["memory_reservation.h"],
    deps = [
        ":device_address",
        ":memory_allocation",
        "//xla/tsl/platform:errors",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "platform_manager",
    srcs = ["platform_manager.cc"],
    hdrs = ["platform_manager.h"],
    deps = [
        ":platform",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/synchronization",
    ],
)

cc_library(
    name = "engine_options",
    hdrs = ["engine_options.h"],
)

cc_library(
    name = "platform_id",
    hdrs = ["platform_id.h"],
    deps = [
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "platform",
    srcs = ["platform.cc"],
    hdrs = ["platform.h"],
    deps = [
        ":device_description",
        ":platform_id",
        "//xla/stream_executor/abi:runtime_abi_version",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
    ],
)

#===--------------------------------------------------------------------------------------------===#
# StreamExecutor plugins
#===--------------------------------------------------------------------------------------------===#

cc_library(
    name = "blas",
    srcs = ["blas.cc"],
    hdrs = ["blas.h"],
    deps = [
        ":blas_proto_cc",
        ":data_type",
        ":device_address",
        ":engine_options",
        ":scratch_allocator",
        ":stream",
        "//xla/tsl/platform:errors",
        "//xla/tsl/protobuf:dnn_proto_cc",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "dnn",
    srcs = ["dnn.cc"],
    hdrs = ["dnn.h"],
    deps = [
        ":data_type",
        ":device_address",
        ":device_description_proto_cc",
        ":engine_options",
        ":scratch_allocator",
        ":semantic_version",
        ":stream",
        "//xla:util",
        "//xla/tsl/lib/strings:proto_serialization",
        "//xla/tsl/protobuf:dnn_proto_cc",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/types:span",
        "@com_google_protobuf//:wrappers_cc_proto",
        "@eigen_archive//:eigen3",  # buildcleaner: keep
        "@tsl//tsl/platform:ml_dtypes",
    ],
)

tf_proto_library(
    name = "blas_proto",
    srcs = ["blas.proto"],
)

cc_library(
    name = "fft",
    hdrs = ["fft.h"],
)

cc_library(
    name = "lazy_op_runner",
    hdrs = ["lazy_op_runner.h"],
    deps = [
        ":dnn",
        ":stream",
        ":stream_executor_h",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/protobuf:dnn_proto_cc",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
    ],
)

cc_library(
    name = "stream_executor_h",
    srcs = ["stream_executor.cc"],
    hdrs = ["stream_executor.h"],
    deps = [
        ":activate_context",
        ":allocator_stats",
        ":blas",
        ":command_buffer",
        ":device_address",
        ":device_description",
        ":device_memory",
        ":dnn",
        ":event",
        ":event_based_timer",
        ":fft",
        ":kernel",
        ":kernel_spec",
        ":memory_allocation",
        ":memory_allocator",
        ":memory_reservation",
        ":memory_space",
        ":module_spec",
        ":platform",
        ":stream",
        ":tensor_map",
        "//xla/stream_executor/gpu:tma_metadata",
        "//xla/tsl/lib/gtl:int_type",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/synchronization",
        "@tsl//tsl/platform:platform_port",
    ],
)

cc_library(
    name = "event",
    hdrs = ["event.h"],
    deps = [
        "@com_google_absl//absl/status",
    ],
)

cc_library(
    name = "memory_allocator",
    srcs = ["memory_allocator.cc"],
    hdrs = ["memory_allocator.h"],
    visibility = internal_visibility([
        ":friends",
        "//third_party/py/jax:__subpackages__",
    ]),
    deps = [
        ":device_address",
        ":memory_allocation",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/synchronization",
    ],
)

cc_library(
    name = "memory_space",
    hdrs = ["memory_space.h"],
    visibility = internal_visibility([
        ":friends",
        "//third_party/py/jax:__subpackages__",
    ]),
    deps = ["@com_google_absl//absl/base:core_headers"],
)

cc_library(
    name = "generic_memory_allocator",
    hdrs = ["generic_memory_allocator.h"],
    deps = [
        ":memory_allocation",
        ":memory_allocator",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/status:statusor",
    ],
)

cc_library(
    name = "generic_memory_allocation",
    hdrs = ["generic_memory_allocation.h"],
    deps = [
        ":device_address",
        ":memory_allocation",
        "@com_google_absl//absl/functional:any_invocable",
    ],
)

cc_library(
    name = "stream",
    srcs = ["stream.cc"],
    hdrs = ["stream.h"],
    deps = [
        ":device_address",
        ":device_description",
        ":device_memory",
        ":event",
        ":event_based_timer",
        ":launch_dim",
        ":platform",
        "//xla/tsl/lib/gtl:int_type",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "event_based_timer",
    hdrs = ["event_based_timer.h"],
    deps = [
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/time",
    ],
)

cc_library(
    name = "executor_cache",
    srcs = ["executor_cache.cc"],
    hdrs = ["executor_cache.h"],
    deps = [
        ":stream_executor_h",
        "//xla/tsl/platform:logging",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/synchronization",
    ],
)

cc_library(
    name = "kernel_symbol_registry",
    srcs = ["kernel_symbol_registry.cc"],
    hdrs = ["kernel_symbol_registry.h"],
    deps = [
        ":platform",
        ":platform_manager",
        "//xla/stream_executor/platform:initialize",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
    ],
)

xla_cc_test(
    name = "kernel_symbol_registry_test",
    srcs = ["kernel_symbol_registry_test.cc"],
    deps = [
        ":kernel_symbol_registry",
        "//xla/stream_executor/cuda:cuda_platform_id",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "kernel_spec",
    srcs = ["kernel_spec.cc"],
    hdrs = ["kernel_spec.h"],
    visibility = internal_visibility([
        ":friends",
        "//xla:native_custom_call_handler_allowlist",
    ]),
    deps = [
        ":kernel",
        ":kernel_args",
        ":kernel_args_packing_spec",
        ":kernel_spec_proto_cc",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
    ],
)

tf_proto_library(
    name = "kernel_spec_proto",
    srcs = ["kernel_spec.proto"],
    deps = [":kernel_args_packing_spec_proto"],
)

xla_cc_test(
    name = "kernel_spec_test",
    srcs = ["kernel_spec_test.cc"],
    deps = [
        ":kernel_args_packing_spec",
        ":kernel_spec",
        ":kernel_spec_proto_cc",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/util:safe_reinterpret_cast",
        "//xla/tsl/util/proto:parse_text_proto",
        "//xla/tsl/util/proto:proto_matchers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "kernel_metadata",
    hdrs = ["kernel_metadata.h"],
)

xla_cc_test(
    name = "kernel_metadata_test",
    srcs = ["kernel_metadata_test.cc"],
    deps = [
        ":kernel_metadata",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "kernel_args_packing_spec",
    srcs = ["kernel_args_packing_spec.cc"],
    hdrs = ["kernel_args_packing_spec.h"],
    deps = [
        ":kernel_args",
        ":kernel_args_packed_vector",
        ":kernel_args_packing_spec_proto_cc",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/types:span",
    ],
)

tf_proto_library(
    name = "kernel_args_packing_spec_proto",
    srcs = ["kernel_args_packing_spec.proto"],
)

xla_cc_test(
    name = "kernel_args_packing_spec_test",
    srcs = ["kernel_args_packing_spec_test.cc"],
    deps = [
        ":device_address",
        ":kernel_args",
        ":kernel_args_packing_spec",
        ":kernel_args_packing_spec_proto_cc",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/util:safe_reinterpret_cast",
        "//xla/tsl/util/proto:parse_text_proto",
        "//xla/tsl/util/proto:proto_matchers",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "kernel",
    hdrs = ["kernel.h"],
    deps = [
        ":event",
        ":kernel_args",
        ":kernel_metadata",
        ":launch_dim",
        ":stream",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

cc_library(
    name = "typed_kernel_factory",
    hdrs = ["typed_kernel_factory.h"],
    deps = [
        ":kernel",
        ":kernel_spec",
        ":stream_executor_h",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "kernel_args_packed_vector",
    hdrs = ["kernel_args_packed_vector.h"],
    deps = [
        ":kernel_args",
        "@com_google_absl//absl/types:span",
    ],
)

xla_cc_test(
    name = "kernel_args_packed_vector_test",
    srcs = ["kernel_args_packed_vector_test.cc"],
    deps = [
        ":kernel_args_packed_vector",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "semantic_version",
    srcs = ["semantic_version.cc"],
    hdrs = ["semantic_version.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "scratch_allocator",
    hdrs = ["scratch_allocator.h"],
    deps = [
        ":device_address",
        ":device_address_allocator",
        ":stream",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

#===--------------------------------------------------------------------------------------------===#
# StreamExecutor internal implementation (visible to StreamExecutor platform implementations)
#===--------------------------------------------------------------------------------------------===#

cc_library(
    name = "plugin_registry",
    srcs = ["plugin_registry.cc"],
    hdrs = ["plugin_registry.h"],
    visibility = [":internal"],
    deps = [
        ":blas",
        ":dnn",
        ":fft",
        ":platform",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
    ],
)

cc_library(
    name = "allocator_stats",
    srcs = ["allocator_stats.cc"],
    hdrs = ["allocator_stats.h"],
    deps = [
        "@com_google_absl//absl/strings:str_format",
        "@tsl//tsl/platform:numbers",
    ],
)

cc_library(
    name = "command_buffer",
    srcs = ["command_buffer.cc"],
    hdrs = ["command_buffer.h"],
    visibility = internal_visibility([":internal"]),
    deps = [
        ":bit_pattern",
        ":device_address",
        ":dnn",
        ":kernel",
        ":kernel_args",
        ":launch_dim",
        ":platform",
        "//xla/tsl/lib/gtl:int_type",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "trace_command_buffer_factory",
    srcs = ["trace_command_buffer_factory.cc"],
    hdrs = ["trace_command_buffer_factory.h"],
    visibility = [":internal"],
    deps = [
        ":command_buffer",
        ":stream",
        ":stream_executor_h",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
    ],
)

cc_library(
    name = "stream_executor_common",
    srcs = ["stream_executor_common.cc"],
    hdrs = ["stream_executor_common.h"],
    deps = [
        ":activate_context",
        ":device_description",
        ":platform",
        ":stream_executor_h",
        "//xla/tsl/util:env_var",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status:statusor",
    ],
)

cc_library(
    name = "stream_common",
    srcs = ["stream_common.cc"],
    hdrs = ["stream_common.h"],
    deps = [
        ":device_description",
        ":fft",
        ":platform",
        ":stream",
        ":stream_executor_h",
        "//xla/tsl/platform:logging",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/synchronization",
        "@tsl//tsl/platform:thread_annotations",
    ],
)

cc_library(
    name = "bit_pattern",
    srcs = ["bit_pattern.cc"],
    hdrs = ["bit_pattern.h"],
    visibility = [":internal"],
    deps = ["@com_google_absl//absl/strings"],
)

# We have a separate `stream_executor_impl` target because in open source we are building multiple
# shared libraries and then link them together (this is an implementation detail of Tensorflow
# framework), and we take extra care not to define symbols in multiple objects. Otherwise we can
# end up with static singletons declared in multiple objects, ODR violations, and many other bad
# things that lead to nearly impossible to debug run time crashes.
cc_library(
    name = "stream_executor_impl",
    deps = [
        ":allocator_stats",  # build_cleaner: keep
        ":blas",  # build_cleaner: keep
        ":command_buffer",  # build_cleaner: keep
        ":device_address",  # build_cleaner: keep
        ":device_description",  # build_cleaner: keep
        ":dnn",  # build_cleaner: keep
        ":executor_cache",  # build_cleaner: keep
        ":fft",  # build_cleaner: keep
        ":kernel",  # build_cleaner: keep
        ":kernel_spec",  # build_cleaner: keep
        ":launch_dim",  # build_cleaner: keep
        ":platform",  # build_cleaner: keep
        ":platform_manager",  # build_cleaner: keep
        ":scratch_allocator",  # build_cleaner: keep
        ":stream_common",  # build_cleaner: keep
        ":stream_executor_common",  # build_cleaner: keep
        ":stream_executor_h",  # build_cleaner: keep
    ] + if_oss(["//xla/tsl/protobuf:dnn_proto_cc_impl"]),
)

cc_library(
    name = "tensor_map",
    hdrs = ["tensor_map.h"],
)

cc_library(
    name = "device_interconnect_resource",
    hdrs = ["device_interconnect_resource.h"],
    deps = [
        ":device_description",
        ":stream_executor_h",
        "@com_google_absl//absl/container:flat_hash_map",
    ],
)

#===--------------------------------------------------------------------------------------------===#
# StreamExecutor tests
#===--------------------------------------------------------------------------------------------===#

xla_cc_test(
    name = "command_buffer_test",
    srcs = ["command_buffer_test.cc"],
    deps = [
        ":command_buffer",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_cc_test(
    name = "generic_memory_allocation_test",
    srcs = ["generic_memory_allocation_test.cc"],
    deps = [
        ":generic_memory_allocation",
        "@com_google_googletest//:gtest",
        "@tsl//tsl/platform:test_main",
    ],
)

xla_cc_test(
    name = "generic_memory_allocator_test",
    srcs = ["generic_memory_allocator_test.cc"],
    deps = [
        ":generic_memory_allocation",
        ":generic_memory_allocator",
        ":memory_allocation",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest",
        "@tsl//tsl/platform:test_main",
    ],
)

xla_cc_test(
    name = "memory_allocator_test",
    srcs = ["memory_allocator_test.cc"],
    deps = [
        ":device_address",
        ":memory_allocation",
        ":memory_allocator",
        "//xla/tsl/platform:env",
        "@com_google_absl//absl/synchronization",
        "@com_google_googletest//:gtest",
        "@tsl//tsl/platform:test_main",
    ],
)

xla_cc_test(
    name = "semantic_version_test",
    srcs = ["semantic_version_test.cc"],
    deps = [
        ":semantic_version",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/hash:hash_testing",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "kernel_args",
    hdrs = ["kernel_args.h"],
    deps = [
        ":device_address",
        ":kernel_metadata",
        ":tensor_map",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:fixed_array",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/functional:overload",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "kernel_stats",
    hdrs = ["kernel_stats.h"],
    deps = ["@com_google_absl//absl/container:flat_hash_map"],
)

xla_cc_test(
    name = "kernel_args_test",
    srcs = ["kernel_args_test.cc"],
    deps = [
        ":device_address",
        ":kernel_args",
        ":kernel_metadata",
        "//xla/stream_executor/host:host_platform",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/platform:test_main",
        "@com_google_absl//absl/types:span",
        "@com_google_benchmark//:benchmark",
        "@com_google_googletest//:gtest",
    ],
)

xla_cc_test(
    name = "stream_executor_test",
    srcs = ["stream_executor_test.cc"],
    deps = [
        ":device_description",
        ":platform",
        ":platform_manager",
        ":stream_executor_h",
        "//xla/stream_executor/host:host_platform",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_cc_test(
    name = "stream_test",
    size = "small",
    srcs = ["stream_test.cc"],
    deps = [
        ":platform",
        ":platform_manager",
        ":stream",
        ":stream_executor_h",
        "//xla/stream_executor/host:host_platform",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/log:check",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_cc_test(
    name = "dnn_test",
    size = "small",
    srcs = ["dnn_test.cc"],
    deps = [
        ":dnn",
        "//xla/tsl/platform:test",
        "//xla/tsl/protobuf:dnn_proto_cc",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_cc_test(
    name = "scoped_module_handle_test",
    srcs = ["scoped_module_handle_test.cc"],
    deps = [
        ":mock_stream_executor",
        ":module_spec",
        ":scoped_module_handle",
        "//xla/tsl/platform:test",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_cc_test(
    name = "device_description_test",
    srcs = ["device_description_test.cc"],
    deps = [
        ":device_description",
        ":device_description_proto_cc",
        ":semantic_version",
        "//xla:xla_data_proto_cc",
        "//xla/backends/gpu/target_config",
        "//xla/stream_executor/rocm:rocm_compute_capability",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_cc_test(
    name = "executor_cache_test",
    srcs = ["executor_cache_test.cc"],
    deps = [
        ":executor_cache",
        ":mock_stream_executor",
        ":stream",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/log",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_cc_test(
    name = "stream_finder_test",
    srcs = ["stream_finder_test.cc"],
    deps = [
        ":mock_platform",
        ":mock_stream",
        ":mock_stream_executor",
        ":stream_finder",
        "//xla/hlo/testlib:test",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/status",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_cc_test(
    name = "bit_pattern_test",
    srcs = ["bit_pattern_test.cc"],
    deps = [
        ":bit_pattern",
        "//xla/tsl/platform:test",
        "@com_google_googletest//:gtest_main",
    ],
)

#===--------------------------------------------------------------------------------------------===#
# Aliases for StreamExecutor platforms
#===--------------------------------------------------------------------------------------------===#

alias(
    name = "cuda_platform",
    actual = "//xla/stream_executor/cuda:all_runtime",
    tags = [
        "cuda-only",
        "gpu",
    ],
)

alias(
    name = "rocm_platform",
    actual = "//xla/stream_executor/rocm:all_runtime",
    tags = [
        "gpu",
        "rocm-only",
    ] + if_google([
        "manual",
    ]),
)

alias(
    name = "sycl_platform",
    actual = "//xla/stream_executor/sycl:all_runtime",
    tags = [
        "gpu",
    ],
)
