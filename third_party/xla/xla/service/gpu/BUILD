# Description:
#   GPU-specific components in XLA service implementation.

load("@bazel_skylib//rules:common_settings.bzl", "bool_flag")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("//xla:xla.default.bzl", "xla_cc_test")
load(
    "//xla/tsl:tsl.bzl",
    "if_google",
    "internal_visibility",
)
load("//xla/tsl:tsl.default.bzl", "filegroup", "get_compatible_with_portable")
load(
    "//xla/tsl/platform:build_config.bzl",
    "tf_proto_library",
)

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = internal_visibility([":friends"]),
    licenses = ["notice"],
)

package_group(
    name = "friends",
    includes = [
        "//xla:friends",
    ],
)

#Filegroup used to collect source files for dependency checking.
filegroup(
    name = "c_srcs",
    data = glob([
        "**/*.cc",
        "**/*.h",
    ]),
)

tf_proto_library(
    name = "backend_configs",
    srcs = ["backend_configs.proto"],
    make_default_target_header_only = True,
    deps = [
        "//xla:autotuning_proto",
        "//xla:xla_data_proto",
        "//xla:xla_proto",
        "//xla/backends/gpu/runtime:collective_types_proto",
        "//xla/codegen/xtile:xtile_config_proto",
        "//xla/stream_executor/gpu:blas_lt_matmul_algorithm_proto",
        "//xla/tsl/protobuf:dnn_proto",
    ],
)

xla_cc_test(
    name = "backend_configs_test",
    srcs = ["backend_configs_test.cc"],
    deps = [
        ":backend_configs_cc",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/tests:xla_internal_test_main",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest",
    ],
)

# Forwarding proto target kept temporarily for downstream consumers (e.g. JAX).
tf_proto_library(
    name = "launch_dimensions_proto",
    srcs = ["launch_dimensions.proto"],
    exports = ["//xla/backends/gpu/core:launch_dimensions_proto"],
    deps = ["//xla/backends/gpu/core:launch_dimensions_proto"],
)

bool_flag(
    name = "enable_xlir",
    build_setting_default = if_google(True, False),
)

tf_proto_library(
    name = "gpu_executable_proto",
    srcs = ["gpu_executable.proto"],
    exports = ["//xla/backends/gpu/executable:gpu_executable_proto"],
    deps = ["//xla/backends/gpu/executable:gpu_executable_proto"],
)

cc_library(
    name = "dense_data_intermediate",
    hdrs = ["dense_data_intermediate.h"],
    compatible_with = get_compatible_with_portable(),
    deps = ["//xla/backends/gpu/executable:dense_data_intermediate"],
)

tf_proto_library(
    name = "dense_data_intermediate_proto",
    srcs = ["dense_data_intermediate.proto"],
    exports = ["//xla/backends/gpu/executable:dense_data_intermediate_proto"],
    deps = ["//xla/backends/gpu/executable:dense_data_intermediate_proto"],
)

xla_cc_test(
    name = "ir_emission_utils_test",
    srcs = ["ir_emission_utils_test.cc"],
    deps = [
        ":backend_configs_cc",
        "//xla:permutation_util",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla/backends/gpu/hlo/analysis:hlo_fusion_analysis",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/hlo/utils:hlo_traversal",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/stream_executor/rocm:rocm_compute_capability",
        "//xla/tests:xla_internal_test_main",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/protobuf:dnn_proto_cc",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest",
    ],
)

cc_library(
    name = "cublas_cudnn",
    hdrs = ["cublas_cudnn.h"],
    compatible_with = get_compatible_with_portable(),
    tags = if_google(["avoid_dep"]),
    deps = [
        "//xla/backends/gpu/libraries/cub:cub_support_utils",
        "//xla/backends/gpu/libraries/cublas:cublas_support_utils",
        "//xla/backends/gpu/libraries/cudnn:cudnn_support_utils",
    ],
)

cc_library(
    name = "cudnn_support_utils",
    hdrs = ["cudnn_support_utils.h"],
    compatible_with = get_compatible_with_portable(),
    tags = if_google(["avoid_dep"]),
    deps = ["//xla/backends/gpu/libraries/cudnn:cudnn_support_utils"],
)

cc_library(
    name = "gpu_transfer_manager",
    tags = if_google(["avoid_dep"]),
    deps = ["//xla/backends/gpu/runtime/transfer_manager:gpu_transfer_manager"],
)
