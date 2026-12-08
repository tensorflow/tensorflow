# Copyright 2026 The OpenXLA Authors.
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

load("@local_config_cuda//cuda:build_defs.bzl", "cuda_library")
load("//xla:xla.default.bzl", "xla_cc_test")
load("//xla/service/gpu:build_defs.bzl", "get_cub_sort_kernel_types")
load("//xla/stream_executor/cuda:build_defs.bzl", "embeddable_cuda_library")
load("//xla/tests:build_defs.bzl", "NVIDIA_GPU_DEFAULT_BACKENDS", "xla_test")
load("//xla/tsl/platform:build_config.bzl", "tf_proto_library")
load("//xla/tsl/platform:rules_cc.bzl", "cc_library")
load("//xla/tsl/util:cc_embed_data.bzl", "cc_embed_data")
load("//xla/util:build_defs.bzl", "text_to_binary_proto")

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    licenses = ["notice"],
)

tf_proto_library(
    name = "scratch_space_lookup_table_proto",
    srcs = ["scratch_space_lookup_table.proto"],
    visibility = ["//xla/backends/gpu/libraries/cub:__subpackages__"],
)

cc_library(
    name = "cub_scratch_size_deviceless_lookup",
    srcs = ["cub_scratch_size_deviceless_lookup.cc"],
    hdrs = ["cub_scratch_size_deviceless_lookup.h"],
    visibility = ["//xla:internal"],
    deps = [
        ":cub_sort_utils",
        ":embed_cub_scratch_size_lookup_table",
        ":scratch_space_lookup_table_proto_cc",
        "//xla/stream_executor:semantic_version",
        "//xla/tsl/util:file_toc",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@riegeli//riegeli/bytes:string_reader",
        "@riegeli//riegeli/messages:parse_message",
        "@riegeli//riegeli/zstd:zstd_reader",
        "@tsl//tsl/platform:path",
    ],
)

cc_library(
    name = "cub_sort_utils",
    srcs = ["cub_sort_utils.cc"],
    hdrs = ["cub_sort_utils.h"],
    visibility = ["//xla:internal"],
    deps = [
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/service:hlo_proto_cc",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/types:span",
    ],
)

xla_cc_test(
    name = "cub_scratch_size_deviceless_lookup_test",
    srcs = ["cub_scratch_size_deviceless_lookup_test.cc"],
    deps = [
        ":cub_scratch_size_deviceless_lookup",
        ":scratch_space_lookup_table_proto_cc",
        "//xla/stream_executor:semantic_version",
        "//xla/tsl/util/proto:parse_text_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_cc_test(
    name = "cub_sort_utils_test",
    srcs = ["cub_sort_utils_test.cc"],
    deps = [
        ":cub_sort_utils",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/parser:hlo_parser",
        "//xla/service:hlo_proto_cc",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

cuda_library(
    name = "generate_cub_scratch_size_lib",
    testonly = True,
    srcs = ["generate_cub_scratch_size_lib.cu.cc"],
    hdrs = ["generate_cub_scratch_size_lib.cu.h"],
    tags = ["cuda-only"],
    deps = [
        ":scratch_space_lookup_table_proto_cc",
        "//xla/tsl/platform:env",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest",
        "@local_config_cuda//cuda:cub_headers",  # buildcleaner: keep
        "@tsl//tsl/platform:path",
    ],
)

xla_test(
    name = "generate_cub_scratch_size_test",
    srcs = ["generate_cub_scratch_size_test.cc"],
    backend_tags = {
        "h100": ["full"],
        "b200": ["full"],
        "gb200": ["full"],
    },
    backends = [
        "h100",
        "a100",
        "b200",
        "gb200",
        "v100",
        "p100",
    ],
    tags = [
        "cuda-only",
        "no_oss",  # Stop this test from being run in OSS presubmits
        "notap",
    ],
    deps = [
        ":generate_cub_scratch_size_lib",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

genrule(
    name = "combine_cub_scratch_size_textprotos",
    srcs = glob(["data/*.textproto"]),
    outs = ["cub_scratch_size_lookup_table.textproto"],
    cmd = "cat /dev/null $(SRCS) > $@",
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
)

text_to_binary_proto(
    name = "cub_scratch_size_lookup_table_binary",
    src = "cub_scratch_size_lookup_table.textproto",
    out = "cub_scratch_size_lookup_table.binarypb",
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    proto_deps = [":scratch_space_lookup_table_proto"],
    proto_name = "xla.gpu.CubScratchSizeLookupTable",
)

# Copybara can't re-write the path to the OSS version inside the genrule cmd, so we need to alias it.
alias(
    name = "zstd_compressor",
    actual = "//xla/tools:zstd_compressor",
)

# Compress the proto to avoid bloating the binary size.
genrule(
    name = "cub_scratch_size_lookup_table_binary_zstd",
    srcs = [":cub_scratch_size_lookup_table_binary"],
    outs = ["cub_scratch_size_lookup_table.binarypb.zstd"],
    cmd = "$(location :zstd_compressor) --compression_level=22 < $(location :cub_scratch_size_lookup_table_binary) > $@",
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tools = [":zstd_compressor"],
)

# HOlasfe

cc_embed_data(
    name = "embed_cub_scratch_size_lookup_table",
    srcs = [":cub_scratch_size_lookup_table_binary_zstd"],
    outs = [
        "embed_cub_scratch_size_lookup_table.cc",
        "embed_cub_scratch_size_lookup_table.h",
    ],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    embedopts = ["--namespace=xla::gpu"],
)

cc_library(
    name = "cub_sort_policy",
    hdrs = ["cub_sort_policy.h"],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    visibility = ["//xla:internal"],
)

cc_library(
    name = "cub_sort_test_utils",
    testonly = True,
    srcs = ["cub_sort_test_utils.cc"],
    hdrs = ["cub_sort_test_utils.h"],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    visibility = ["//xla:internal"],
    deps = [
        ":cub_sort_policy",
        "//xla/stream_executor/cuda:compiled_cuda_architectures",
        "//xla/stream_executor/cuda:cuda_compute_capability",
    ],
)

cc_library(
    name = "cub_sort_types",
    srcs = ["cub_sort_types.cc"],
    hdrs = ["cub_sort_types.h"],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    visibility = ["//xla:internal"],
    deps = [
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
    ],
)

xla_cc_test(
    name = "cub_sort_types_test",
    srcs = ["cub_sort_types_test.cc"],
    deps = [
        ":cub_sort_types",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "scratch_bump_allocator",
    srcs = ["scratch_bump_allocator.cc"],
    hdrs = ["scratch_bump_allocator.h"],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    visibility = ["//xla:internal"],
    deps = [
        "//xla:util",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

xla_cc_test(
    name = "scratch_bump_allocator_test",
    srcs = ["scratch_bump_allocator_test.cc"],
    deps = [
        ":scratch_bump_allocator",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "cub_sort_planner",
    srcs = ["cub_sort_planner.cc"],
    hdrs = ["cub_sort_planner.h"],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    visibility = ["//xla:internal"],
    deps = [
        ":cub_sort_policy",
        ":cub_sort_types",
        ":scratch_bump_allocator",
        "//xla:shape_util",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
    ],
)

xla_cc_test(
    name = "cub_sort_planner_test",
    srcs = ["cub_sort_planner_test.cc"],
    deps = [
        ":cub_sort_planner",
        ":cub_sort_policy",
        ":cub_sort_types",
        "//xla:xla_data_proto_cc",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

embeddable_cuda_library(
    name = "cub_sort_kernels_exclusive_sum",
    srcs = [
        "cub_sort_kernels_exclusive_sum.cu.cc",
        "cub_sort_kernels_impl.h",
    ],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    register_with_cudart = False,
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cub_sort_policy",
        "//xla:xla_data_proto_cc",
        "@local_config_cuda//cuda:cub_headers",
    ],
)

[embeddable_cuda_library(
    name = "cub_sort_kernels_type_{}".format(typename),
    srcs = [
        "cub_sort_kernels_impl.cu.cc",
        "cub_sort_kernels_impl.h",
    ],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    local_defines = ["CUB_TYPE_" + typename.upper()],
    register_with_cudart = False,
    tags = [
        "cuda-only",
        "gpu",
    ],
    deps = [
        ":cub_sort_policy",
        "//xla:xla_data_proto_cc",
        "@local_config_cuda//cuda:cub_headers",
        "@local_config_cuda//cuda:cuda_headers",
    ],
) for typename in get_cub_sort_kernel_types()]

cc_library(
    name = "cub_sort_kernels",
    srcs = [
        "cub_sort_kernels.cc",
        "cub_sort_kernels_impl.h",
    ],
    hdrs = ["cub_sort_kernels.h"],
    # copybara:uncomment compatible_with = ["//buildenv/target:non_prod"],
    tags = [
        "cuda-only",
        "gpu",
    ],
    visibility = ["//xla:internal"],
    deps = [
        ":cub_sort_kernels_exclusive_sum",  # buildcleaner: keep
        ":cub_sort_policy",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/stream_executor/cuda:cuda_elf_utils",
        "//xla/stream_executor/cuda:cudart_kernel_registry",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
    ] + [
        ":cub_sort_kernels_type_{}".format(typename)
        for typename in get_cub_sort_kernel_types()
    ],
)

xla_test(
    name = "cub_sort_kernels_test",
    srcs = ["cub_sort_kernels_test.cc"],
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = ["cuda-only"],
    deps = [
        ":cub_sort_kernels",
        ":cub_sort_planner",
        ":cub_sort_policy",
        ":cub_sort_types",
        "//xla:types",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:device_address_allocator",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor:launch_dim",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_address_allocator",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor:typed_kernel_factory",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/stream_executor/cuda:cuda_elf_utils",
        "//xla/stream_executor/cuda:cuda_fatbin",
        "//xla/stream_executor/cuda:cuda_platform",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "cub_sort_thunk_emitter",
    srcs = ["cub_sort_thunk_emitter.cc"],
    hdrs = ["cub_sort_thunk_emitter.h"],
    # copybara:uncomment compatible_with = [],
    tags = [
        "cuda-only",
        "gpu",
    ],
    visibility = ["//xla:internal"],
    deps = [
        ":cub_sort_kernels",
        ":cub_sort_planner",
        ":cub_sort_policy",
        "//xla:shape_util",
        "//xla:status_macros",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla/backends/gpu/codegen:gpu_kernel_spec",
        "//xla/backends/gpu/codegen/kernels:custom_kernel",
        "//xla/backends/gpu/libraries/native_custom_call_thunks:native_custom_call_emitter_context",
        "//xla/backends/gpu/runtime:custom_kernel_thunk",
        "//xla/backends/gpu/runtime:thunk",
        "//xla/codegen/emitters:kernel_arguments",
        "//xla/ffi:attributes",
        "//xla/hlo/ir:hlo",
        "//xla/service:buffer_assignment",
        "//xla/service:gpu_topology",
        "//xla/service:shaped_slice",
        "//xla/service/gpu:cublas_cudnn",
        "//xla/service/gpu:launch_dimensions",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:kernel_args_packing_spec",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor:launch_dim",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/stream_executor/cuda:cuda_elf_utils",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/functional:overload",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@local_config_cuda//cuda:cuda_headers",
    ],
)

cc_library(
    name = "cub_sort_thunk_emitter_registration",
    srcs = ["cub_sort_thunk_emitter_registration.cc"],
    # copybara:uncomment compatible_with = [],
    tags = [
        "cuda-only",
        "gpu",
    ],
    visibility = ["//xla:internal"],
    deps = [
        ":cub_sort_thunk_emitter",
        "//xla/backends/gpu/libraries/native_custom_call_thunks:native_custom_call_handler_registration",
        "//xla/service/gpu:cublas_cudnn",
    ],
    alwayslink = True,
)

xla_test(
    name = "cub_sort_thunk_emitter_test",
    srcs = ["cub_sort_thunk_emitter_test.cc"],
    backends = NVIDIA_GPU_DEFAULT_BACKENDS,
    tags = ["cuda-only"],
    deps = [
        ":cub_sort_planner",
        ":cub_sort_policy",
        ":cub_sort_test_utils",
        ":cub_sort_thunk_emitter",
        ":cub_sort_thunk_emitter_registration",
        "//xla:shape_util",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/backends/gpu/libraries/native_custom_call_thunks:native_custom_call_emitter_context",
        "//xla/backends/gpu/libraries/native_custom_call_thunks:native_custom_call_handler_testlib",
        "//xla/backends/gpu/runtime:buffer_allocations",
        "//xla/backends/gpu/runtime:command",
        "//xla/backends/gpu/runtime:command_buffer_thunk",
        "//xla/backends/gpu/runtime:command_executor",
        "//xla/backends/gpu/runtime:custom_kernel_thunk",
        "//xla/backends/gpu/runtime:thunk",
        "//xla/backends/gpu/runtime:thunk_id",
        "//xla/backends/gpu/runtime:thunk_proto_cc",
        "//xla/backends/gpu/runtime:thunk_test_utils",
        "//xla/backends/gpu/target_config",
        "//xla/codegen/emitters:kernel_arguments",
        "//xla/ffi:attribute_map",
        "//xla/ffi:attributes",
        "//xla/hlo/ir:hlo",
        "//xla/runtime:buffer_use",
        "//xla/service:buffer_assignment",
        "//xla/service:gpu_topology",
        "//xla/service:shaped_slice",
        "//xla/service/gpu:cublas_cudnn",
        "//xla/service/gpu:gpu_device_info_for_tests",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:device_address_allocator",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:device_description_proto_cc",
        "//xla/stream_executor:kernel_spec",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:platform_manager",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_address_allocator",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/cuda:compiled_cuda_architectures",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/stream_executor/cuda:cuda_elf_utils",
        "//xla/stream_executor/cuda:cuda_platform",
        "//xla/stream_executor/rocm:rocm_compute_capability",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)
