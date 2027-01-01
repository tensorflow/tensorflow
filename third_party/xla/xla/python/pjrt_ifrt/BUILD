load("@bazel_skylib//rules:build_test.bzl", "build_test")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("//xla:xla.default.bzl", "xla_cc_test")
load("//xla/python/pjrt_ifrt:pjrt_ifrt.bzl", "pjrt_ifrt_package_groups")
load("//xla/tsl:tsl.bzl", "internal_visibility")
load("//xla/tsl:tsl.default.bzl", "get_compatible_with_portable")
load("//xla/tsl/platform:build_config.bzl", "tf_proto_library")
# copybara:uncomment load("@bazel_skylib//:bzl_library.bzl", "bzl_library")

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = internal_visibility([
        ":users",
        ":friends",
        ":internal",
    ]),
)

exports_files([
    "BUILD",
])

pjrt_ifrt_package_groups()

# TODO(hyeontaek): Move this target out of pjrt_ifrt.
cc_library(
    name = "xla_ifrt",
    srcs = [
        "xla_client.cc",
        "xla_compiler.cc",
        "xla_sharding.cc",
        "xla_sharding_spec.cc",
    ],
    hdrs = [
        "xla_client.h",
        "xla_compiler.h",
        "xla_sharding.h",
        "xla_sharding_spec.h",
    ],
    compatible_with = get_compatible_with_portable(),
    deps = [
        ":xla_compiler_proto_cc",
        "//xla:array",
        "//xla:shape_util",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/ir:tile_assignment",
        "//xla/pjrt:pjrt_executable",
        "//xla/pjrt:pjrt_relocatable",
        "//xla/python/ifrt",
        "//xla/python/ifrt:serdes",
        "//xla/python/ifrt:serdes_version",
        "//xla/service:device_assignment",
        "//xla/tsl/concurrency:ref_count",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/hash",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:cord",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/types:span",
        "@llvm-project//mlir:IR",
    ],
)

tf_proto_library(
    name = "xla_host_callback_proto",
    srcs = ["xla_host_callback.proto"],
    deps = [
        "//xla:xla_data_proto",
        "@com_google_protobuf//:any_proto",
    ],
)

tf_proto_library(
    name = "xla_compiler_proto",
    srcs = ["xla_compiler.proto"],
    deps = ["//xla/pjrt/proto:compile_options_proto"],
)

tf_proto_library(
    name = "xla_sharding_proto",
    srcs = ["xla_sharding.proto"],
    deps = [
        "//xla:xla_data_proto",
        "//xla/python/ifrt:device_proto",
    ],
)

tf_proto_library(
    name = "xla_sharding_spec_proto",
    srcs = ["xla_sharding_spec.proto"],
    protodeps = [
        "//xla:xla_data_proto",
    ],
)

cc_library(
    name = "xla_sharding_serdes_util",
    hdrs = ["xla_sharding_serdes_util.h"],
    compatible_with = get_compatible_with_portable(),
    visibility = ["//visibility:private"],
    deps = [
        "//xla:xla_data_proto_cc",
    ],
)

cc_library(
    name = "xla_sharding_serdes",
    srcs = ["xla_sharding_serdes.cc"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        ":xla_ifrt",
        ":xla_sharding_proto_cc",
        ":xla_sharding_serdes_util",
        "//xla:xla_data_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/python/ifrt",
        "//xla/python/ifrt:serdes",
        "//xla/python/ifrt:serdes_version",
        "//xla/python/ifrt:sharding_serdes",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:cord",
        "@com_google_absl//absl/strings:string_view",
    ],
    alwayslink = True,
)

cc_library(
    name = "xla_sharding_spec_serdes",
    srcs = ["xla_sharding_spec_serdes.cc"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        ":xla_ifrt",
        ":xla_sharding_serdes_util",
        ":xla_sharding_spec_proto_cc",
        "//xla:xla_data_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/python/ifrt:rtti",
        "//xla/python/ifrt:serdes",
        "//xla/python/ifrt:serdes_version",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:cord",
        "@com_google_absl//absl/strings:string_view",
    ],
    alwayslink = True,
)

xla_cc_test(
    name = "xla_sharding_serdes_test",
    srcs = ["xla_sharding_serdes_test.cc"],
    deps = [
        ":xla_ifrt",
        ":xla_sharding_proto_cc",
        ":xla_sharding_serdes",
        "//xla:xla_data_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/python/ifrt",
        "//xla/python/ifrt:device_test_util",
        "//xla/python/ifrt:serdes",
        "//xla/python/ifrt:serdes_proto_cc",
        "//xla/python/ifrt:serdes_test_util",
        "//xla/python/ifrt:serdes_version",
        "//xla/python/ifrt:sharding_serdes",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_cc_test(
    name = "xla_sharding_spec_serdes_test",
    srcs = ["xla_sharding_spec_serdes_test.cc"],
    deps = [
        ":xla_ifrt",
        ":xla_sharding_spec_proto_cc",
        ":xla_sharding_spec_serdes",
        "//xla:xla_data_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/python/ifrt",
        "//xla/python/ifrt:serdes",
        "//xla/python/ifrt:serdes_proto_cc",
        "//xla/python/ifrt:serdes_test_util",
        "//xla/python/ifrt:serdes_version",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "xla_executable_abi_version",
    srcs = ["xla_executable_abi_version.cc"],
    hdrs = ["xla_executable_abi_version.h"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        "//xla/pjrt:pjrt_abi_version",
        "//xla/python/ifrt:rtti",
        "//xla/python/ifrt:serdes",
        "//xla/python/ifrt:serdes_proto_cc",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
    ],
)

cc_library(
    name = "xla_executable_version",
    srcs = ["xla_executable_version.cc"],
    hdrs = ["xla_executable_version.h"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        ":executable_metadata_proto_cc",
        ":xla_executable_abi_version",
        "//xla/python/ifrt",
        "//xla/python/ifrt:serdes",
        "//xla/python/ifrt:serdes_proto_cc",
        "//xla/python/ifrt:serdes_version",
        "//xla/python/ifrt:serdes_week_4_old_version_accessor",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

cc_library(
    name = "xla_executable_version_serdes",
    srcs = ["xla_executable_version_serdes.cc"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        ":executable_metadata_proto_cc",
        ":xla_executable_version",
        "//xla/python/ifrt:rtti",
        "//xla/python/ifrt:serdes",
        "//xla/python/ifrt:serdes_version",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:cord",
        "@com_google_absl//absl/strings:string_view",
    ],
    alwayslink = True,
)

tf_proto_library(
    name = "executable_metadata_proto",
    srcs = ["executable_metadata.proto"],
    visibility = internal_visibility([
        ":friends",
        ":internal",
    ]),
    deps = [
        "//xla:xla_data_proto",
        "//xla/python/ifrt:dtype_proto",
        "//xla/python/ifrt:layout_proto",
        "//xla/python/ifrt:shape_proto",
    ],
)

# TODO(hyeontaek): Move this target out of pjrt_ifrt.
cc_library(
    name = "xla_array_impl_test_lib",
    testonly = True,
    srcs = ["xla_array_impl_test_lib.cc"],
    deps = [
        ":pjrt_layout",
        "//xla:shape_util",
        "//xla/pjrt:pjrt_compiler",
        "//xla/pjrt:pjrt_layout",
        "//xla/python/ifrt",
        "//xla/python/ifrt:test_util",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_for_library",
    ],
    alwayslink = True,
)

# TODO(hyeontaek): Move this target out of pjrt_ifrt.
build_test(
    name = "xla_array_impl_test_no_impl",
    targets = [":xla_array_impl_test_lib"],
)

# TODO(hyeontaek): Move this target out of pjrt_ifrt.
cc_library(
    name = "xla_executable_impl_test_lib",
    testonly = True,
    srcs = ["xla_executable_impl_test_lib.cc"],
    deps = [
        ":basic_string_array",
        ":executable_metadata_proto_cc",
        ":pjrt_layout",
        ":pjrt_layout_serdes",
        ":xla_executable_version",
        ":xla_ifrt",
        "//xla/client:executable_build_options",
        "//xla/pjrt:compiled_memory_stats",
        "//xla/pjrt:mlir_to_hlo",
        "//xla/pjrt:pjrt_executable",
        "//xla/pjrt:pjrt_layout",
        "//xla/python/ifrt",
        "//xla/python/ifrt:test_util",
        "//xla/python/ifrt:user_context",
        "//xla/python/ifrt/hlo:hlo_program",
        "//xla/tsl/concurrency:future",
        "//xla/tsl/lib/core:status_test_util",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/platform:test",
        "//xla/tsl/util/proto:proto_matchers",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:cord",
        "@com_google_absl//absl/types:span",
        "@llvm-project//mlir:IR",
        "@tsl//tsl/platform:protobuf",
    ],
    alwayslink = True,
)

# TODO(hyeontaek): Move this target out of pjrt_ifrt.
build_test(
    name = "xla_executable_test_no_impl",
    targets = [":xla_executable_impl_test_lib"],
)

cc_library(
    name = "pjrt_executable_impl_test_lib",
    testonly = True,
    srcs = ["pjrt_executable_impl_test_lib.cc"],
    deps = [
        ":executable_metadata_proto_cc",
        ":pjrt_ifrt",
        ":xla_ifrt",
        "//xla:literal",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla/client:executable_build_options",
        "//xla/pjrt:mlir_to_hlo",
        "//xla/pjrt:pjrt_executable",
        "//xla/python/ifrt",
        "//xla/python/ifrt:basic_device_list",
        "//xla/python/ifrt:custom_options_util",
        "//xla/python/ifrt:serdes",
        "//xla/python/ifrt:serdes_proto_cc",
        "//xla/python/ifrt:serdes_test_util",
        "//xla/python/ifrt:serdes_version",
        "//xla/python/ifrt:test_util",
        "//xla/python/ifrt:user_context",
        "//xla/python/ifrt/hlo:hlo_program",
        "//xla/service:device_assignment",
        "//xla/tsl/concurrency:future",
        "//xla/tsl/concurrency:ref_count",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/platform:test",
        "//xla/tsl/util/proto:proto_matchers",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:cord",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@llvm-project//mlir:IR",
        "@tsl//tsl/platform:protobuf",
    ],
    alwayslink = True,
)

build_test(
    name = "pjrt_executable_test_no_impl",
    targets = [":pjrt_executable_impl_test_lib"],
)

# TODO(hyeontaek): Move this target out of pjrt_ifrt.
xla_cc_test(
    name = "xla_sharding_test",
    size = "small",
    srcs = ["xla_sharding_test.cc"],
    deps = [
        ":pjrt_cpu_client_multi_process_test_lib",
        ":xla_ifrt",
        "//xla:array",
        "//xla:xla_data_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/ir:tile_assignment",
        "//xla/python/ifrt",
        "//xla/python/ifrt:basic_device_list",
        "//xla/python/ifrt:device_test_util",
        "//xla/python/ifrt:tuple_impl_test_lib",
        "//xla/tsl/platform:errors",
        "@com_google_absl//absl/hash:hash_testing",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_cc_test(
    name = "xla_sharding_spec_test",
    size = "small",
    srcs = ["xla_sharding_spec_test.cc"],
    deps = [
        ":xla_ifrt",
        "//xla:array",
        "//xla:xla_data_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/ir:mesh_and_axis",
        "//xla/hlo/ir:named_sharding",
        "//xla/hlo/ir:tile_assignment",
        "//xla/python/ifrt",
        "//xla/python/ifrt:device_test_util",
        "//xla/tsl/platform:errors",
        "@com_google_absl//absl/hash:hash_testing",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

# TODO(hyeontaek): Move this target out of pjrt_ifrt.
cc_library(
    name = "array_test_util",
    testonly = True,
    srcs = ["array_test_util.cc"],
    hdrs = ["array_test_util.h"],
    visibility = internal_visibility([
        ":friends",
        ":internal",
    ]),
    deps = [
        ":pjrt_dtype",
        "//xla:literal",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla/pjrt:pjrt_layout",
        "//xla/python/ifrt",
        "//xla/tsl/concurrency:future",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
    ],
)

# TODO(hyeontaek): Move this target out of pjrt_ifrt.
cc_library(
    name = "reshard_impl_test_lib",
    testonly = True,
    srcs = ["reshard_impl_test_lib.cc"],
    visibility = internal_visibility([
        ":friends",
        ":internal",
    ]),
    deps = [
        ":array_test_util",
        ":pjrt_dtype",
        ":xla_ifrt",
        "//xla:literal",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla/hlo/ir:hlo_sharding",
        "//xla/pjrt:pjrt_compiler",
        "//xla/pjrt:pjrt_layout",
        "//xla/python/ifrt",
        "//xla/python/ifrt:test_util",
        "//xla/python/ifrt:value_util",
        "//xla/tsl/concurrency:future",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_for_library",
    ],
    alwayslink = True,
)

# TODO(hyeontaek): Move this target out of pjrt_ifrt.
build_test(
    name = "reshard_impl_test_no_impl",
    targets = [":reshard_impl_test_lib"],
)

cc_library(
    name = "array_slice_impl_test_lib",
    testonly = True,
    srcs = ["array_slice_impl_test_lib.cc"],
    visibility = internal_visibility([":friends"]),
    deps = [
        ":array_test_util",
        ":xla_ifrt",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla/hlo/ir:hlo_sharding",
        "//xla/hlo/ir:tile_assignment",
        "//xla/pjrt:host_memory_spaces",
        "//xla/pjrt:pjrt_compiler",
        "//xla/pjrt:pjrt_layout",
        "//xla/python/ifrt",
        "//xla/python/ifrt:test_util",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_for_library",
    ],
    alwayslink = True,
)

# TODO(hyeontaek): Move this target out of pjrt_ifrt.
build_test(
    name = "array_slice_impl_test_no_impl",
    targets = [":array_slice_impl_test_lib"],
)

cc_library(
    name = "pjrt_ifrt",
    srcs = [
        "pjrt_array.cc",
        "pjrt_client.cc",
        "pjrt_compiler.cc",
        "pjrt_device.cc",
        "pjrt_executable.cc",
        "pjrt_host_callback.cc",
        "pjrt_memory.cc",
        "pjrt_remap.cc",
        "pjrt_topology.cc",
        "pjrt_tuple.cc",
    ],
    hdrs = [
        "pjrt_array.h",
        "pjrt_client.h",
        "pjrt_compiler.h",
        "pjrt_device.h",
        "pjrt_executable.h",
        "pjrt_host_callback.h",
        "pjrt_memory.h",
        "pjrt_remap.h",
        "pjrt_topology.h",
        "pjrt_tuple.h",
    ],
    compatible_with = get_compatible_with_portable(),
    deps = [
        ":basic_string_array",
        ":executable_metadata_proto_cc",
        ":gpu_xla_executable_abi_version",
        ":gpu_xla_executable_abi_version_serdes",
        ":pjrt_attribute_map_util",
        ":pjrt_buffer_hash_util",
        ":pjrt_custom_options",
        ":pjrt_dtype",
        ":pjrt_layout",
        ":pjrt_layout_serdes",
        ":tpu_xla_executable_abi_version",
        ":tpu_xla_executable_abi_version_serdes",
        ":transfer_server_interface",
        ":xla_executable_abi_version",
        ":xla_executable_version",
        ":xla_executable_version_serdes",
        ":xla_ifrt",
        ":xla_sharding_serdes",
        ":xla_sharding_spec_serdes",
        "//xla:custom_options",
        "//xla:future",
        "//xla:literal",
        "//xla:shape_util",
        "//xla:status_macros",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla/ffi:execution_context",
        "//xla/ffi:type_registry",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/translate/mhlo_to_hlo:type_to_shape",
        "//xla/hlo/utils:hlo_sharding_util",
        "//xla/pjrt:host_callback",
        "//xla/pjrt:host_memory_spaces",
        "//xla/pjrt:layout_mode",
        "//xla/pjrt:maybe_owning_mlir_module",
        "//xla/pjrt:pjrt_client",
        "//xla/pjrt:pjrt_common",
        "//xla/pjrt:pjrt_compiler",
        "//xla/pjrt:pjrt_device_description",
        "//xla/pjrt:pjrt_executable",
        "//xla/pjrt:pjrt_layout",
        "//xla/pjrt:pjrt_relocatable",
        "//xla/pjrt:utils",
        "//xla/pjrt/distributed:client",
        "//xla/pjrt/distributed:key_value_store_interface",
        "//xla/pjrt/distributed:protocol_proto_cc",
        "//xla/pjrt/distributed:topology_util",
        "//xla/pjrt/distributed/coordination:coordination_service",
        "//xla/pjrt/distributed/coordination:coordination_service_agent",
        "//xla/pjrt/distributed/coordination:coordination_service_proto_cc",
        "//xla/python/ifrt",
        "//xla/python/ifrt:attribute_map",
        "//xla/python/ifrt:basic_bundle",
        "//xla/python/ifrt:basic_device_list",
        "//xla/python/ifrt:buffer_hash_util",
        "//xla/python/ifrt:client_impl_util",
        "//xla/python/ifrt:custom_options_util",
        "//xla/python/ifrt:serdes_version",
        "//xla/python/ifrt:serdes_week_4_old_version_accessor",
        "//xla/python/ifrt:sharding_serdes",
        "//xla/python/ifrt:user_context",
        "//xla/python/ifrt/hlo:hlo_program",
        "//xla/runtime:device_id",
        "//xla/service:device_assignment",
        "//xla/service:hlo_proto_cc",
        "//xla/tsl/concurrency:executor",
        "//xla/tsl/concurrency:future",
        "//xla/tsl/concurrency:ref_count",
        "//xla/tsl/distributed_runtime:call_options",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:logging",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/log:vlog_is_on",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:cord",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@tsl//tsl/platform",
        "@tsl//tsl/platform:protobuf",
    ],
)

xla_cc_test(
    name = "pjrt_compiler_test",
    size = "small",
    srcs = ["pjrt_compiler_test.cc"],
    deps = [
        ":pjrt_ifrt",
        ":xla_ifrt",
        "//xla:shape_util",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla/hlo/builder:xla_computation",
        "//xla/pjrt:maybe_owning_mlir_module",
        "//xla/pjrt:pjrt_abi_version",
        "//xla/pjrt:pjrt_client",
        "//xla/pjrt:pjrt_common",
        "//xla/pjrt:pjrt_compiler",
        "//xla/pjrt:pjrt_device_description",
        "//xla/pjrt:pjrt_executable",
        "//xla/pjrt:pjrt_layout",
        "//xla/pjrt:pjrt_relocatable",
        "//xla/python/ifrt",
        "//xla/python/ifrt:attribute_map",
        "//xla/python/ifrt:mock",
        "//xla/python/ifrt:rtti",
        "//xla/python/ifrt/hlo:hlo_program",
        "//xla/tsl/concurrency:ref_count",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "pjrt_cpu_client_test_lib",
    testonly = True,
    srcs = ["pjrt_cpu_client_test_lib.cc"],
    deps = [
        ":pjrt_ifrt",
        "//xla/pjrt/plugin/xla_cpu:cpu_client_options",
        "//xla/pjrt/plugin/xla_cpu:xla_cpu_pjrt_client",
        "//xla/python/ifrt",
        "//xla/python/ifrt:test_util",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
    ],
    alwayslink = True,
)

cc_library(
    name = "pjrt_cpu_client_multi_process_test_lib",
    testonly = True,
    srcs = ["pjrt_cpu_client_multi_process_test_lib.cc"],
    deps = [
        ":pjrt_ifrt",
        "//xla/pjrt/plugin/xla_cpu:cpu_client_options",
        "//xla/pjrt/plugin/xla_cpu:xla_cpu_pjrt_client",
        "//xla/python/ifrt",
        "//xla/python/ifrt:test_util",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
    ],
    alwayslink = True,
)

# TODO(hyeontaek): Remove this target after migration is done.
alias(
    name = "tfrt_cpu_client_test_lib",
    actual = ":pjrt_cpu_client_test_lib",
)

cc_library(
    name = "hash_values_benchmark_lib",
    testonly = True,
    srcs = ["hash_values_benchmark_lib.cc"],
    deps = [
        ":pjrt_dtype",
        ":xla_ifrt",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:xla_data_proto_cc",
        "//xla/hlo/ir:hlo_sharding",
        "//xla/python/ifrt",
        "//xla/python/ifrt:test_util",
        "//xla/tsl/concurrency:future",
        "//xla/tsl/platform:test_benchmark",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
    ],
    alwayslink = True,
)

xla_cc_test(
    name = "pjrt_cpu_hash_values_benchmark",
    srcs = [],
    args = ["--benchmark_filter=all"],
    tags = [
        "manual",
        "notap",
    ],
    deps = [
        ":hash_values_benchmark_lib",
        ":pjrt_cpu_client_multi_process_test_lib",
        "//xla/tsl/platform:test_main",
    ],
)

cc_library(
    name = "pjrt_custom_options",
    srcs = ["pjrt_custom_options.cc"],
    hdrs = ["pjrt_custom_options.h"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        "//xla/python/ifrt:custom_options_util",
        "@com_google_absl//absl/strings:string_view",
    ],
    alwayslink = True,
)

cc_library(
    name = "pjrt_attribute_map_util",
    srcs = ["pjrt_attribute_map_util.cc"],
    hdrs = ["pjrt_attribute_map_util.h"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        "//xla/pjrt:pjrt_common",
        "//xla/python/ifrt:attribute_map",
        "@com_google_absl//absl/container:flat_hash_map",
    ],
)

xla_cc_test(
    name = "pjrt_attribute_map_util_test",
    srcs = ["pjrt_attribute_map_util_test.cc"],
    deps = [
        ":pjrt_attribute_map_util",
        "//xla/pjrt:pjrt_common",
        "//xla/python/ifrt:attribute_map",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "pjrt_dtype",
    srcs = ["pjrt_dtype.cc"],
    hdrs = ["pjrt_dtype.h"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        "//xla:xla_data_proto_cc",
        "//xla/python/ifrt",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

cc_library(
    name = "pjrt_layout",
    srcs = ["pjrt_layout.cc"],
    hdrs = ["pjrt_layout.h"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        ":pjrt_dtype",
        "//xla:shape_util",
        "//xla/pjrt:pjrt_layout",
        "//xla/python/ifrt",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
    ],
)

xla_cc_test(
    name = "pjrt_layout_test",
    srcs = ["pjrt_layout_test.cc"],
    deps = [
        ":pjrt_layout",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla/pjrt:pjrt_layout",
        "//xla/python/ifrt",
        "//xla/python/ifrt:basic_device_list",
        "//xla/python/ifrt:mock",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

tf_proto_library(
    name = "pjrt_layout_serdes_proto",
    srcs = ["pjrt_layout_serdes.proto"],
    deps = ["//xla:xla_data_proto"],
)

cc_library(
    name = "pjrt_layout_serdes",
    srcs = ["pjrt_layout_serdes.cc"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        ":pjrt_layout",
        ":pjrt_layout_serdes_proto_cc",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla/pjrt:pjrt_layout",
        "//xla/python/ifrt:rtti",
        "//xla/python/ifrt:serdes",
        "//xla/python/ifrt:serdes_version",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:cord",
        "@com_google_absl//absl/strings:string_view",
    ],
    alwayslink = True,
)

xla_cc_test(
    name = "pjrt_layout_serdes_test",
    srcs = ["pjrt_layout_serdes_test.cc"],
    deps = [
        ":pjrt_layout",
        ":pjrt_layout_serdes",
        "//xla:shape_util",
        "//xla/pjrt:pjrt_layout",
        "//xla/python/ifrt:rtti",
        "//xla/python/ifrt:serdes",
        "//xla/python/ifrt:serdes_test_util",
        "//xla/python/ifrt:serdes_version",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "basic_string_array",
    srcs = ["basic_string_array.cc"],
    hdrs = ["basic_string_array.h"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla/pjrt:pjrt_layout",
        "//xla/python/ifrt",
        "//xla/python/ifrt:user_context",
        "//xla/tsl/concurrency:future",
        "//xla/tsl/concurrency:ref_count",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:cord",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
    ],
)

xla_cc_test(
    name = "basic_string_array_test",
    srcs = ["basic_string_array_test.cc"],
    deps = [
        ":basic_string_array",
        ":pjrt_cpu_client_multi_process_test_lib",
        "//xla:future",
        "//xla/pjrt:host_memory_spaces",
        "//xla/python/ifrt",
        "//xla/python/ifrt:cleanup",
        "//xla/python/ifrt:test_util",
        "//xla/tsl/concurrency:future",
        "//xla/tsl/concurrency:ref_count",
        "//xla/tsl/lib/core:status_test_util",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:cord",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_cc_test(
    name = "pjrt_array_impl_test_cpu",
    size = "small",
    srcs = ["pjrt_array_impl_test_cpu.cc"],
    deps = [
        ":pjrt_cpu_client_multi_process_test_lib",
        "//xla/python/ifrt:array_impl_test_lib",
        "//xla/python/ifrt:test_util",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest",
    ],
)

cc_library(
    name = "pjrt_buffer_hash_util",
    srcs = ["pjrt_buffer_hash_util.cc"],
    hdrs = ["pjrt_buffer_hash_util.h"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        "//xla:comparison_util",
        "//xla:literal",
        "//xla:shape_util",
        "//xla/pjrt:pjrt_client",
        "//xla/pjrt:pjrt_layout",
        "//xla/python/ifrt",
        "//xla/python/ifrt:buffer_hash_util",
        "//xla/tsl/concurrency:executor",
        "//xla/tsl/concurrency:future",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
    ],
)

xla_cc_test(
    name = "pjrt_xla_array_impl_test_cpu",
    srcs = ["pjrt_xla_array_impl_test_cpu.cc"],
    deps = [
        ":pjrt_cpu_client_multi_process_test_lib",
        ":xla_array_impl_test_lib",
        "@com_google_googletest//:gtest",
    ],
)

xla_cc_test(
    name = "pjrt_buffer_hash_util_test",
    size = "small",
    srcs = ["pjrt_buffer_hash_util_test.cc"],
    deps = [
        ":pjrt_buffer_hash_util",
        "//xla:literal",
        "//xla:literal_util",
        "//xla/pjrt:pjrt_client",
        "//xla/pjrt/plugin/xla_cpu:cpu_client_options",
        "//xla/pjrt/plugin/xla_cpu:xla_cpu_pjrt_client",
        "//xla/python/ifrt",
        "//xla/python/ifrt:buffer_hash_util",
        "//xla/tsl/concurrency:executor",
        "//xla/tsl/concurrency:future",
        "//xla/tsl/platform:env",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_cc_test(
    name = "pjrt_bundle_impl_test_cpu",
    size = "small",
    srcs = ["pjrt_bundle_impl_test_cpu.cc"],
    deps = [
        ":pjrt_cpu_client_multi_process_test_lib",
        "//xla/python/ifrt:bundle_impl_test_lib",
        "//xla/python/ifrt:test_util",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest",
    ],
)

xla_cc_test(
    name = "pjrt_client_impl_test_cpu",
    size = "small",
    srcs = [],
    deps = [
        ":pjrt_cpu_client_multi_process_test_lib",
        "//xla/python/ifrt:client_impl_test_lib",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_cc_test(
    name = "pjrt_executable_impl_test_cpu",
    size = "small",
    srcs = [],
    deps = [
        ":pjrt_cpu_client_multi_process_test_lib",
        ":pjrt_executable_impl_test_lib",
        ":xla_executable_impl_test_lib",
        "//xla/python/ifrt:test_util",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_cc_test(
    name = "pjrt_tuple_impl_test_cpu",
    size = "small",
    srcs = [],
    deps = [
        ":pjrt_cpu_client_multi_process_test_lib",
        "//xla/python/ifrt:tuple_impl_test_lib",
        "@com_google_googletest//:gtest_main",
    ],
)

xla_cc_test(
    name = "pjrt_remap_impl_test_cpu",
    size = "small",
    srcs = [],
    deps = [
        ":pjrt_cpu_client_multi_process_test_lib",
        "//xla/python/ifrt:remap_impl_test_lib",
        "@com_google_googletest//:gtest_main",
    ],
)

# copybara:uncomment_begin
# bzl_library(
#     name = "pjrt_ifrt_bzl",
#     srcs = ["pjrt_ifrt.bzl"],
#     parse_tests = False,
#     visibility = ["//visibility:private"],
#     deps = ["//xla/tsl:package_groups_bzl"],
# )
#
# bzl_library(
#     name = "pjrt_ifrt_google_bzl",
#     srcs = ["pjrt_ifrt.google.bzl"],
#     parse_tests = False,
#     visibility = ["//visibility:private"],
# )
# copybara:uncomment_end

cc_library(
    name = "transfer_server_interface",
    hdrs = ["transfer_server_interface.h"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        "//xla/pjrt:pjrt_client",
        "//xla/python/ifrt",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "tpu_xla_executable_abi_version",
    srcs = ["tpu_xla_executable_abi_version.cc"],
    hdrs = ["tpu_xla_executable_abi_version.h"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        ":xla_executable_abi_version",
        "//xla/pjrt:pjrt_abi_version",
        "//xla/python/ifrt:rtti",
    ],
)

cc_library(
    name = "tpu_xla_executable_abi_version_serdes",
    srcs = ["tpu_xla_executable_abi_version_serdes.cc"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        ":tpu_xla_executable_abi_version",
        ":xla_executable_abi_version",
        "//xla/pjrt:pjrt_abi_version",
        "//xla/pjrt:pjrt_api",
        "//xla/pjrt/c:pjrt_c_api_abi_version_helpers",
        "//xla/pjrt/c:pjrt_c_api_hdrs",
        "//xla/pjrt/plugin:plugin_names",
        "//xla/pjrt/proto:pjrt_abi_version_proto_cc",
        "//xla/python/ifrt:rtti",
        "//xla/python/ifrt:serdes",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:cord",
        "@com_google_absl//absl/strings:string_view",
    ],
    alwayslink = True,
)

cc_library(
    name = "pjrt_c_api_tpu_xla_executable_abi_version_serdes_register",
    srcs = ["pjrt_c_api_tpu_xla_executable_abi_version_serdes_register.cc"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        ":tpu_xla_executable_abi_version_serdes",
    ],
    alwayslink = 1,
)

cc_library(
    name = "gpu_xla_executable_abi_version",
    srcs = ["gpu_xla_executable_abi_version.cc"],
    hdrs = ["gpu_xla_executable_abi_version.h"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        ":xla_executable_abi_version",
        "//xla/pjrt:pjrt_abi_version",
        "//xla/python/ifrt:rtti",
    ],
)

cc_library(
    name = "gpu_xla_executable_abi_version_serdes",
    srcs = ["gpu_xla_executable_abi_version_serdes.cc"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        ":gpu_xla_executable_abi_version",
        ":xla_executable_abi_version",
        "//xla/pjrt:pjrt_abi_version",
        "//xla/pjrt:pjrt_api",
        "//xla/pjrt:pjrt_compiler",
        "//xla/pjrt/c:pjrt_c_api_abi_version_helpers",
        "//xla/pjrt/c:pjrt_c_api_hdrs",
        "//xla/pjrt/plugin:plugin_names",
        "//xla/pjrt/proto:pjrt_abi_version_proto_cc",
        "//xla/python/ifrt:rtti",
        "//xla/python/ifrt:serdes",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:cord",
        "@com_google_absl//absl/strings:string_view",
    ],
    alwayslink = 1,
)

cc_library(
    name = "stream_executor_gpu_xla_executable_abi_version_serdes_register",
    srcs = ["stream_executor_gpu_xla_executable_abi_version_serdes_register.cc"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        ":gpu_xla_executable_abi_version_serdes",
        "//xla/pjrt:pjrt_abi_version",
        "//xla/pjrt/proto:pjrt_abi_version_proto_cc",
        "//xla/pjrt/se:stream_executor_pjrt_abi_version",
        "@com_google_absl//absl/status:statusor",
    ],
    alwayslink = True,
)

xla_cc_test(
    name = "gpu_xla_executable_abi_version_serdes_test",
    srcs = ["gpu_xla_executable_abi_version_serdes_test.cc"],
    deps = [
        ":gpu_xla_executable_abi_version",
        ":gpu_xla_executable_abi_version_serdes",
        ":xla_executable_abi_version",
        "//xla/pjrt:pjrt_abi_version",
        "//xla/pjrt:pjrt_api",
        "//xla/pjrt:pjrt_compiler",
        "//xla/pjrt/c:pjrt_c_api_hdrs",
        "//xla/pjrt/gpu:abi_helpers",
        "//xla/pjrt/plugin:plugin_names",
        "//xla/pjrt/plugin/xla_gpu:gpu_static_registration",  # buildcleaner: keep
        "//xla/pjrt/proto:pjrt_abi_version_proto_cc",
        "//xla/stream_executor:semantic_version",
        "//xla/stream_executor/abi:executable_abi_version",
        "//xla/stream_executor/abi:executable_abi_version_proto_cc",
        "//xla/stream_executor/abi:runtime_abi_version",
        "//xla/stream_executor/cuda:cuda_platform_id",
        "//xla/stream_executor/cuda:cuda_runtime_abi_version",
        "//xla/stream_executor/cuda:cuda_runtime_abi_version_registration",  # buildcleaner: keep
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest_main",
    ],
)
