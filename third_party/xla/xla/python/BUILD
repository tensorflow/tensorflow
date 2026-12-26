load("@xla//third_party/rules_python/python:py_binary.bzl", "py_binary")
load("@xla//third_party/rules_python/python:py_library.bzl", "py_library")
load("@xla//third_party/rules_python/python:py_test.bzl", "py_test")
load(
    "//xla:xla.default.bzl",
    "xla_cc_test",
    "xla_py_test_deps",
)
load("//xla/python:package_groups.bzl", "XLA_PYTHON_PROFILER_USERS", "XLA_PYTHON_XLA_CLIENT_USERS", "XLA_PYTHON_XLA_EXTENSION_USERS")
load("//xla/python:pywrap.bzl", "nanobind_pywrap_extension")
load(
    "//xla/tsl:tsl.bzl",
    "if_google",
    "internal_visibility",
)
load("//xla/tsl:tsl.default.bzl", "get_compatible_with_libtpu_portable", "get_compatible_with_portable", "tsl_pybind_extension")
load("//xla/tsl/platform:rules_cc.bzl", "cc_library")

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = internal_visibility([":jax"]),
    licenses = ["notice"],
)

package_group(
    name = "friends",
    includes = [
        "//xla:friends",
        "//xla:internal",
    ],
)

package_group(
    name = "jax",
    packages = [
        "//third_party/py/jax/...",
    ],
)

exports_files(
    srcs = ["pyinit_stub.c"],
    visibility = [":friends"],
)

py_library(
    name = "xla_client",
    srcs = ["xla_client.py"],
    type_checking = True,
    visibility = internal_visibility(XLA_PYTHON_XLA_CLIENT_USERS),
    deps = if_google([
        ":_hlo_pass",
        ":_ops",
        ":_profiler",
        ":_profile_data",
        ":_xla_builder",
        "//third_party/py/jax/jaxlib:xla_client",
        "@ml_dtypes_py//ml_dtypes",
        "//third_party/py/numpy",
    ]),
)

py_library(
    name = "xla_extension",
    srcs = ["xla_extension.py"],
    type_checking = True,
    visibility = internal_visibility(XLA_PYTHON_XLA_EXTENSION_USERS),
    deps = if_google([
        ":_hlo",
        "//third_party/py/jax/jaxlib:_jax",
    ]),
)

tsl_pybind_extension(
    name = "status_casters_ext",
    testonly = 1,
    srcs = ["status_casters_ext.cc"],
    deps = [
        "//xla/pjrt:exceptions",
        "//xla/pjrt:status_casters",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@nanobind",
    ],
)

py_test(
    name = "status_casters_test",
    srcs = ["status_casters_test.py"],
    main = "status_casters_test.py",
    strict_deps = True,
    tags = ["no_oss"],
    type_checking = False,
    deps = [
        ":status_casters_ext",
        "@absl_py//absl/testing:absltest",
    ] + xla_py_test_deps(),
)

cc_library(
    name = "dlpack_types",
    srcs = ["dlpack_types.cc"],
    hdrs = ["dlpack_types.h"],
    compatible_with = get_compatible_with_libtpu_portable(),
    copts = [
        "-fexceptions",
        "-fno-strict-aliasing",
    ],
    features = ["-use_header_modules"],
    visibility = internal_visibility([":friends"]),
    deps = [
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "@com_google_absl//absl/status:statusor",
        "@dlpack",
    ],
)

cc_library(
    name = "bytes_dtype",
    srcs = ["bytes_dtype.cc"],
    hdrs = ["bytes_dtype.h"],
    compatible_with = [],
    copts = [
        "-fexceptions",
        "-fno-strict-aliasing",
    ],
    features = ["-use_header_modules"],
    visibility = internal_visibility([":friends"]),
    deps = [
        ":nb_numpy",
        ":safe_static_init",
        "//third_party/py/numpy:headers",
        "//xla/tsl/python/lib/core:numpy",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings:cord",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@nanobind",
        "@rules_python//python/cc:current_py_cc_headers",  # buildcleaner: keep
    ],
)

tsl_pybind_extension(
    name = "bytes_dtype_test_ext",
    testonly = 1,
    srcs = ["bytes_dtype_test_ext.cc"],
    deps = [
        ":bytes_dtype",
        ":nb_numpy",
        ":types",
        "//xla/python/ifrt",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:cord",
        "@com_google_absl//absl/strings:cord_test_helpers",
        "@com_google_absl//absl/strings:string_view",
        "@nanobind",
        "@rules_python//python/cc:current_py_cc_headers",  # buildcleaner: keep
    ],
)

py_test(
    name = "bytes_dtype_test",
    srcs = ["bytes_dtype_test.py"],
    main = "bytes_dtype_test.py",
    strict_deps = True,
    tags = ["no_oss"],
    type_checking = False,
    deps = [
        ":bytes_dtype_test_ext",
        "//third_party/py/numpy",
        "@absl_py//absl/testing:absltest",
        "@ml_dtypes_py//ml_dtypes",  # buildcleaner: keep
    ] + xla_py_test_deps(),
)

cc_library(
    name = "types",
    srcs = ["types.cc"],
    hdrs = [
        "types.h",
        "version.h",
    ],
    compatible_with = get_compatible_with_libtpu_portable(),
    copts = [
        "-fexceptions",
        "-fno-strict-aliasing",
    ],
    features = ["-use_header_modules"],
    visibility = internal_visibility([":friends"]),
    deps = [
        ":bytes_dtype",
        ":nb_numpy",
        ":safe_static_init",
        ":strides",
        "//xla:literal",
        "//xla:shape_util",
        "//xla:status_macros",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla/pjrt:exceptions",
        "//xla/python/ifrt",
        "//xla/python/pjrt_ifrt:pjrt_dtype",
        "//xla/tsl/platform:logging",
        "//xla/tsl/platform:statusor",
        "//xla/tsl/python/lib/core:numpy",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@nanobind",
        "@rules_python//python/cc:current_py_cc_headers",  # buildcleaner: keep
    ],
)

cc_library(
    name = "strides",
    srcs = ["strides.cc"],
    hdrs = ["strides.h"],
    compatible_with = get_compatible_with_libtpu_portable(),
    visibility = internal_visibility([":friends"]),
    deps = [
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla/tsl/platform:logging",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "literal_type_casters",
    hdrs = ["literal_type_casters.h"],
    compatible_with = [],
    copts = [
        "-fexceptions",
        "-fno-strict-aliasing",
    ],
    features = ["-use_header_modules"],
    visibility = internal_visibility([":friends"]),
    deps = [
        ":types",
        "//xla:literal",
        "//xla:shape_util",
        "@com_google_absl//absl/container:inlined_vector",
        "@nanobind",
    ],
)

cc_library(
    name = "inspect_sharding",
    srcs = ["inspect_sharding.cc"],
    hdrs = ["inspect_sharding.h"],
    visibility = internal_visibility([":friends"]),
    deps = [
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/service:custom_call_sharding_helper",
        "//xla/service/spmd:spmd_partitioner",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings:string_view",
    ],
    # Always register 'InspectSharding' custom partitioning handler.
    alwayslink = 1,
)

cc_library(
    name = "custom_partition_callback",
    srcs = ["custom_partition_callback.cc"],
    hdrs = ["custom_partition_callback.h"],
    visibility = internal_visibility([":friends"]),
    deps = [
        "//xla:debug_options_flags",
        "//xla:shape_util",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla/hlo/builder:xla_computation",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/pass:hlo_pass_pipeline",
        "//xla/hlo/transforms:call_inliner",
        "//xla/pjrt:mlir_to_hlo",
        "//xla/pjrt/c:pjrt_c_api_custom_partitioner_extension_hdrs",
        "//xla/pjrt/c:pjrt_c_api_hdrs",
        "//xla/pjrt/c:pjrt_c_api_status_utils",
        "//xla/service:custom_call_sharding_helper",
        "//xla/service:hlo_module_config",
        "//xla/service/spmd:spmd_partitioner",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "custom_call_batch_partitioner",
    srcs = ["custom_call_batch_partitioner.cc"],
    hdrs = ["custom_call_batch_partitioner.h"],
    visibility = internal_visibility([":friends"]),
    deps = [
        "//xla:shape_util",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/utils:hlo_sharding_util",
        "//xla/service:custom_call_sharding_helper",
        "//xla/service/spmd:spmd_partitioner",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
    ],
)

cc_library(
    name = "debug_callback_partitioner",
    srcs = ["debug_callback_partitioner.cc"],
    hdrs = ["debug_callback_partitioner.h"],
    visibility = internal_visibility([":friends"]),
    deps = [
        "//xla:shape_util",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/ir:hlo_sharding",
        "//xla/service:custom_call_sharding_helper",
        "//xla/service/spmd:spmd_partitioner",
        "@com_google_absl//absl/status",
    ],
    # Always register 'DebugCallbackCustomCallPartitioner' custom partitioning handler.
    alwayslink = 1,
)

nanobind_pywrap_extension(
    name = "_hlo_pass",
    srcs = ["hlo_pass.cc"],
    pytype_deps = [
        "//third_party/py/jax/jaxlib:_jax",
    ],
    pytype_srcs = ["_hlo_pass.pyi"],
    stub_replacement_patterns = {
        "_hlo_pass.__prefix__": "from jax.jaxlib._jax import HloModule",
    },
    visibility = [":friends"],
    deps = [
        "//xla/hlo/pass:hlo_pass",
        "//xla/hlo/transforms:call_inliner",
        "//xla/hlo/transforms/simplifiers:flatten_call_graph",
        "//xla/hlo/transforms/simplifiers:hlo_dce",
        "//xla/hlo/transforms/simplifiers:tuple_simplifier",
        "//xla/pjrt:status_casters",
        "@nanobind",
    ],
)

nanobind_pywrap_extension(
    name = "_xla_builder",
    srcs = ["xla_builder.cc"],
    pytype_deps = [
        ":_hlo",
        "//third_party/py/jax/jaxlib:_jax",
    ],
    pytype_srcs = ["_xla_builder.pyi"],
    stub_replacement_patterns = {
        "_xla_builder.__prefix__": "from ._hlo import XlaComputation, OpSharding_Type, ProgramShape, Shape",
    },
    deps = [
        ":nb_helpers",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla/hlo/builder:xla_builder",
        "//xla/pjrt:status_casters",
        "//xla/service:name_uniquer",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/synchronization",
        "@nanobind",
    ],
)

nanobind_pywrap_extension(
    name = "_ops",
    srcs = ["ops.cc"],
    postprocess_stubgen = ":posprocess_ops_stub",
    pytype_deps = [
        ":_hlo",
        ":_xla_builder",
        "//third_party/py/jax/jaxlib:_jax",
    ],
    pytype_srcs = ["_ops.pyi"],
    stub_replacement_patterns = {
        "_ops.__prefix__": "\n".join([
            "from ._xla_builder import XlaOp, XlaBuilder",
            "from ._hlo import Literal, PrimitiveType, Shape, XlaComputation",
            "from typing import Any",
            "ChannelHandle = Any",
            "ConvolutionDimensionNumbers = Any",
            "DotDimensionNumbers = Any",
            "Layout = Any",
            "LiteralSlice = Any",
            "GatherDimensionNumbers = Any",
            "PaddingConfig = Any",
            "PrecisionConfig = Any",
            "ReplicaGroup = Any",
            "ResultAccuracy = Any",
            "ScatterDimensionNumbers = Any",
        ]),
    },
    deps = [
        ":literal_type_casters",
        ":nb_absl_span",
        ":nb_helpers",
        ":types",
        "//xla:literal",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla/hlo/builder:xla_builder",
        "//xla/hlo/builder:xla_computation",
        "//xla/hlo/builder/lib:approx_topk",
        "//xla/hlo/builder/lib:approx_topk_shape",
        "//xla/hlo/builder/lib:comparators",
        "//xla/hlo/builder/lib:lu_decomposition",
        "//xla/hlo/builder/lib:math",
        "//xla/hlo/builder/lib:qr",
        "//xla/hlo/builder/lib:self_adjoint_eig",
        "//xla/hlo/builder/lib:sorting",
        "//xla/hlo/builder/lib:svd",
        "//xla/pjrt:status_casters",
        "//xla/service:hlo_proto_cc",
        "@com_google_absl//absl/hash",
        "@com_google_absl//absl/types:span",
        "@nanobind",
    ],
)

nanobind_pywrap_extension(
    name = "_hlo",
    srcs = ["hlo.cc"],
    additional_stubgen_deps = [
        "//third_party/py/numpy",
    ],
    pytype_srcs = ["_hlo.pyi"],
    deps = [
        ":dlpack_types",
        ":nb_absl_span",
        ":nb_numpy",
        ":types",
        "//xla:array",
        "//xla:debug_options_flags",
        "//xla:literal",
        "//xla:shape_util",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla/hlo/builder:xla_computation",
        "//xla/hlo/ir:backend_config",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/parser:hlo_parser",
        "//xla/pjrt:exceptions",
        "//xla/pjrt:status_casters",
        "//xla/service:hlo_graph_dumper",
        "//xla/service:hlo_module_config",
        "//xla/service:hlo_proto_cc",
        "//xla/service/spmd/shardy/stablehlo_round_trip:stablehlo_import",
        "//xla/tsl/lib/strings:proto_serialization",
        "//xla/tsl/platform:env",
        "//xla/tsl/python/lib/core:numpy",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/hash",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@dlpack",
        "@llvm-project//mlir:Support",
        "@nanobind",
        "@tsl//tsl/platform:protobuf",
    ],
)

py_binary(
    name = "posprocess_ops_stub",
    srcs = ["posprocess_ops_stub.py"],
    type_checking = True,
    visibility = ["//visibility:private"],
    deps = [
        "@absl_py//absl:app",
    ],
)

cc_library(
    name = "refine_polymorphic_shapes",
    srcs = ["refine_polymorphic_shapes.cc"],
    hdrs = ["refine_polymorphic_shapes.h"],
    visibility = internal_visibility([":friends"]),
    deps = [
        "//xla/mlir/utils:error_util",
        "//xla/mlir_hlo:mhlo_passes",
        "//xla/mlir_hlo:stablehlo_extension_passes",
        "//xla/service/spmd/shardy:utils",
        "//xla/service/spmd/shardy/round_trip_common:import_constants",
        "//xla/service/spmd/shardy/sdy_round_trip:pipelines",
        "//xla/tsl/platform:errors",
        "//xla/tsl/platform:logging",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:BytecodeWriter",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:FuncExtensions",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Parser",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:Transforms",
        "@shardy//shardy/dialect/sdy/ir:dialect",
        "@stablehlo//:base",
        "@stablehlo//:chlo_ops",
        "@stablehlo//:stablehlo_ops",
    ],
)

cc_library(
    name = "safe_static_init",
    hdrs = ["safe_static_init.h"],
    copts = ["-fexceptions"],
    features = ["-use_header_modules"],
    visibility = internal_visibility([":friends"]),
    deps = [
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/synchronization",
        "@nanobind",
    ],
)

cc_library(
    name = "profiler_utils",
    srcs = ["profiler_utils.cc"],
    hdrs = ["profiler_utils.h"],
    compatible_with = get_compatible_with_portable(),
    visibility = internal_visibility([":friends"]),
    deps = [
        "//xla/backends/profiler:profiler_backends",
        "//xla/backends/profiler/plugin:plugin_tracer",
        "//xla/backends/profiler/plugin:profiler_c_api_hdrs",
        "//xla/pjrt/c:pjrt_c_api_hdrs",
        "//xla/pjrt/c:pjrt_c_api_helpers",
        "//xla/pjrt/c:pjrt_c_api_profiler_extension_hdrs",
        "@com_google_absl//absl/log:absl_log",
        "@tsl//tsl/profiler/lib:profiler_factory",
        "@tsl//tsl/profiler/lib:profiler_interface",
        "@tsl//tsl/profiler/protobuf:profiler_options_proto_cc",
    ],
)

nanobind_pywrap_extension(
    name = "_profiler",
    srcs = ["profiler.cc"],
    pytype_deps = ["//third_party/py/typing_extensions"],
    pytype_srcs = ["_profiler.pyi"],
    stub_replacement_patterns = {
        "_profiler.__prefix__": "from ._profile_data import ProfileData",
    },
    visibility = internal_visibility([
        ":jax",
        "//third_party/py/torch_tpu:__subpackages__",
    ]),
    deps = [
        ":aggregate_profile",
        ":profiler_utils",
        ":xplane_to_profile_instructions",
        "//xla/backends/profiler:profiler_backends",
        "//xla/backends/profiler/cpu:python_tracer",
        "//xla/backends/profiler/plugin:plugin_tracer",
        "//xla/backends/profiler/subprocess:subprocess_profiler",
        "//xla/backends/profiler/subprocess:subprocess_registry",
        "//xla/backends/profiler/util:metadata_registry",
        "//xla/pjrt:exceptions",
        "//xla/pjrt:status_casters",
        "//xla/pjrt/c:pjrt_c_api_hdrs",
        "//xla/python/profiler:profile_data_lib",
        "//xla/tsl/platform:macros",
        "//xla/tsl/profiler/rpc:profiler_server_impl",
        "//xla/tsl/profiler/rpc/client:capture_profile",
        "//xla/tsl/profiler/rpc/client:profiler_client_impl",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@nanobind",
        "@tsl//tsl/platform:protobuf",
        "@tsl//tsl/profiler/lib:profiler_session",
        "@tsl//tsl/profiler/lib:traceme",
        "@tsl//tsl/profiler/protobuf:profiled_instructions_proto_cc",
        "@tsl//tsl/profiler/protobuf:profiler_options_proto_cc",
        "@tsl//tsl/profiler/protobuf:xplane_proto_cc",
    ],
)

nanobind_pywrap_extension(
    name = "_profile_data",
    srcs = ["profile_data.cc"],
    copts = [
        "-fexceptions",
        "-fno-strict-aliasing",
    ],
    pytype_srcs = ["_profile_data.pyi"],
    visibility = internal_visibility([
        ":jax",
        "//third_party/py/torch_tpu:__subpackages__",
    ]),
    deps = [
        "//xla/python/profiler:profile_data_lib",
        "@nanobind",
        "@tsl//tsl/platform:protobuf",
        "@tsl//tsl/profiler/protobuf:xplane_proto_cc",
    ],
)

py_test(
    name = "profile_data_test",
    srcs = ["profile_data_test.py"],
    main = "profile_data_test.py",
    strict_deps = True,
    tags = [
        "no_oss",
        "optonly",
    ],
    type_checking = False,
    deps =
        if_google([
            "//third_party/py/jax",
            "//pyglib:gfile",
            "@absl_py//absl/testing:absltest",
        ]),
)

nanobind_pywrap_extension(
    name = "_gpu_ondevice_tracing",
    srcs = ["gpu_ondevice_tracing.cc"],
    pytype_srcs = ["_gpu_ondevice_tracing.pyi"],
    visibility = internal_visibility([":jax"] + XLA_PYTHON_PROFILER_USERS),
    deps = [
        "//xla/tsl/profiler/backends/gpu:ondevice_event_receiver",
        "//xla/tsl/profiler/backends/gpu:ondevice_trace_event",
        "@com_google_absl//absl/strings:string_view",
        "@nanobind",
    ],
)

nanobind_pywrap_extension(
    name = "_gpu_spec",
    srcs = ["gpu_spec.cc"],
    pytype_srcs = ["_gpu_spec.pyi"],
    visibility = internal_visibility([":jax"] + XLA_PYTHON_PROFILER_USERS),
    deps = [
        "//xla/backends/gpu/target_config",
        "//xla/pjrt:exceptions",
        "//xla/service:gpu_topology",
        "@nanobind",
    ],
)

cc_library(
    name = "logging",
    srcs = ["logging.cc"],
    hdrs = ["logging.h"],
    visibility = internal_visibility([":friends"]),
    deps = [
        "@com_google_absl//absl/log:initialize",
    ],
)

cc_library(
    name = "xplane_to_profile_instructions",
    srcs = ["xplane_to_profile_instructions.cc"],
    hdrs = ["xplane_to_profile_instructions.h"],
    deps = [
        "//xla:xla_proto_cc",
        "//xla/backends/profiler/gpu:gpu_kernel_launch_proto_cc",
        "//xla/backends/profiler/gpu:kernel_details_parser",
        "//xla/service:hlo_profiling_utils",
        "//xla/service:hlo_proto_cc",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:types",
        "//xla/tsl/profiler/convert:xla_op_utils",
        "//xla/tsl/profiler/utils:file_system_utils",
        "//xla/tsl/profiler/utils:tf_xplane_visitor",
        "//xla/tsl/profiler/utils:xplane_schema",
        "//xla/tsl/profiler/utils:xplane_utils",
        "//xla/tsl/profiler/utils:xplane_visitor",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@tsl//tsl/platform:protobuf",
        "@tsl//tsl/profiler/protobuf:profiled_instructions_proto_cc",
        "@tsl//tsl/profiler/protobuf:xplane_proto_cc",
    ],
)

xla_cc_test(
    name = "xplane_to_profile_instructions_test",
    srcs = ["xplane_to_profile_instructions_test.cc"],
    deps = [
        ":xplane_to_profile_instructions",
        "//xla/backends/profiler/gpu:gpu_kernel_launch_proto_cc",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/service:hlo_profiling_utils",
        "//xla/service:hlo_proto_cc",
        "//xla/tsl/platform:test",
        "//xla/tsl/platform:test_main",
        "//xla/tsl/profiler/convert:xla_op_utils",
        "//xla/tsl/profiler/rpc/client:save_profile",
        "//xla/tsl/profiler/utils:file_system_utils",
        "//xla/tsl/profiler/utils:xplane_builder",
        "//xla/tsl/profiler/utils:xplane_schema",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@tsl//tsl/profiler/protobuf:profiled_instructions_proto_cc",
        "@tsl//tsl/profiler/protobuf:profiled_instructions_proto_cc_impl",
        "@tsl//tsl/profiler/protobuf:xplane_proto_cc",
    ],
)

cc_library(
    name = "nb_helpers",
    hdrs = ["nb_helpers.h"],
    compatible_with = [],
    copts = ["-fexceptions"],
    features = ["-use_header_modules"],
    deps = [
        "@com_google_absl//absl/strings:str_format",
        "@nanobind",
        "@rules_python//python/cc:current_py_cc_headers",
    ],
)

cc_library(
    name = "nb_numpy",
    srcs = ["nb_numpy.cc"],
    hdrs = ["nb_numpy.h"],
    compatible_with = get_compatible_with_libtpu_portable(),
    copts = ["-fexceptions"],
    features = ["-use_header_modules"],
    visibility = internal_visibility([":friends"]),
    deps = [
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@nanobind",
        # copybara:uncomment_begin
        # "//third_party/py/numpy:multiarray",  # build_cleaner: keep
        # copybara:uncomment_end
        "@rules_python//python/cc:current_py_cc_headers",
        "//xla/tsl/python/lib/core:numpy",
    ],
)

cc_library(
    name = "nb_absl_inlined_vector",
    hdrs = ["nb_absl_inlined_vector.h"],
    compatible_with = [],
    copts = ["-fexceptions"],
    features = ["-use_header_modules"],
    visibility = internal_visibility([":friends"]),
    deps = [
        "@com_google_absl//absl/container:inlined_vector",
        "@nanobind",
    ],
)

cc_library(
    name = "nb_absl_span",
    hdrs = ["nb_absl_span.h"],
    compatible_with = [],
    copts = ["-fexceptions"],
    features = ["-use_header_modules"],
    visibility = internal_visibility([":friends"]),
    deps = [
        "@com_google_absl//absl/types:span",
        "@nanobind",
    ],
)

cc_library(
    name = "nb_absl_flat_hash_map",
    hdrs = ["nb_absl_flat_hash_map.h"],
    compatible_with = [],
    copts = ["-fexceptions"],
    features = ["-use_header_modules"],
    visibility = internal_visibility([":friends"]),
    deps = [
        "@com_google_absl//absl/container:flat_hash_map",
        "@nanobind",
    ],
)

cc_library(
    name = "nb_absl_flat_hash_set",
    hdrs = ["nb_absl_flat_hash_set.h"],
    compatible_with = [],
    copts = ["-fexceptions"],
    features = ["-use_header_modules"],
    visibility = internal_visibility([":friends"]),
    deps = [
        "@com_google_absl//absl/container:flat_hash_set",
        "@nanobind",
    ],
)

cc_library(
    name = "nb_status",
    hdrs = ["nb_status.h"],
    compatible_with = [],
    copts = ["-fexceptions"],
    features = ["-use_header_modules"],
    visibility = internal_visibility([":friends"]),
    deps = [
        "@com_google_absl//absl/status",
        "@nanobind",
    ],
)

cc_library(
    name = "aggregate_profile",
    srcs = ["aggregate_profile.cc"],
    hdrs = ["aggregate_profile.h"],
    deps = [
        ":xplane_to_profile_instructions",
        "//xla/backends/profiler/gpu:gpu_kernel_launch_proto_cc",
        "//xla/backends/profiler/gpu:kernel_details_parser",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/types:span",
        "@com_google_protobuf//:any_cc_proto",
        "@tsl//tsl/profiler/protobuf:profiled_instructions_proto_cc",
    ],
)

xla_cc_test(
    name = "aggregate_profile_test",
    srcs = ["aggregate_profile_test.cc"],
    deps = [
        ":aggregate_profile",
        "//xla/backends/profiler/gpu:gpu_kernel_launch_proto_cc",
        "//xla/tsl/platform:test",
        "//xla/tsl/platform:test_main",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_protobuf//:wrappers_cc_proto",
        "@tsl//tsl/profiler/protobuf:profiled_instructions_proto_cc",
        "@tsl//tsl/profiler/protobuf:profiled_instructions_proto_cc_impl",
    ],
)

py_test(
    name = "xla_compiler_test",
    srcs = ["xla_compiler_test.py"],
    main = "xla_compiler_test.py",
    strict_deps = True,
    tags = ["no_oss"],
    type_checking = False,
    deps = [
        ":xla_extension",
        "//third_party/py/numpy",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ] + xla_py_test_deps(),
)

cc_library(
    name = "version",
    hdrs = ["version.h"],
    compatible_with = [],
    visibility = internal_visibility([":friends"]),
)

tsl_pybind_extension(
    name = "xla_transform",
    srcs = ["xla_transform_py.cc"],
    deps = [
        "//xla/service:xla_transform",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@nanobind",
    ],
)

py_test(
    name = "xla_transform_test",
    srcs = ["xla_transform_test.py"],
    tags = ["no_oss"],
    type_checking = False,
    deps = [
        ":xla_extension",
        ":xla_transform",
        "//third_party/py/numpy",  # buildcleaner: keep (needed at runtime by the extension module)
        "@absl_py//absl/testing:absltest",
    ] + xla_py_test_deps(),
)

py_test(
    name = "xla_hlo_test",
    srcs = ["xla_hlo_test.py"],
    main = "xla_hlo_test.py",
    strict_deps = True,
    tags = ["no_oss"],
    type_checking = False,
    deps = [
        ":_hlo",
        ":xla_client",
        "@absl_py//absl/logging",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ] + if_google([
        "//xla/service:hlo_pb2",
    ]) + xla_py_test_deps(),
)
