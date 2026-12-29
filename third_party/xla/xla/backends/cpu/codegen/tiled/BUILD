load("@xla//third_party/rules_python/python:py_test.bzl", "py_test")
load("//xla:xla.default.bzl", "xla_cc_test")
load("//xla/tsl/platform:rules_cc.bzl", "cc_library")

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    licenses = ["notice"],
)

py_test(
    name = "tiled_kernel_test",
    srcs = ["tiled_kernel_test.py"],
    main = "tiled_kernel_test.py",
    strict_deps = True,
    tags = [
        "no_oss",
    ],
    type_checking = False,
    deps = [
        "//third_party/py/numpy",
        "//xla/backends/cpu/testlib",
        "//xla/codegen/testlib",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

cc_library(
    name = "tiled_fusion_support",
    srcs = ["tiled_fusion_support.cc"],
    hdrs = ["tiled_fusion_support.h"],
    visibility = [
        "//xla/backends/cpu/codegen:__pkg__",
        "//xla/backends/cpu/codegen/tiled/tools:__pkg__",
        "//xla/backends/cpu/hlo/analysis/cost_model:__pkg__",
        "//xla/backends/cpu/transforms:__pkg__",
    ],
    deps = [
        "//xla:shape_util",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla/hlo/ir:hlo",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/types:span",
    ],
)

xla_cc_test(
    name = "tiled_fusion_support_test",
    srcs = ["tiled_fusion_support_test.cc"],
    deps = [
        ":tiled_fusion_support",
        "//xla:xla_data_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "tiled_fusion_emitter",
    srcs = ["tiled_fusion_emitter.cc"],
    hdrs = ["tiled_fusion_emitter.h"],
    visibility = [
        "//xla/backends/cpu/codegen:__pkg__",
        "//xla/backends/cpu/codegen/tiled/tools:__pkg__",
    ],
    deps = [
        ":tiled_fusion_support",
        "//xla:shape_util",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/backends/cpu:target_machine_options",
        "//xla/backends/cpu/codegen:kernel_api_ir_builder",
        "//xla/codegen:kernel_definition",
        "//xla/codegen:kernel_spec",
        "//xla/codegen:mlir_kernel_source",
        "//xla/codegen/emitters:kernel_api_builder",
        "//xla/codegen/emitters:symbolic_expr_context_mlir",
        "//xla/codegen/emitters/ir:xla",
        "//xla/codegen/xtile:block_level_parameters",
        "//xla/codegen/xtile:tiling_from_block_parameters",
        "//xla/codegen/xtile/codegen:fusion_emitter",
        "//xla/hlo/analysis:symbolic_map",
        "//xla/hlo/analysis/indexing:symbolic_map",
        "//xla/hlo/analysis/tiling:tile",
        "//xla/hlo/analysis/tiling:tiled_hlo",
        "//xla/hlo/analysis/tiling:tiling_util",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/utils:hlo_traversal",
        "//xla/runtime:work_dimensions",
        "//xla/service:buffer_assignment",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:IR",
    ],
)

xla_cc_test(
    name = "tiled_fusion_emitter_test",
    srcs = ["tiled_fusion_emitter_test.cc"],
    deps = [
        ":tiled_fusion_emitter",
        "//xla:xla_proto_cc",
        "//xla/backends/cpu/codegen:device_spec",
        "//xla/backends/cpu/codegen:fusion_compiler",
        "//xla/backends/cpu/codegen:fusion_emitter",
        "//xla/codegen:kernel_definition",
        "//xla/codegen:mlir_kernel_source",
        "//xla/codegen/emitters:symbolic_expr_context_mlir",
        "//xla/hlo/analysis:alias_info",
        "//xla/hlo/analysis:hlo_ordering",
        "//xla/hlo/analysis/indexing:symbolic_map",
        "//xla/hlo/analysis/tiling:tile",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/hlo/utils:hlo_traversal",
        "//xla/service:buffer_assignment",
        "//xla/service:buffer_value",
        "//xla/service:logical_buffer",
        "//xla/service/cpu:cpu_executable",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
        "@llvm-project//mlir:IR",
    ],
)
