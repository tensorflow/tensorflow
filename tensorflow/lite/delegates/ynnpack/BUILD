load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("//tensorflow:tensorflow.default.bzl", "get_compatible_with_portable")
load("//tensorflow/lite:build_def.bzl", "tflite_copts")

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:LICENSE"],
    default_visibility = ["//visibility:public"],
    licenses = ["notice"],
)

cc_library(
    name = "ynnpack_delegate",
    srcs = [
        "attention.cc",
        "attention.h",
        "copy.cc",
        "copy.h",
        "dot.cc",
        "dot.h",
        "elementwise.cc",
        "elementwise.h",
        "gated_delta.cc",
        "gated_delta.h",
        "moe.cc",
        "moe.h",
        "pooling.cc",
        "pooling.h",
        "reduction.cc",
        "reduction.h",
        "softmax.cc",
        "softmax.h",
        "utils.cc",
        "utils.h",
        "ynnpack_delegate.cc",
    ],
    hdrs = ["ynnpack_delegate.h"],
    compatible_with = get_compatible_with_portable(),
    copts = tflite_copts(),
    linkstatic = True,
    deps = [
        "//tensorflow/lite:builtin_ops",
        "//tensorflow/lite:minimal_logging",
        "//tensorflow/lite/core:subgraph",
        "//tensorflow/lite/core/c:common",
        "//tensorflow/lite/kernels:kernel_util",
        "//tensorflow/lite/types:half",
        "@XNNPACK//ynnpack",
        "@XNNPACK//ynnpack/composites",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/types:span",
        "@flatbuffers//:runtime_cc",
        "@slinky//slinky/base:thread_pool",
        "@slinky//slinky/base:thread_pool_impl",
    ],
)

cc_library(
    name = "attention_model",
    testonly = True,
    srcs = ["attention_model.cc"],
    hdrs = ["attention_model.h"],
    copts = tflite_copts(),
    deps = [
        ":ynnpack_delegate",
        "//tensorflow/lite/c:c_api_types",
        "//tensorflow/lite/c:common",
        "//tensorflow/lite/kernels:test_util",
        "//tensorflow/lite/schema:schema_fbs",
        "@flatbuffers//:runtime_cc",
    ],
)

cc_binary(
    name = "attention_bench",
    testonly = True,
    srcs = ["attention_bench.cc"],
    copts = tflite_copts(),
    deps = [
        ":attention_model",
        ":ynnpack_delegate",
        "//tensorflow/lite/c:common",
        "@com_google_benchmark//:benchmark_main",
    ],
)

cc_test(
    name = "attention_test",
    srcs = ["attention_test.cc"],
    copts = tflite_copts(),
    deps = [
        ":attention_model",
        ":ynnpack_delegate",
        "//tensorflow/lite/c:common",
        "//tensorflow/lite/kernels:test_util",
        "//tensorflow/lite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers//:runtime_cc",
    ],
)

cc_library(
    name = "gated_delta_model",
    testonly = True,
    srcs = ["gated_delta_model.cc"],
    hdrs = ["gated_delta_model.h"],
    copts = tflite_copts(),
    deps = [
        ":ynnpack_delegate",
        "//tensorflow/lite:framework",
        "//tensorflow/lite/c:c_api_types",
        "//tensorflow/lite/c:common",
        "//tensorflow/lite/kernels:test_util",
        "//tensorflow/lite/schema:schema_fbs",
        "//tensorflow/lite/types:half",
        "@eigen_archive//:eigen3",
        "@flatbuffers//:runtime_cc",
    ],
)

cc_binary(
    name = "gated_delta_bench",
    testonly = True,
    srcs = ["gated_delta_bench.cc"],
    copts = tflite_copts(),
    deps = [
        ":gated_delta_model",
        "//tensorflow/lite/c:c_api_types",
        "//tensorflow/lite/c:common",
        "//tensorflow/lite/schema:schema_fbs",
        "@com_google_benchmark//:benchmark_main",
        "@eigen_archive//:eigen3",
    ],
)

cc_test(
    name = "gated_delta_test",
    srcs = ["gated_delta_test.cc"],
    copts = tflite_copts(),
    deps = [
        ":gated_delta_model",
        "//tensorflow/lite/c:c_api_types",
        "//tensorflow/lite/c:common",
        "//tensorflow/lite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers//:runtime_cc",
    ],
)

cc_test(
    name = "elementwise_test",
    srcs = ["elementwise_test.cc"],
    copts = tflite_copts(),
    deps = [
        ":ynnpack_delegate",
        "//tensorflow/compiler/mlir/lite/schema:schema_conversion_utils",
        "//tensorflow/lite:framework",
        "//tensorflow/lite:schema_fbs_version",
        "//tensorflow/lite/core:framework",
        "//tensorflow/lite/core/c:common",
        "//tensorflow/lite/core/kernels:builtin_ops",
        "//tensorflow/lite/schema:schema_fbs",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers//:runtime_cc",
    ],
)

cc_test(
    name = "moe_test",
    srcs = ["moe_test.cc"],
    copts = tflite_copts(),
    deps = [
        ":ynnpack_delegate",
        "//tensorflow/lite:builtin_ops",
        "//tensorflow/lite:framework",
        "//tensorflow/lite/c:c_api_types",
        "//tensorflow/lite/c:common",
        "//tensorflow/lite/core/api:op_resolver",
        "//tensorflow/lite/kernels:kernel_util",
        "//tensorflow/lite/kernels:test_util",
        "//tensorflow/lite/schema:schema_fbs",
        "//tensorflow/lite/types:half",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_googletest//:gtest_main",
        "@eigen_archive//:eigen3",
        "@flatbuffers//:runtime_cc",
    ],
)

cc_binary(
    name = "moe_bench",
    testonly = True,
    srcs = ["moe_bench.cc"],
    copts = tflite_copts(),
    deps = [
        ":ynnpack_delegate",
        "//tensorflow/lite:framework",
        "//tensorflow/lite/c:c_api_types",
        "//tensorflow/lite/c:common",
        "//tensorflow/lite/kernels:test_util",
        "//tensorflow/lite/schema:schema_fbs",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_benchmark//:benchmark_main",
        "@flatbuffers//:runtime_cc",
    ],
)
