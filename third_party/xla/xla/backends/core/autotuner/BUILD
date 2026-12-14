load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("//xla:xla.default.bzl", "xla_cc_test")
load("//xla/tsl/platform:build_config.bzl", "tf_proto_library")

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = [":friends"],
    licenses = ["notice"],
)

package_group(
    name = "friends",
    includes = [
        "//xla:friends",
    ],
)

cc_library(
    name = "codegen_backend",
    hdrs = ["codegen_backend.h"],
    deps = [
        ":backend_config_proto_cc",
        ":backends_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/service:executable",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "fake_codegen_backend",
    testonly = 1,
    hdrs = ["fake_codegen_backend.h"],
    deps = [
        ":backend_config_proto_cc",
        ":backends_proto_cc",
        ":codegen_backend",
        "//xla/hlo/ir:hlo",
        "//xla/service:executable",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "mock_codegen_backend",
    testonly = 1,
    hdrs = ["mock_codegen_backend.h"],
    deps = [
        ":backend_config_proto_cc",
        ":backends_proto_cc",
        ":codegen_backend",
        "//xla:autotuning_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/service:executable",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/hash",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_for_library",
    ],
)

cc_library(
    name = "autotune_fingerprint",
    srcs = ["autotune_fingerprint.cc"],
    hdrs = ["autotune_fingerprint.h"],
    deps = [
        "//xla:xla_proto_cc",
        "//xla/hlo/ir:hlo",
        "@com_google_absl//absl/strings",
        "@com_google_protobuf//:protobuf",
        "@tsl//tsl/platform:fingerprint",
    ],
)

xla_cc_test(
    name = "autotune_fingerprint_test",
    srcs = ["autotune_fingerprint_test.cc"],
    deps = [
        ":autotune_fingerprint",
        "//xla:xla_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/tsl/platform:test",
        "@com_google_googletest//:gtest_main",
        "@tsl//tsl/platform:fingerprint",
    ],
)

cc_library(
    name = "hlo_extractor",
    srcs = ["hlo_extractor.cc"],
    hdrs = ["hlo_extractor.h"],
    deps = [
        ":autotune_fingerprint",
        "//xla/hlo/ir:hlo",
        "//xla/tsl/util:sorted_range",
        "@com_google_absl//absl/container:flat_hash_map",
        "@tsl//tsl/platform:fingerprint",
    ],
)

xla_cc_test(
    name = "hlo_extractor_test",
    srcs = ["hlo_extractor_test.cc"],
    deps = [
        ":hlo_extractor",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "codegen_orchestrator",
    srcs = ["codegen_orchestrator.cc"],
    hdrs = ["codegen_orchestrator.h"],
    deps = [
        ":backends_proto_cc",
        ":codegen_backend",
        "//xla:autotune_cache_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/service:executable",
        "//xla/stream_executor:kernel_stats",
        "//xla/tsl/concurrency:executor",
        "//xla/tsl/concurrency:future",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:errors",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@tsl//tsl/platform:protobuf",
    ],
)

xla_cc_test(
    name = "codegen_orchestrator_test",
    srcs = ["codegen_orchestrator_test.cc"],
    deps = [
        ":backends_proto_cc",
        ":codegen_backend",
        ":codegen_orchestrator",
        ":mock_codegen_backend",
        "//xla:literal_util",
        "//xla/backends/gpu/runtime:gpu_executable",
        "//xla/backends/gpu/runtime:thunk",
        "//xla/backends/gpu/runtime:thunk_executor",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/service:executable",
        "//xla/service:hlo_proto_cc",
        "//xla/service/gpu:backend_configs_cc",
        "//xla/stream_executor:kernel_stats",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_googletest//:gtest_main",
        "@tsl//tsl/platform:path",
    ],
)

cc_library(
    name = "autotuner",
    srcs = ["autotuner.cc"],
    hdrs = ["autotuner.h"],
    deps = [
        ":autotune_fingerprint",
        ":autotuner_cache_interface",
        ":autotuning_proto_cc",
        ":backends_proto_cc",
        ":codegen_orchestrator",
        ":config_runner",
        ":config_selector",
        ":hlo_extractor",
        ":profiler",
        "//xla:autotune_results_proto_cc",
        "//xla:autotuning_proto_cc",
        "//xla:status_macros",
        "//xla/hlo/ir:hlo",
        "//xla/tsl/concurrency:future",
        "//xla/tsl/platform:env",
        "//xla/tsl/util:sorted_range",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/log:vlog_is_on",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@com_google_protobuf//:protobuf",
        "@tsl//tsl/platform:protobuf",
    ],
)

cc_library(
    name = "config_assigner",
    srcs = ["config_assigner.cc"],
    hdrs = ["config_assigner.h"],
    deps = [
        ":autotune_fingerprint",
        ":autotuner",
        ":autotuner_cache_interface",
        ":backends_proto_cc",
        ":codegen_backend",
        ":codegen_orchestrator",
        ":hlo_extractor",
        "//xla:autotune_cache_proto_cc",
        "//xla:autotuning_proto_cc",
        "//xla:status_macros",
        "//xla/backends/gpu/core/autotuner:autotuner_status_key",
        "//xla/hlo/ir:hlo",
        "//xla/pjrt/distributed:key_value_store_interface",
        "//xla/service:dump",
        "//xla/tools:hlo_decomposer_lib",
        "//xla/tsl/concurrency:executor",
        "//xla/tsl/concurrency:future",
        "//xla/tsl/lib/math:math_util",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:errors",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/log:vlog_is_on",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@tsl//tsl/platform:fingerprint",
        "@tsl//tsl/platform:protobuf",
    ],
)

xla_cc_test(
    name = "config_assigner_test",
    srcs = ["config_assigner_test.cc"],
    deps = [
        ":autotune_fingerprint",
        ":autotuner",
        ":autotuner_cache_interface",
        ":backends_proto_cc",
        ":codegen_backend",
        ":codegen_orchestrator",
        ":config_assigner",
        ":mock_codegen_backend",
        ":profiler",
        "//xla:literal_util",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/pjrt/distributed:key_value_store_interface",
        "//xla/service:executable",
        "//xla/service:hlo_proto_cc",
        "//xla/service:shaped_buffer",
        "//xla/service/gpu:backend_configs_cc",
        "//xla/stream_executor:device_description",
        "//xla/tsl/distributed_runtime:call_options",
        "//xla/tsl/distributed_runtime/coordination:coordination_service_agent",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:test",
        "//xla/tsl/testing:temporary_directory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@tsl//tsl/platform:path",
    ],
)

xla_cc_test(
    name = "autotuner_test",
    srcs = ["autotuner_test.cc"],
    deps = [
        ":autotuner",
        ":autotuner_cache_interface",
        ":autotuning_proto_cc",
        ":backends_proto_cc",
        ":codegen_backend",
        ":codegen_orchestrator",
        ":mock_codegen_backend",
        ":profiler",
        "//xla:autotune_results_proto_cc",
        "//xla:autotuning_proto_cc",
        "//xla:shape_util",
        "//xla:xla_data_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/service:executable",
        "//xla/service:hlo_module_executable",
        "//xla/service:shaped_buffer",
        "//xla/stream_executor:device_description",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:test",
        "//xla/tsl/testing:temporary_directory",
        "//xla/tsl/util/proto:parse_text_proto",
        "//xla/tsl/util/proto:proto_matchers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@com_google_protobuf//:protobuf",
        "@tsl//tsl/platform:path",
        "@tsl//tsl/platform:protobuf",
    ],
)

cc_library(
    name = "profiler",
    hdrs = ["profiler.h"],
    deps = [
        "//xla/service:executable",
        "//xla/service:shaped_buffer",
        "//xla/tsl/platform:statusor",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/time",
    ],
)

# TODO(b/444398084): Rename to autotuner_cache.h as it is no longer just an interface.
cc_library(
    name = "autotuner_cache_interface",
    srcs = ["autotuner_cache_interface.cc"],
    hdrs = ["autotuner_cache_interface.h"],
    deps = [
        ":backend_config_proto_cc",
        ":backends_proto_cc",
        ":codegen_backend",
        "//xla/hlo/ir:hlo",
        "//xla/stream_executor:device_description",
        "//xla/tsl/util:sorted_range",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@tsl//tsl/platform:fingerprint",
    ],
)

cc_library(
    name = "autotune_cache_store",
    hdrs = ["autotune_cache_store.h"],
    deps = [
        ":autotuner_cache_interface",
        "//xla:autotune_cache_proto_cc",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
    ],
)

xla_cc_test(
    name = "directory_store_test",
    srcs = ["directory_store_test.cc"],
    deps = [
        ":autotuner_cache_interface",
        ":backends_proto_cc",
        ":directory_store",
        "//xla:autotune_cache_proto_cc",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:test",
        "//xla/tsl/testing:temporary_directory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_googletest//:gtest_main",
        "@tsl//tsl/platform:path",
    ],
)

cc_library(
    name = "tiered_cache",
    srcs = ["tiered_cache.cc"],
    hdrs = ["tiered_cache.h"],
    deps = [
        ":autotune_cache_store",
        ":autotune_fingerprint",
        ":autotuner_cache_interface",
        "//xla:autotune_cache_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/service:hlo_module_config",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@tsl//tsl/platform:protobuf",
    ],
)

cc_library(
    name = "in_memory_store",
    srcs = ["in_memory_store.cc"],
    hdrs = ["in_memory_store.h"],
    deps = [
        ":autotune_cache_store",
        "//xla:autotune_cache_proto_cc",
        "//xla/tsl/platform:env",
        "//xla/tsl/util:sorted_range",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@tsl//tsl/platform:protobuf",
    ],
)

xla_cc_test(
    name = "in_memory_store_test",
    srcs = ["in_memory_store_test.cc"],
    deps = [
        ":backends_proto_cc",
        ":in_memory_store",
        "//xla:autotune_cache_proto_cc",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "directory_store",
    srcs = ["directory_store.cc"],
    hdrs = ["directory_store.h"],
    deps = [
        ":autotune_cache_store",
        ":autotuner_cache_interface",
        "//xla:autotune_cache_proto_cc",
        "//xla/tsl/lib/io:buffered_inputstream",
        "//xla/tsl/lib/io:random_inputstream",
        "//xla/tsl/platform:env",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@tsl//tsl/platform:path",
    ],
)

xla_cc_test(
    name = "tiered_cache_test",
    srcs = ["tiered_cache_test.cc"],
    deps = [
        ":autotune_cache_store",
        ":autotuner_cache_interface",
        ":backends_proto_cc",
        ":codegen_backend",
        ":directory_store",
        ":fake_codegen_backend",
        ":in_memory_store",
        ":tiered_cache",
        "//xla:autotune_cache_proto_cc",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:test",
        "//xla/tsl/testing:temporary_directory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest_main",
        "@tsl//tsl/platform:path",
    ],
)

cc_library(
    name = "config_runner",
    srcs = ["config_runner.cc"],
    hdrs = ["config_runner.h"],
    deps = [
        ":autotuning_proto_cc",
        ":backends_proto_cc",
        ":codegen_backend",
        ":codegen_orchestrator",
        ":profiler",
        "//xla:autotune_cache_proto_cc",
        "//xla:autotune_results_proto_cc",
        "//xla:autotuning_proto_cc",
        "//xla:util",
        "//xla/hlo/ir:hlo",
        "//xla/service:executable",
        "//xla/service:shaped_buffer",
        "//xla/tsl/util/proto:proto_utils",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@com_google_protobuf//:any_cc_proto",
    ],
)

xla_cc_test(
    name = "config_runner_test",
    srcs = ["config_runner_test.cc"],
    deps = [
        ":autotuning_proto_cc",
        ":backends_proto_cc",
        ":config_runner",
        ":mock_codegen_backend",
        ":profiler",
        "//xla:autotuning_proto_cc",
        "//xla:shape_util",
        "//xla/hlo/ir:hlo",
        "//xla/service:executable",
        "//xla/service:hlo_module_executable",
        "//xla/service:service_executable_run_options",
        "//xla/service:shaped_buffer",
        "//xla/tsl/platform:env",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "config_selector",
    srcs = ["config_selector.cc"],
    hdrs = ["config_selector.h"],
    deps = [
        ":backends_proto_cc",
        ":config_runner",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
    ],
)

xla_cc_test(
    name = "config_selector_test",
    srcs = ["config_selector_test.cc"],
    deps = [
        ":backends_proto_cc",
        ":codegen_backend",
        ":config_runner",
        ":config_selector",
        ":mock_codegen_backend",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_main",
    ],
)

tf_proto_library(
    name = "backends_proto",
    srcs = ["backends.proto"],
    visibility = ["//visibility:public"],
)

tf_proto_library(
    name = "backend_config_proto",
    srcs = ["backend_config.proto"],
    visibility = ["//visibility:public"],
    deps = [
        "//xla:autotuning_proto",
        "//xla/backends/cpu:ynn_fusion_options_proto",
        "//xla/codegen/xtile:xtile_config_proto",
        "//xla/service/cpu:backend_config_proto",
        "//xla/service/gpu:backend_configs",
        "//xla/tsl/protobuf:dnn_proto",
    ],
)

tf_proto_library(
    name = "autotuning_proto",
    srcs = ["autotuning.proto"],
    deps = [
        "//xla:autotune_cache_proto",
        "@com_google_protobuf//:duration_proto",
    ],
)

xla_cc_test(
    name = "triton_version_test",
    srcs = ["triton_version_test.cc"],
    data = [
        "//third_party/triton:workspace",
    ],
    env = {
        "WORKSPACE_BZL_PATH": "$(rootpath //third_party/triton:workspace)",
    },
    deps = [
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
        "@triton//:triton_version",
    ],
)

xla_cc_test(
    name = "autotune_cache_test",
    srcs = ["autotune_cache_test.cc"],
    deps = [
        ":autotuner_cache_interface",
        ":backends_proto_cc",
        ":codegen_backend",
        ":fake_codegen_backend",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:device_description_proto_cc",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)
