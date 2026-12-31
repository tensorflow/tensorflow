load("@rules_cc//cc:defs.bzl", "cc_library")
load("//xla/tests:build_defs.bzl", "xla_test")

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = ["//visibility:public"],
    licenses = ["notice"],
)

_CPU_TARGET_COMPATIBLE_WITH = [
    "@platforms//cpu:x86_64",
]

_CPU_TAGS = [
    "no_oss",
    "nomsan",
    "not_run:arm",
]

cc_library(
    name = "cpu_aot_test_lib",
    testonly = True,
    srcs = ["cpu_aot_test_lib.cc"],
    hdrs = ["cpu_aot_test_lib.h"],
    visibility = ["//visibility:private"],
    deps = [
        "//xla/backends/cpu:target_machine_options",
        "//xla/pjrt:pjrt_client",
        "//xla/pjrt/plugin/xla_cpu:cpu_client_options",
        "//xla/pjrt/plugin/xla_cpu:cpu_topology",
        "//xla/pjrt/plugin/xla_cpu:cpu_topology_description",
        "//xla/pjrt/plugin/xla_cpu:xla_cpu_pjrt_client",
        "//xla/tests:aot_interception_pjrt_client",
        "//xla/tests/aot_compatibility:test_lib",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

xla_test(
    name = "elementwise_aot_test",
    srcs = ["elementwise_aot_test.cc"],
    backends = ["cpu"],
    data = glob(["executables/elementwise_aot_test_cpu/**/*.pbtxt"]),
    tags = _CPU_TAGS,
    target_compatible_with = _CPU_TARGET_COMPATIBLE_WITH,
    deps = [
        ":cpu_aot_test_lib",
        "//xla:error_spec",
        "//xla:literal",
        "//xla/service:hlo_module_config",
        "//xla/tests:literal_test_util",
        "//xla/tests:xla_internal_test_main",
        "//xla/tests/aot_compatibility:test_lib",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

xla_test(
    name = "fft_aot_test",
    srcs = ["fft_aot_test.cc"],
    backends = ["cpu"],
    data = glob(["executables/fft_aot_test_cpu/**/*.pbtxt"]),
    tags = _CPU_TAGS,
    target_compatible_with = _CPU_TARGET_COMPATIBLE_WITH,
    deps = [
        ":cpu_aot_test_lib",
        "//xla:error_spec",
        "//xla:literal",
        "//xla:literal_util",
        "//xla:types",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/tests:literal_test_util",
        "//xla/tests:xla_internal_test_main",
        "//xla/tests/aot_compatibility:test_lib",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/strings:string_view",
    ],
)

xla_test(
    name = "rng_get_and_update_state_aot_test",
    srcs = ["rng_get_and_update_state_aot_test.cc"],
    backends = ["cpu"],
    data = glob(["executables/rng_get_and_update_state_aot_test_cpu/**/*.pbtxt"]),
    tags = _CPU_TAGS,
    target_compatible_with = _CPU_TARGET_COMPATIBLE_WITH,
    deps = [
        ":cpu_aot_test_lib",
        "//xla:literal",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/tests:xla_internal_test_main",
        "//xla/tests/aot_compatibility:test_lib",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/numeric:int128",
        "@com_google_absl//absl/strings:string_view",
    ],
)

xla_test(
    name = "rng_seed_aot_test",
    srcs = ["rng_seed_aot_test.cc"],
    backends = ["cpu"],
    data = glob(["executables/rng_seed_aot_test_cpu/**/*.pbtxt"]),
    tags = _CPU_TAGS,
    target_compatible_with = _CPU_TARGET_COMPATIBLE_WITH,
    deps = [
        ":cpu_aot_test_lib",
        "//xla:literal",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/tests:xla_internal_test_main",
        "//xla/tests/aot_compatibility:test_lib",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/strings:string_view",
    ],
)

xla_test(
    name = "topk_aot_test",
    srcs = ["topk_aot_test.cc"],
    backends = ["cpu"],
    data = glob(["executables/topk_aot_test_cpu/**/*.pbtxt"]),
    tags = _CPU_TAGS,
    target_compatible_with = _CPU_TARGET_COMPATIBLE_WITH,
    deps = [
        ":cpu_aot_test_lib",
        "//xla:literal",
        "//xla:literal_util",
        "//xla/hlo/testlib:verified_hlo_module",
        "//xla/tests:literal_test_util",
        "//xla/tests:xla_internal_test_main",
        "//xla/tests/aot_compatibility:test_lib",
        "//xla/tsl/platform:test",
        "@com_google_absl//absl/strings:string_view",
    ],
)
