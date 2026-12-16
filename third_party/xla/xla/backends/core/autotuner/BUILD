load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("//xla/tsl:tsl.bzl", "if_google")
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
    tags = if_google(["avoid_dep"]),
    deps = ["//xla/core/autotuner:codegen_backend"],
)

cc_library(
    name = "hlo_extractor",
    hdrs = ["hlo_extractor.h"],
    tags = if_google(["avoid_dep"]),
    deps = ["//xla/core/autotuner:hlo_extractor"],
)

cc_library(
    name = "codegen_orchestrator",
    hdrs = ["codegen_orchestrator.h"],
    tags = if_google(["avoid_dep"]),
    deps = ["//xla/core/autotuner:codegen_orchestrator"],
)

cc_library(
    name = "autotuner",
    hdrs = ["autotuner.h"],
    tags = if_google(["avoid_dep"]),
    deps = ["//xla/core/autotuner"],
)

cc_library(
    name = "config_assigner",
    hdrs = ["config_assigner.h"],
    tags = if_google(["avoid_dep"]),
    deps = ["//xla/core/autotuner:config_assigner"],
)

cc_library(
    name = "profiler",
    hdrs = ["profiler.h"],
    tags = if_google(["avoid_dep"]),
    deps = ["//xla/core/autotuner:profiler"],
)

cc_library(
    name = "autotuner_cache_interface",
    hdrs = ["autotuner_cache_interface.h"],
    tags = if_google(["avoid_dep"]),
    deps = ["//xla/core/autotuner:autotuner_cache_interface"],
)

tf_proto_library(
    name = "backends_proto",
    srcs = ["backends.proto"],
    tags = if_google(["avoid_dep"]),
    visibility = ["//visibility:public"],
    exports = ["//xla/core/autotuner:backends_proto"],
    deps = ["//xla/core/autotuner:backends_proto"],
)

tf_proto_library(
    name = "backend_config_proto",
    srcs = ["backend_config.proto"],
    tags = if_google(["avoid_dep"]),
    visibility = ["//visibility:public"],
    exports = ["//xla/core/autotuner:backend_config_proto"],
    deps = ["//xla/core/autotuner:backend_config_proto"],
)

tf_proto_library(
    name = "autotuning_proto",
    srcs = ["autotuning.proto"],
    tags = if_google(["avoid_dep"]),
    exports = ["//xla/core/autotuner:autotuning_proto"],
    deps = ["//xla/core/autotuner:autotuning_proto"],
)
