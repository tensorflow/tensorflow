# Forwarding targets for libraries moved to //xla/backends/gpu/hlo/analysis/cost_model.
#
# TODO: Remove once all external users have migrated to
# //xla/backends/gpu/hlo/analysis/cost_model.

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load(
    "//xla/tsl:tsl.bzl",
    "if_google",
    "internal_visibility",
)
load("//xla/tsl:tsl.default.bzl", "get_compatible_with_portable")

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

cc_library(
    name = "fusion_analysis_cache",
    hdrs = ["fusion_analysis_cache.h"],
    tags = if_google(["avoid_dep"]),
    deps = ["//xla/backends/gpu/hlo/analysis/cost_model:fusion_analysis_cache"],
)

cc_library(
    name = "gpu_dot_fusion_cost_model",
    hdrs = ["gpu_dot_fusion_cost_model.h"],
    tags = if_google(["avoid_dep"]),
    deps = ["//xla/backends/gpu/hlo/analysis/cost_model:gpu_dot_fusion_cost_model"],
)

cc_library(
    name = "gpu_hlo_cost_analysis",
    hdrs = ["gpu_hlo_cost_analysis.h"],
    compatible_with = get_compatible_with_portable(),
    tags = if_google(["avoid_dep"]),
    deps = ["//xla/backends/gpu/hlo/analysis/cost_model:gpu_hlo_cost_analysis"],
)

cc_library(
    name = "gpu_indexing_performance_model",
    hdrs = ["gpu_indexing_performance_model.h"],
    tags = if_google(["avoid_dep"]),
    deps = ["//xla/backends/gpu/hlo/analysis/cost_model:gpu_indexing_performance_model"],
)

cc_library(
    name = "gpu_performance_model",
    hdrs = ["gpu_performance_model.h"],
    tags = if_google(["avoid_dep"]),
    deps = ["//xla/backends/gpu/hlo/analysis/cost_model:gpu_performance_model"],
)

cc_library(
    name = "gpu_performance_model_base",
    hdrs = ["gpu_performance_model_base.h"],
    tags = if_google(["avoid_dep"]),
    deps = ["//xla/backends/gpu/hlo/analysis/cost_model:gpu_performance_model_base"],
)

alias(
    name = "hlo_op_profile_proto_cc_impl",
    actual = "//xla/backends/gpu/hlo/analysis/cost_model:hlo_op_profile_proto_cc_impl",
)

cc_library(
    name = "hlo_op_profiles",
    hdrs = ["hlo_op_profiles.h"],
    compatible_with = get_compatible_with_portable(),
    tags = if_google(["avoid_dep"]),
    deps = ["//xla/backends/gpu/hlo/analysis/cost_model:hlo_op_profiles"],
)
