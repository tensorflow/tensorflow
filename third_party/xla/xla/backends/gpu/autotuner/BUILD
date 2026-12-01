load("//xla/tsl:tsl.bzl", "if_google")

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = [
        "//xla/backends/gpu:__pkg__",
        "//xla/backends/gpu/hlo/transforms:__subpackages__",
        "//xla/service/gpu:__subpackages__",
    ],
    licenses = ["notice"],
)

alias(
    name = "autotuner_main",
    actual = "//xla/backends/gpu/core/autotuner:autotuner_main",
    tags = if_google(["avoid_dep"]),
)
