# Copyright 2026 The OpenXLA Authors. All Rights Reserved.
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

"""Build macro that compile a Mhlo or StableHlo file into a Aot Result


To use from your BUILD file, add the following line to load the macro:

load("//xla/service:xla_compile.bzl", "xla_aot_compile_cpu", "xla_aot_compile_gpu")

Then call the macro like this:

xla_aot_compile(
    name = "test_aot_result",
    module = ":test_module_file",
)

"""

load("//xla:xla.default.bzl", "xla_compile_msan_flags", "xla_compile_target_cpu")
load("//xla/backends/gpu/target_config:target_config_map.bzl", gpu_target_config_map = "target_config_map")
load("//xla/tsl/platform/default:cuda_build_defs.bzl", "if_cuda_newer_than")

visibility("public")

xla_compile_tool = "//xla/service:xla_compile"

_MIN_CUDA_VERSION = {
    # SM107a requires PTX 9.4, available starting with CUDA 13.4.
    "vr_nvl72": "13_4",
}

def target_llvm_triple():
    """Returns the target LLVM triple to be used for compiling the target."""

    # For triples of other targets, see:
    # http://llvm.org/docs/doxygen/html/Triple_8h_source.html
    return select({
        "//xla/tsl:android_arm": "armv7-none-android",
        "//xla/tsl:ios": "arm64-none-ios",
        "//xla/tsl:ios_x86_64": "x86_64-apple-ios",
        "//xla/tsl:linux_ppc64le": "ppc64le-ibm-linux-gnu",
        "//xla/tsl:linux_aarch64": "aarch64-none-linux-gnu",
        "//xla/tsl:macos_x86_64": "x86_64-none-darwin",
        "//xla/tsl:macos_arm64": "aarch64-none-darwin",
        "//xla/tsl:windows": "x86_64-none-windows",
        "//xla/tsl:linux_s390x": "systemz-none-linux-gnu",
        "//xla/tsl:arm_any": "aarch64-none-linux-gnu",
        "//conditions:default": "x86_64-pc-linux",
    })

def xla_aot_compile_cpu(
        name,
        module,
        target_cpu = xla_compile_target_cpu(),
        target_features = "",
        target_triple = target_llvm_triple(),
        xla_flags = "",
        tags = None,
        target_compatible_with = None):
    """Runs xla_compile to compile an MHLO or StableHLO module into an AotCompilationResult for CPU

    Args:
        name: The name of the build rule.
        module: The MHLO or StableHLO file to compile.
        target_cpu: The cpu name to compile for.
        target_triple: The target triple to compile for.
        target_features: The target features to compile for.
        xla_flags: Additional XLA_FLAGS to set during compilation.
        tags: Optional tags for the underlying genrule.
        target_compatible_with: Optional platform constraints for the underlying genrule.
    """

    # Run xla_compile to generate the file containing an AotCompilationResult.
    srcs = [module]

    cmd = ("$(location " + xla_compile_tool + ")" +
           " --module_file=$(location " + module + ")" +
           " --output_file=$(location " + name + ")" +
           " --platform=cpu" +
           " --target_cpu=" + target_cpu +
           " --target_triple=" + target_triple +
           " --target_features=" + target_features +
           xla_compile_msan_flags())
    if xla_flags:
        cmd = "XLA_FLAGS=\"" + xla_flags + "\" " + cmd

    native.genrule(
        name = ("gen_" + name),
        srcs = srcs,
        outs = [name],
        cmd = cmd,
        tags = tags,
        target_compatible_with = target_compatible_with,
        tools = [xla_compile_tool],
    )

    return

def xla_aot_compile_gpu(
        name,
        module,
        gpu_targets = None,
        autotune_results = None,
        xla_flags = "",
        gpu_target_config = None):
    """Runs xla_compile to compile an MHLO, StableHLO or HLO module into an AotCompilationResult for GPU

    Args:
        name: The name of the build rule.
        module: The MHLO or StableHLO file to compile.
        gpu_targets: The list of gpu targets.
        autotune_results: Optional AOT AutotuneResults or AutotuneCache file.
        xla_flags: Additional XLA_FLAGS to set during compilation.
        gpu_target_config: Optional serialized GpuTargetConfigProto file (mutually exclusive with gpu_targets).
    """
    if bool(gpu_targets) == bool(gpu_target_config):
        fail("Exactly one of gpu_targets or gpu_target_config must be specified.")

    targets = (
        [("", gpu_target_config)] if gpu_target_config else [
            (target, gpu_target_config_map[target])
            for target in gpu_targets
        ]
    )

    res = []
    for target, target_config in targets:
        # Run xla_compile to generate the file containing an AotCompilationResult.
        compiled_binary = (name + "_" + target) if target else name
        cmd = (
            "$(location " + xla_compile_tool + ")" +
            " --module_file=$(location " + module + ")" +
            " --output_file=$(location " + compiled_binary + ")" +
            " --platform=gpu" +
            " --gpu_target_config=$(execpath " + target_config + ")"
        )
        srcs = [module, target_config]
        flags = []
        if autotune_results:
            srcs.append(autotune_results)
            flags.append("--xla_load_autotune_cache_from=$(location " + autotune_results + ")")
        if xla_flags:
            flags.append(xla_flags)
        if flags:
            cmd = "XLA_FLAGS=\"" + " ".join(flags) + "\" " + cmd
        cmd = (
            "if ! err=`" + cmd + " 2>&1`; then " +
            "echo \"$$err\" >&2; " +
            "if echo \"$$err\" | grep -q \"Deviceless cuDNN compilation requires cuDNN >=\"; then " +
            "touch $(location " + compiled_binary + "); " +
            "else exit 1; fi; fi"
        )
        native.genrule(
            name = "gen_" + compiled_binary,
            srcs = srcs,
            outs = [compiled_binary],
            cmd = cmd,
            tags = ["manual"] if target in _MIN_CUDA_VERSION else [],
            tools = [xla_compile_tool],
            # copybara:comment_begin(oss-only)
            target_compatible_with = select({
                "@local_config_cuda//:is_cuda_enabled": [],
                "//conditions:default": ["@platforms//:incompatible"],
            }),
            # copybara:comment_end
        )
        if target in _MIN_CUDA_VERSION:
            res = res + if_cuda_newer_than(_MIN_CUDA_VERSION[target], [compiled_binary])
        else:
            res = res + [compiled_binary]
    if gpu_targets:
        native.filegroup(
            name = name,
            data = res,
        )

def xla_aot_compile_gpu_runtime_autotuning(
        name,
        module,
        gpu_target_config):
    """Runs xla_compile to compile an MHLO or StableHLO module into an AotCompilationResult for GPU

    Args:
        name: The name of the build rule.
        module: The MHLO or StableHLO file to compile.
        gpu_target_config: The serialized GpuTargetConfigProto
    """

    # Run xla_compile to generate the file containing an AotCompilationResult.
    native.genrule(
        name = ("gen_" + name),
        srcs = [module, gpu_target_config],
        outs = [name],
        cmd = (
            "$(location " + xla_compile_tool + ")" +
            " --module_file=$(location " + module + ")" +
            " --output_file=$(location " + name + ")" +
            " --platform=gpu" +
            " --gpu_target_config=$(location " + gpu_target_config + ")"
        ),
        tools = [xla_compile_tool],
        # copybara:comment_begin(oss-only)
        target_compatible_with = select({
            "@local_config_cuda//:is_cuda_enabled": [],
            "//conditions:default": ["@platforms//:incompatible"],
        }),
        # copybara:comment_end
    )

def xla_aot_compile_gpu_for_platform(
        name,
        module,
        target_platform_version):
    """Runs xla_compile to compile an MHLO or StableHLO module into an AotCompilationResult for GPU.

    Args:
        name: The name of the build rule.
        module: The MHLO or StableHLO file to compile.
        target_platform_version: The name of the target platform version to compile for.
    """

    # Run xla_compile to generate the file containing an AotCompilationResult.
    native.genrule(
        name = ("gen_" + name),
        srcs = [module],
        outs = [name],
        cmd = (
            "$(location " + xla_compile_tool + ")" +
            " --module_file=$(location " + module + ")" +
            " --output_file=$(location " + name + ")" +
            " --platform=gpu" +
            " --target_platform_version=" + target_platform_version
        ),
        tools = [xla_compile_tool],
        # copybara:comment_begin(oss-only)
        target_compatible_with = select({
            "@local_config_cuda//:is_cuda_enabled": [],
            "//conditions:default": ["@platforms//:incompatible"],
        }),
        # copybara:comment_end
    )
