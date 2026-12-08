"""Pinned CuTeDSL runtime artifact published with CUTLASS releases."""

load("//third_party:repo.bzl", "tf_mirror_urls")
load(
    "//third_party/gpus:nvidia_common_rules.bzl",
    "get_cuda_version",
    "get_env_var",
)

CUTLASS_CUTEDSL_RUNTIME_VERSION = "4.8.1"

# Non-CUDA builds can still analyze the test-only FFI target. CUDA 12 is the
# oldest artifact in this release and is used only when CUDA is not configured.
_DEFAULT_CUDA_MAJOR = "12"

_ARTIFACTS = {
    "aarch64-cuda12": "b3842ad7fc6ad5cad494ba877c54e5040ea2e0767a111892c13672fde9ad72b5",
    "aarch64-cuda13": "f49a346f32deda4612f2f0c328f0e0cd14663060a335c2e34ec3bc3633d1f9cf",
    "x86_64-cuda12": "348e2cf3faa9c1337bb320c7e46a0d913ea2d5ffe6b41cd8c67f1db467f17f06",
    "x86_64-cuda13": "29d63cc94c4888f773190a75f4dbcd12b8624fb87560437b989c1fe95dea485b",
}

_HOST_ARCHITECTURES = {
    "aarch64": "aarch64",
    "amd64": "x86_64",
    "x86_64": "x86_64",
}

_TARGET_ARCHITECTURES = {
    "linux-aarch64": "aarch64",
    "linux-sbsa": "aarch64",
    "linux-x86_64": "x86_64",
}

def _architecture(repository_ctx):
    target = get_env_var(repository_ctx, "CUDA_REDIST_TARGET_PLATFORM")
    if target:
        if target not in _TARGET_ARCHITECTURES:
            fail("Unsupported CUDA_REDIST_TARGET_PLATFORM: {}".format(target))
        return _TARGET_ARCHITECTURES[target]

    host = repository_ctx.os.arch
    if host not in _HOST_ARCHITECTURES:
        fail("Unsupported host architecture: {}".format(host))
    return _HOST_ARCHITECTURES[host]

def _cutlass_cutedsl_runtime_impl(repository_ctx):
    build_file = repository_ctx.path(repository_ctx.attr.build_file)
    architecture = _architecture(repository_ctx)
    cuda_version = get_cuda_version(repository_ctx)
    cuda_major = (
        cuda_version.split(".")[0] if cuda_version else _DEFAULT_CUDA_MAJOR
    )
    artifact = "{}-cuda{}".format(architecture, cuda_major)
    if artifact not in _ARTIFACTS:
        fail(
            "Unsupported CuTeDSL runtime platform {}; supported platforms: {}".format(
                artifact,
                sorted(_ARTIFACTS.keys()),
            ),
        )

    archive = "cutlass-install-{}-cu{}-{}.tar.gz".format(
        architecture,
        cuda_major,
        CUTLASS_CUTEDSL_RUNTIME_VERSION,
    )
    repository_ctx.download_and_extract(
        url = tf_mirror_urls(
            "https://github.com/NVIDIA/cutlass/releases/download/v{}/{}".format(
                CUTLASS_CUTEDSL_RUNTIME_VERSION,
                archive,
            ),
        ),
        sha256 = _ARTIFACTS[artifact],
        stripPrefix = "{}/cu{}".format(architecture, cuda_major),
    )
    repository_ctx.symlink(build_file, "BUILD.bazel")

_cutlass_cutedsl_runtime = repository_rule(
    implementation = _cutlass_cutedsl_runtime_impl,
    attrs = {
        "build_file": attr.label(allow_single_file = True, mandatory = True),
    },
    environ = [
        "CUDA_REDIST_TARGET_PLATFORM",
        "HERMETIC_CUDA_VERSION",
        "TF_CUDA_VERSION",
    ],
)

def repo():
    _cutlass_cutedsl_runtime(
        name = "cutlass_cutedsl_runtime",
        build_file = "//third_party/cutlass_cutedsl_runtime:cutlass_cutedsl_runtime.BUILD",
    )
