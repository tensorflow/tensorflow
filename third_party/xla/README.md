# XLA

TEST only

XLA (Accelerated Linear Algebra) is an open-source machine learning (ML)
compiler for GPUs, CPUs, and ML accelerators.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/openxla_dark.svg">
  <img alt="OpenXLA Ecosystem" src="docs/images/openxla.svg">
</picture>

The XLA compiler takes models from popular ML frameworks such as PyTorch,
TensorFlow, and JAX, and optimizes them for high-performance execution across
different hardware platforms including GPUs, CPUs, and ML accelerators.

[openxla.org](https://openxla.org/) is the project's website.

## Get started

If you want to use XLA to compile your ML project, refer to the corresponding
documentation for your ML framework:

* [PyTorch](https://pytorch.org/xla)
* [TensorFlow](https://www.tensorflow.org/xla)
* [JAX](https://jax.readthedocs.io/en/latest/notebooks/quickstart.html)

If you're not contributing code to the XLA compiler, you don't need to clone and
build this repo. Everything here is intended for XLA contributors who want to
develop the compiler and XLA integrators who want to debug or add support for ML
frontends and hardware backends.

## Contribute

If you'd like to contribute to XLA, review
[How to Contribute](docs/contributing.md) and then see the
[developer guide](docs/developer_guide.md).

## Contacts

*   For questions, contact the maintainers - maintainers at openxla.org

## Resources

*   [Community Resources](https://github.com/openxla/community)

## Code of Conduct

While under TensorFlow governance, all community spaces for SIG OpenXLA are
subject to the
[TensorFlow Code of Conduct](https://github.com/tensorflow/tensorflow/blob/master/CODE_OF_CONDUCT.md).

## CI Checks

Status of GitHub Actions checks evaluated on pull requests and internal
submissions. Any GitHub Actions check not listed below (such as nightly,
postsubmit, multi-device, ASAN, or formatting checks) is non-blocking for
submission.

<!-- BEGIN_CI_STATUS_TABLE -->
| Check | Status |
| --- | --- |
| `XLA Linux ARM64 CPU` | Blocking |
| `XLA Linux X86 GPU ONEAPI` | Non-blocking |
| `XLA Linux x86 AMD Instinct GPU` | Non-blocking |
| `XLA Linux x86 CPU` | Blocking |
| `XLA Linux x86 CPU WORKSPACE` | Blocking |
| `XLA Linux x86 GPU Hermetic ROCm` | Blocking |
| `XLA Linux x86 GPU T4` | Blocking |
| `XLA Windows x86 CPU` | Blocking |
| `JAX Linux x86 AMD Instinct GPU` | Non-blocking |
| `JAX Linux x86 CPU Bzlmod` | Blocking |
| `JAX Linux x86 GPU T4` | Blocking |
| `JAX Windows x86 CPU` | Blocking |
| `GitHub Actions Security Analysis` | Blocking |
| `actionlint` | Blocking |
| `bazel-query` | Blocking |
| `bazel-tags` | Blocking |
| `buildifier-lint` | Blocking |
| `clang-tidy-cuda` | Non-blocking |
| `dwyu` | Non-blocking |
| `license-check` | Non-blocking |
| `no-cuda-only-targets-in-rocm-build` | Blocking |
| `no-gpu-targets-in-cpu-build` | Blocking |
| `no-rocm-only-targets-in-cuda-build` | Blocking |
<!-- END_CI_STATUS_TABLE -->
