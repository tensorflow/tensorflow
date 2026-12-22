<!-- disableFinding(LINK_RELATIVE_G3DOC) -->

# TPU Debugging Overview

This section includes a collection of guides and reference docs for debugging
TPU programs. Both JAX and TPU-SDK provide an extensive set of debugging tools
and techniques, and choosing the right one is a technical decision itself.

Debugging can be divided into several levels, where each group offers
diagnostics for a specific topic or area.

## JAX

When starting debugging your JAX model, JAX offers a high-level and intuitive
API and flags for logging and troubleshooting your model. If you are just
starting, consider it as your first choice for any investigation, before jumping
directly to a more complex tooling:

*   [JAX’s official debugging docs
    page](https://docs.jax.dev/en/latest/debugging.html)

## HLO debugging

For TPU, the JAX program is lowered to HLO, which can be extensively inspected
for errors. HLO dumps provide an insight into generated modules:

*   [Dump HLO & LLO computations](../hlo_dumps.md)

## Domain-specific debugging

For a range of domain-specific errors, check out the following documentation on
some common cases:

-   [01 - Megascale Error Handling & Hangs](../megascale/debugging_workflow.md)
-   [02 - Megascale Stragglers](../megascale/debugging_workflow.md#debugging-stragglers-in-megascale)
-   [03 - Megascale Performance](../megascale/debugging_workflow.md#performance)
-   [04 - OOM + HBM OOM (Error code 1000)](../oom_debugging.md)
-   [05 - TPU Program On-device Debugging](../tpu_on_device_debugging/overview.md)
-   [06 - Reporting JAX/XLA Compile-time Crashes on TPU](../jax_compile_crash.md)
-   07 - Pallas/Mosaic Kernel Debugging (coming soon)
-   [08 - Data Non-determinism](../tpu_data_non_determinism/overview.md)
-   09 - Numerics-related Errors (coming soon)
-   10 - SparseCore Debugging Tools
    -   [SparseCore Mismatch Detector](../sparsecore_mismatch_detector.md)
    -   [XLA Flags: SparseCore](../sparsecore_flags.md)
-   [11 - HLO & LLO Dumps](../hlo_dumps.md)
