# Debugging data non-determinism

<!-- disableFinding(LINK_RELATIVE_G3DOC) -->

This set of documentation describes debugging techniques when your *TPU programs
do not work as expected*. This can include program non-determinism in outputs or
observable intermediate results, unexpected NaNs/Inf, wrong outputs, and more.

The localization and debugging workflow involves amending XLA code and rerunning
the reproducer with a new recompiled binary, similar to
[on-device debugging workflow](../tpu_on_device_debugging/overview.md).

**XLA SDC checker (XSC)**, the main tool described in these guides, is a set of
XLA instrumentations (flags) designed to help detect some cases of silent data
corruptions (SDC) on a TPU. It can detect non-deterministic corrupt outcomes of
the execution (of the same instructions on the same data), which makes it a
useful debugging tool. It can also detect NaN/Inf values in the results.

## Common symptoms & localization approach

For large-scale TPU program debugging the localization is usually the most
complicated part, involving different techniques depending on the category of
symptoms observed, most common ones are:

*   **Data non-determinism observed**

    *   Any of the observed program outputs (e.g. loss) are non-deterministic,
        i.e. diverge across several runs on the same inputs
    *   XSC reported non-determinism
    *   Next steps:
        *   Use the
            [XLA Silent Data Corruption Checker (XSC) with HLO re-run and extra debugging flags](./xsc_debug_nondeterminism.md)
        *   Use the [ICI SDC test](./ici_sdc_test.md) to check if an ICI link is
            corrupting data or causing slowness.
        *   Enable the [LLO linter](../tpu_llo_linter.md) to analyze TensorCore
            LLO instructions during compilation.

*   **NaN/Inf observed**

    *   Unexpected NaNs or Infinities are observed in program output or in
        internal state/computation result
    *   Next steps:
        *   Use the
            [XLA Silent Data Corruption Checker (XSC) for NaN/Inf Tracing](./xsc_debug_nans.md)
        *   Enable the [LLO linter](../tpu_llo_linter.md) to analyze TensorCore
            LLO instructions during compilation.
