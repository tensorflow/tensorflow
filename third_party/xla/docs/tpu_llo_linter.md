# XLA:TPU LLO Linter

## Summary

The **XLA:TPU LLO Linter** is a compile-time analysis tool for TensorCore
Low-Level Optimizer (LLO) programs. It inspects the final generated LLO
instructions during XLA compilation to detect synchronization hazards, memory
data races, uninitialized or out-of-scope memory reads, and out-of-bounds memory
accesses without adding device runtime overhead or modifying the emitted TPU
binary.

The linter includes two categories of checks:

*   **Static control-flow analysis:** Inspect basic blocks and the control-flow
    graph directly without simulating instruction execution (e.g.,
    `scoped_buffer_protection` for Megacore barrier verification).
*   **Simulation-based stepping analyses:** Steps through the LLO instruction
    stream on the host to track registers, memory spaces (SMEM, VMEM, HBM,
    SFLAG), and active DMA queues (used by `dma_race`, `scoped_alloc_boundary`,
    `smem_poison_use`, `vmem_poison_use`, and `bounds_check`).

You can run a workload with the LLO linter enabled by passing
`--xla_tpu_enable_llo_linter=true` along with the desired analysis flags via
`LIBTPU_INIT_ARGS` (and setting `TPU_STDERR_LOG_LEVEL=0` so `libtpu` prints
`[LLO_LINT]` messages to `stderr`):

```sh
export TPU_STDERR_LOG_LEVEL=0
export LIBTPU_INIT_ARGS="
  --xla_tpu_enable_llo_linter=true
  --xla_tpu_enable_llo_race_analysis=true
  --xla_tpu_enable_llo_bounds_check_analysis=true
  --xla_tpu_llo_linter_analyze_tpu_custom_calls=true
  --xla_tpu_llo_linter_fail_fast=false"
```

By default, `--xla_tpu_llo_linter_fail_fast=true` and stepping analyses abort on
the first detected error .

Set `--xla_tpu_llo_linter_fail_fast=false` to enable **silent/collected
reporting mode**, where all detected errors and warnings are logged to `stderr`
with `[LLO_LINT]` prefixes and compilation continues (unless
`--xla_tpu_llo_linter_crash_on_error=true` is also set).

## Enable the linter and select targets

The linter is controlled by a primary switch, two group flags, and a
fine-grained target filter:

*   `--xla_tpu_enable_llo_linter` `[default: false]`: Primary switch. Must be
    `true` for any linter pass to run. When enabled by itself on a Megacore TPU,
    only `scoped_buffer_protection` runs by default.
*   `--xla_tpu_enable_llo_race_analysis` `[default: false]`: Enables the
    stepping race-analysis group (`dma_race`, `scoped_alloc_boundary`, and
    `smem_poison_use`). Does **not** enable `vmem_poison_use` unless explicitly
    requested via `--xla_tpu_llo_linter_targets`.
*   `--xla_tpu_enable_llo_bounds_check_analysis` `[default: false]`: Enables the
    stepping `bounds_check` target.
*   `--xla_tpu_llo_linter_targets="<rules>"` `[default: unset / auto (or "")]`:
    Turns individual linter targets on or off using `;`-separated `+`/`-`
    case-insensitive regex rules (or `*`), evaluated in order from left to
    right.
    *   **auto or "" (default):** Uses the default target selection determined
        by the group flags above (and any target not matched by a rule also
        keeps its default state).
    *   ** `* (+* / -*)` **: Wildcard matching **all** targets (not just the
        defaults). `+` is optional, so `*` enables every target regardless of
        the group flags, and `-*` disables all unmatched targets.

| Target name                | Category                             | Default when `--xla_tpu_enable_llo_linter=true`                  | How to enable                                                                                           |
| :------------------------- | :----------------------------------- | :--------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------ |
| `scoped_buffer_protection` | Static CFG pass<br />(Megacore only) | **ON** (on Megacore targets)                                     | On by default; disable via<br />`--xla_tpu_llo_linter_targets=-scoped_buffer_protection`                |
| `dma_race`                 | Stepping                             | **ON** if<br />`--xla_tpu_enable_llo_race_analysis=true`         | `--xla_tpu_enable_llo_race_analysis=true` or<br />`--xla_tpu_llo_linter_targets=+dma_race`              |
| `scoped_alloc_boundary`    | Stepping                             | **ON** if<br />`--xla_tpu_enable_llo_race_analysis=true`         | `--xla_tpu_enable_llo_race_analysis=true` or<br />`--xla_tpu_llo_linter_targets=+scoped_alloc_boundary` |
| `smem_poison_use`          | Stepping                             | **ON** if<br />`--xla_tpu_enable_llo_race_analysis=true`         | `--xla_tpu_enable_llo_race_analysis=true` or<br />`--xla_tpu_llo_linter_targets=+smem_poison_use`       |
| `vmem_poison_use`          | Stepping                             | **OFF**                                                          | `--xla_tpu_llo_linter_targets=+vmem_poison_use`                                                         |
| `bounds_check`             | Stepping                             | **ON** if<br />`--xla_tpu_enable_llo_bounds_check_analysis=true` | `--xla_tpu_enable_llo_bounds_check_analysis=true` or<br />`--xla_tpu_llo_linter_targets=+bounds_check`  |

**Target rule examples (`--xla_tpu_llo_linter_targets`):**

*   Enable every linter target (including `vmem_poison_use` and `bounds_check`,
    overriding group flags): `--xla_tpu_llo_linter_targets="*"`
*   Keep the default target selection (determined by the group flags):
    `--xla_tpu_llo_linter_targets=auto` (or "")
*   Enable standard race analysis plus `vmem_poison_use`:
    `--xla_tpu_enable_llo_race_analysis=true`
    `--xla_tpu_llo_linter_targets="+vmem_poison_use"`
*   Run **only** `dma_race` (disabling all other targets, including
    `scoped_buffer_protection`): `--xla_tpu_llo_linter_targets="+dma_race;-*"`
*   Run race analysis without SMEM poison checking:
    `--xla_tpu_enable_llo_race_analysis=true`
    `--xla_tpu_llo_linter_targets="-smem_poison_use"`

## What the linter checks and controlling flags

*   **Megacore Scoped Buffer Protection (`scoped_buffer_protection`):** Static
    control-flow analysis on Megacore TPUs (`TC0`/`TC1`). Verifies that when one
    core issues a chip-local DMA targeting a remote scoped allocation, a
    Megacore barrier separates the DMA from any out-of-scope allocations in the
    same memory space on the sibling core so reclaimed buffers cannot be
    overwritten.
*   **DMA Race and Sync-Flag Analysis (`dma_race`):** Tracks in-flight DMAs and
    synchronization flags (`SFLAG`) during stepping to detect overlapping memory
    accesses (DMA vs. DMA and scalar load/store vs. active SMEM DMA) and
    sync-flag lifecycle bugs (unwaited DMAs left on a sync flag at scope/module
    exit, clearing a sync flag without waiting, waiting on an inactive flag, or
    mismatched wait byte counts).
    *   `--xla_tpu_llo_race_analysis_check_vld_vst` `[default: false]`: Also
        checks vector loads (`vld`) and stores (`vst`) against in-flight VMEM
        DMA buffers (off by default to save compile time).
    *   `--xla_tpu_llo_race_analysis_hlo_debug_filter="<filter>"` and
        `--xla_tpu_llo_race_analysis_sflag_debug_filter=<uint32>` (which
        requires the former to be set to the matching HLO): Enable verbose
        `LOG(INFO)` tracing of DMA and sync-flag state transitions for matching
        HLOs or a specific sync-flag offset.
*   **Scoped Allocation Boundary Analysis (`scoped_alloc_boundary`):** Tracks
    active scoped allocations in SMEM, VMEM, and SFLAG as the stepper enters and
    exits LLO regions, and verifies that no non-strided DMA source or
    destination buffer partially straddles the start or end boundary of an
    active scoped allocation.
*   **SMEM and VMEM Poison / Uninitialized Use Analysis (`smem_poison_use`,
    `vmem_poison_use`):** Tracks initialization state across SMEM/scalar
    registers (`smem_poison_use`) and VMEM/vector registers (`vmem_poison_use`).
    Memory starts as uninitialized (except hardware descriptors and module
    inputs) and scoped allocations are marked poisoned when their defining LLO
    region exits. Loading uninitialized or poisoned memory taints the
    destination register, and an error is reported when a tainted register is
    consumed by a compute, addressing, branch, DMA, or store instruction.
*   **Compile-Time Bounds Check Analysis (`bounds_check`):** Tracks the
    underlying allocation for address-producing scalar registers across pointer
    arithmetic and verifies that every scalar load/store (`sld`/`sst`), vector
    load/store (`vld`/`vst`), and DMA source/destination transfer range falls
    within `[0, size_in_bytes)` of its target allocation.

## Error reporting modes and deciphering output

### 1. Fail-fast vs. silent/collected reporting

Two flags control how the linter reports findings and whether compilation
aborts:

*   `--xla_tpu_llo_linter_fail_fast` `[default: true]`:
    *   When `true`, the stepping pass aborts immediately upon encountering the
        first error and returns a compilation failure (`INTERNAL: RET_CHECK
        failure ... [LLO_LINT] <target> :: <error_key>: @(<module>:<hlo>)
        <details>`).
    *   When `false`, the stepper logs the error and continues stepping the rest
        of the module to collect all findings.
*   `--xla_tpu_llo_linter_crash_on_error` `[default: false]`:
    *   When `false` (and `fail_fast=false`), findings are logged to `stderr`
        with `[LLO_LINT]` prefixes and compilation succeeds so the TPU program
        can continue running.
    *   When `true`, compilation fails with an `INTERNAL` status after the
        module analysis finishes if any `[LLO_LINT] ERROR` was recorded
        (including errors from `scoped_buffer_protection`).

### 2. Deciphering `[LLO_LINT]` log output

When running with `TPU_STDERR_LOG_LEVEL=0` and
`--xla_tpu_llo_linter_fail_fast=false`, the linter prints structured
`[LLO_LINT]` lines to `stderr`.

Informational lines use `[LLO_LINT] <location_tag> :: <message>` (without an
embedded severity label) for enabled targets, pass lists, stepping progress, and
final counts. Each finding line (`ERROR` or `WARNING`) has the format:

```
[LLO_LINT] <SEVERITY> :: <target> :: <location_tag> :: <error_key>  :: <details> (x<count>)
```

*   **`<SEVERITY>`:**
    *   `ERROR`: A confirmed invariant violation (race, unwaited sync flag,
        poison use, out-of-bounds access, or unprotected Megacore scoped
        buffer).
    *   `WARNING`: A diagnostic condition where static state was lost or a limit
        was reached (e.g., `Failed to infer address`,
        `Exceeded loop iteration limit`, `Conditional shalt executed`,
        `Spilled value has unknown roots`).
*   **`<target>`:** The target that produced the finding (`dma_race`,
    `scoped_alloc_boundary`, `smem_poison_use`, `vmem_poison_use`,
    `bounds_check`, `scoped_buffer_protection`, or `core` for shared stepper
    warnings).
*   **`<location_tag>`:**
    *   For stepping targets (`dma_race`,
    `scoped_alloc_boundary`, `smem_poison_use`, `vmem_poison_use`,
    `bounds_check`, and `core` warnings): the enclosing LLO region's HLO
    instruction name (`custom-call.1`, `fusion.3`, etc.), or
    `<no-hlo-instruction>` when no HLO instruction is associated with the
    region.
    *   For non stepping targets(`scoped_buffer_protection`, module-level
        `core` findings, and info lines): `<hlo_name> (<N> dedups total)` or
        `tlp`
*   **`(x<count>)` deduplication and caps:** In collected mode
    (`--xla_tpu_llo_linter_fail_fast=false`), if the same instruction triggers
    the exact same error across multiple loop iterations, the linter
    deduplicates it into a single log line with `(x<count>)` at the end. To
    prevent log flooding, the linter prints at most **5 unique findings** per
    `(target, error_key)` pair (and at most **1 warning** per warning key) per
    module.

## Controlling execution time and false positives

Stepping analyses simulate instruction execution across basic blocks and loops
on the host CPU, so compilation time scales with the number of executed steps
(loop trip counts) and the instruction classes tracked by active targets
(`vmem_poison_use` steps all vector compute ops; `bounds_check` and
`--xla_tpu_llo_race_analysis_check_vld_vst=true` step all `vld`/`vst` ops;
default `dma_race`, `scoped_alloc_boundary`, and `smem_poison_use` step only
scalar and sync-flag ops). When values or branch predicates depend on runtime
inputs, the stepper skips checks rather than guessing to avoid false positives.

**Use the following flags to bound compilation time and filter noisy findings:**

*   `--xla_tpu_llo_linter_loop_iteration_limit=<int64>` `[default: unlimited]`:
    Caps simulated iterations per loop execution (e.g., `4` or `8`). Once
    reached, the stepper merges loop-modified state as unknown
    (`{erased-by-merge}`), exits the loop, and logs
    `WARNING :: core :: Exceeded loop iteration limit`.
*   `--xla_tpu_llo_linter_step_limit=<int64>` `[default: 10000000000 (1e10)]`:
    Caps total executed steps per module before stopping cleanly
    (`...reached executed step count limit of <N>, stopping`).
*   `--xla_tpu_llo_linter_targets="<rules>"`: Disables specific analysis targets
    that produce noisy false positives on a workload or add unnecessary stepping
    overhead (for example, `--xla_tpu_llo_linter_targets="-smem_poison_use"` or
    `"-scoped_buffer_protection"`, or running only a single check via
    `"+dma_race;-*"`).
*   `--xla_tpu_llo_linter_analyze_tpu_custom_calls=<bool>` `[default: false]`:
    Controls whether findings inside `tpu_custom_call` kernels (Pallas/Mosaic)
    are reported.
*   `--xla_tpu_llo_linter_hlo_filter="<filter>"` `[default: all HLOs]`:
    `;`-separated `+`/`-` regex rules restricting which HLOs report findings—for
    example, `"-custom-call.12;*"` to suppress a noisy kernel, or
    `"+fusion.25;-*"` to check only a single HLO.
*   `--xla_tpu_llo_linter_provisional_execution_depth=<int64>` `[default: 0]`:
    When a conditional branch (`if`/`while`) predicate cannot be statically
    resolved, the stepper enters *provisional execution* to traverse the body
    and merge modified state. By default (`0`), error reporting and state
    mutations are suppressed inside provisional execution to avoid false
    positives on untaken paths; increase to `1` or `2` only to inspect inside
    data-dependent branches.
