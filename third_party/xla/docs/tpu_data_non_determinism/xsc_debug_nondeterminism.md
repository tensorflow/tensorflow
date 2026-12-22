# Debugging non-determinism with XSC

XLA SDC Checker (XSC) is based on detecting cases of non-determinism and
originally intended to be used for detecting bad hardware (this topic is not
covered in this document). Since XSC can detect non-determinism, it can also
detect non-determinism which results from bugs in XLA itself (both HLOs and
kernels). It reports them as SDC events that need to be analyzed to localize the
cause of non-determinism.

## Two approaches to investigate non-determinism

There are two primary approaches to detect and localize non-determinism with
XSC, each with distinct trade-offs:

### Approach 1: In-line HLO Re-run (`--xla_tpu_sdc_check_repeat_count` > 0)

*   **How it works:** Each instrumented HLO executes multiple times back-to-back
    on-device, asserting output checksum equality immediately.
*   **Pros:** Self-contained on-device detection without offline log diffing;
    immediately identifies the culprit HLO upon mismatch; supports silent
    reporting mode to gather multiple events across a run.
*   **Cons:** Limited coverage of HLOs, i.e. cannot instrument asynchronous
    operations (e.g. async collective start/done) or operations with aliased
    buffers;

### Approach 2: Explicit Checksum Tracing (`--xla_tpu_sdc_check_repeat_count` = 0)

*   **How it works:** Operations execute once without rerun; checksums of input
    and/or output for specific HLOs are written to files.
*   **Pros:** Can instrument operations unsupported by HLO rerun, including
    async collective operations, etc.
*   **Cons:** Requires offline diffing of dumped trace files across chips or
    runs to identify the first divergence point; requires log recorder
    infrastructure (`--xla_tpu_enable_log_recorder=true`).

## SDC Events analysis: Bad chips or XLA bugs

All detected non-determinism is reported as SDC events, and you need to
distinguish between the events indicating bad chips from those indicating
XLA/kernel bugs. The best way to do so is to collect statistics over many events
and reason about event locality:

*   If all collected events are identified at the same chip (or a small number
    of chips) and happen in various HLOs/kernels, it most probably indicates
    hardware issues.
*   If the events are distributed evenly across the chips in the slice, but
    mostly happen in the same/similar HLOs (e.g. the similar `AllReduce` HLOs,
    or similar kernels), then it may indicate some bug in those HLOs.

## In-line HLO rerun

### Basic configuration

Enable XSC with the following flag. By default, it instruments the most
non-trivial HLOs to run the HLO twice and check if the output checksum is the
same for both runs.

```
--xla_tpu_enable_sdc_checker=true
```

You can see the list of instrumented HLOs in the compilation logs, including the
reason of non-instrumenting, for example:

![With XSC enabled, logs include messages like "HLO is instrumented (HLO rerun, double-checksum, alternating-cores) :: pad_add_fusion" for each of the instrumented HLOs](./images/xsc_basic_config.png)

More configuration options:

*   [**Silent reporting**](#silent-reporting-of-sdc-events): It is recommended
    to use "silent reporting mode", where XSC does not crash the program but
    allows it to continue execution after reporting SDC event information to the
    log. Set the flag: `--xla_tpu_sdc_check_halt_on_detection=false`
*   [**Increase number of HLO repeats**](#controlling-the-number-of-hlo-repeats):
    It may be beneficial in some cases to increase the number of HLO reruns by
    setting N>1: `--xla_tpu_sdc_check_repeat_count=N`
*   [**Filtering instrumented HLOs**](#fine-level-hlo-filtering): Make debugging
    more focused on particular HLO kinds or particular set of HLOs. Set the
    flag: `--xla_tpu_sdc_checker_extra_filter=...`

If the basic configuration does not find *any* events:
[Compile your program without **deduplicated HLOs**](#working-with-deduplicated-hlos).

Depending on your program, also see:

*   [Disable HLO input/output **aliasing**](#checking-hlo-with-aliasing)
*   [Change the **checksum algorithm**](#change-checksum-algorithm)

### Silent reporting of SDC events

By default, your program will crash when an SDC event is detected.

With the following flag set, XSC will instrument code to NOT crash the TPU
program on SDC event detection, but **log SDC event data to the program log and
continue program execution**. This option allows collecting more than one SDC
instance during TPU program execution.

```sh
--xla_tpu_sdc_check_halt_on_detection=false # Default: true
```

**Example output:**

![XSC report with silent reporting enabled, an SDC event is logged for all-reduce.3 and following operations sum.3 and all-reduce.10 are logged without errors](./images/xsc_silent_reporting.png)

<a id="fine_level_hlo_filtering"></a>

### Fine-level HLO filtering

By default, all HLOs are included in instrumentation. Filtering for certain HLOs
can aid in localizing the problematic HLO or removing false positives. You can
filter HLO with the following flag:

```
--xla_tpu_sdc_checker_extra_filter=...
```

**Setting the flag:**

*   The value of a flag is a sequence of regexp-like clauses separated with `;`.
*   The rules are either allowlist rules (starting with `+`, optional) or
    denylist rules (starting with `-`).
*   Rules are case insensitive.
*   Rules are applied in the order they are specified in the string:
    *   `tlp` means TLP outside of any HLO
    *   `<regex>` specifies a rule for an HLO name, it will be applied as a full
        match of the HLO name, same as if it were `^<regex>$`.
    *   `*` means any HLO name including TLP

**Examples:**

*   `"*"` - all HLOs or TLP are allowed,
*   `""` - same as above,
*   `"-"` - the same as "-*",
*   `".*"` - HLOs are allowed but TLP is not considered,
*   `"all-reduce.*;-"` - only allows all-reduce HLOs,
*   `"-all-reduce.123;all-reduce.*;"` - all-reduces except for all-reduce.123.

### Controlling the number of HLO repeats

Enabled by default, this involves instrumenting some HLOs, such that the same
HLO is executed two or more times on the same inputs, and asserting that the
results from all runs are identical. The assertion is based on the checksum of
the output data.

You can increase the number of repeats with the following flag:

```sh
--xla_tpu_sdc_check_repeat_count=N # By default N=1
```

Increasing the number of re-runs may increase the chances of reproducing some
rare cases of non-determinism.

**NOTE:** When the flag is set to N>0, XSC cannot instrument asynchronous
operations since one cannot execute operation start or done twice.

### Working with deduplicated HLOs

When XLA knows that the result of compilation of some HLOs will be exactly the
same, it compiles them only once and reuses the code between all of them, a set
of equivalent HLOs is usually called deduplicated HLOs and only instrumented
once:

![XSC report showing deduplicated fusion operations](./images/xsc_deduplicated_hlos.png)

When an SDC Event is being reported it mentions all deduplicated HLOs since
there is no way of distinguishing them, but for understanding what exact HLO
actually produced the SDC event, it is usually useful to disambiguate them.
Passing the following flag helps to compile all HLOs without deduplication:

```sh
--xla_jf_hlo_deduplication_all_unique=true
```

This may result in significant increase in compilation time and program size in
some cases (with possibility of OOM). To mitigate that effect, it is recommended
to specify exact names of HLOs to not deduplicate based on the SDC events being
investigated:

```sh
--xla_jf_hlo_deduplication_all_unique_filter='fusion25.*'
```

### Checking HLO with aliasing

XSC does not copy inputs before rerun and assumes them to be unchecked, so it
cannot instrument HLOs with aliased input/output. You can use the following flag
to force HLOs specified by this filter to not have aliasing (unless HLO requires
it).

```sh
--xla_tpu_disable_aliasing_extra_filter=...
```

### Change checksum algorithm

XSC supports two checksum algorithms: 'xor' and a variation of 'siphash13'. The
default algorithm is a simple xor which proved to be most efficient with enough
precision for most of the cases.

"SipHash 1-3" may be enabled when it is known that xor checksum won't be good
for the particular data sets, or when there is a suspicion for that. To do so,
set the flag:

```sh
--xla_tpu_sdc_checker_checksum_algo='siphash13'
```

### SparseCore HLO rerun

Some of SparseCore programs, namely offloaded collectives, also support **HLO
rerun directly on SparseCore**. TensorCore instrumentation does NOT support
rerun of *-start or *-done of the offloaded collective, so rerunning the
operation on SparseCore is the only way to reproduce non-determinism.

SparseCore instrumentation is enabled with the following flag.

```
--xla_tpu_enable_sc_sdc_checker=true
```

**NOTE:** The XSC should still be enabled.

The number of reruns may be changed with the following flag. Not specifying this
flag results in XSC performing the same number of operations on SparseCore, as
it does on TensorCore.

```
--xla_tpu_enable_sc_sdc_checker_loop_iteration_count=N
```

### Instrumenting custom kernels

Sometimes kernels implementation does not comply with requirements of
determinism XSC assumes. For example, in case of ragged kernels, some part of
the output tensor is intentionally left uninitialized.

To address this problem XSC forces initialization of all kernel outputs with 0
value, which causes extra overhead and may hide some of the issues. Even with
zeroing output buffers, custom kernels' may still produce non deterministic
results for any reason the author of the kernel may have. Sometimes it is
beneficial to disable all kernel implementation:

```
--xla_tpu_sdc_checker_enable_tpu_custom_calls=false
```

If there are just a few kernels which should be disabled, more
[flexible HLO name filtering](#fine-level-hlo-filtering) can be used.

### Double-checksum

XSC has an option to compute each of the checksum twice in a row and see if it
has changed across the computations. This checksum can be enabled with:

```
--xla_tpu_sdc_checker_double_check_checksums='true'
```

An event detected here would mean that the buffers are corrupted at the moment
of checksumming. Such corruption may be a result of the HLO being executed or
any other HLO executed concurrently to it.

Usually this feature is combined with enabling checksumming of the HLO inputs:

```
--xla_tpu_sdc_check_inputs=true
```

And, disabling HLO rerun to allow the XSC to instrument more HLOs (i.e.
asynchronous operations which cannot be instrumented when N>0):

```sh
--xla_tpu_sdc_check_repeat_count=0
```

### Performance impact of the instrumentation

Rerunning HLOs and checksumming inputs and outputs comes at cost. Depending on
how many HLOs are instrumented and how big checksummed buffers are the
performance impact of the instrumentation may be significant.

With checksumming only outputs and only 1 HLO rerun, on an average model you can
expect performance overhead of 1.8-2.5x. For debugging, it is usually not a
problem unless extra execution time impacts reproducibility of the issue being
debugged.

## Explicit Checksum Tracing

Explicit Checksum Tracing is designed to overcome the limitations of HLO rerun.

To execute operations only once, set:

```bash
--xla_tpu_enable_sdc_checker=true
--xla_tpu_sdc_check_repeat_count=0
--xla_tpu_sdc_checker_explicit_checksum_tracing=true
--xla_tpu_sdc_checker_explicit_checksum_tracing_output=<dir>
```

As HLOs execute, the input and/or output checksums are written to an on-device
HBM buffer. Whenever the buffer fills up, or at program completion, the buffer
is flushed via the host LLO logger to produce structured, per-core trace files.
This approach allows instrumenting operations that cannot be re-run (such as
collective communications like AllReduce, AllGather, and asynchronous copies).

### Trace modes

Set with:

```bash
--xla_tpu_sdc_checker_checksum_trace_mode="<mode>"
```

*   collectives (default): records inputs to collective operations
*   collectives-with-outputs: records both input and output checksums for
    collective operations
*   all: records checksums for all instrumentable HLOs in the module.
*   internal-checksums: only records programmatic internal checksums emitted in
    custom Pallas kernels.

### Understanding trace output

The files are saved as `<core_location>_explicit_checksum_trace.txt` (e.g.,
`0x0x0_TC0_explicit_checksum_trace.txt`).

Example:

```
-rw-r----- 1 username primarygroup 83093571 Apr  9 01:22 0x0x0_TC0_explicit_checksum_trace.txt
-rw-r----- 1 username primarygroup 83093571 Apr  9 01:22 0x1x0_TC0_explicit_checksum_trace.txt
-rw-r----- 1 username primarygroup 83093571 Apr  9 01:22 0x2x0_TC0_explicit_checksum_trace.txt
-rw-r----- 1 username primarygroup 83093571 Apr  9 01:22 0x3x0_TC0_explicit_checksum_trace.txt
-rw-r----- 1 username primarygroup 83093571 Apr  9 01:22 0x4x0_TC0_explicit_checksum_trace.txt
-rw-r----- 1 username primarygroup 83093571 Apr  9 01:22 0x5x0_TC0_explicit_checksum_trace.txt
-rw-r----- 1 username primarygroup 83093571 Apr  9 01:22 0x6x0_TC0_explicit_checksum_trace.txt
-rw-r----- 1 username primarygroup 83093571 Apr  9 01:22 0x7x0_TC0_explicit_checksum_trace.txt
-rw-r----- 1 username primarygroup 83093571 Apr  9 01:22 1x0x0_TC0_explicit_checksum_trace.txt
-rw-r----- 1 username primarygroup 83093571 Apr  9 01:22 1x1x0_TC0_explicit_checksum_trace.txt
-rw-r----- 1 username primarygroup 83093571 Apr  9 01:22 1x2x0_TC0_explicit_checksum_trace.txt
-rw-r----- 1 username primarygroup 83093571 Apr  9 01:22 1x3x0_TC0_explicit_checksum_trace.txt
-rw-r----- 1 username primarygroup 83093571 Apr  9 01:22 1x4x0_TC0_explicit_checksum_trace.txt
```

Each record follows the format:

```
record: <index>, checksums: <optional input_checksum>/<output_checksum>, module: <module_name>, hlo: <hlo_name>
```

Example:

```
record: 0, checksums: 0xfffffc00/0x63800000, module: jit_f_with_all_reduce, hlo: param.1
record: 1, checksums: 0x884ea6fa/0x287a7565, module: jit_f_with_all_reduce, hlo: psum.7 (collective)
```

*   For entry parameters (such as `param.1`), the input checksum displays
    `0xfffffc00` (a dummy sentinel value indicating no input operand exists),
    while the second value (`0x63800000`) is the checksum of the output passed.
*   For collective operations (such as `psum.7`), the first checksum
    (`0x884ea6fa`) is the local input before communication, and the second
    checksum (`0x287a7565`) is the global reduced output across all
    participating chips.

### Analysis of the sequences

There are many ways to use this machinery depending on the debugging scenario.
The simplest case would be when one can just run the same program from HLO dumps
and specify different output directories for different runs. In this case the
contents of the two directories can be compared directly.

In case of debugging on a real model, the same directory may be used, but some
scripting is needed to understand what checksum sequences to compare.

### Caveats

The instrumentation must be used with caution, there are few things one might
bump into, and there will be more if we start using this machinery more

*   When we instrument all HLOs we may bump into OOM, continuing debugging
    requires using an extra filter to avoid it
*   Instrumentation itself may result in disappearing of non-determinism, again
    extra filtering can help
*   There are some known cases when non-determinism is expected for some HLOs,
    those must be filtered out manually

## Flags reference

*   `--xla_tpu_enable_sdc_checker=true`: enables instrumentation on TensorCore
*   `--xla_tpu_sdc_check_repeat_count`: the number of HLO reruns, default: 1
    (reruns HLO once after the primary HLO execution)
*   `--xla_tpu_sdc_check_halt_on_detection`: if false, enables silent reporting
    mode, default: true
*   `--xla_tpu_sdc_checker_explicit_checksum_tracing=true`: enables explicit
    checksum tracing
*   `--xla_tpu_sdc_checker_explicit_checksum_tracing_output`: output directory
    for explicit checksum tracing
*   `--xla_tpu_sdc_checker_checksum_trace_mode`: sets the trace mode for
    explicit checksum tracing, default: 'collectives'
*   `--xla_tpu_enable_sc_sdc_checker='true'`: if xla_tpu_enable_sdc_checker is
    set also enables checks on SparseCore
*   `--xla_tpu_enable_sc_sdc_checker_loop_iteration_count`: specifies number of
    reruns on SparseCore, default: value xla_tpu_sdc_check_repeat_count
*   `--xla_tpu_sdc_check_inputs`: if the inputs of the HLO need to be
    checksummed, default: false
*   `--xla_tpu_sdc_checker_enable_tpu_custom_calls`: if the kernels need to be
    instrumented, default: true
*   `--xla_tpu_sdc_checker_checksum_algo`: specifies checksum algorithm to be
    used, values: {'default', 'xor', 'siphash13'}, default: 'xor'
*   `--xla_tpu_sdc_checker_double_check_checksums`: enables double-checksumming,
    default: false
*   `--xla_tpu_sdc_checker_extra_filter=...`
*   `--xla_tpu_disable_aliasing_extra_filter=...`
*   `--xla_jf_hlo_deduplication_all_unique=true`
*   `--xla_jf_hlo_deduplication_all_unique_filter=...`

## Debug event information

<!-- disableFinding(LINK_RELATIVE_G3DOC) -->

When a
[debug callback is registered](../tpu_on_device_debugging/debug_callback.md),
the XSC reports the events noted in:
[SDC HLO output mismatch](../tpu_on_device_debugging/debug_callback.md#sdc-hlo-output-mismatch-sdc_output_mismatch)

To receive `SDC_OUTPUT_MISMATCH` callbacks, enable silent reporting with
`--xla_tpu_sdc_check_halt_on_detection=false` and
`--xla_tpu_sdc_checker_enable_sdc_event_callbacks=true` (in addition to
`--xla_tpu_enable_sdc_checker=true`).
