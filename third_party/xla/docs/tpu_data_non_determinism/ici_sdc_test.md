# Debugging ICI corruption and slowness

ICI SDC test (`xla-sdc-checker-ici-sdc-test`) is a special code (implemented as
a special CustomCall HLO) which is part of XLA SDC Checker that can be used as
HLO (i.e. explicitly injected in the module) or can be injected at the start of
any TPU program.

It helps answer two questions:

*   **Is any ICI link corrupting data?** (ICI corruption)
*   **Is any ICI link abnormally slow or stuck?** (ICI timeout)

How it works:

1.  Every TensorCore sends a buffer of random data plus its checksum to each of
    its neighbor cores (by default, chips 1 hop away).
2.  Every core waits for its sends and receives to finish, then verifies the
    checksum of each buffer it received.
3.  This is repeated for a given number of iterations. Several iterations are in
    flight at the same time (pipelining) to keep the links busy.

If a **checksum** does not match, an SDC event is reported with information
about the sender and receiver cores to be used for localization. If a
**timeout** is set and a send or receive wait takes longer than it, an SDC event
is reported with the core and the iteration number.

The test requires more than one chip (compilation fails on a single-chip
multi-core topology, and does not transfer to the neighboring core on the same
chip). It runs every time the program runs, so it adds time to each execution.

## Recommended configuration

```
--xla_tpu_enable_sdc_checker=true
--xla_tpu_sdc_check_repeat_count=0
--xla_tpu_sdc_check_halt_on_detection=false
--xla_tpu_ici_sdc_test_max_distance=1
--xla_tpu_ici_sdc_test_pipeline_depth=13
--xla_tpu_ici_sdc_test_buffer_size_chunks=256
--xla_tpu_ici_sdc_test_packet_size_chunks=256
--xla_tpu_ici_sdc_test_iterations=5000
--xla_tpu_ici_sdc_test_run_on_program_start=true
--xla_tpu_enable_log_recorder=true
--xla_tpu_ici_sdc_test_sflag_wait_timeout_ms=5
```

With LLO logger enabled, raw stats from the ICI SDC test are printed:

```
[0x0x0_TC0@1:1:-]: IciSdcTest :: ICI BW: 57 (GiB/s), clock: 1050 (MHz), data: 20000 (MiB), time: 340 (ms), delay iterations: -1
[0x0x0_TC1@1:1:-]: IciSdcTest :: ICI BW: 57 (GiB/s), clock: 1050 (MHz), data: 20000 (MiB), time: 340 (ms), delay iterations: -1
```

Note that bandwidth (BW) is computed as the total amount of data transferred to
all the neighbors / elapsed time, and may be misleading because:

a. some neighbors are reachable via the same link, and b. same link is used for
TC0/TC1.

## Finding a corrupting ICI link

Example of reported **checksum mismatch** issue:

```
[XLA_SDC_CHECKER] chip [0x0x0_TC0] host [<hostname>:pe1:0] ::> ICI transfer from 1x0x0_TC0 to 0x0x0_TC0 failed checksum verification
[XLA_SDC_CHECKER] chip [0x0x0_TC0] host [<hostname>:pe1:0] ::> ICI transfer from 1x0x0_TC1 to 0x0x0_TC0 failed checksum verification
[XLA_SDC_CHECKER] chip [0x0x0_TC0] host [<hostname>:pe1:0] ::> ICI transfer from 0x1x0_TC0 to 0x0x0_TC0 failed checksum verification
[XLA_SDC_CHECKER] chip [0x0x0_TC0] host [<hostname>:pe1:0] ::> ICI transfer from 0x1x0_TC1 to 0x0x0_TC0 failed checksum verification
[XLA_SDC_CHECKER] chip [0x0x0_TC0] host [<hostname>:pe1:0] ::> ICI transfer from 1x0x0_TC0 to 0x0x0_TC0 failed checksum verification
[XLA_SDC_CHECKER] chip [0x0x0_TC0] host [<hostname>:pe1:0] ::> ICI transfer from 1x0x0_TC1 to 0x0x0_TC0 failed checksum verification
[XLA_SDC_CHECKER] chip [0x0x0_TC0] host [<hostname>:pe1:0] ::> ICI transfer from 0x1x0_TC0 to 0x0x0_TC0 failed checksum verification
```

A mismatch between a sender and a receiver points to the ICI path between them.
With `xla_tpu_ici_sdc_test_max_distance=1` this is usually a single link. If the
same link shows up repeatedly, it is very likely bad.

## Finding a slow/hanging ICI link

When the `xla_tpu_ici_sdc_test_sflag_wait_timeout_ms` is set, the SDC checker
will report timeout events for any ICI transfers that couldn’t complete within
the timeout.

Example of reported **ICI timeout** issue:

![ICI timeout logs for S0, S1, and S2, highlighting SEND flag timeouts at iteration 1180 and RECV timeouts at 1194 and 1208.](./images/ici_sdc_test_timeout.png)

When a link is slow, timeouts spread across the slice like a wave:

*   The cores directly attached to the slow link (`S0`) time out first, at
    iteration K.
*   Their neighbors (`S1`) are delayed next and time out at a later iteration,
    then their neighbors (`S2`), and so on.

To find the slow link, collect the timeout events from all cores and find the
cores with the smallest iteration number. These are the cores directly attached
to the slow link (`S0`), and the slow link is between them. They usually report
SEND timeouts, meaning their data could not leave the chip.

## Flags reference

Required:

*   `--xla_tpu_enable_sdc_checker=true`: enables SDC checker. Without it the
    test is a no-op.
*   `--xla_tpu_ici_sdc_test_run_on_program_start=true`: injects the test at the
    start of the program. (Required unless injecting the
    `xla-sdc-checker-ici-sdc-test` CustomCall HLO manually)

Recommended:

*   `--xla_tpu_sdc_check_repeat_count=0`: disables XSC HLO rerun, so only the
    ICI test runs.
*   `--xla_tpu_ici_sdc_test_emit_compact_code=true`: emits compact code.
    Recommended **only** for large slices to avoid long compile times, as it
    increases SMEM usage (which may cause SMEM OOMs).

Test configs:

*   `--xla_tpu_ici_sdc_test_iterations`: number of iterations, default: 10
*   `--xla_tpu_ici_sdc_test_max_distance`: max Manhattan distance (in chips)
    between a core and the neighbors it sends to, default: 1
*   `--xla_tpu_ici_sdc_test_pipeline_depth`: number of extra iterations in
    flight at the same time, default: 4
*   `--xla_tpu_ici_sdc_test_buffer_size_chunks`: size of the buffer sent to each
    neighbor per iteration, in 4 KiB chunks, default: 32
*   `--xla_tpu_ici_sdc_test_packet_size_chunks`: size of each DMA packet, in 4
    KiB chunks, default: 4
*   `--xla_tpu_ici_sdc_test_sflag_wait_timeout_ms`: if N > 0, reports any
    send/receive wait longer than N ms as an event, default: 0 (off)

Reporting:

*   `--xla_tpu_sdc_check_halt_on_detection`: if true crashes the program on the
    first event, if false reports events and continues (silent reporting is
    strongly recommended, especially for timeout detection).
*   `--xla_tpu_enable_log_recorder=true`: needed to see events in the logs when
    not crashing, and to see the ICI bandwidth summary.

## Debug event information

<!-- disableFinding(LINK_RELATIVE_G3DOC) -->

When a
[debug callback is registered (via libtpu.sdk.debug)](../tpu_on_device_debugging/debug_callback.md),
the ICI SDC test reports the events below.

A timeout triggers two callbacks:

*   one with `metadata["is_ici_sdc_timeout"]` and
*   a second log callback with `metadata["is_ici_sdc_test_log"]`, which carries
    the iteration number.

To receive `is_ici_sdc_mismatch` and `is_ici_sdc_timeout` callbacks, enable
silent reporting with `--xla_tpu_sdc_check_halt_on_detection=false` and
`--xla_tpu_sdc_checker_enable_sdc_event_callbacks=true`.

### ICI SDC checksum mismatch

```
# metadata
{
    "core_location": "...",
    "is_ici_sdc_mismatch": True,
    "ici_sdc_mismatch": {  # Fields populated only when known
        "src_core": "0x0x0_TC0",
        "src_chips_coordinates": [0, 0, 0],
        "src_core_index": 0,
        "dst_core": "1x0x0_TC1",
        "dst_chips_coordinates": [1, 0, 0],
        "dst_core_index": 1,
    },
}

# payload
{}
```

### ICI SDC transfer timeout

```
# metadata
{
    "core_location": "...",
    "is_ici_sdc_timeout": True,
    "ici_sdc_timeout": {  # Fields populated only when known
        "core": "0x0x0_TC0",
        "chips_coordinates": [0, 0, 0],
        "core_index": 0,
        "send": True,  # True: SEND wait timed out; False: RECV wait timed out
    },
}

# payload
{}
```

### ICI SDC timeout log

```
# metadata
{
    "core_location": "0x0x0_TC0",
    "launch_id": 104,  # Optional: runtime launch identifier
    "is_ici_sdc_test_log": True,
    "user_tag": "ICI transfer wait on SEND flag timed out on 0x0x0_TC0 at iteration $1 on core with global core index $0",
}

# payload
{
    "literal": np.array([0, 1180], dtype=np.int32),  # [global_core_id, iteration]
    "global_core_id": 0,
    "iteration": 1180,  # Iteration at which the timeout was observed
    # "errors": ["..."],  # Only if decomposing `literal` fails; fields above may then be absent
}
```

The iteration number is what you need to find the slow link (see "Finding a
slow/hanging ICI link"). Requires `--xla_tpu_enable_log_recorder=true`,
`--xla_tpu_enable_log_callback=true` (both enabled by default), and
`--xla_tpu_sdc_check_halt_on_detection=false` (default is `true`).

Note: `metadata["user_tag"]` contains the raw format template (`$1` and `$0` are
not substituted); read `payload["iteration"]` and `payload["global_core_id"]`
instead.
