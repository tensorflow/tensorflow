# AI Assistant Guidelines for XLA:CPU

Follow [xla/AGENTS.md](../../AGENTS.md) as the base guidelines.

## Architecture & Migration Direction

*   **MLIR emitters**: Put new codegen work in
    `xla/backends/cpu/codegen/emitters/` and `xla/backends/cpu/codegen/tiled/`.
    Do not add features or optimizations to legacy LLVM IR emitters
    (`xla/service/cpu/ir_emitter*`).
*   **Intrinsics**: Put new math and conversion intrinsics in YNNPACK when
    possible. Otherwise, we only accept C++-generated bitcode intrinsics in
    `xla/codegen/intrinsic/cpp/` (`CppGenIntrinsicLibrary`), not hand-written
    LLVM IR builders, external `libm`/`compiler-rt` calls, or legacy CPU math
    emitters.
*   **FMA semantics**: Never emit `llvm.fmuladd` (`CreateFMulAdd`,
    `#pragma STDC FP_CONTRACT`); it allows target-dependent rounding. Use
    `llvm.fma`, `std::fma`, `__builtin_fma*`, or `__builtin_elementwise_fma`.

## Requirements Before Review

*   **Change description**:
    *   Use plain, direct Markdown describing the final diff against `HEAD` (no
        filler, intermediate steps, reverted attempts, or conversation history).
    *   For non-trivial changes, use short orthogonal sections: **Status quo**,
        **Why**, **Design choices**, and **Compromises / Alternatives**.
*   **Shrink pass**: Do a simplification pass before requesting review: reuse
    existing helpers, remove duplicated logic and repeated checks across layers,
    and drop unreachable defensive checks and dead code.
*   **Compiler layering**: Put invariants and unsupported-op checks in the
    verifier or legality layer, not ad-hoc inside backend lowering.
*   **Tests**:
    *   Avoid test bloat: use table-driven tests, drop tests that cannot fail or
        repeat existing coverage, and prefer a short end-to-end or lit test over
        a large hand-built IR unit test covering the same path.
    *   For changes that affect numerics or semantics, FileCheck alone is not
        enough. Execute the compiled code and compare against a reference (for
        example, the HLO interpreter or a naive implementation) or check
        invariants across inputs.
*   **Benchmarks**: If any performance change is suspected, run the XLA:CPU
    benchmarks (`//xla/backends/cpu/benchmarks:hlo_benchmark_test`) and report
    both wins and losses.
*   **Verification**: Run affected unit tests and execute an affected HLO module
    end-to-end (for example, with `run_hlo_module`) against a reference. Rerun
    after any amend or rebase.
