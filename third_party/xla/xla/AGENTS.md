# AI Assistant Guidelines for OpenXLA Development

This document provides guidelines for AI code assistants when generating,
suggesting, or modifying code within the OpenXLA codebase (everything under
`xla/` in this repository).

## General Context

*   **Impact:** OpenXLA is a core compiler for machine learning acceleration. Changes here affect the open-source community and various hardware backends.
*   **Code Quality:** Adhere to [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html) and OpenXLA-specific conventions.
*   **Portability:** This code is open-sourced and runs on a number of host platforms (e.g. Linux, Windows, etc.)

## Repository Layout and Build

*   Source lives under `xla/`. Include paths are relative to the repository
    root, e.g. `#include "xla/hlo/ir/hlo_module.h"`.
*   Bazel labels use the same prefix, e.g. `//xla/hlo/ir:hlo_module`.
*   Build and test with Bazel, e.g. `bazel test //xla/service:hlo_verifier_test`.
*   Common external dependencies and their labels:
    `@com_google_absl//absl/...`, `@llvm-project//mlir/...`,
    `@llvm-project//llvm/...`, `@com_google_googletest//:gtest_main`,
    `@com_google_protobuf//:protobuf`. TSL (the platform layer) lives in-tree
    under `//xla/tsl/...`.
*   Test macros: `xla_cc_test` from `//xla:xla.default.bzl` (hardware-
    independent unit tests) and `xla_test` from `//xla/tests:build_defs.bzl`
    (tests that run on configured hardware backends).

## Change Size, Scope, and Readability

Keep every change small, single-intent, and easy for a human reviewer to read
(see Google's
[Small CLs guide](https://google.github.io/eng-practices/review/developer/small-cls.html)
and `docs/contributing.md`):

*   **Small, self-contained changes**: Scope each change to one minimal logical
    unit across a focused set of files. Judge size by cohesion: ~100–300
    non-test lines is a rough ballpark, not a target (smaller is always fine,
    and cohesive changes can be larger; when in doubt, err smaller). Decompose
    larger features, passes, or migrations into a series of small changes that
    each build, pass tests, and revert cleanly on their own. Include related
    unit tests in the same change as the logic they verify, and include a real
    caller or unit test for any new API (do not land unused scaffolding).
*   **Single intent**: Address one thing per change. Separate
    behavior-preserving refactorings, renames, file moves, and mechanical
    cleanups from behavioral changes, bug fixes, or optimizations, and separate
    flag-guarded implementation from enabling a flag by default. Touch only what
    the task requires: leave untouched sibling functions and files alone rather
    than bundling drive-by cleanups, formatting churn, or unrelated fixes. When
    a task spans multiple concerns or grows large, propose splitting it before
    writing a monolithic change (unless the user explicitly asks to keep edits
    together).
*   **Human-readable code and descriptions**: Optimize for human reviewability,
    not just passing tests. Prefer straightforward code that matches surrounding
    conventions over speculative abstractions, extra plumbing, or defensive
    checks for impossible states. Keep comments and change descriptions concise
    and focused on *why* (invariants, motivation, trade-offs), omitting
    narration that merely restates the code or diff. Code comments must stand on
    their own at the file's level of abstraction: explain why the code is there,
    not how you arrived at it. Do not rely on context a future reader won't
    have—such as the original change description, the prior code, or the task or
    conversation that produced it—and avoid task-specific details that may go
    stale as the rest of the codebase evolves.

## Coding Guidelines for AI Assistance

1.  **Error Handling (`absl::Status`, `absl::StatusOr`)**:
    *   **Always** use `absl::Status` or `absl::StatusOr<T>` for functions that can encounter recoverable errors.
    *   **Macros**:
        *   Use header `absl/status/status_macros.h`.
        *   Use `ABSL_RETURN_IF_ERROR` for error propagation.
        *   Use `ABSL_ASSIGN_OR_RETURN` for `StatusOr` assignments.
    *   **Safely access `StatusOr<T>` values**: Check `.ok()` before accessing,
        or unwrap via `ABSL_ASSIGN_OR_RETURN` (never call `.value()` or
        `*status_or` unchecked).

2.  **Assertions & Invariant Checks (`TF_RET_CHECK`)**:
    *   **Avoid `DCHECK` / `LOG(DFATAL)`** for checking returnable errors.
    *   **Prefer `TF_RET_CHECK`**:
        *   Located in `xla/status_macros.h`.
        *   Use strict internal invariant checks inside functions returning `absl::Status` / `StatusOr`.
        *   Limit `TF_RET_CHECK` to unverified internal invariants; return an
            explicit status (such as `absl::InvalidArgumentError`) for invalid
            inputs or expected failures. Inside internal helpers, do not repeat
            preconditions already enforced by callers or owning types.
        *   Example:
            ```cpp
            #include "xla/status_macros.h"

            absl::Status Process(const Thing* t) {
              TF_RET_CHECK(t != nullptr) << "Thing cannot be null";
              // ...
              return absl::OkStatus();
            }
            ```

3.  **Decision making**:
    *   **Avoid `bool`** for returning a decision to do or not to do something.
    *   **Prefer `Decision`**:
        *   Located in `xla/service/decision.h`
        *   Example:
            ```cpp
            #include "xla/service/decision.h"

            using AutotunerDecision = Decision;

            AutotunerDecision ShouldAutotuneCublasCall(HloInstruction* instr) {
                // ...
                return AutotunerDecision::Forbid("Cublas autotuning was explicitly disabled");
            }

            void AutotuneCublas(const AutotunerDecision& decision) {
                if (decision.IsForbidden()) {
                    return;
                }
                ...
            ```

4.  **Performance Sensitivity, Containers, and Determinism**:
    *   OpenXLA is a compiler; patterns should be efficient.
    *   Avoid unnecessary string copies or expensive allocations in hot paths (e.g., HLO passes).
    *   Prefer Abseil container algorithms (`absl::c_find`, `absl::c_any_of`,
        `absl::c_all_of`, `absl::c_sort`, `absl::c_transform` from
        `absl/algorithm/container.h`) over iterator-pair `std::*` algorithms on
        full containers.
    *   Prefer `absl::flat_hash_map` and `absl::flat_hash_set` over
        `std::unordered_map` and `std::unordered_set`, and `std::vector` indexed
        by dense ID over `std::map` for dense integer keys.
    *   **Deterministic iteration**: Never iterate directly over pointer-keyed
        or unordered hash containers (`absl::flat_hash_map`,
        `absl::flat_hash_set`) when creating instructions, assigning IDs, or
        emitting code. Sort by a deterministic key (such as
        `HloInstruction::unique_id()` or name) or use `HloInstructionMap` so
        compilation output is reproducible across runs.
    *   Use `int64_t` when computing element counts, byte sizes, or strides to
        prevent 32-bit signed integer overflow.

5.  **Testing**:
    *   Write unit tests using `EXPECT_EQ`, `EXPECT_TRUE`, etc., and GoogleMock
        container matchers (`ElementsAre`, `UnorderedElementsAre`, `IsEmpty`,
        `FieldsAre`, `Optional`).
    *   Use the status testing macros `ASSERT_OK_AND_ASSIGN`, `ASSERT_OK`, and
        `EXPECT_OK` from `<gmock/gmock.h>` and the status matchers
        (`absl_testing::IsOk`, `absl_testing::IsOkAndHolds`,
        `absl_testing::StatusIs`) from `absl/status/status_matchers.h` instead
        of their legacy `TF_*` or `tsl::testing::*` counterparts:
        *   DO NOT USE `TF_ASSERT_OK_AND_ASSIGN`, `TF_ASSERT_OK`, and
            `TF_EXPECT_OK`.
        *   When you refactor code that uses the `TF_*` macros, replace them,
            but do not touch unrelated code.
        *   Never write weak boolean error checks like
            `EXPECT_FALSE(status.ok())`; verify both the error code and message
            substring with
            `absl_testing::StatusIs(absl::StatusCode::k..., HasSubstr("..."))`.
        *   When testing functions returning `xla::Decision`, assert on
            `decision.Explain()` whenever a case is forbidden.
    *   Put tests and `using ::testing::...;` declarations into an anonymous
        `namespace {` block.
    *   Use `HloInterpreterReferenceMixin<HloTestBase>` or
        `HloHardwareIndependentTestBase` for compiler pass tests locally where
        possible (do not use `HloTestBaseLegacy`), and configure flags by
        overriding `GetDebugOptionsForTest()`.
    *   Embed HLO modules directly in C++ unit tests using `R"hlo(...)hlo"` raw
        string literals rather than imperative `HloInstruction::Create*` builder
        chains or standalone `.hlo` files.
    *   Test helper functions must return `absl::Status` or `absl::StatusOr<T>`
        rather than calling `CHECK(...)` inside helpers.
    *   When running GPU tests, pass `--config=cuda` to the test command.
    *   Ensure tests are deterministic and do not flake (never use
        `absl::SleepFor` or unseeded RNGs).

6.  **BUILD targets**:
    *   When defining BUILD targets prefer these XLA specific rules:
        *   Instead of `proto_library` use `tf_proto_library`. There is no need
            to define language specific targets with `tf_proto_library`.
        *   Instead of `cc_test` use `xla_cc_test` (or `xla_test` when the test
            requires a real hardware backend).

7.  **C++20 (`-std=c++20`), Control Flow, and Explicit Typing**:
    *   **C++20 standard**: The codebase compiles with `-std=c++20` and
        `-Wc++20-compat-pedantic`. Do not use C++23 or later features, and
        continue using Abseil equivalents for style-restricted or non-portable
        C++20 library headers:
        *   Use `absl::Span` (`absl/types/span.h`), never `std::span` (`<span>`).
        *   Use `absl::StrCat` / `absl::StrFormat`, never `std::format`
            (`<format>`).
        *   Use Abseil container algorithms (`absl::c_*`), never `std::ranges`
            (`<ranges>`).
        *   Prefer `absl::bit_cast` (`absl/base/casts.h`) over `std::bit_cast`
            for portability across older `libstdc++` sysroots (e.g., GCC 10).
    *   **Preferred C++20 idioms**:
        *   Use `= default` for memberwise `operator==` and omit redundant
            `operator!=` overloads (C++20 synthesizes `!=` from `==`).
        *   Use defaulted `operator<=>` (`<compare>`) when all members compare
            lexicographically in declaration order. In headers reachable from
            CUDA (`.cu.cc`) translation units, prefer a member
            `auto operator<=>(const T&) const = default;` (or explicitly default
            `operator==` alongside a `friend operator<=>`) to avoid an
            NVCC <=13.2 `cudafe++` bug (`nvbug3908399`) where a defaulted
            `friend operator<=>` emits an undefined `friend operator==`.
        *   Prefer `std::erase` / `std::erase_if` (from the container's own
            header, not `<algorithm>`) over the erase-remove idiom,
            `.contains(key)` over `.find(key) != .end()` on associative
            containers when the value is not also looked up, and `requires`
            clauses over `std::enable_if` SFINAE.
    *   **C++17 compatibility boundary**: Keep external-facing ABI headers under
        `xla/ffi/api/` compatible with C++17.
    *   **Braces and early returns**: Always enclose `if`, `for`, and `while`
        bodies in `{}` braces, even for single-line statements (preventing macro
        expansion bugs with `ABSL_RETURN_IF_ERROR`), and prefer early returns or
        `continue` over deep nesting.
    *   **Avoid `auto`** in public headers or complex logic chains; spell out
        types explicitly when unwrapping `absl::StatusOr<T>` or where integer
        width matters (`int64_t` vs. `int32_t`).

8.  **Compiler Phases & Invariants**:
    *   **Phase Ordering**: Understand where your pass or change sits in the pipeline (e.g., Optimizations, Layout Assignment, Fusion).
    *   **Invariants**: Respect the invariants of the current phase.
        *   *Example*: Do not generate `kCustomCall` instructions before the relevant expansion pass if they are not supported by the HLO verifier at that stage.
        *   *Example*: Do not rely on layout information before Layout
            Assignment. Passes running *after* Layout Assignment or Memory Space
            Assignment must preserve physical layouts (`minor_to_major`) and
            memory spaces (`Layout::memory_space()`).
    *   **Metadata and `OriginalValue` preservation**: Return an accurate
        `bool changed` from `HloPassInterface::RunImpl`, and preserve
        `sharding()`, `metadata()`, `frontend_attributes()`, `original_value()`
        (`OriginalValue`), and control dependencies when replacing or
        decomposing HLO instructions.
    *   **Corner-case shapes and semantics**: Handle dynamic dimensions
        (`shape.is_dynamic()`), zero-element arrays
        (`ShapeUtil::IsZeroElementArray(shape)`), rank-0 scalars, tuple/token
        shapes, sub-byte element types (`s4`, `u4`, `s2`, `u2`), and
        `DynamicSlice` start-index clamping
        (`[0, max(0, operand_dim - slice_dim)]`). Only check cases that can
        reach the current pass or component; skip checks for cases already
        excluded by an earlier pass, verifier, or documented contract.

9.  **Namespaces**:
    *   Prefer `xla::gpu` over nested namespaces.
    *   Never put namespace-level `using` declarations in `.h` files, and always
        qualify `std::` and `absl::` explicitly at call sites.

10. **MLIR and Triton Codegen**:
    *   **Always** use the static `OpTy::create(rewriter, ...)` method when creating MLIR operations.
    *   **Avoid** using `rewriter.create<OpTy>(...)`. This syntax is deprecated.
    *   Create top-level MLIR modules with
        `xla::llvm_ir::CreateMlirModuleOp(loc)`
        (`xla/service/llvm_ir/llvm_util.h`) rather than
        `mlir::ModuleOp::create(loc)`, and pass a cached
        `mlir::SymbolTableCollection` instead of constructing
        `mlir::SymbolTable(module_op)` inside per-operation rewrite patterns
        ($O(N^2)$).
    *   Validate Triton tile element counts (`<= 1,048,576`) and device shared
        memory limits from `se::DeviceDescription` before invoking the emitter.

11. **License Headers**:
    *   Any new source or build files created in this codebase must include the
        OpenXLA Apache 2.0 copyright header at the top of the file.
    *   Replace `<YEAR>` in the template below with the current 4-digit calendar
        year (e.g., `2026`—do not leave `<YEAR>` literally or copy an outdated
        year):
        ```cpp
        /* Copyright <YEAR> The OpenXLA Authors.

        Licensed under the Apache License, Version 2.0 (the "License");
        you may not use this file except in compliance with the License.
        You may obtain a copy of the License at

            http://www.apache.org/licenses/LICENSE-2.0

        Unless required by applicable law or agreed to in writing, software
        distributed under the License is distributed on an "AS IS" BASIS,
        WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
        See the License for the specific language governing permissions and
        limitations under the License.
        ==============================================================================*/
        ```
        (Use `#` comment prefixes for Python and `BUILD` files.)

12. **Portability and Compatibility Policies**:
    *   **Avoiding `#ifdef`s** (see `docs/avoiding_ifdefs.md`): Never use
        `#if` / `#ifdef` to skip unit tests (query `se::DeviceDescription` at
        runtime and call `GTEST_SKIP()`); use
        `if constexpr (tsl::kIsDebugBuild)` instead of `#ifndef NDEBUG`; and
        never conditionally `#include` CUDA, ROCm, or cuDNN headers in public
        `.h` files.
    *   **GPU AOT Compatibility** (see `docs/gpu_aot_compatibility.md`):
        Maintain 6-month backward and 2-week forward compatibility for
        `GpuExecutableProto`, `ThunkProto`, and transitive protos; use a 2-phase
        rollout (runtime support first, compiler emission after 2 weeks) for new
        thunks or custom-call/FFI targets; and register runtime-read
        `DebugOptions` field numbers in `kRuntimeFields` in
        `xla/debug_options_runtime_fields.cc`.
    *   **CUDA/cuDNN Dynamic Version Checks**: Guard any CUDA/cuDNN API, enum,
        or struct field introduced after major version `X.0` with an explicit
        runtime version check (`driver_version()`, `runtime_version()`, or
        library version) and register newly called C API symbols in
        `xla/tsl/cuda/*.symbols`.
    *   **CPU Runtime ABI**: Preserve bidirectional compatibility across
        `CompilationResultProto`, `ThunkProto`, and `XLA_CPU_KernelCallFrame`
        within the same `kHostExecutionAbiVersion`
        (`xla/backends/cpu/runtime/host_execution_abi.h`).

## Code Review & Compatibility Skills

When authoring or reviewing changes in the areas below, apply the corresponding
review skill in `.agents/skills/` (also symlinked under `.claude/skills/`):

*   **GPU AOT Compatibility**
    (`.agents/skills/gpu_aot_compatibility_review/SKILL.md`): 6-month backward
    and 2-week forward compatibility checks for changes touching
    `xla/backends/gpu/runtime/...`, `xla/backends/gpu/collectives/...`,
    `xla/service/gpu/gpu_executable.proto`, `xla/debug_options_flags.cc`, or
    transitive proto dependencies of `GpuExecutableProto` and `ThunkProto` (see
    `docs/gpu_aot_compatibility.md`).
*   **CUDA & cuDNN API Compatibility**
    (`.agents/skills/cuda_api_review/SKILL.md`): Compile-time header version
    floors, runtime `X.0` driver/toolkit version checks, and
    `xla/tsl/cuda/*.symbols` dynamic stub registration for changes touching
    `xla/stream_executor/cuda/...`.
*   **Avoiding `#ifdef`s** (`.agents/skills/avoid_ifdefs_review/SKILL.md`):
    Preprocessor conditional classification and `StreamExecutor` / runtime-`if`
    / `if constexpr (tsl::kIsDebugBuild)` / separate-target alternatives for C++
    changes adding or extending `#if` / `#ifdef` / `#ifndef` directives (see
    `docs/avoiding_ifdefs.md`).
*   **CPU Runtime & `CpuExecutable` ABI Compatibility**
    (`.agents/skills/cpu_abi_compatibility_review/SKILL.md`): Compatibility
    checks under `kHostExecutionAbiVersion` for changes touching
    `xla/backends/cpu/runtime/...`, `xla/service/cpu/cpu_executable*`, or
    `CompilationResultProto`.

## Editing This File

This file is shared between the open-source repository and Google-internal
development. Keep it in open-source terms only: repository-relative paths
(`xla/...`), OSS macro names (`ABSL_RETURN_IF_ERROR`, `ABSL_ASSIGN_OR_RETURN`),
Bazel labels (`//xla/...`, `@repo//...`), and `bazel` commands.
