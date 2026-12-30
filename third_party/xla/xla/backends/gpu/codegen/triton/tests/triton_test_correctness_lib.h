/* Copyright 2026 The OpenXLA Authors.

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

#ifndef XLA_BACKENDS_GPU_CODEGEN_TRITON_TESTS_TRITON_TEST_CORRECTNESS_LIB_H_
#define XLA_BACKENDS_GPU_CODEGEN_TRITON_TESTS_TRITON_TEST_CORRECTNESS_LIB_H_

#include "absl/functional/function_ref.h"
#include "absl/status/statusor.h"
#include "xla/error_spec.h"
#include "xla/literal.h"

namespace xla::gpu {

// Executes a test module via `execute_fn` with
// `xla_gpu_unsupported_triton_poison_oob_loads=false`, and optionally again
// with `=true` when `run_with_poison_oob_loads` is true, comparing each result
// against `reference` using `error_spec`. When only the poisoned run fails,
// emits an explanatory diagnostic header before the literal mismatch report.
void RunAndCompareWithPoisonOob(
    const Literal& reference, const ErrorSpec& error_spec,
    bool run_with_poison_oob_loads,
    absl::FunctionRef<absl::StatusOr<Literal>(bool poison_oob_loads)>
        execute_fn);

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_CODEGEN_TRITON_TESTS_TRITON_TEST_CORRECTNESS_LIB_H_
