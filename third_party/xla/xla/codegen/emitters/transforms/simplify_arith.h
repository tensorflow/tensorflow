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

#ifndef XLA_CODEGEN_EMITTERS_TRANSFORMS_SIMPLIFY_ARITH_H_
#define XLA_CODEGEN_EMITTERS_TRANSFORMS_SIMPLIFY_ARITH_H_

#include "absl/functional/function_ref.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LogicalResult.h"

namespace xla::emitters {

struct SimplifyArithOptions {
  // Rewrite `arith.minimumf`/`arith.maximumf` to `cmpf` + `select` without NaN
  // propagation. Takes precedence over `explicit_nan_propagation`.
  bool fast_min_max = false;
  // Rewrite `arith.minimumf`/`arith.maximumf` with explicit NaN propagation
  // (used when targeting backends without IEEE 754-2019 min/max semantics).
  bool explicit_nan_propagation = false;
};

// Simplifies arithmetic operations in `func` using XLA's range-aware
// simplification patterns plus any backend patterns added by
// `populate_backend_patterns`, followed by SCF canonicalization.
mlir::LogicalResult SimplifyArith(
    mlir::func::FuncOp func, SimplifyArithOptions options = {},
    absl::FunctionRef<void(mlir::RewritePatternSet&)>
        populate_backend_patterns = [](mlir::RewritePatternSet&) {});

}  // namespace xla::emitters

#endif  // XLA_CODEGEN_EMITTERS_TRANSFORMS_SIMPLIFY_ARITH_H_
