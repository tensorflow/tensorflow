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

#ifndef XLA_CODEGEN_EMITTERS_SYMBOLIC_EXPR_CONTEXT_MLIR_H_
#define XLA_CODEGEN_EMITTERS_SYMBOLIC_EXPR_CONTEXT_MLIR_H_

#include "mlir/IR/MLIRContext.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"

namespace xla {

// Registers a `SymbolicExprContext` owned 1:1 by `mlir_context` (if not already
// registered). Its locking mode dynamically tracks
// `mlir_context->isThreadSafeLockingEnabled()`.
//
// Note: When `mlir_context->isThreadSafeLockingEnabled()` is false,
// `SymbolicExpr` uniquing is lock-free and NOT thread-safe. Callers must ensure
// that such an `MLIRContext` is not accessed concurrently across multiple
// threads (e.g., by borrowing a per-thread `MLIRContext` from an `ObjectPool`).
void RegisterSymbolicExprStorage(mlir::MLIRContext* mlir_context);

// Returns the `SymbolicExprContext` owned by `mlir_context`.
// `RegisterSymbolicExprStorage(mlir_context)` must have been called first.
SymbolicExprContext* GetSymbolicExprContext(mlir::MLIRContext* mlir_context);

}  // namespace xla

#endif  // XLA_CODEGEN_EMITTERS_SYMBOLIC_EXPR_CONTEXT_MLIR_H_
