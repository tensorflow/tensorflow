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
// Shared target-neutral driver and helpers for flattening multi-dimensional
// tensors and vectors to 1D across XLA's MLIR emitter backends.

#ifndef XLA_CODEGEN_EMITTERS_TRANSFORMS_FLATTEN_TENSORS_COMMON_H_
#define XLA_CODEGEN_EMITTERS_TRANSFORMS_FLATTEN_TENSORS_COMMON_H_

#include "absl/functional/function_ref.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LogicalResult.h"

namespace xla::emitters {

// Returns a 1D tensor type with the same element type and total element count
// as `tensor_type`. Requires `tensor_type.hasStaticShape()`.
mlir::RankedTensorType GetFlattenedType(mlir::RankedTensorType tensor_type);

// Flattens all multi-dimensional statically shaped tensors and vectors in
// `module` using the target-neutral rewrite patterns plus any backend patterns
// added by `populate_backend_patterns`. Returns failure if greedy rewriting
// fails or if any `builtin.unrealized_conversion_cast` op remains afterward.
mlir::LogicalResult FlattenTensors(
    mlir::ModuleOp module, absl::FunctionRef<void(mlir::RewritePatternSet&)>
                               populate_backend_patterns);

}  // namespace xla::emitters

#endif  // XLA_CODEGEN_EMITTERS_TRANSFORMS_FLATTEN_TENSORS_COMMON_H_
