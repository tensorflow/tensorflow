/* Copyright 2024 The OpenXLA Authors.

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

#ifndef XLA_MLIR_HLO_STABLEHLO_EXT_TRANSFORMS_SDY_REFINE_SHAPES_H_
#define XLA_MLIR_HLO_STABLEHLO_EXT_TRANSFORMS_SDY_REFINE_SHAPES_H_

#include <functional>

#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"

namespace mlir {
namespace stablehlo_ext {

/// Optional callback allowing downstream integrators to expose additional
/// single-region ops whose operand `operandIdx` safely forwards a replicated
/// shape constant exclusively to an entry-block argument. Returns the matching
/// entry-block `BlockArgument` belonging to `op` with
/// `getArgNumber() == operandIdx` and the same type as
/// `op->getOperand(operandIdx)` (and no other consumers of that operand inside
/// `op`), or null if forwarding is not safe or `op` is unrecognized.
using RegionBlockArgResolver =
    std::function<BlockArgument(Operation* op, unsigned operandIdx)>;

/// Populates extension patterns for refining shapes of Shardy ops.
void populateSdyShapeRefinementPatterns(
    MLIRContext* context, RewritePatternSet* patterns,
    RegionBlockArgResolver extraRegionBlockArgResolver = nullptr);

}  // namespace stablehlo_ext
}  // namespace mlir

#endif  // XLA_MLIR_HLO_STABLEHLO_EXT_TRANSFORMS_SDY_REFINE_SHAPES_H_
