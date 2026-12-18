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

#ifndef XLA_MLIR_HLO_STABLEHLO_EXT_TRANSFORMS_STABLEHLO_REFINE_SHAPES_H_
#define XLA_MLIR_HLO_STABLEHLO_EXT_TRANSFORMS_STABLEHLO_REFINE_SHAPES_H_

#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/PatternMatch.h"
#include "stablehlo_ext/transforms/sdy_refine_shapes.h"

namespace mlir {
namespace stablehlo_ext {

// Populates extension patterns for refining shapes of StableHLO and Shardy ops
// together with base StableHLO refinement and folding patterns.
void populateStablehloExtRefineShapesPatterns(
    RewritePatternSet* patterns, MLIRContext* context,
    RegionBlockArgResolver extraRegionBlockArgResolver = nullptr);

// Populates only the StableHLO-extension and Shardy shape-refinement patterns
// (without re-adding base StableHLO patterns or float folding), intended for
// callers passing an `additionalPatternsFn` to
// `stablehlo::refineEntryFunction`.
void populateStablehloExtAdditionalRefineShapesPatterns(
    RewritePatternSet* patterns, MLIRContext* context,
    RegionBlockArgResolver extraRegionBlockArgResolver = nullptr);

}  // namespace stablehlo_ext
}  // namespace mlir

#endif  // XLA_MLIR_HLO_STABLEHLO_EXT_TRANSFORMS_STABLEHLO_REFINE_SHAPES_H_
