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

#ifndef XLA_CODEGEN_XTILE_TILING_FROM_BLOCK_PARAMETERS_H_
#define XLA_CODEGEN_XTILE_TILING_FROM_BLOCK_PARAMETERS_H_

#include <cstdint>

#include "absl/base/nullability.h"
#include "absl/status/statusor.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/tiling/tiled_hlo.h"
#include "xla/hlo/analysis/tiling/tiling_config.pb.h"
#include "xla/hlo/analysis/tiling/tiling_space.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/utils/hlo_traversal.h"

namespace xla::xtile {

// Returns concrete tile sizes for the dimensions of `tiling_space`, in
// tiling space order. Sizes are returned "as is", i.e. they are not rounded
// up to the next power of 2. Returns InvalidArgumentError if any configured
// tile size is non-positive (a zero-sized sequential dimension without an
// explicit config still falls back to its dimension size).
//
// Returns an `InvalidArgument` error if `block_level_parameters.tiling` is
// set; use the `TilingConfig` overload instead.
absl::StatusOr<llvm::SmallVector<int64_t>> GetTilingSpaceConcreteSizes(
    const ::xla::TilingSpace& tiling_space,
    const xla::xtile::BlockLevelParameters& block_level_parameters,
    bool enable_same_shape_multi_output_fusion);

// Returns concrete tile sizes for the dimensions of `tiling_space`, in
// tiling space order, extracted from `tiling_config` (not rounded up to the
// next power of 2).
//
// Requires that `tiling_space` was created from `fusion_body`.
absl::StatusOr<llvm::SmallVector<int64_t>> GetTilingSpaceConcreteSizes(
    const ::xla::TilingSpace& tiling_space, const TilingConfig& tiling_config,
    const HloComputation& fusion_body);

// When `config.has_tiling()` is set, verifies `config` against `fusion_body`
// (rejecting mixed legacy and `TilingConfig` fields); legacy-only configs are
// left to their consumers. Converts the proto to `BlockLevelParameters`.
absl::StatusOr<BlockLevelParameters> ParseAndVerifyBlockLevelParameters(
    const HloComputation& fusion_body, const BlockLevelFusionConfig& config);

// Helper used only during the transition from legacy `BlockLevelParameters` to
// `TilingConfig`. Verifies `block_level_parameters.tiling` when set (rejecting
// mixed legacy fields); otherwise converts legacy fields using `tiling_space`
// from `fusion_body`. Leaves legacy `xtile::Tile` backend configs on
// `fusion_body`; callers persisting the result must clear them on all
// `kSequential` instructions (including `kScan`, which has no `extra` anchor;
// TODO(b/600304856): add a shared helper with its first caller).
absl::StatusOr<TilingConfig> ToTilingConfig(
    const ::xla::TilingSpace& tiling_space, const HloComputation& fusion_body,
    const BlockLevelParameters& block_level_parameters,
    bool enable_same_shape_multi_output_fusion);

// Creates a `TilingSpace` for `fusion`, extracts and pads concrete tile sizes
// from `block_level_parameters`, and tiles `fusion`. Uses `TilingConfig` when
// `block_level_parameters.tiling` is set (requiring
// `--xla_experimental_tiling_options=new_config`). When `new_config` is
// enabled on a single fusion computation, legacy `block_level_parameters` are
// converted through `ToTilingConfig` first; otherwise they use the legacy
// path. `symbolic_expr_context` (or `mlir_context`) must outlive the returned
// `TiledHloComputation`.
absl::StatusOr<TiledHloComputation> TileFusionFromBlockParameters(
    const HloFusionAdaptor& fusion,
    const BlockLevelParameters& block_level_parameters,
    bool enable_same_shape_multi_output_fusion,
    SymbolicExprContext* absl_nonnull symbolic_expr_context);

absl::StatusOr<TiledHloComputation> TileFusionFromBlockParameters(
    const HloFusionAdaptor& fusion,
    const BlockLevelParameters& block_level_parameters,
    bool enable_same_shape_multi_output_fusion,
    mlir::MLIRContext* absl_nonnull mlir_context);

}  // namespace xla::xtile

#endif  // XLA_CODEGEN_XTILE_TILING_FROM_BLOCK_PARAMETERS_H_
