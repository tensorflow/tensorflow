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

#ifndef XLA_CODEGEN_XTILE_CODEGEN_FUSION_EMITTER_H_
#define XLA_CODEGEN_XTILE_CODEGEN_FUSION_EMITTER_H_

#include <cstdint>
#include <optional>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "xla/autotuning.pb.h"
#include "xla/codegen/xtile/codegen/emitter_helpers.h"
#include "xla/codegen/xtile/ir/xtile_ops.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/tiling/scheduling.h"
#include "xla/hlo/analysis/tiling/tiled_hlo.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/stream_executor/device_description.h"

namespace xla::xtile {

// Emits an xtile module.
// fn_name: The name of the function to emit.
// fusion: The fusion instruction to emit.
// tiled_computation: The tiled computation to emit.
// mlir_context: The MLIR context to use.
// collective_spec: Collective scratch/signal/rank entry arguments, if any.
// gpu_cc: When set, used check for supported data types (e.g. FNUZ on ROCm),
// Omit otherwise.
// is_cpu: Whether the target backend is CPU.
// num_pids: If non-null, receives the number of program IDs in the schedule.
// group_size: Group size for L2 program ID remapping in ragged-dot fusions.
// Values <= 1 disable remapping.
absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> EmitXTileModule(
    absl::string_view fn_name, const HloFusionInstruction& fusion,
    const ::xla::TiledHloComputation& tiled_computation,
    mlir::MLIRContext& mlir_context, const CollectiveEntrySpec& collective_spec,
    const std::optional<stream_executor::GpuComputeCapability>& gpu_cc,
    int num_tiles_per_pid, bool is_cpu, int64_t* absl_nullable num_pids,
    int64_t group_size = 1);

// Emits the instructions of one tiled HLO region and returns the tensors for
// `roots`. Example: neg(p0) region -> extracts p0, negates it, returns [neg].
// A tuple-shaped root, such as a variadic reduce, returns one tensor per
// result.
absl::StatusOr<std::vector<TensorValue>> EmitTiledComputation(
    EmitterContext& emitter_ctx, const ::xla::TiledHloRegion& region,
    absl::Span<const ::xla::TiledHloInstruction* const> roots);

// Binds sequential dims whose tile covers the full dim to 0.
// Example: reduce over dim 0 of f32[5,3] with tile size 5 -> binds dim 0 to 0.
absl::StatusOr<std::vector<ScopedMapBinding<SequentialDimValueMap>>>
EmitFullyTiledSequentialDimensions(
    mlir::ImplicitLocOpBuilder& b, EmitterContext& emitter_ctx,
    const ::xla::TiledHloComputation& tiled_computation);

// Creates an XTile module and entry function, then lets `emit_body` fill it.
// Example: EmitXTileModule passes a body that emits one generic schedule.
absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> EmitXTileModuleWithBody(
    absl::string_view fn_name, const HloFusionInstruction& fusion,
    mlir::MLIRContext& mlir_context, const CollectiveEntrySpec& collective_spec,
    const std::optional<stream_executor::GpuComputeCapability>& gpu_cc,
    absl::FunctionRef<absl::Status(mlir::ImplicitLocOpBuilder&,
                                   xtile::EntryFuncOp)>
        emit_body);

// Reorders ragged-dot program IDs to keep the column operand block hot in L2
// when group_size > 1. Example: non-contracting ragged dot with group_size = 2
// -> groups two consecutive M-tiles before advancing N.
mlir::Value ApplyGroupSizeProgramIdRemapping(
    mlir::ImplicitLocOpBuilder& b, const HloFusionInstruction& fusion,
    const ::xla::TiledHloComputation& tiled_computation,
    const ::xla::Schedule& schedule, mlir::Value program_id,
    int64_t group_size);

// Evaluates a single-dimension symbolic expression of block id `pid` in
// `[0, num_pids)`. Returns constant 0 directly when `expr` is constant 0.
mlir::Value EvaluateBlockExpr(mlir::ImplicitLocOpBuilder& b, mlir::Value pid,
                              int64_t num_pids, SymbolicExpr expr);

// Runs `body(tile_in_block)` for each tile assigned to `pid`.
// Example: 10 tiles on 4 blocks -> blocks 0-1 run 3 tiles (0, 1, 2) and
// blocks 2-3 run 2 tiles (0, 1) inside an scf.for loop.
//  - `count_expr` is a 1-D symbolic expression of `pid` in `[0, num_pids)`,
//    bounded above by `max_count` (which must be > 0).
//  - `max_count == 1` and `count_expr` is constant 1 -> no loop, no guard;
//    calls `body(0)`.
//  - `max_count == 1` otherwise -> scf.if (count > 0), calls `body(0)`.
//  - `max_count > 1` -> scf.for from 0 to `count` stepping by 1.
//  - Leaves the builder's insertion point where it was on entry.
absl::Status EmitTileLoop(mlir::ImplicitLocOpBuilder& b, mlir::Value pid,
                          int64_t num_pids, SymbolicExpr count_expr,
                          int32_t max_count,
                          absl::FunctionRef<absl::Status(mlir::Value)> body);

// Emits one tile of a tiled computation and hands every root tile to `store`.
// Example: normal fusion inserts each root tile into its output buffer; a
// phased peer-op fusion collects sends or outputs to write.
//  - Binds full-tile sequential dims, emits tiled scans first, emits the root
//    region, invokes `store` for every root output, then closes any open scan
//    loop.
//  - In `store`, `output_index` is the output index within `root` and
//    `result_index` is the flat output index across all roots.
//  - Leaves the builder's insertion point where it was on entry.
absl::Status EmitTile(
    EmitterContext& emitter_ctx,
    absl::FunctionRef<absl::Status(
        const TiledHloInstruction& root, int64_t output_index,
        int64_t result_index, TensorValue value, const TileInfo& tile_info)>
        store);

}  // namespace xla::xtile

#endif  // XLA_CODEGEN_XTILE_CODEGEN_FUSION_EMITTER_H_
