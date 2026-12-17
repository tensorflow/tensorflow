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

#include <optional>
#include <vector>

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
absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> EmitXTileModule(
    absl::string_view fn_name, const HloFusionInstruction& fusion,
    const ::xla::TiledHloComputation& tiled_computation,
    mlir::MLIRContext& mlir_context, const CollectiveEntrySpec& collective_spec,
    const std::optional<stream_executor::GpuComputeCapability>& gpu_cc,
    int num_tiles_per_pid, bool is_cpu = false);

// Emits the instructions of one tiled HLO region and returns the tensors for
// `roots`. Example: neg(p0) region -> extracts p0, negates it, returns [neg].
// A tuple-shaped root, such as a variadic reduce, returns one tensor per
// result.
absl::StatusOr<std::vector<TensorValue>> EmitTiledComputation(
    EmitterContext& emitter_ctx, const ::xla::TiledHloRegion& region,
    absl::Span<const ::xla::TiledHloInstruction* const> roots);

// Binds sequential dims whose tile covers the full dim to 0.
// Example: reduce over dim 0 of f32[5,3] with tile size 5 -> binds dim 0 to 0.
absl::StatusOr<std::vector<ScopedSequentialDimBinding>>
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
    const ::xla::Schedule& schedule, mlir::Value program_id);

}  // namespace xla::xtile

#endif  // XLA_CODEGEN_XTILE_CODEGEN_FUSION_EMITTER_H_
