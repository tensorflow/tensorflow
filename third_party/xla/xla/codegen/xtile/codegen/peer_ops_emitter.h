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

#ifndef XLA_CODEGEN_XTILE_CODEGEN_PEER_OPS_EMITTER_H_
#define XLA_CODEGEN_XTILE_CODEGEN_PEER_OPS_EMITTER_H_

#include <cstdint>
#include <optional>
#include <variant>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "llvm/ADT/ArrayRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "xla/codegen/xtile/codegen/emitter_helpers.h"
#include "xla/codegen/xtile/ir/xtile_ops.h"
#include "xla/shape.h"

// Helpers that emit the GPU-to-GPU parts of an XTile kernel: writing a tile
// into a peer GPU's buffer and reading tiles that peers sent.

namespace xla::xtile {

// Where a tile goes in a peer scratch buffer.
struct PeerScratchOffsetParams {
  const Shape& shape;       // Shape of the whole scratch buffer.
  mlir::Value block_index;  // GPU slice index; null when dim 0 is not outer.
  // Launch counter for alternating two buffer copies; nullopt for single copy.
  std::optional<mlir::Value> kernel_epoch;
  int64_t scratch_buffer_alignment_bytes;
};

// Returns how far into a peer's scratch buffer a tile starts, in elements.
//
// Example: f32[2,4,8] on 2 GPUs (32 floats/slice, two copies):
//   copy 0: [ GPU 0: 0..31 ][ GPU 1: 32..63 ]
//   copy 1: [ GPU 0: 64..95 ][ GPU 1: 96..127 ]
//  - kernel_epoch = nullopt: one copy, so copy term is 0 (GPU slice only).
//  - kernel_epoch = epoch: two copies alternating by ((epoch - 1) % 2) * half.
//  - If dim 0 is outer in memory, adds block_index * slice_elems.
//  - Returns null Value when both GPU-slice and copy terms are 0.
absl::StatusOr<mlir::Value> ComputePeerScratchOffset(
    mlir::ImplicitLocOpBuilder& b, const PeerScratchOffsetParams& params);

// Tile shape and indexing inputs shared by send and receive.
struct PeerTile {
  const Shape& shape;                // Full scratch buffer shape, rank >= 1.
  mlir::RankedTensorType tile_type;  // Tile shape (dim 0 == 1) and dtype.
  mlir::ValueRange tile_offsets;     // [0] is peer GPU on send / src on read.
  llvm::ArrayRef<int64_t> tile_strides;
  std::optional<mlir::Value> kernel_epoch;  // Launch counter if two copies.
  int64_t scratch_buffer_alignment_bytes;
};

// Where EmitPeerOp gets the scratch buffer pointer from.
// Example: 4 GPUs, 2 exchanges (slots 0 and 1).
//
// - ScratchTable: one kernel argument per exchange, each a table of 4
//   pointers, one per GPU.
//     (%tbl0: memref<4xi64>, %tbl1: memref<4xi64>, ...)
//     slot 1, GPU 2 -> select_buffer %tbl1[2]
//
// - FlatScratchTable: one kernel argument holds every table back to back.
//     (%tbl: memref<8xi64>, ...)   // [slot 0: gpu 0..3][slot 1: gpu 0..3]
//     slot 1, GPU 2 -> select_buffer %tbl[1 * 4 + 2]
//   dynamic_slot_offset is set when one loop handles many same-shaped ops,
//   so the slot is only known at run time.
//
// - PreloadedScratch: not a kernel argument. The scratch pointer was loaded
//   once at kernel start, so no pointer load is needed here. Used when the
//   pointer is fixed for the whole block. Not used when one block sends to
//   several peers, or in same-shape loops.
struct PreloadedScratch {
  mlir::Value buffer;
};
struct ScratchTable {
  int64_t slot;
};
struct FlatScratchTable {
  int64_t slot;
  // Loop variable added to slot when one loop handles many same-shaped ops.
  std::optional<mlir::Value> dynamic_slot_offset;
};
using ScratchSource =
    std::variant<PreloadedScratch, ScratchTable, FlatScratchTable>;

// Writes value into the peer GPU's scratch buffer (first half of @all_to_all).
// Example: on 2 GPUs, GPU 0 writes its 1x16x16 tile into slot 0 on GPU 1.
absl::Status EmitPeerSend(mlir::ImplicitLocOpBuilder& b, xtile::EntryFuncOp fn,
                          const PeerTile& tile, const ScratchSource& source,
                          TensorValue value);

// Reads a tile from this GPU's own scratch buffer after the barrier.
// Example: after the barrier, GPU 1 reads peer 0's 1x16x16 tile from slot 0.
absl::StatusOr<TensorValue> EmitPeerReceive(mlir::ImplicitLocOpBuilder& b,
                                            xtile::EntryFuncOp fn,
                                            const PeerTile& tile,
                                            const ScratchSource& source);

}  // namespace xla::xtile

#endif  // XLA_CODEGEN_XTILE_CODEGEN_PEER_OPS_EMITTER_H_
