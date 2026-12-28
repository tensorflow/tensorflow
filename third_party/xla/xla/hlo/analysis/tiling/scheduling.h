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

#ifndef XLA_HLO_ANALYSIS_TILING_SCHEDULING_H_
#define XLA_HLO_ANALYSIS_TILING_SCHEDULING_H_

#include <cstdint>
#include <string>

#include "absl/log/check.h"
#include "absl/status/statusor.h"
#include "llvm/ADT/MapVector.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/tiling/tiled_hlo.h"

namespace xla {

struct Schedule {
  // Maps from the parallel dimension ID to the symbolic expression that depends
  // on the program ID and the tile ID.
  //
  // On GPU the program ID corresponds to the block ID and the tile ID
  // corresponds to the induction variable of the scf.for loop over the tiles
  // within the block.
  //
  // On CPU the program ID corresponds to the thread ID and the tile ID
  // corresponds to the induction variable of the scf.for loop over the tiles
  // within the thread.
  llvm::MapVector<int64_t, SymbolicExpr> dim_id_to_pid_expr;

  // The number of program IDs.
  int64_t num_pids = 0;

  // The number of tiles.
  int64_t num_tiles = 0;

  // How many tiles each block can handle in total. A block can handle fewer of
  // this computation's tiles, or none.
  int64_t num_tiles_per_pid = 0;

  // First tile of this computation handled by a block, as a function of the
  // block's index counted from the phase's first block.
  SymbolicExpr first_tile_for_pid_expr;

  // First tile inside the block's group (equals first_tile_for_pid_expr when
  // num_groups == 1).
  SymbolicExpr first_tile_in_group_expr;

  // Number of tiles handled by each group (equals num_tiles when
  // num_groups == 1).
  int64_t tiles_per_group = 0;

  // How many tiles a block handles for this computation, as a function of the
  // block's index counted from the phase's first block.
  SymbolicExpr num_tiles_for_pid_expr;

  // Block count of the fastest-varying component of the flat tile id, i.e. the
  // last of the block counts the tile id is delinearized over. 0 when the
  // schedule is not a plain row-major delinearization of a single flat grid.
  int64_t innermost_block_count = 0;

  // This allows GUnit to print the tile.
  template <typename Sink>
  friend void AbslStringify(Sink& sink, const Schedule& tiled_hlo) {
    sink.Append(tiled_hlo.ToString());
  }
  SymbolicExpr GetPidExpr(int64_t dim_id) const {
    auto it = dim_id_to_pid_expr.find(dim_id);
    CHECK(it != dim_id_to_pid_expr.end())
        << "Dimension ID " << dim_id << " not found in the schedule.";
    return it->second;
  }

  int64_t GetNumTilesPerPid() const { return num_tiles_per_pid; }
  SymbolicExpr GetFirstTileForPidExpr() const {
    return first_tile_for_pid_expr;
  }
  SymbolicExpr GetFirstTileInGroupExpr() const {
    return first_tile_in_group_expr;
  }
  SymbolicExpr GetNumTilesForPidExpr() const { return num_tiles_for_pid_expr; }

  std::string ToString() const;
};

// Returns a map from pid to the tile indices.
absl::StatusOr<Schedule> GetSchedule(
    const TiledHloComputation& tiled_computation,
    int32_t num_tiles_per_pid = 1);

// How to spread a computation's tiles over blocks: each block gets one
// unbroken run of tiles, and runs differ in length by at most one tile.
// Example: 10 tiles on 4 blocks -> 3, 3, 2, 2; start_block = 3 -> blocks 3, 0
// get 3.
//  - num_pids: number of blocks, > 0.
//  - num_groups: blocks are split into this many equal groups (one per GPU in
//    a collective), each spreading its own share of the tiles. > 0 and divides
//    num_pids.
//  - With num_groups > 1, each group gets an equal slice of group_dim:
//    4 columns, 2 groups -> group 0 gets columns 0-1, group 1 columns 2-3.
struct BlockRangeScheduleOptions {
  int32_t num_pids = 1;
  int32_t num_groups = 1;
  // Block inside each group that gets the group's first tile, in
  // [0, num_pids / num_groups). If tiles don't divide evenly, the extra tiles
  // go to start_block and the blocks after it, wrapping around.
  int32_t start_block = 0;
  // Which dim is split between groups, counted among parallel dims only.
  // Unused when num_groups == 1.
  int64_t group_dim = 0;
};

// Which tiles inside a group one block handles.
// Example: 10 tiles, 4 blocks, start_block 1 -> block 1 gets first = 0,
// count = 3; max_count = 3.
struct BlockTiles {
  SymbolicExpr first;
  SymbolicExpr count;
  int32_t max_count = 0;
};

// Returns which tiles in its group each block handles.
// Example: 2 GPUs, 8 blocks (4 per GPU), 10 tiles per GPU, start_block 1 ->
// blocks 1 and 5 get first = 0, count = 3; blocks 0 and 4 get first = 8,
// count = 2.
//  - `first` and `count` take the block's phase-local id as dimension 0.
//  - `options.group_dim` is ignored.
absl::StatusOr<BlockTiles> GetBlockTiles(
    const BlockRangeScheduleOptions& options, int64_t tiles_per_group,
    SymbolicExprContext* ctx);
// Requires RegisterSymbolicExprStorage(ctx).
absl::StatusOr<BlockTiles> GetBlockTiles(
    const BlockRangeScheduleOptions& options, int64_t tiles_per_group,
    mlir::MLIRContext* ctx);

// Builds the Schedule of one tiled computation on options.num_pids blocks
// split into options.num_groups groups.
absl::StatusOr<Schedule> GetScheduleForNumPids(
    const TiledHloComputation& tiled_computation,
    const BlockRangeScheduleOptions& options);

}  // namespace xla

#endif  // XLA_HLO_ANALYSIS_TILING_SCHEDULING_H_
