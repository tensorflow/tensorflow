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

#ifndef XLA_CODEGEN_TILING_SCHEDULING_H_
#define XLA_CODEGEN_TILING_SCHEDULING_H_

#include <cstdint>
#include <string>

#include "absl/log/check.h"
#include "absl/status/statusor.h"
#include "llvm/ADT/MapVector.h"
#include "xla/codegen/tiling/tiled_hlo.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_expr.h"

namespace xla::gpu {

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
  int64_t num_pids;

  // The number of tiles.
  int64_t num_tiles;

  // How many tiles each block can handle in total. A block can handle fewer of
  // this computation's tiles, or none.
  int64_t num_tiles_per_pid;

  // First tile of this computation handled by a block, as a function of the
  // block's index counted from the phase's first block.
  SymbolicExpr first_tile_for_pid_expr;

  // How many tiles a block handles for this computation, as a function of the
  // block's index counted from the phase's first block.
  SymbolicExpr num_tiles_for_pid_expr;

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
  SymbolicExpr GetNumTilesForPidExpr() const { return num_tiles_for_pid_expr; }

  std::string ToString() const;
};

// Returns a map from pid to the tile indices.
absl::StatusOr<Schedule> GetSchedule(
    const TiledHloComputation& tiled_computation,
    int32_t num_tiles_per_pid = 1);

// Several tiled computations can share the same blocks, with their tiles
// placed one after another. A tiled computation here is one output and the
// ops that produce it, e.g. one output of a variadic all-gather.
//
// Example: computations A and B share 8 blocks, in 2 groups of 4 (one group
// per peer GPU). Each block handles 4 tiles in total. A has 5 tiles per group
// and B has 10. Group 0 (group 1 looks the same):
//
//   block 0:  [A A A A]
//   block 1:  [A B B B]
//   block 2:  [B B B B]
//   block 3:  [B B B .]
//
//   A: num_preceding_tiles 0, blocks get 4, 1, 0, 0 tiles
//   B: num_preceding_tiles 5, blocks get 0, 3, 4, 3 tiles
//   (If B had 6 tiles, blocks would get 0, 3, 3, 0.)
struct BlockRangeScheduleOptions {
  // The number of blocks in the phase: 8 in the example.
  int32_t num_pids = 1;

  // How many tiles each block handles in total, across all computations that
  // share the blocks: 4 in the example. A block can handle fewer of this
  // computation's tiles, or none.
  int32_t num_tiles_per_pid = 1;

  // How many tiles of earlier computations come before this one in each
  // group: 5 for B in the example (A's 5 tiles). 0 for the first computation.
  int64_t num_preceding_tiles = 0;

  // Number of block groups: 2 in the example. All computations share the
  // same groups, so 2 peers means 2 groups however many computations there
  // are. Groups have the same size because block 1 of group 0 on one GPU
  // pairs up with block 1 of group 1 on the peer GPU.
  int32_t num_groups = 1;
};

// Builds the Schedule of one tiled computation (A or B in the example above)
// on `options.num_pids` blocks split into `options.num_groups` groups.
absl::StatusOr<Schedule> GetScheduleForNumPids(
    const TiledHloComputation& tiled_computation,
    const BlockRangeScheduleOptions& options);

}  // namespace xla::gpu

namespace xla {
using ::xla::gpu::GetSchedule;
using ::xla::gpu::Schedule;
}  // namespace xla

#endif  // XLA_CODEGEN_TILING_SCHEDULING_H_
