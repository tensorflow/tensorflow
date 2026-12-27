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

#include "xla/hlo/analysis/tiling/scheduling.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/hlo/analysis/indexing/symbolic_map.h"
#include "xla/hlo/analysis/indexing_test_utils.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/tiling/tile.h"
#include "xla/hlo/analysis/tiling/tiled_hlo.h"
#include "xla/hlo/analysis/tiling/tiling_space.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/utils/hlo_traversal.h"

namespace xla {
namespace {

using absl_testing::IsOkAndHolds;
using absl_testing::StatusIs;
using mlir::MLIRContext;
using testing::ElementsAreArray;
using testing::HasSubstr;

}  // namespace

MATCHER_P(MatchSchedule, schedule_string, "") {
  return ExplainMatchResult(
      true, ApproximateMatch(schedule_string, arg.ToString()), result_listener);
}

class SchedulingTest : public HloHardwareIndependentTestBase {
 public:
  SchedulingTest() : HloHardwareIndependentTestBase() {
    RegisterSymbolicExprStorage(&mlir_context_);
  }

  HloInstruction* ParseAndGetRoot(absl::string_view hlo_string) {
    auto module_or = ParseAndReturnVerifiedModule(hlo_string);
    CHECK_OK(module_or);
    module_ = std::move(module_or.value());
    return module_->entry_computation()->root_instruction();
  }

  absl::StatusOr<TiledHloComputation> ParseAndTile(
      absl::string_view hlo_string, absl::Span<const int64_t> tile_sizes = {}) {
    HloInstruction* root = ParseAndGetRoot(hlo_string);
    auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
    ABSL_ASSIGN_OR_RETURN(auto tiling_space,
                     TilingSpace::Create(*fusion_adaptor, &mlir_context_));
    if (!tile_sizes.empty()) {
      ABSL_RETURN_IF_ERROR(tiling_space->AssignTileSizes(tile_sizes));
    }
    ABSL_ASSIGN_OR_RETURN(
        TiledHloComputation tiled_computation,
        TiledHloComputation::Tile(*fusion_adaptor, std::move(tiling_space)));
    tiled_computation.Simplify();
    tiled_computation.SortInstructionsPostOrder();
    return tiled_computation;
  }

  mlir::MLIRContext mlir_context_;
  std::unique_ptr<VerifiedHloModule> module_;
};

TEST_F(SchedulingTest, OnlyParallelDimensionsTwoTilesPerProgramId) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"(
    fusion {
      p0 = f32[2,97]{1,0} parameter(0)
      p1 = f32[2,97]{1,0} parameter(1)
      ROOT subtract = f32[2,97]{1,0} subtract(p0, p1)
    }
    ENTRY main {
      p0 = f32[2,97]{1,0} parameter(0)
      p1 = f32[2,97]{1,0} parameter(1)
      ROOT fusion = f32[2,97]{1,0} fusion(p0, p1), kind=kLoop, calls=fusion
    })",
                                    {1, 32}));
  auto scheduling = GetSchedule(tiled_computation, 2);
  EXPECT_THAT(scheduling,
              IsOkAndHolds(MatchSchedule("d0 -> (pid * 2 + tid) / 4, "
                                         "d1 -> (pid * 2 + tid) mod 4, "
                                         "num_pids=4, num_tiles=8")));
}

TEST_F(SchedulingTest, OnlyParallelDimensionsThreeTilesPerProgramId) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"(
    fusion {
      p0 = f32[2,97]{1,0} parameter(0)
      p1 = f32[2,97]{1,0} parameter(1)
      ROOT subtract = f32[2,97]{1,0} subtract(p0, p1)
    }
    ENTRY main {
      p0 = f32[2,97]{1,0} parameter(0)
      p1 = f32[2,97]{1,0} parameter(1)
      ROOT fusion = f32[2,97]{1,0} fusion(p0, p1), kind=kLoop, calls=fusion
    })",
                                    {1, 32}));
  auto scheduling = GetSchedule(tiled_computation, 3);
  EXPECT_THAT(scheduling,
              IsOkAndHolds(MatchSchedule("d0 -> (pid * 3 + tid) / 4, "
                                         "d1 -> (pid * 3 + tid) mod 4, "
                                         "num_pids=3, num_tiles=8")));
}

TEST_F(SchedulingTest, OnlyParallelDimensions) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"(
    fusion {
      p0 = f32[2,97]{1,0} parameter(0)
      p1 = f32[2,97]{1,0} parameter(1)
      ROOT subtract = f32[2,97]{1,0} subtract(p0, p1)
    }
    ENTRY main {
      p0 = f32[2,97]{1,0} parameter(0)
      p1 = f32[2,97]{1,0} parameter(1)
      ROOT fusion = f32[2,97]{1,0} fusion(p0, p1), kind=kLoop, calls=fusion
    })",
                                    {1, 32}));
  auto scheduling = GetSchedule(tiled_computation);
  EXPECT_THAT(scheduling,
              IsOkAndHolds(MatchSchedule("d0 -> pid / 4, d1 -> pid mod 4, "
                                         "num_pids=8, num_tiles=8")));
}

TEST_F(SchedulingTest, ReductionsAndContractionsAreNotSupported) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"(
    max {
      p1 = f32[] parameter(1)
      p0 = f32[] parameter(0)
      ROOT m = f32[] maximum(p0, p1)
    }
    fusion {
      p0 = f32[2,97]{1,0} parameter(0)
      constant = f32[] constant(-inf)
      reduce = f32[2] reduce(p0, constant), dimensions={1}, to_apply=max
      broadcast = f32[2,97]{1,0} broadcast(reduce), dimensions={0}
      ROOT subtract = f32[2,97]{1,0} subtract(p0, broadcast)
    }
    ENTRY main {
      p0 = f32[2,97]{1,0} parameter(0)
      ROOT fusion = f32[2,97]{1,0} fusion(p0), kind=kLoop, calls=fusion
    })",
                                    {1, 32, /*reduction_tile_size=*/8}));
  EXPECT_THAT(GetSchedule(tiled_computation),
              IsOkAndHolds(MatchSchedule("d0 -> pid / 4, d1 -> pid mod 4, "
                                         "num_pids=8, num_tiles=8")));
}

TEST_F(SchedulingTest, GetDotPermutationMultipleBatchDims) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"(
    fusion {
      p0 = f32[2,3,16,128]{3,2,1,0} parameter(0)
      p1 = f32[2,3,128,4096]{3,2,1,0} parameter(1)
      ROOT dot = f32[2,3,16,4096]{3,2,1,0} dot(p0, p1),
        lhs_batch_dims={0,1}, lhs_contracting_dims={3},
        rhs_batch_dims={0,1}, rhs_contracting_dims={2}
    }
    ENTRY main {
      p0 = f32[2,3,16,128]{3,2,1,0} parameter(0)
      p1 = f32[2,3,128,4096]{3,2,1,0} parameter(1)
      ROOT fusion = f32[2,3,16,4096]{3,2,1,0} fusion(p0, p1), kind=kLoop, calls=fusion
    })",
                                    {1, 1, 8, 64, 32}));
  // d0, d1 are batch. d2 is m, d3 is n.
  EXPECT_THAT(
      GetSchedule(tiled_computation),
      IsOkAndHolds(MatchSchedule("d0 -> pid / 384, d1 -> (pid mod 384) / 128, "
                                 "d2 -> pid mod 384 mod 128 mod 2, "
                                 "d3 -> (pid mod 384 mod 128) / 2, "
                                 "num_pids=768, num_tiles=768")));
}

// kRaggedNonContracting M/N swap heuristic:
// When M_avg = M_total/G < N, the scheduler traverses N more slowly
// so that LHS activation tiles (size M_avg) stay in L2 cache.
//
// Shapes: LHS f32[64,256] (M=64,K=256), RHS f32[8,256,128] (G=8,K=256,N=128)
//   group_sizes s32[8], output f32[64,128]
//   M_avg = 64/8 = 8 < N = 128  →  swap M and N traversal order.
//
// TilingSpace:
//   dim 0: M=64   kParallel
//   dim 1: N=128  kParallel
//   dim 2: G=8    kSequential  (G outer loop, tile_size=1)
//   dim 3: K=256  kSequential  (K inner loop, tile_size=32)
//
// Tile sizes: [BLOCK_M=8, BLOCK_N=16, tile_G=1, BLOCK_K=32]
//   M blocks = 64/8 = 8, N blocks = 128/16 = 8, total = 64 tiles.
//
// Without swap: d0(M) is outer (slower), d1(N) is inner (faster).
// With swap:    d1(N) is outer (slower), d0(M) is inner (faster).
//   → d0 → pid % 8, d1 → pid / 8.
TEST_F(SchedulingTest, GetRaggedDotNonContractingPermutationSwapsMN) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"(
    fusion {
      lhs = f32[64,256] parameter(0)
      rhs = f32[8,256,128] parameter(1)
      gs  = s32[8] parameter(2)
      ROOT rd = f32[64,128] ragged-dot(lhs, rhs, gs),
          lhs_contracting_dims={1}, rhs_contracting_dims={1},
          lhs_ragged_dims={0}, rhs_group_dims={0}
    }
    ENTRY main {
      p0 = f32[64,256] parameter(0)
      p1 = f32[8,256,128] parameter(1)
      p2 = s32[8] parameter(2)
      ROOT fusion = f32[64,128] fusion(p0, p1, p2), kind=kLoop, calls=fusion
    })",
                                    {8, 16, 1, 32}));
  // M_avg = 8 < N = 128 → swap: N outer (slower), M inner (faster).
  EXPECT_THAT(
      GetSchedule(tiled_computation),
      IsOkAndHolds(MatchSchedule(
          "d0 -> pid mod 8, d1 -> pid / 8, num_pids=64, num_tiles=64")));
}

// When M_avg >= N, no swap is beneficial (LHS is the larger operand).
// Shapes: LHS f32[512,256] (M=512,K=256), RHS f32[8,256,64] (G=8,K=256,N=64)
//   M_avg = 512/8 = 64 >= N = 64  →  no swap (condition is M_avg < N).
// Tile sizes: [BLOCK_M=32, BLOCK_N=32, tile_G=1, BLOCK_K=32]
//   M blocks = 512/32 = 16, N blocks = 64/32 = 2, total = 32 tiles.
TEST_F(SchedulingTest, GetRaggedDotNonContractingPermutationNoSwapWhenMGeN) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"(
    fusion {
      lhs = f32[512,256] parameter(0)
      rhs = f32[8,256,64] parameter(1)
      gs  = s32[8] parameter(2)
      ROOT rd = f32[512,64] ragged-dot(lhs, rhs, gs),
          lhs_contracting_dims={1}, rhs_contracting_dims={1},
          lhs_ragged_dims={0}, rhs_group_dims={0}
    }
    ENTRY main {
      p0 = f32[512,256] parameter(0)
      p1 = f32[8,256,64] parameter(1)
      p2 = s32[8] parameter(2)
      ROOT fusion = f32[512,64] fusion(p0, p1, p2), kind=kLoop, calls=fusion
    })",
                                    {32, 32, 1, 32}));
  // M_avg = 64 >= N = 64 → no swap: d0(M) outer (slower), d1(N) inner (faster).
  EXPECT_THAT(
      GetSchedule(tiled_computation),
      IsOkAndHolds(MatchSchedule(
          "d0 -> pid / 2, d1 -> pid mod 2, num_pids=32, num_tiles=32")));
}

// d0 and d4 share the peer index (pid / 4); output 1 is padded on d5.
TEST_F(SchedulingTest, VariadicAllGatherSharesPeerIndex) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"(
    f {
      p0 = f32[1,2,8,16] parameter(0)
      p1 = s32[1,2] parameter(1)
      ag = (f32[4,2,8,16], s32[4,2]) all-gather(p0, p1),
        replica_groups={{0,1,2,3}}, dimensions={0}
      gte0 = f32[4,2,8,16] get-tuple-element(ag), index=0
      gte1 = s32[4,2] get-tuple-element(ag), index=1
      ROOT t = (f32[4,2,8,16], s32[4,2]) tuple(gte0, gte1)
    }

    ENTRY e {
      arg0 = f32[1,2,8,16] parameter(0)
      arg1 = s32[1,2] parameter(1)
      ROOT fusion = (f32[4,2,8,16], s32[4,2]) fusion(arg0, arg1),
        kind=kCustom, calls=f
    })",
                                    {1, 1, 4, 16, 1, 1}));
  EXPECT_THAT(GetSchedule(tiled_computation),
              IsOkAndHolds(MatchSchedule(
                  "d0 -> pid / 4, d1 -> (pid mod 4) / 2, "
                  "d2 -> pid mod 4 mod 2, d3 -> 0, "
                  "d4 -> pid / 4 + ((pid mod 4) / 2) * 8, d5 -> pid mod 4, "
                  "num_pids=16, num_tiles=16")));
}

TEST_F(SchedulingTest, VariadicAllGatherNonZeroGatherDim) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"(
    f {
      p0 = f32[2,1,16] parameter(0)
      p1 = s32[2,1] parameter(1)
      ag = (f32[2,4,16], s32[2,4]) all-gather(p0, p1),
        replica_groups={{0,1,2,3}}, dimensions={1}
      gte0 = f32[2,4,16] get-tuple-element(ag), index=0
      gte1 = s32[2,4] get-tuple-element(ag), index=1
      ROOT t = (f32[2,4,16], s32[2,4]) tuple(gte0, gte1)
    }

    ENTRY e {
      arg0 = f32[2,1,16] parameter(0)
      arg1 = s32[2,1] parameter(1)
      ROOT fusion = (f32[2,4,16], s32[2,4]) fusion(arg0, arg1),
        kind=kCustom, calls=f
    })",
                                    {1, 1, 8, 1, 1}));
  EXPECT_THAT(
      GetSchedule(tiled_computation),
      IsOkAndHolds(MatchSchedule("d0 -> (pid mod 4) / 2, d1 -> pid / 4, "
                                 "d2 -> pid mod 4 mod 2, d3 -> pid mod 4, "
                                 "d4 -> pid / 4 + ((pid mod 4) / 2) * 8, "
                                 "num_pids=16, num_tiles=16")));
}

// Output 1 has no private dims; padded tiles push d2 past the last peer.
TEST_F(SchedulingTest, VariadicAllGatherOutputWithoutPrivateDimsIsPadded) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"(
    f {
      p0 = s32[1,2] parameter(0)
      p1 = s32[1] parameter(1)
      ag = (s32[4,2], s32[4]) all-gather(p0, p1),
        replica_groups={{0,1,2,3}}, dimensions={0}
      gte0 = s32[4,2] get-tuple-element(ag), index=0
      gte1 = s32[4] get-tuple-element(ag), index=1
      ROOT t = (s32[4,2], s32[4]) tuple(gte0, gte1)
    }

    ENTRY e {
      arg0 = s32[1,2] parameter(0)
      arg1 = s32[1] parameter(1)
      ROOT fusion = (s32[4,2], s32[4]) fusion(arg0, arg1), kind=kCustom,
        calls=f
    })",
                                    {1, 1, 1}));
  EXPECT_THAT(GetSchedule(tiled_computation),
              IsOkAndHolds(MatchSchedule("d0 -> pid / 2, d1 -> pid mod 2, "
                                         "d2 -> pid / 2 + (pid mod 2) * 4, "
                                         "num_pids=8, num_tiles=8")));
}

// Output 1's single-tile private dim (d3) cannot mask; d2 is pushed out of
// bounds.
TEST_F(SchedulingTest, VariadicAllGatherOutputWithSingleTileIsPadded) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"(
    f {
      p0 = s32[1,2] parameter(0)
      p1 = s32[1,1] parameter(1)
      ag = (s32[4,2], s32[4,1]) all-gather(p0, p1),
        replica_groups={{0,1,2,3}}, dimensions={0}
      gte0 = s32[4,2] get-tuple-element(ag), index=0
      gte1 = s32[4,1] get-tuple-element(ag), index=1
      ROOT t = (s32[4,2], s32[4,1]) tuple(gte0, gte1)
    }

    ENTRY e {
      arg0 = s32[1,2] parameter(0)
      arg1 = s32[1,1] parameter(1)
      ROOT fusion = (s32[4,2], s32[4,1]) fusion(arg0, arg1), kind=kCustom,
        calls=f
    })",
                                    {1, 1, 1, 1}));
  EXPECT_THAT(GetSchedule(tiled_computation),
              IsOkAndHolds(MatchSchedule("d0 -> pid / 2, d1 -> pid mod 2, "
                                         "d2 -> pid / 2 + (pid mod 2) * 4, "
                                         "d3 -> pid mod 2, "
                                         "num_pids=8, num_tiles=8")));
}

// Six outputs with 2..10 tiles/peer share peer index `pid / 10`.
TEST_F(SchedulingTest, VariadicAllGatherWithMixedTileCounts) {
  ASSERT_OK_AND_ASSIGN(
      const TiledHloComputation tiled_computation,
      ParseAndTile(R"(
    f {
      p0 = f32[1,163840] parameter(0)
      p1 = pred[1,256] parameter(1)
      p2 = s32[1,512] parameter(2)
      p3 = pred[1,2] parameter(3)
      p4 = pred[1,2] parameter(4)
      p5 = s32[1,16] parameter(5)
      ag = (f32[4,163840], pred[4,256], s32[4,512], pred[4,2], pred[4,2],
        s32[4,16]) all-gather(p0, p1, p2, p3, p4, p5),
        replica_groups={{0,1,2,3}}, dimensions={0}
      gte0 = f32[4,163840] get-tuple-element(ag), index=0
      gte1 = pred[4,256] get-tuple-element(ag), index=1
      gte2 = s32[4,512] get-tuple-element(ag), index=2
      gte3 = pred[4,2] get-tuple-element(ag), index=3
      gte4 = pred[4,2] get-tuple-element(ag), index=4
      gte5 = s32[4,16] get-tuple-element(ag), index=5
      ROOT t = (f32[4,163840], pred[4,256], s32[4,512], pred[4,2], pred[4,2],
        s32[4,16]) tuple(gte0, gte1, gte2, gte3, gte4, gte5)
    }

    ENTRY e {
      p0 = f32[1,163840] parameter(0)
      p1 = pred[1,256] parameter(1)
      p2 = s32[1,512] parameter(2)
      p3 = pred[1,2] parameter(3)
      p4 = pred[1,2] parameter(4)
      p5 = s32[1,16] parameter(5)
      ROOT fusion = (f32[4,163840], pred[4,256], s32[4,512], pred[4,2],
        pred[4,2], s32[4,16]) fusion(p0, p1, p2, p3, p4, p5), kind=kCustom,
        calls=f
    })",
                   {1, 16384, 1, 64, 1, 128, 1, 1, 1, 1, 1, 4}));
  EXPECT_THAT(
      GetSchedule(tiled_computation),
      IsOkAndHolds(MatchSchedule(
          "d0 -> pid / 10, d1 -> pid mod 10, "
          "d2 -> pid / 10 + ((pid mod 10) / 4) * 16, d3 -> pid mod 10, "
          "d4 -> pid / 10 + ((pid mod 10) / 4) * 16, d5 -> pid mod 10, "
          "d6 -> pid / 10 + ((pid mod 10) / 2) * 8, d7 -> pid mod 10, "
          "d8 -> pid / 10 + ((pid mod 10) / 2) * 8, d9 -> pid mod 10, "
          "d10 -> pid / 10 + ((pid mod 10) / 4) * 16, d11 -> pid mod 10, "
          "num_pids=40, num_tiles=40")));
}

TEST_F(SchedulingTest, VariadicAllGatherTileSpanningPeersIsRejected) {
  HloInstruction* root = ParseAndGetRoot(R"(
    f {
      p0 = f32[1,8,16] parameter(0)
      p1 = s32[1,8] parameter(1)
      ag = (f32[4,8,16], s32[4,8]) all-gather(p0, p1),
        replica_groups={{0,1,2,3}}, dimensions={0}
      gte0 = f32[4,8,16] get-tuple-element(ag), index=0
      gte1 = s32[4,8] get-tuple-element(ag), index=1
      ROOT t = (f32[4,8,16], s32[4,8]) tuple(gte0, gte1)
    }

    ENTRY e {
      arg0 = f32[1,8,16] parameter(0)
      arg1 = s32[1,8] parameter(1)
      ROOT fusion = (f32[4,8,16], s32[4,8]) fusion(arg0, arg1),
        kind=kCustom, calls=f
    })");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(auto tiling_space,
                       TilingSpace::Create(*fusion_adaptor, &mlir_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({2, 8, 16, 1, 8}));
  EXPECT_THAT(
      TiledHloComputation::Tile(*fusion_adaptor, std::move(tiling_space)),
      StatusIs(absl::StatusCode::kUnimplemented,
               HasSubstr("expected tile size to divide per-rank size")));
}

// Both outputs have 2 gather tiles/peer; output 1 is padded past the last peer.
TEST_F(SchedulingTest, VariadicAllGatherMultipleTilesPerPeerOnGatherDim) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"(
    f {
      p0 = f32[4,16] parameter(0)
      p1 = s32[2] parameter(1)
      ag = (f32[16,16], s32[8]) all-gather(p0, p1),
        replica_groups={{0,1,2,3}}, dimensions={0}
      gte0 = f32[16,16] get-tuple-element(ag), index=0
      gte1 = s32[8] get-tuple-element(ag), index=1
      ROOT t = (f32[16,16], s32[8]) tuple(gte0, gte1)
    }

    ENTRY e {
      arg0 = f32[4,16] parameter(0)
      arg1 = s32[2] parameter(1)
      ROOT fusion = (f32[16,16], s32[8]) fusion(arg0, arg1),
        kind=kCustom, calls=f
    })",
                                    {2, 8, 1}));
  EXPECT_THAT(
      GetSchedule(tiled_computation),
      IsOkAndHolds(MatchSchedule(
          "d0 -> (pid / 4) * 2 + pid mod 4 mod 2, d1 -> (pid mod 4) / 2, "
          "d2 -> (pid / 4) * 2 + pid mod 4 + ((pid mod 4) / 2) * 8, "
          "num_pids=16, num_tiles=16")));
}

TEST_F(SchedulingTest,
       InteriorVariadicAllGatherConsumedByElementwiseSharesPeerIndex) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"(
    f {
      p0 = f32[2,16] parameter(0)
      p1 = s32[4] parameter(1)
      ag = (f32[8,16], s32[16]) all-gather(p0, p1),
        replica_groups={{0,1,2,3}}, dimensions={0}
      gte0 = f32[8,16] get-tuple-element(ag), index=0
      gte1 = s32[16] get-tuple-element(ag), index=1
      c0 = bf16[8,16] convert(gte0)
      c1 = f32[16] convert(gte1)
      ROOT t = (bf16[8,16], f32[16]) tuple(c0, c1)
    }

    ENTRY e {
      arg0 = f32[2,16] parameter(0)
      arg1 = s32[4] parameter(1)
      ROOT fusion = (bf16[8,16], f32[16]) fusion(arg0, arg1),
        kind=kCustom, calls=f
    })",
                                    {2, 8, 2}));
  EXPECT_THAT(GetSchedule(tiled_computation),
              IsOkAndHolds(MatchSchedule("d0 -> pid / 2, d1 -> pid mod 2, "
                                         "d2 -> (pid / 2) * 2 + pid mod 2, "
                                         "num_pids=8, num_tiles=8")));
}

TEST_F(SchedulingTest, VariadicAllGatherWithDotProducersSharesPeerIndex) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"(
    f {
      lhs0 = f32[2,8] parameter(0)
      rhs0 = f32[8,16] parameter(1)
      lhs1 = f32[4,8] parameter(2)
      rhs1 = f32[8,32] parameter(3)
      dot0 = f32[2,16] dot(lhs0, rhs0),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
      dot1 = f32[4,32] dot(lhs1, rhs1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
      ag = (f32[8,16], f32[16,32]) all-gather(dot0, dot1),
        replica_groups={{0,1,2,3}}, dimensions={0}
      gte0 = f32[8,16] get-tuple-element(ag), index=0
      gte1 = f32[16,32] get-tuple-element(ag), index=1
      ROOT t = (f32[8,16], f32[16,32]) tuple(gte0, gte1)
    }

    ENTRY e {
      lhs0 = f32[2,8] parameter(0)
      rhs0 = f32[8,16] parameter(1)
      lhs1 = f32[4,8] parameter(2)
      rhs1 = f32[8,32] parameter(3)
      ROOT fusion = (f32[8,16], f32[16,32]) fusion(lhs0, rhs0, lhs1, rhs1),
        kind=kCustom, calls=f
    })",
                                    {2, 8, 2, 16, 8, 8}));
  EXPECT_THAT(
      GetSchedule(tiled_computation),
      IsOkAndHolds(MatchSchedule(
          "d0 -> pid / 4 + ((pid mod 4) / 2) * 8, d1 -> pid mod 4, "
          "d2 -> (pid / 4) * 2 + pid mod 4 mod 2, d3 -> (pid mod 4) / 2, "
          "num_pids=16, num_tiles=16")));
}

// Replica dims d4 and d5 share `pid / 2`; root 1 is padded on d5.
TEST_F(SchedulingTest, VariadicReduceScatterSharesShardIndex) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"(
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }

    f {
      p0 = f32[4,64] parameter(0)
      p1 = f32[4,1] parameter(1)
      rs = (f32[2,64], f32[2,1]) reduce-scatter(p0, p1),
        replica_groups={{0,1}}, dimensions={0}, to_apply=add
      gte0 = f32[2,64] get-tuple-element(rs), index=0
      gte1 = f32[2,1] get-tuple-element(rs), index=1
      ROOT t = (f32[2,64], f32[2,1]) tuple(gte0, gte1)
    }

    ENTRY e {
      arg0 = f32[4,64] parameter(0)
      arg1 = f32[4,1] parameter(1)
      ROOT fusion = (f32[2,64], f32[2,1]) fusion(arg0, arg1),
        kind=kCustom, calls=f
    })",
                                    {1, 32, 1, 1}));
  EXPECT_THAT(
      GetSchedule(tiled_computation),
      IsOkAndHolds(MatchSchedule(
          "d0 -> (pid mod 2) / 2, d1 -> pid mod 2 mod 2, d2 -> pid mod 2, "
          "d3 -> 0, d4 -> pid / 2, d5 -> pid / 2 + (pid mod 2) * 2, "
          "num_pids=4, num_tiles=4")));
}

// Output 0 has 2 scattered tiles/shard on d0; d4 and d5 carry the peer index.
TEST_F(SchedulingTest, VariadicReduceScatterMultipleTilesPerShard) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"(
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }

    f {
      p0 = f32[8,64] parameter(0)
      p1 = f32[8,1] parameter(1)
      rs = (f32[4,64], f32[4,1]) reduce-scatter(p0, p1),
        replica_groups={{0,1}}, dimensions={0}, to_apply=add
      gte0 = f32[4,64] get-tuple-element(rs), index=0
      gte1 = f32[4,1] get-tuple-element(rs), index=1
      ROOT t = (f32[4,64], f32[4,1]) tuple(gte0, gte1)
    }

    ENTRY e {
      arg0 = f32[8,64] parameter(0)
      arg1 = f32[8,1] parameter(1)
      ROOT fusion = (f32[4,64], f32[4,1]) fusion(arg0, arg1),
        kind=kCustom, calls=f
    })",
                                    {1, 64, 2, 1}));
  EXPECT_THAT(GetSchedule(tiled_computation),
              IsOkAndHolds(MatchSchedule(
                  "d0 -> pid mod 2, d1 -> 0, d2 -> pid mod 2, d3 -> 0, "
                  "d4 -> pid / 2, d5 -> pid / 2 + (pid mod 2) * 2, "
                  "num_pids=4, num_tiles=4")));
}

TEST_F(SchedulingTest, VariadicReduceScatterWithDotProducers) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"(
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }

    f {
      lhs0 = f32[16,8] parameter(0)
      rhs0 = f32[8,16] parameter(1)
      lhs1 = f32[32,8] parameter(2)
      rhs1 = f32[8,32] parameter(3)
      dot0 = f32[16,16] dot(lhs0, rhs0),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
      dot1 = f32[32,32] dot(lhs1, rhs1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
      rs = (f32[4,16], f32[8,32]) reduce-scatter(dot0, dot1),
        replica_groups={{0,1,2,3}}, dimensions={0}, to_apply=add
      gte0 = f32[4,16] get-tuple-element(rs), index=0
      gte1 = f32[8,32] get-tuple-element(rs), index=1
      ROOT t = (f32[4,16], f32[8,32]) tuple(gte0, gte1)
    }

    ENTRY e {
      lhs0 = f32[16,8] parameter(0)
      rhs0 = f32[8,16] parameter(1)
      lhs1 = f32[32,8] parameter(2)
      rhs1 = f32[8,32] parameter(3)
      ROOT fusion = (f32[4,16], f32[8,32]) fusion(lhs0, rhs0, lhs1, rhs1),
        kind=kCustom, calls=f
    })",
                                    {1, 8, 1, 16, 8, 8}));
  EXPECT_THAT(GetSchedule(tiled_computation),
              IsOkAndHolds(MatchSchedule(
                  "d0 -> (pid mod 4) / 2, d1 -> pid mod 4 mod 2, "
                  "d2 -> (pid mod 4) / 2, d3 -> pid mod 4 mod 2, "
                  "d4 -> pid / 4 + ((pid mod 4) / 2) * 8, d5 -> pid / 4, "
                  "num_pids=16, num_tiles=16")));
}

TEST_F(SchedulingTest, TwoShotAllGatherSchedulesReplicaDimension) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"(
    f {
      p0 = f32[6,2] parameter(0)
      ROOT ag = f32[6,8] all-gather(p0),
        replica_groups={{0,1,2,3}}, dimensions={1},
        backend_config={"collective_backend_config":{"kernel_strategy":"KERNEL_STRATEGY_TRITON_TWO_SHOT"}}
    }

    ENTRY e {
      arg0 = f32[6,2] parameter(0)
      ROOT fusion = f32[6,8] fusion(arg0), kind=kCustom, calls=f
    })",
                                    {2, 1}));
  EXPECT_THAT(GetSchedule(tiled_computation),
              IsOkAndHolds(
                  MatchSchedule("d0 -> (pid mod 6) / 2, d1 -> pid mod 6 mod 2, "
                                "d2 -> pid / 6, num_pids=24, num_tiles=24")));
}

TEST_F(SchedulingTest, SingleOperandReduceScatterReplicaDimension) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"(
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }

    f {
      p0 = f32[8,64] parameter(0)
      ROOT rs = f32[4,64] reduce-scatter(p0),
        replica_groups={{0,1}}, dimensions={0}, to_apply=add
    }

    ENTRY e {
      arg0 = f32[8,64] parameter(0)
      ROOT fusion = f32[4,64] fusion(arg0), kind=kCustom, calls=f
    })",
                                    {1, 32}));
  EXPECT_THAT(GetSchedule(tiled_computation),
              IsOkAndHolds(
                  MatchSchedule("d0 -> (pid mod 4) / 2, d1 -> pid mod 4 mod 2, "
                                "d2 -> pid / 4, num_pids=8, num_tiles=8")));
}

// Output 1 (`f32[1,4]`, tile `[1, 1]`) has 2 tiles/peer along scatter dim 1;
// padded programs push d5 by `((pid mod 4) / 2) * 4` past the last peer.
TEST_F(SchedulingTest,
       VariadicReduceScatterPaddedOutputWithTiledScatterDimIsMasked) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"(
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }

    f {
      p0 = f32[1,32] parameter(0)
      p1 = f32[1,8] parameter(1)
      rs = (f32[1,16], f32[1,4]) reduce-scatter(p0, p1),
        replica_groups={{0,1}}, dimensions={1}, to_apply=add
      gte0 = f32[1,16] get-tuple-element(rs), index=0
      gte1 = f32[1,4] get-tuple-element(rs), index=1
      ROOT t = (f32[1,16], f32[1,4]) tuple(gte0, gte1)
    }

    ENTRY e {
      arg0 = f32[1,32] parameter(0)
      arg1 = f32[1,8] parameter(1)
      ROOT fusion = (f32[1,16], f32[1,4]) fusion(arg0, arg1),
        kind=kCustom, calls=f
    })",
                                    {1, 2, 1, 1}));
  EXPECT_THAT(GetSchedule(tiled_computation),
              IsOkAndHolds(MatchSchedule(
                  "d0 -> (pid mod 4) / 4, d1 -> pid mod 4 mod 4, "
                  "d2 -> (pid mod 4) / 2, d3 -> pid mod 4 mod 2, "
                  "d4 -> pid / 4, d5 -> pid / 4 + ((pid mod 4) / 2) * 4, "
                  "num_pids=8, num_tiles=8")));
}

// Output 1 (`f32[4,1]`, tile `[1, 1]`) has 2 tiles/peer along scatter dim 0;
// padded programs push d4 by `((pid mod 4) / 2) * 4` past the last peer.
TEST_F(SchedulingTest,
       VariadicReduceScatterPaddedInputWithTiledScatterDimIsMasked) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"(
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }

    f {
      p0 = f32[32] parameter(0)
      p1 = f32[8,1] parameter(1)
      rs = (f32[16], f32[4,1]) reduce-scatter(p0, p1),
        replica_groups={{0,1}}, dimensions={0}, to_apply=add
      gte0 = f32[16] get-tuple-element(rs), index=0
      gte1 = f32[4,1] get-tuple-element(rs), index=1
      ROOT t = (f32[16], f32[4,1]) tuple(gte0, gte1)
    }

    ENTRY e {
      arg0 = f32[32] parameter(0)
      arg1 = f32[8,1] parameter(1)
      ROOT fusion = (f32[16], f32[4,1]) fusion(arg0, arg1),
        kind=kCustom, calls=f
    })",
                                    {2, 1, 1}));
  EXPECT_THAT(GetSchedule(tiled_computation),
              IsOkAndHolds(MatchSchedule(
                  "d0 -> pid mod 4, d1 -> pid mod 4, d2 -> 0, "
                  "d3 -> pid / 4, d4 -> pid / 4 + ((pid mod 4) / 2) * 4, "
                  "num_pids=8, num_tiles=8")));
}

TEST_F(SchedulingTest,
       VariadicTwoShotAllGatherPaddedSingleTileGatherDimIsMasked) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"(
    f {
      p0 = f32[4,2] parameter(0)
      p1 = s32[1,2] parameter(1)
      ag = (f32[4,4], s32[1,4]) all-gather(p0, p1),
        replica_groups={{0,1}}, dimensions={1},
        backend_config={"collective_backend_config":{"kernel_strategy":"KERNEL_STRATEGY_TRITON_TWO_SHOT"}}
      gte0 = f32[4,4] get-tuple-element(ag), index=0
      gte1 = s32[1,4] get-tuple-element(ag), index=1
      ROOT t = (f32[4,4], s32[1,4]) tuple(gte0, gte1)
    }

    ENTRY e {
      arg0 = f32[4,2] parameter(0)
      arg1 = s32[1,2] parameter(1)
      ROOT fusion = (f32[4,4], s32[1,4]) fusion(arg0, arg1),
        kind=kCustom, calls=f
    })",
                                    {2, 1, 1, 2}));
  EXPECT_THAT(GetSchedule(tiled_computation),
              IsOkAndHolds(
                  MatchSchedule("d0 -> (pid mod 4) / 2, d1 -> pid mod 4 mod 2, "
                                "d2 -> pid mod 4, d3 -> (pid mod 4) * 2, "
                                "d4 -> pid / 4, d5 -> pid / 4, "
                                "num_pids=8, num_tiles=8")));
}

namespace {

std::string MakeNegateHlo(int64_t rows, int64_t cols) {
  std::string shape = absl::StrFormat("f32[%d,%d]{1,0}", rows, cols * 32);
  return absl::StrFormat(R"hlo(
fusion {
  p0 = %1$s parameter(0)
  ROOT negate = %1$s negate(p0)
}

ENTRY main {
  p0 = %1$s parameter(0)
  ROOT fusion = %1$s fusion(p0), kind=kLoop, calls=fusion
})hlo",
                         shape);
}

// Negate fusion whose shape equals `tile_counts` so all-1 tiles keep that
// grid. Example: {2, 4} -> f32[2,4]{1,0}.
std::string MakeAllOnesNegateHlo(absl::Span<const int64_t> tile_counts) {
  std::vector<int64_t> layout;
  layout.reserve(tile_counts.size());
  for (int64_t i = static_cast<int64_t>(tile_counts.size()) - 1; i >= 0; --i) {
    layout.push_back(i);
  }
  std::string shape =
      absl::StrFormat("f32[%s]{%s}", absl::StrJoin(tile_counts, ","),
                      absl::StrJoin(layout, ","));
  return absl::StrFormat(R"hlo(
  fusion {
    p0 = %1$s parameter(0)
    ROOT negate = %1$s negate(p0)
  }

  ENTRY main {
    p0 = %1$s parameter(0)
    ROOT fusion = %1$s fusion(p0), kind=kLoop, calls=fusion
  })hlo",
                         shape);
}

// Evaluates which tiles each block visits in order, e.g. "(0,0) (0,1)".
// Example: 2 blocks, 2 tiles each -> {"(0,0) (0,1)", "(1,0) (1,1)"}.
std::vector<std::string> TilesPerBlock(const Schedule& schedule, int64_t rank) {
  SymbolicExpr count_expr = schedule.GetNumTilesForPidExpr();
  std::vector<SymbolicExpr> dim_exprs;
  dim_exprs.reserve(rank);
  for (int64_t d = 0; d < rank; ++d) {
    dim_exprs.push_back(schedule.GetPidExpr(d));
  }
  std::vector<std::string> result;
  result.reserve(schedule.num_pids);
  for (int64_t pid = 0; pid < schedule.num_pids; ++pid) {
    const int64_t count = count_expr.Evaluate({pid});
    std::vector<std::string> tiles;
    tiles.reserve(count);
    for (int64_t tid = 0; tid < count; ++tid) {
      std::vector<int64_t> coords;
      coords.reserve(rank);
      for (int64_t d = 0; d < rank; ++d) {
        coords.push_back(dim_exprs[d].Evaluate({pid, tid}));
      }
      tiles.push_back(absl::StrCat("(", absl::StrJoin(coords, ","), ")"));
    }
    result.push_back(absl::StrJoin(tiles, " "));
  }
  return result;
}

struct ScheduleForNumPidsCase {
  std::string name;
  std::vector<int64_t> tile_counts;  // Tiles per dim, e.g. {2, 4}.
  BlockRangeScheduleOptions options;
  // Tiles each block visits, in order. Example: "(0,0) (0,1)".
  std::vector<std::string> expected_tiles;
};

struct InvalidScheduleArgsCase {
  std::string name;
  int64_t rows = 3;
  int64_t cols = 3;
  std::string hlo = "";
  std::vector<int64_t> tile_sizes = {1, 32};
  int32_t num_pids;
  int32_t num_groups = 1;
  int32_t start_block = 0;
  int64_t group_dim = 0;
  absl::StatusCode expected_code = absl::StatusCode::kInvalidArgument;
  std::string expected_error;
};

}  // namespace

class ScheduleForNumPidsTest
    : public SchedulingTest,
      public testing::WithParamInterface<ScheduleForNumPidsCase> {
 protected:
  absl::StatusOr<TiledHloComputation> ParseAndTileOnes(
      absl::Span<const int64_t> tile_counts) {
    return ParseAndTile(MakeAllOnesNegateHlo(tile_counts),
                        std::vector<int64_t>(tile_counts.size(), 1));
  }
};

TEST_P(ScheduleForNumPidsTest, SplitsTilesOverAllBlocks) {
  const ScheduleForNumPidsCase& tc = GetParam();
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled,
                       ParseAndTileOnes(tc.tile_counts));
  ASSERT_OK_AND_ASSIGN(const Schedule schedule,
                       GetScheduleForNumPids(tiled, tc.options));
  EXPECT_THAT(TilesPerBlock(schedule, tc.tile_counts.size()),
              ElementsAreArray(tc.expected_tiles));
  const int64_t pids_per_group = schedule.num_pids / tc.options.num_groups;
  SymbolicExpr first_tile_expr = schedule.GetFirstTileForPidExpr();
  SymbolicExpr first_in_group_expr = schedule.GetFirstTileInGroupExpr();
  for (int64_t pid = 0; pid < schedule.num_pids; ++pid) {
    EXPECT_EQ(first_in_group_expr.Evaluate({pid}),
              first_tile_expr.Evaluate({pid}) -
                  (pid / pids_per_group) * schedule.tiles_per_group);
  }
  int64_t longest = 0;
  for (absl::string_view block_tiles : tc.expected_tiles) {
    std::vector<absl::string_view> tokens =
        absl::StrSplit(block_tiles, ' ', absl::SkipEmpty());
    longest = std::max(longest, static_cast<int64_t>(tokens.size()));
  }
  EXPECT_EQ(schedule.GetNumTilesPerPid(), longest);
  int64_t num_tiles = 1;
  for (int64_t count : tc.tile_counts) {
    num_tiles *= count;
  }
  EXPECT_EQ(schedule.num_tiles, num_tiles);
}

INSTANTIATE_TEST_SUITE_P(
    ScheduleForNumPidsTests, ScheduleForNumPidsTest,
    testing::ValuesIn<ScheduleForNumPidsCase>({
        {.name = "SingleBlock",
         .tile_counts = {2, 3},
         .options = {.num_pids = 1},
         .expected_tiles = {"(0,0) (0,1) (0,2) (1,0) (1,1) (1,2)"}},
        {.name = "EvenUnrotated",
         .tile_counts = {2, 4},
         .options = {.num_pids = 4},
         .expected_tiles = {"(0,0) (0,1)", "(0,2) (0,3)", "(1,0) (1,1)",
                            "(1,2) (1,3)"}},
        {.name = "EvenRotated",
         .tile_counts = {2, 4},
         .options = {.num_pids = 4, .start_block = 3},
         .expected_tiles = {"(0,2) (0,3)", "(1,0) (1,1)", "(1,2) (1,3)",
                            "(0,0) (0,1)"}},
        {.name = "RemainderFewerThanBlocks",
         .tile_counts = {1, 2},
         .options = {.num_pids = 3},
         .expected_tiles = {"(0,0)", "(0,1)", ""}},
        {.name = "RotatedFewerThanBlocks",
         .tile_counts = {1, 2},
         .options = {.num_pids = 4, .start_block = 3},
         .expected_tiles = {"(0,1)", "", "", "(0,0)"}},
        // 10 tiles on 4 blocks, block 3 goes first: blocks 3 and 0 get 3 tiles.
        {.name = "RotatedWithRemainder",
         .tile_counts = {2, 5},
         .options = {.num_pids = 4, .start_block = 3},
         .expected_tiles = {"(0,3) (0,4) (1,0)", "(1,1) (1,2)", "(1,3) (1,4)",
                            "(0,0) (0,1) (0,2)"}},
        // 2 groups of 4 blocks, 5 tiles each, block 2 goes first in each group.
        {.name = "MultiGroupRotatedWithRemainder",
         .tile_counts = {2, 5},
         .options = {.num_pids = 8, .num_groups = 2, .start_block = 2},
         .expected_tiles = {"(0,3)", "(0,4)", "(0,0) (0,1)", "(0,2)", "(1,3)",
                            "(1,4)", "(1,0) (1,1)", "(1,2)"}},
        // Split along col dim: group 0 gets col 0, group 1 gets col 1.
        {.name = "GroupDim1InnerTilePerGroup",
         .tile_counts = {2, 2},
         .options = {.num_pids = 4, .num_groups = 2, .group_dim = 1},
         .expected_tiles = {"(0,0)", "(1,0)", "(0,1)", "(1,1)"}},
        // Leading dim is 1, so split along col dim keeps row-major order.
        {.name = "GroupDim1UnitLeadingDim",
         .tile_counts = {1, 4},
         .options = {.num_pids = 4, .num_groups = 2, .group_dim = 1},
         .expected_tiles = {"(0,0)", "(0,1)", "(0,2)", "(0,3)"}},
        // Split along col dim with 2 cols per group.
        {.name = "GroupDim1MultiInnerTiles",
         .tile_counts = {2, 4},
         .options = {.num_pids = 4, .num_groups = 2, .group_dim = 1},
         .expected_tiles = {"(0,0) (0,1)", "(1,0) (1,1)", "(0,2) (0,3)",
                            "(1,2) (1,3)"}},
        // Zero tiles: skips group-split math and gives every block 0 tiles.
        {.name = "ZeroLeadingDimWithGroups",
         .tile_counts = {0, 4},
         .options = {.num_pids = 4, .num_groups = 2, .group_dim = 1},
         .expected_tiles = {"", "", "", ""}},
        // Single group ignores group_dim even when out of range.
        {.name = "SingleGroupIgnoresGroupDim",
         .tile_counts = {2, 4},
         .options = {.num_pids = 4, .num_groups = 1, .group_dim = 5},
         .expected_tiles = {"(0,0) (0,1)", "(0,2) (0,3)", "(1,0) (1,1)",
                            "(1,2) (1,3)"}},
        // 3D split along middle dim: group 0 gets index 0, group 1 gets
        // index 1.
        {.name = "ThreeDMiddleGroupDim",
         .tile_counts = {2, 2, 2},
         .options = {.num_pids = 4, .num_groups = 2, .group_dim = 1},
         .expected_tiles = {"(0,0,0) (0,0,1)", "(1,0,0) (1,0,1)",
                            "(0,1,0) (0,1,1)", "(1,1,0) (1,1,1)"}},
    }),
    [](const auto& info) { return info.param.name; });

TEST_F(SchedulingTest, GetSchedulePreservesNumTilesPerPidForTileCounts) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled,
                       ParseAndTile(MakeNegateHlo(1, 5), {1, 32}));
  ASSERT_OK_AND_ASSIGN(const Schedule schedule, GetSchedule(tiled, 4));
  EXPECT_EQ(schedule.GetNumTilesPerPid(), 4);
  EXPECT_EQ(schedule.tiles_per_group, 5);
  SymbolicExpr first_tile_expr = schedule.GetFirstTileForPidExpr();
  SymbolicExpr count_expr = schedule.GetNumTilesForPidExpr();
  SymbolicExpr row = schedule.GetPidExpr(0);
  SymbolicExpr col = schedule.GetPidExpr(1);
  std::vector<int64_t> counts;
  int64_t next_tile = 0;
  for (int64_t pid = 0; pid < schedule.num_pids; ++pid) {
    counts.push_back(count_expr.Evaluate({pid}));
    EXPECT_EQ(first_tile_expr.Evaluate({pid}), next_tile);
    EXPECT_EQ(schedule.first_tile_in_group_expr.Evaluate({pid}), next_tile);
    for (int64_t tid = 0; tid < counts.back(); ++tid) {
      EXPECT_EQ(row.Evaluate({pid, tid}), 0);
      EXPECT_EQ(col.Evaluate({pid, tid}), next_tile);
      ++next_tile;
    }
  }
  EXPECT_THAT(counts, ElementsAreArray({4, 1}));
  EXPECT_EQ(next_tile, 5);
}

constexpr absl::string_view kVariadicAllGatherHlo = R"(
    f {
      p0 = s32[1,3] parameter(0)
      p1 = s32[1] parameter(1)
      ag = (s32[2,3], s32[2]) all-gather(p0, p1),
        replica_groups={{0,1}}, dimensions={0}
      gte0 = s32[2,3] get-tuple-element(ag), index=0
      gte1 = s32[2] get-tuple-element(ag), index=1
      ROOT t = (s32[2,3], s32[2]) tuple(gte0, gte1)
    }
    ENTRY e {
      p0 = s32[1,3] parameter(0)
      p1 = s32[1] parameter(1)
      ROOT fusion = (s32[2,3], s32[2]) fusion(p0, p1), kind=kCustom, calls=f
    })";

// 2 peers x 3 tiles/peer = 6 tiles across 4 blocks: pids 0,1 get 2; 2,3 get 1.
TEST_F(SchedulingTest, GetScheduleForNumPidsVariadicAllGather) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled,
                       ParseAndTile(kVariadicAllGatherHlo, {1, 1, 1}));
  ASSERT_OK_AND_ASSIGN(const Schedule schedule,
                       GetScheduleForNumPids(tiled, {.num_pids = 4}));
  EXPECT_EQ(schedule.num_tiles, 6);
  std::vector<int64_t> counts;
  int64_t next_tile = 0;
  for (int64_t pid = 0; pid < schedule.num_pids; ++pid) {
    counts.push_back(schedule.GetNumTilesForPidExpr().Evaluate({pid}));
    EXPECT_EQ(schedule.GetFirstTileForPidExpr().Evaluate({pid}), next_tile);
    for (int64_t tid = 0; tid < counts.back(); ++tid) {
      int64_t peer = next_tile / 3;
      int64_t col = next_tile % 3;
      EXPECT_EQ(schedule.GetPidExpr(0).Evaluate({pid, tid}), peer);
      EXPECT_EQ(schedule.GetPidExpr(1).Evaluate({pid, tid}), col);
      EXPECT_EQ(schedule.GetPidExpr(2).Evaluate({pid, tid}), peer + col * 2);
      ++next_tile;
    }
  }
  EXPECT_THAT(counts, ElementsAreArray({2, 2, 1, 1}));
}

TEST_F(SchedulingTest, GetScheduleForNumPidsHandlesMoreThanInt32MaxTiles) {
  ASSERT_OK_AND_ASSIGN(
      const TiledHloComputation tiled,
      ParseAndTile(MakeNegateHlo(/*rows=*/65536, /*cols=*/65536), {1, 32}));
  ASSERT_OK_AND_ASSIGN(const Schedule schedule,
                       GetScheduleForNumPids(tiled, {.num_pids = 1 << 20}));
  EXPECT_EQ(schedule.num_pids, 1 << 20);
  EXPECT_EQ(schedule.num_tiles, int64_t{65536} * 65536);
  EXPECT_EQ(schedule.GetNumTilesPerPid(), 1 << 12);
  const int64_t last_pid = (1 << 20) - 1;
  const int64_t last_tid = (1 << 12) - 1;
  EXPECT_EQ(schedule.GetNumTilesForPidExpr().Evaluate({last_pid}), 1 << 12);
  EXPECT_EQ(schedule.GetPidExpr(0).Evaluate({last_pid, last_tid}), 65535);
  EXPECT_EQ(schedule.GetPidExpr(1).Evaluate({last_pid, last_tid}), 65535);
  // Too few blocks (> INT32_MAX tiles per pid) returns InvalidArgumentError.
  EXPECT_THAT(GetScheduleForNumPids(tiled, {.num_pids = 1}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("exceeds INT32_MAX")));
}

TEST_F(SchedulingTest, GetScheduleForNumPidsKeepsDotTileOrder) {
  // Even when LHS < RHS (where GetSchedule swaps m/n), GetScheduleForNumPids
  // keeps natural [0, 1] parallel order.
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation dot_tiled,
                       ParseAndTile(R"(
        f { a = f32[32,16] parameter(0) b = f32[16,64] parameter(1)
            ROOT d = f32[32,64] dot(a, b), lhs_contracting_dims={1}, rhs_contracting_dims={0} }
        ENTRY e { a = f32[32,16] parameter(0) b = f32[16,64] parameter(1)
            ROOT f = f32[32,64] fusion(a, b), kind=kCustom, calls=f })",
                                    {16, 16, 16}));
  ASSERT_OK_AND_ASSIGN(const Schedule dot_sched,
                       GetScheduleForNumPids(dot_tiled, {.num_pids = 8}));
  EXPECT_EQ(dot_sched.GetPidExpr(0).Evaluate({1}), 0);
  EXPECT_EQ(dot_sched.GetPidExpr(1).Evaluate({1}), 1);
}

class ScheduleForNumPidsRejectsInvalidArgsTest
    : public SchedulingTest,
      public testing::WithParamInterface<InvalidScheduleArgsCase> {};

TEST_P(ScheduleForNumPidsRejectsInvalidArgsTest, RejectsInvalidArgs) {
  const InvalidScheduleArgsCase& tc = GetParam();
  const std::string hlo =
      tc.hlo.empty() ? MakeNegateHlo(tc.rows, tc.cols) : tc.hlo;
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled,
                       ParseAndTile(hlo, tc.tile_sizes));
  EXPECT_THAT(GetScheduleForNumPids(tiled, {.num_pids = tc.num_pids,
                                            .num_groups = tc.num_groups,
                                            .start_block = tc.start_block,
                                            .group_dim = tc.group_dim}),
              StatusIs(tc.expected_code, HasSubstr(tc.expected_error)));
}

INSTANTIATE_TEST_SUITE_P(
    ScheduleForNumPidsRejectsInvalidArgsTests,
    ScheduleForNumPidsRejectsInvalidArgsTest,
    testing::ValuesIn<InvalidScheduleArgsCase>({
        {.name = "ZeroBlocks",
         .num_pids = 0,
         .expected_error = "Expected positive"},
        {.name = "ZeroGroups",
         .num_pids = 4,
         .num_groups = 0,
         .expected_error = "Expected positive"},
        {.name = "NegativeStartBlock",
         .num_pids = 4,
         .start_block = -1,
         .expected_error = "Expected positive"},
        {.name = "StartBlockOutOfRange",
         .num_pids = 4,
         .num_groups = 2,
         .start_block = 2,
         .expected_error = "start_block (2) must be less than pids_per_group"},
        {.name = "BlocksNotDivisibleByGroups",
         .num_pids = 5,
         .num_groups = 3,
         .expected_error = "num_pids (5) must be divisible by num_groups (3)"},
        {.name = "TilesNotDivisibleByGroups",
         .num_pids = 4,
         .num_groups = 2,
         .expected_error =
             "Parallel group_dim 0 tile count (3) must be divisible by "
             "num_groups (2)"},
        {.name = "GroupDimNotDivisibleByGroups",
         .rows = 2,
         .cols = 3,
         .num_pids = 4,
         .num_groups = 2,
         .group_dim = 1,
         .expected_error =
             "Parallel group_dim 1 tile count (3) must be divisible by "
             "num_groups (2)"},
        {.name = "NegativeGroupDim",
         .num_pids = 4,
         .num_groups = 2,
         .group_dim = -1,
         .expected_error = "group_dim (-1) must be in [0, 2)"},
        {.name = "GroupDimTooLarge",
         .num_pids = 4,
         .num_groups = 2,
         .group_dim = 2,
         .expected_error = "group_dim (2) must be in [0, 2)"},
        {.name = "RejectsVariadicAllGatherWithGroups",
         .hlo = std::string(kVariadicAllGatherHlo),
         .tile_sizes = {1, 1, 1},
         .num_pids = 4,
         .num_groups = 2,
         .expected_code = absl::StatusCode::kUnimplemented,
         .expected_error =
             "Block groups are not supported on collective instructions."},
        {.name = "RejectsTwoShotAllGatherWithGroups",
         .hlo = R"(
            f { p0 = f32[6,2] parameter(0)
                ROOT ag = f32[6,8] all-gather(p0), replica_groups={{0,1,2,3}},
                  dimensions={1}, backend_config={"collective_backend_config":{"kernel_strategy":"KERNEL_STRATEGY_TRITON_TWO_SHOT"}} }
            ENTRY e { p0 = f32[6,2] parameter(0)
                      ROOT fusion = f32[6,8] fusion(p0), kind=kCustom, calls=f })",
         .tile_sizes = {2, 1},
         .num_pids = 4,
         .num_groups = 2,
         .expected_code = absl::StatusCode::kUnimplemented,
         .expected_error =
             "Block groups are not supported on collective instructions."},
    }),
    [](const auto& info) { return info.param.name; });

struct BlockTilesCase {
  std::string name;
  BlockRangeScheduleOptions options;
  int64_t tiles_per_group;
  int32_t expected_max_count = 0;
  std::vector<int64_t> expected_first;
  std::vector<int64_t> expected_count;
  std::string expected_error;
};

class GetBlockTilesTest : public SchedulingTest,
                          public testing::WithParamInterface<BlockTilesCase> {};

TEST_P(GetBlockTilesTest, SplitsOrRejects) {
  const BlockTilesCase& tc = GetParam();
  absl::StatusOr<BlockTiles> result =
      GetBlockTiles(tc.options, tc.tiles_per_group, &mlir_context_);
  if (!tc.expected_error.empty()) {
    EXPECT_THAT(result, StatusIs(absl::StatusCode::kInvalidArgument,
                                 HasSubstr(tc.expected_error)));
    return;
  }
  ASSERT_OK(result);
  EXPECT_EQ(result->max_count, tc.expected_max_count);
  std::vector<int64_t> firsts;
  std::vector<int64_t> counts;
  for (int64_t pid = 0; pid < tc.options.num_pids; ++pid) {
    firsts.push_back(result->first.Evaluate({pid}));
    counts.push_back(result->count.Evaluate({pid}));
  }
  EXPECT_THAT(firsts, ElementsAreArray(tc.expected_first));
  EXPECT_THAT(counts, ElementsAreArray(tc.expected_count));
}

INSTANTIATE_TEST_SUITE_P(
    GetBlockTilesTests, GetBlockTilesTest,
    testing::ValuesIn<BlockTilesCase>({
        {"MultiGroupRotated",
         {.num_pids = 8, .num_groups = 2, .start_block = 1, .group_dim = 99},
         10,
         3,
         {8, 0, 3, 6, 8, 0, 3, 6},
         {2, 3, 3, 2, 2, 3, 3, 2}},
        {"ZeroTiles", {.num_pids = 4}, 0, 0, {0, 0, 0, 0}, {0, 0, 0, 0}},
        {"NegativeTiles", {.num_pids = 4}, -1, 0, {}, {}, "tiles_per_group"},
        {"InvalidOptions",
         {.num_pids = 5, .num_groups = 3},
         4,
         0,
         {},
         {},
         "divisible by num_groups"},
    }),
    [](const auto& info) { return info.param.name; });

TEST_F(SchedulingTest, GetScheduleRejectsInvalidInputs) {
  const std::string hlo = MakeNegateHlo(/*rows=*/2, /*cols=*/4);
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation concrete,
                       ParseAndTile(hlo, {1, 32}));
  EXPECT_THAT(GetSchedule(concrete, /*num_tiles_per_pid=*/0),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("num_tiles_per_pid")));
  EXPECT_THAT(GetSchedule(concrete, /*num_tiles_per_pid=*/-1),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("num_tiles_per_pid")));

  ASSERT_OK_AND_ASSIGN(const TiledHloComputation symbolic, ParseAndTile(hlo));
  EXPECT_THAT(GetSchedule(symbolic),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("tile sizes to be assigned")));
}

TEST_F(SchedulingTest, GetScheduleNonAnchorDotRootSkipsPermutation) {
  HloInstruction* fusion = ParseAndGetRoot(R"hlo(
    fusion {
      lhs = f32[32,16] parameter(0)
      rhs = f32[16,64] parameter(1)
      ROOT dot = f32[32,64] dot(lhs, rhs),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY main {
      lhs = f32[32,16] parameter(0)
      rhs = f32[16,64] parameter(1)
      ROOT fusion = f32[32,64] fusion(lhs, rhs), kind=kCustom, calls=fusion
    })hlo");
  const HloComputation* fused = fusion->fused_instructions_computation();
  const HloInstruction* lhs = fused->parameter_instruction(0);
  const HloInstruction* rhs = fused->parameter_instruction(1);
  const HloInstruction* dot = fused->root_instruction();
  std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
      HloFusionAdaptor::ForInstruction(fusion);

  auto space = std::make_unique<TilingSpace>(&mlir_context_);
  // Own the parallel dimensions on non-root parameters so `dot` has no entries
  // for its output dimensions in the tiling space.
  space->AppendDimension(lhs, /*dim_position=*/0, /*dim_size=*/32,
                         TilingSpace::DimensionSemantics::kParallel);
  space->AppendDimension(rhs, /*dim_position=*/1, /*dim_size=*/64,
                         TilingSpace::DimensionSemantics::kParallel);
  // Register `dot`'s contracting dimension at dim_position=2 for tile
  // propagation.
  space->AppendDimension(dot, /*dim_position=*/2, /*dim_size=*/16,
                         TilingSpace::DimensionSemantics::kSequential);
  const int64_t num_dims = space->num_dimensions();
  space->AppendRootTile(OpTile(
      *space,
      {GetDefaultDimTile(TiledDimId(0),
                         CreateSymbolExpr(0, num_dims, &mlir_context_), 32),
       GetDefaultDimTile(TiledDimId(1),
                         CreateSymbolExpr(1, num_dims, &mlir_context_), 64)}));
  ASSERT_OK(space->AssignTileSizes({16, 16, 16}));

  ASSERT_OK_AND_ASSIGN(
      TiledHloComputation tiled_computation,
      TiledHloComputation::Tile(*fusion_adaptor, std::move(space)));
  tiled_computation.Simplify();
  tiled_computation.SortInstructionsPostOrder();

  // ByteSizeOf(lhs) < ByteSizeOf(rhs) would trigger an M/N swap if `dot` owned
  // its parallel dimensions; instead the swap is skipped and row-major order is
  // preserved.
  EXPECT_THAT(GetSchedule(tiled_computation),
              IsOkAndHolds(MatchSchedule(
                  "d0 -> pid / 4, d1 -> pid mod 4, num_pids=8, num_tiles=8")));
}

TEST_F(SchedulingTest, GetScheduleRejectsOverflowingTileCounts) {
  HloInstruction* fusion =
      ParseAndGetRoot(MakeNegateHlo(/*rows=*/1, /*cols=*/1));
  const HloInstruction* negate =
      fusion->fused_instructions_computation()->root_instruction();
  std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
      HloFusionAdaptor::ForInstruction(fusion);

  constexpr int64_t kLargeDim = int64_t{1} << 32;
  auto space = std::make_unique<TilingSpace>(&mlir_context_);
  space->AppendDimension(negate, /*dim_position=*/0, /*dim_size=*/kLargeDim,
                         TilingSpace::DimensionSemantics::kParallel);
  space->AppendDimension(negate, /*dim_position=*/1, /*dim_size=*/kLargeDim,
                         TilingSpace::DimensionSemantics::kParallel);
  const int64_t num_dims = space->num_dimensions();
  space->AppendRootTile(OpTile(
      *space, {GetDefaultDimTile(TiledDimId(0),
                                 CreateSymbolExpr(0, num_dims, &mlir_context_),
                                 kLargeDim),
               GetDefaultDimTile(TiledDimId(1),
                                 CreateSymbolExpr(1, num_dims, &mlir_context_),
                                 kLargeDim)}));
  ASSERT_OK(space->AssignTileSizes({1, 1}));

  ASSERT_OK_AND_ASSIGN(
      TiledHloComputation tiled_computation,
      TiledHloComputation::Tile(*fusion_adaptor, std::move(space)));
  tiled_computation.Simplify();
  tiled_computation.SortInstructionsPostOrder();

  EXPECT_THAT(
      GetSchedule(tiled_computation),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("overflow")));
  EXPECT_THAT(
      GetScheduleForNumPids(tiled_computation,
                            {.num_pids = 2, .num_groups = 2, .group_dim = 1}),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("overflow")));
}

TEST_F(SchedulingTest, GetScheduleRejectsIndependentOutputsNumPeersOverflow) {
  HloInstruction* fusion = ParseAndGetRoot(kVariadicAllGatherHlo);
  const HloComputation* fused = fusion->fused_instructions_computation();
  const HloInstruction* gte0 = fused->root_instruction()->operand(0);
  const HloInstruction* gte1 = fused->root_instruction()->operand(1);
  std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
      HloFusionAdaptor::ForInstruction(fusion);

  constexpr int64_t kLargeDim = int64_t{1} << 62;
  auto space = std::make_unique<TilingSpace>(&mlir_context_);
  space->AppendDimension(gte0, /*dim_position=*/0, /*dim_size=*/2,
                         TilingSpace::DimensionSemantics::kParallel);
  space->AppendDimension(gte0, /*dim_position=*/1, /*dim_size=*/kLargeDim,
                         TilingSpace::DimensionSemantics::kParallel);
  space->AppendDimension(gte1, /*dim_position=*/0, /*dim_size=*/2,
                         TilingSpace::DimensionSemantics::kParallel);
  const int64_t num_dims = space->num_dimensions();
  space->AppendRootTile(OpTile(
      *space,
      {GetDefaultDimTile(TiledDimId(0),
                         CreateSymbolExpr(0, num_dims, &mlir_context_), 2),
       GetDefaultDimTile(TiledDimId(1),
                         CreateSymbolExpr(1, num_dims, &mlir_context_),
                         kLargeDim)}));
  space->AppendRootTile(OpTile(
      *space,
      {GetDefaultDimTile(TiledDimId(2),
                         CreateSymbolExpr(2, num_dims, &mlir_context_), 2)}));
  ASSERT_OK(space->AssignTileSizes({1, 1, 1}));

  ASSERT_OK_AND_ASSIGN(
      TiledHloComputation tiled_computation,
      TiledHloComputation::Tile(*fusion_adaptor, std::move(space)));
  tiled_computation.Simplify();
  tiled_computation.SortInstructionsPostOrder();

  EXPECT_THAT(
      GetSchedule(tiled_computation),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("overflow")));
}

}  // namespace xla
