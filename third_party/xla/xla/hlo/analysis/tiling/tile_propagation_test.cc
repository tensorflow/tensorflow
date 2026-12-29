/* Copyright 2025 The OpenXLA Authors.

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

#include "xla/hlo/analysis/tiling/tile_propagation.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "absl/types/span.h"
#include "llvm/ADT/SmallVector.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/symbolic_map.h"
#include "xla/hlo/analysis/tiling/test_utils.h"
#include "xla/hlo/analysis/tiling/tile.h"
#include "xla/hlo/analysis/tiling/tiling_space.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/shape.h"
#include "xla/util.h"
#include "xla/xla.pb.h"

namespace xla {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::llvm::SmallVector;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Pair;

class TilePropagationTest : public HloHardwareIndependentTestBase {
 public:
  TilePropagationTest() = default;

  HloInstruction* ParseAndGetRoot(absl::string_view hlo_string) {
    auto module_or = ParseAndReturnVerifiedModule(hlo_string);
    CHECK_OK(module_or);
    module_ = std::move(module_or.value());
    return module_->entry_computation()->root_instruction();
  }

  absl::StatusOr<std::unique_ptr<TilingSpace>> PropagateToConcat(
      absl::string_view hlo_text, absl::Span<const int64_t> tile_sizes = {}) {
    HloInstruction* slice = ParseAndGetRoot(hlo_text);
    absl::StatusOr<std::unique_ptr<TilingSpace>> space = TilingSpace::Create(
        *HloFusionAdaptor::ForInstruction(slice), &symbolic_expr_context_);
    if (!space.ok()) return space.status();
    if (!tile_sizes.empty()) {
      if (absl::Status s = (*space)->AssignTileSizes(tile_sizes); !s.ok()) {
        return s;
      }
    }
    absl::StatusOr<Tiles> slice_operands =
        PropagateTileToInput(**space, *slice, (*space)->tiled_roots()[0], 0);
    if (!slice_operands.ok()) return slice_operands.status();
    if (absl::Status s = PropagateTileToInput(**space, *slice->operand(0),
                                              (*slice_operands)[0], 0)
                             .status();
        !s.ok()) {
      return s;
    }
    return space;
  }

  struct PadOfExpandReshapeResult {
    std::unique_ptr<TilingSpace> tiling_space;
    Tiles tiles;
  };

  absl::StatusOr<PadOfExpandReshapeResult> PropagatePadOfExpandReshape(
      int64_t outer_dim, int64_t inner_dim, int64_t pad_low,
      int64_t tile_size) {
    int64_t flat_size = outer_dim * inner_dim;
    int64_t padded_size = flat_size + pad_low;
    HloInstruction* fusion = ParseAndGetRoot(absl::Substitute(
        R"(
          HloModule m
          f {
            p0 = f32[$0,$1] parameter(0)
            c0 = f32[] constant(0)
            r = f32[$2] reshape(p0)
            ROOT pad = f32[$3] pad(r, c0), padding=$4_0
          }
          ENTRY e {
            p0 = f32[$0,$1] parameter(0)
            ROOT fusion = f32[$3] fusion(p0), kind=kCustom, calls=f
          }
        )",
        outer_dim, inner_dim, flat_size, padded_size, pad_low));
    const HloComputation* fused = fusion->fused_instructions_computation();
    const HloInstruction* pad = fused->root_instruction();
    const HloInstruction* reshape = pad->operand(0);
    absl::StatusOr<std::unique_ptr<TilingSpace>> tiling_space =
        TilingSpace::Create(*HloFusionAdaptor::ForInstruction(fusion),
                            &symbolic_expr_context_);
    if (!tiling_space.ok()) {
      return tiling_space.status();
    }
    if (absl::Status s = (*tiling_space)->AssignTileSizes({tile_size});
        !s.ok()) {
      return s;
    }
    absl::StatusOr<Tiles> pad_operands = PropagateTileToInput(
        **tiling_space, *pad, (*tiling_space)->tiled_roots()[0], 0);
    if (!pad_operands.ok()) {
      return pad_operands.status();
    }
    absl::StatusOr<Tiles> reshape_operands =
        PropagateTileToInput(**tiling_space, *reshape, (*pad_operands)[0], 0);
    if (!reshape_operands.ok()) {
      return reshape_operands.status();
    }
    return PadOfExpandReshapeResult{std::move(*tiling_space),
                                    std::move(*reshape_operands)};
  }

  SymbolicExprContext symbolic_expr_context_;
  std::unique_ptr<VerifiedHloModule> module_;
};

TEST_F(TilePropagationTest, CanPropagateToInputsOfElementwiseOp) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[10,20] parameter(0)
      p1 = f32[10,20] parameter(1)
      ROOT add0 = f32[10,20] add(p0, p1)
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  EXPECT_THAT(PropagateTileToInput(
                  *tiling_space, *root,
                  GetTestTile(*tiling_space, root->shape().dimensions()), 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1)
      -> offsets [tid_0 * ts_0, tid_1 * ts_1]
         sizes [ts_0, ts_1]
         strides [1, 2]
         upper bounds [10, 20]
    1) (tid_0, tid_1)
      -> offsets [tid_0 * ts_0, tid_1 * ts_1]
         sizes [ts_0, ts_1]
         strides [1, 2]
         upper bounds [10, 20]
  )")));
}

TEST_F(TilePropagationTest, CanPropagateToOutputsOfElementwiseOp) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[10,20] parameter(0)
      p1 = f32[10,20] parameter(1)
      ROOT add0 = f32[10,20] add(p0, p1)
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  constexpr absl::string_view kExpected = R"(
    0) (tid_0, tid_1)
      -> offsets [tid_0 * ts_0, tid_1 * ts_1]
         sizes [ts_0, ts_1]
         strides [1, 2]
         upper bounds [10, 20]
  )";

  EXPECT_THAT(PropagateTileToOutput(
                  *tiling_space, *root,
                  GetTestTile(*tiling_space, root->shape().dimensions()), 0),
              IsOkAndHolds(MatchToString(kExpected)));
  EXPECT_THAT(PropagateTileToOutput(
                  *tiling_space, *root,
                  GetTestTile(*tiling_space, root->shape().dimensions()), 1),
              IsOkAndHolds(MatchToString(kExpected)));
}

TEST_F(TilePropagationTest, CanPropagateToInputsOfClampWithScalarBounds) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[] parameter(0)
      p1 = f32[10,20] parameter(1)
      p2 = f32[] parameter(2)
      ROOT clamp0 = f32[10,20] clamp(p0, p1, p2)
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  EXPECT_THAT(PropagateTileToInput(
                  *tiling_space, *root,
                  GetTestTile(*tiling_space, root->shape().dimensions()), 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1)
      -> offsets []
         sizes []
         strides []
         upper bounds []
    1) (tid_0, tid_1)
      -> offsets [tid_0 * ts_0, tid_1 * ts_1]
         sizes [ts_0, ts_1]
         strides [1, 2]
         upper bounds [10, 20]
    2) (tid_0, tid_1)
      -> offsets []
         sizes []
         strides []
         upper bounds []
  )")));
}

TEST_F(TilePropagationTest, CanPropagateToOutputsOfClampWithScalarBounds) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[] parameter(0)
      p1 = f32[10,20] parameter(1)
      p2 = f32[10,20] parameter(2)
      ROOT clamp0 = f32[10,20] clamp(p0, p1, p2)
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  EXPECT_THAT(
      PropagateTileToOutput(
          *tiling_space, *root,
          GetTestTile(*tiling_space, root->operand(0)->shape().dimensions()),
          0),
      IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1)
      -> offsets [0, 0]
         sizes [16, 32]
         strides [1, 1]
         upper bounds [10, 20]
  )")));
  EXPECT_THAT(
      PropagateTileToOutput(
          *tiling_space, *root,
          GetTestTile(*tiling_space, root->operand(1)->shape().dimensions()),
          1),
      IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1)
      -> offsets [tid_0 * ts_0, tid_1 * ts_1]
         sizes [ts_0, ts_1]
         strides [1, 2]
         upper bounds [10, 20]
  )")));
}

TEST_F(TilePropagationTest, CanPropagateToInputsOfAllReduceOp) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    %add {
      %p0 = f32[] parameter(0)
      %p1 = f32[] parameter(1)
      ROOT %a = f32[] add(p0, p1)
    }
    ENTRY %module {
      %p0 = f32[2,8,256] parameter(0)
      ROOT %ar = f32[2,8,256] all-reduce(p0), replica_groups={{0,1}},
        to_apply=%add
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  EXPECT_THAT(PropagateTileToInput(
                  *tiling_space, *root,
                  GetTestTile(*tiling_space, root->shape().dimensions()), 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2)
      -> offsets [tid_0 * ts_0, tid_1 * ts_1, tid_2 * ts_2]
         sizes [ts_0, ts_1, ts_2]
         strides [1, 2, 3]
         upper bounds [2, 8, 256]
  )")));
}

TEST_F(TilePropagationTest, CanPropagateToInputsOfAllGatherOp) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[64,256] parameter(0)
      ROOT all_gather = f32[128,256] all-gather(p0), replica_groups={{0,1}}, dimensions={0}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  EXPECT_THAT(PropagateTileToInput(
                  *tiling_space, *root,
                  GetTestTile(*tiling_space, root->shape().dimensions()), 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1)
      -> offsets [(tid_0 * ts_0) mod 64 + ((tid_0 * ts_0) / 128) * 64, tid_1 * ts_1]
         sizes [ts_0, ts_1]
         strides [1, 2]
         upper bounds [64, 256]
         replica ids {
           offsets [(tid_0 * ts_0) / 64]
           sizes [1]
           strides [1]
           upper bounds [2]
         }
  )")));
}

TEST_F(TilePropagationTest, CanPropagateToInputsOfVariadicAllGatherOp) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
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
      p0 = f32[1,2,8,16] parameter(0)
      p1 = s32[1,2] parameter(1)
      ROOT fusion = (f32[4,2,8,16], s32[4,2]) fusion(p0, p1), kind=kCustom,
        calls=f
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  const HloInstruction* ag =
      root->fused_instructions_computation()->GetInstructionWithName("ag");
  ASSERT_EQ(tiling_space->tiled_roots().size(), 2);

  // Output `k` comes from operand `k` (`p0` has gather size 1 -> output 4).
  // For valid tiles (`tid_0 * ts_0 < 4`), the input offset `(tid_0 * ts_0) / 4`
  // is 0; if the schedule pads a tile past 4, it evaluates to >= 1 so the read
  // is masked out. Output 0 uses `tid_0` and output 1 uses `tid_4`, which the
  // scheduler later maps to the same peer.
  ASSERT_OK_AND_ASSIGN(
      Tiles operand_0_tiles,
      PropagateTileToInput(*tiling_space, *ag, tiling_space->tiled_roots()[0],
                           /*output_index=*/0));
  EXPECT_THAT(operand_0_tiles, MatchToString(R"(
    0) (tid_0, tid_1, tid_2, tid_3, tid_4, tid_5)
      -> offsets [(tid_0 * ts_0) / 4, tid_1 * ts_1, tid_2 * ts_2, tid_3 * ts_3]
         sizes [ts_0, ts_1, ts_2, ts_3]
         strides [1, 1, 1, 1]
         upper bounds [1, 2, 8, 16]
         replica ids {
           offsets [tid_0 * ts_0]
           sizes [1]
           strides [1]
           upper bounds [4]
         }
  )"));

  ASSERT_OK_AND_ASSIGN(
      Tiles operand_1_tiles,
      PropagateTileToInput(*tiling_space, *ag, tiling_space->tiled_roots()[1],
                           /*output_index=*/1));
  EXPECT_THAT(operand_1_tiles, MatchToString(R"(
    0) (tid_0, tid_1, tid_2, tid_3, tid_4, tid_5)
      -> offsets [(tid_4 * ts_4) / 4, tid_5 * ts_5]
         sizes [ts_4, ts_5]
         strides [1, 1]
         upper bounds [1, 2]
         replica ids {
           offsets [tid_4 * ts_4]
           sizes [1]
           strides [1]
           upper bounds [4]
         }
  )"));

  EXPECT_THAT(
      PropagateTilesToInputs(*tiling_space, *ag, tiling_space->tiled_roots()),
      IsOkAndHolds(ElementsAre(operand_0_tiles[0], operand_1_tiles[0])));
}

TEST_F(TilePropagationTest, PropagateTilesToInputsForVariadicReduce) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    add_pair {
      a = f32[] parameter(0)
      b = s32[] parameter(1)
      c = f32[] parameter(2)
      d = s32[] parameter(3)
      add_f = f32[] add(a, c)
      add_s = s32[] add(b, d)
      ROOT t = (f32[], s32[]) tuple(add_f, add_s)
    }
    ENTRY e {
      p0 = f32[8,16] parameter(0)
      p1 = s32[8,16] parameter(1)
      c0 = f32[] constant(0)
      c1 = s32[] constant(0)
      ROOT reduce = (f32[8], s32[8]) reduce(p0, p1, c0, c1), dimensions={1},
        to_apply=add_pair
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({4, 16}));
  const OpTile& root_tile = tiling_space->tiled_roots()[0];

  EXPECT_THAT(PropagateTilesToInputs(*tiling_space, *root, {root_tile}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected 2 output tile(s)")));

  EXPECT_THAT(
      PropagateTilesToInputs(*tiling_space, *root, {root_tile, root_tile}),
      IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1) -> offsets [tid_0 * 4, 0]
      sizes [4, 16] strides [1, 1] upper bounds [8, 16]
    1) (tid_0, tid_1) -> offsets [tid_0 * 4, 0]
      sizes [4, 16] strides [1, 1] upper bounds [8, 16]
    2) (tid_0, tid_1)
      -> offsets [] sizes [] strides [] upper bounds []
    3) (tid_0, tid_1)
      -> offsets [] sizes [] strides [] upper bounds []
  )")));
}

TEST_F(TilePropagationTest, CanPropagateFromVariadicAllGatherToDotProducers) {
  HloInstruction* fusion = ParseAndGetRoot(R"(
    HloModule m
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
    }
  )");
  const HloInstruction* ag =
      fusion->fused_instructions_computation()->GetInstructionWithName("ag");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(fusion),
                          &symbolic_expr_context_));
  ASSERT_OK_AND_ASSIGN(
      Tiles ag_op0,
      PropagateTileToInput(*tiling_space, *ag, tiling_space->tiled_roots()[0],
                           /*output_index=*/0));
  EXPECT_THAT(
      PropagateTileToInput(*tiling_space, *ag->operand(0), ag_op0[0], 0),
      IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2, tid_3, tid_4, tid_5)
      -> offsets [(tid_0 * ts_0) mod 2 + ((tid_0 * ts_0) / 8) * 2, tid_5 * ts_5]
         sizes [ts_0, ts_5]
         strides [1, 1]
         upper bounds [2, 8]
         replica ids {
           offsets [(tid_0 * ts_0) / 2]
           sizes [1]
           strides [1]
           upper bounds [4]
         }
    1) (tid_0, tid_1, tid_2, tid_3, tid_4, tid_5)
      -> offsets [tid_5 * ts_5, tid_1 * ts_1]
         sizes [ts_5, ts_1]
         strides [1, 1]
         upper bounds [8, 16]
         replica ids {
           offsets [(tid_0 * ts_0) / 2]
           sizes [1]
           strides [1]
           upper bounds [4]
         }
  )")));

  ASSERT_OK_AND_ASSIGN(
      Tiles ag_op1,
      PropagateTileToInput(*tiling_space, *ag, tiling_space->tiled_roots()[1],
                           /*output_index=*/1));
  EXPECT_THAT(
      PropagateTileToInput(*tiling_space, *ag->operand(1), ag_op1[0], 0),
      IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2, tid_3, tid_4, tid_5)
      -> offsets [(tid_2 * ts_2) mod 4 + ((tid_2 * ts_2) / 16) * 4, tid_4 * ts_4]
         sizes [ts_2, ts_4]
         strides [1, 1]
         upper bounds [4, 8]
         replica ids {
           offsets [(tid_2 * ts_2) / 4]
           sizes [1]
           strides [1]
           upper bounds [4]
         }
    1) (tid_0, tid_1, tid_2, tid_3, tid_4, tid_5)
      -> offsets [tid_4 * ts_4, tid_3 * ts_3]
         sizes [ts_4, ts_3]
         strides [1, 1]
         upper bounds [8, 32]
         replica ids {
           offsets [(tid_2 * ts_2) / 4]
           sizes [1]
           strides [1]
           upper bounds [4]
         }
  )")));
}

TEST_F(TilePropagationTest,
       AllGatherInputOffsetPreservesSchedulePaddingOutOfBounds) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = f32[2,16] parameter(0)
      p1 = pred[2] parameter(1)
      ag = (f32[4,16], pred[4]) all-gather(p0, p1),
        replica_groups={{0,1}}, dimensions={0}
      gte0 = f32[4,16] get-tuple-element(ag), index=0
      gte1 = pred[4] get-tuple-element(ag), index=1
      ROOT t = (f32[4,16], pred[4]) tuple(gte0, gte1)
    }

    ENTRY e {
      p0 = f32[2,16] parameter(0)
      p1 = pred[2] parameter(1)
      ROOT fusion = (f32[4,16], pred[4]) fusion(p0, p1), kind=kCustom, calls=f
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({1, 4, 1}));
  const HloInstruction* ag =
      root->fused_instructions_computation()->GetInstructionWithName("ag");

  // Simulate a padded block for output 1 (`pred[4]` from `pred[2]`) by adding
  // `output_dim_size = 4` to its gather-dim offset (`tid_2 + 4`).
  OpTile padded_output_tile = tiling_space->tiled_roots()[1];
  SmallVector<DimTile> dim_tiles(padded_output_tile.dim_tiles());
  dim_tiles[0].offset = dim_tiles[0].offset + 4;
  ASSERT_OK_AND_ASSIGN(
      Tiles operand_1_tiles,
      PropagateTileToInput(*tiling_space, *ag,
                           padded_output_tile.CloneWithNewDims(dim_tiles),
                           /*output_index=*/1));
  ASSERT_EQ(operand_1_tiles.size(), 1);
  // At `tid_2 = 1` (padded offset = 5), `5 % 2 = 1` alone would wrap back
  // inside `pred[2]`. With the overflow term, the input offset is
  // `(5 % 2) + (5 / 4) * 2 = 3 >= 2`, keeping it out of bounds.
  EXPECT_EQ(operand_1_tiles[0].offsets()[0].Evaluate({0, 0, 1}), 3);
  EXPECT_GE(operand_1_tiles[0].offsets()[0].Evaluate({0, 0, 1}),
            operand_1_tiles[0].upper_bounds()[0].Evaluate({0, 0, 1}));
}

TEST_F(TilePropagationTest, VariadicAllGatherRejectsOutOfRangeOutputIndex) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = f32[1,8] parameter(0)
      p1 = s32[1,8] parameter(1)
      ag = (f32[4,8], s32[4,8]) all-gather(p0, p1),
        replica_groups={{0,1,2,3}}, dimensions={0}
      gte0 = f32[4,8] get-tuple-element(ag), index=0
      gte1 = s32[4,8] get-tuple-element(ag), index=1
      ROOT t = (f32[4,8], s32[4,8]) tuple(gte0, gte1)
    }

    ENTRY e {
      p0 = f32[1,8] parameter(0)
      p1 = s32[1,8] parameter(1)
      ROOT fusion = (f32[4,8], s32[4,8]) fusion(p0, p1), kind=kCustom, calls=f
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  const HloInstruction* ag =
      root->fused_instructions_computation()->GetInstructionWithName("ag");
  EXPECT_THAT(
      PropagateTileToInput(*tiling_space, *ag, tiling_space->tiled_roots()[0],
                           /*output_index=*/2),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

// Constraints on the tiling space variables hold for every tile derived from
// the output tile and must survive the propagation (like `CloneWithNewDims`).
TEST_F(TilePropagationTest, AllGatherKeepsTileConstraints) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = f32[1,8] parameter(0)
      ROOT ag = f32[4,8] all-gather(p0), replica_groups={{0,1,2,3}},
        dimensions={0}
    }

    ENTRY e {
      p0 = f32[1,8] parameter(0)
      ROOT fusion = f32[4,8] fusion(p0), kind=kCustom, calls=f
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  OpTile output_tile = tiling_space->tiled_roots()[0];
  const SymbolicExpr tid_1 = CreateSymbolicVariable(1, &symbolic_expr_context_);
  output_tile.AddConstraint(tid_1, Interval{0, 1});
  ASSERT_OK_AND_ASSIGN(
      Tiles operand_tiles,
      PropagateTileToInput(*tiling_space, *root->fused_expression_root(),
                           output_tile, /*output_index=*/0));
  ASSERT_EQ(operand_tiles.size(), 1);
  EXPECT_THAT(operand_tiles[0].constraints(),
              ElementsAre(Pair(tid_1, Interval{0, 1})));
}

TEST_F(TilePropagationTest, CanPropagateToInputsOfReduceScatterOp) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }
    ENTRY e {
      p0 = f32[128,256] parameter(0)
      ROOT reduce_scatter = f32[64,256] reduce-scatter(p0), replica_groups={{0,1}}, dimensions={0}, to_apply=add
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root,
                                   tiling_space->tiled_roots()[0], 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2)
      -> offsets [tid_0 * ts_0 * 2 + tid_2 * 64, tid_1 * ts_1]
         sizes [ts_0 * 2, ts_1]
         strides [1, 1]
         upper bounds [128, 256]
  )")));
}

TEST_F(TilePropagationTest, CanPropagateFromReduceScatterToDotOp) {
  HloInstruction* fusion = ParseAndGetRoot(R"(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }
    fusion {
      p0 = f32[128,256] parameter(0)
      p1 = f32[256,512] parameter(1)
      dot = f32[128,512] dot(p0, p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      ROOT reduce_scatter = f32[64,512] reduce-scatter(dot), replica_groups={{0,1}}, dimensions={0}, to_apply=add
    }
    ENTRY e {
      p0 = f32[128,256] parameter(0)
      p1 = f32[256,512] parameter(1)
      ROOT fusion = f32[64,512] fusion(p0, p1), kind=kCustom, calls=fusion
    }
  )");
  const HloInstruction* root = fusion->fused_expression_root();
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(fusion),
                          &symbolic_expr_context_));
  ASSERT_OK_AND_ASSIGN(auto rs_operands,
                       PropagateTileToInput(*tiling_space, *root,
                                            tiling_space->tiled_roots()[0], 0));
  EXPECT_THAT(
      PropagateTileToInput(*tiling_space, *root->operand(0), rs_operands[0], 0),
      IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2, tid_3)
      -> offsets [tid_0 * ts_0 * 2 + tid_2 * 64, tid_3 * ts_3]
         sizes [ts_0 * 2, ts_3]
         strides [1, 1]
         upper bounds [128, 256]
    1) (tid_0, tid_1, tid_2, tid_3)
      -> offsets [tid_3 * ts_3, tid_1 * ts_1]
         sizes [ts_3, ts_1]
         strides [1, 1]
         upper bounds [256, 512]
  )")));
}

TEST_F(TilePropagationTest, CanPropagateToInputsOfReduceScatterOpScatterDim1) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }
    ENTRY e {
      p0 = f32[128,256] parameter(0)
      ROOT reduce_scatter = f32[128,128] reduce-scatter(p0), replica_groups={{0,1}}, dimensions={1}, to_apply=add
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root,
                                   tiling_space->tiled_roots()[0], 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2)
      -> offsets [tid_0 * ts_0, tid_1 * ts_1 * 2 + tid_2 * 128]
         sizes [ts_0, ts_1 * 2]
         strides [1, 1]
         upper bounds [128, 256]
  )")));
}

TEST_F(TilePropagationTest, ReduceScatterRejectsNonUnitScatterStride) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }
    ENTRY e {
      p0 = f32[128,256] parameter(0)
      ROOT reduce_scatter = f32[128,128] reduce-scatter(p0), replica_groups={{0,1}}, dimensions={1}, to_apply=add
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  // GetTestTile assigns stride = index + 1 = 2 on dimension 1. Symbolic
  // propagation records `ts_1 == 1` and canonicalizes the scatter dimension's
  // stride to 1, since any valid tiling under that constraint has unit stride.
  EXPECT_THAT(PropagateTileToInput(
                  *tiling_space, *root,
                  GetTestTile(*tiling_space, root->shape().dimensions()), 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2)
      -> offsets [tid_0 * ts_0, -tid_2 * ts_1 + tid_1 * ts_1 + tid_2 * 128]
         sizes [ts_0, ts_1 * 2]
         strides [1, 1]
         upper bounds [128, 256]
  )")));
  // Symbolic propagation records `ts_1 == 1` for constant stride 2.
  EXPECT_TRUE(tiling_space->IsSatisfiedBy({128, 1}));
  EXPECT_FALSE(tiling_space->IsSatisfiedBy({128, 64}));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> concrete_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  ASSERT_OK(concrete_space->AssignTileSizes({128, 64}));
  OpTile strided_tile = concrete_space->tiled_roots()[0];
  SmallVector<DimTile> dim_tiles(strided_tile.dim_tiles());
  dim_tiles[1].stride = CreateSymbolicConstant(2, &symbolic_expr_context_);
  EXPECT_THAT(
      PropagateTileToInput(*concrete_space, *root,
                           strided_tile.CloneWithNewDims(std::move(dim_tiles)),
                           0),
      StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("Non-unit stride")));
}

TEST_F(TilePropagationTest, ReduceScatterCanonicalizesStrideForSizeOneTile) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }
    ENTRY e {
      p0 = f32[128,256] parameter(0)
      ROOT reduce_scatter = f32[128,128] reduce-scatter(p0), replica_groups={{0,1}}, dimensions={1}, to_apply=add
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({128, 1}));
  OpTile tile = tiling_space->tiled_roots()[0];

  // Positive stride > 1 on a size-1 tile is canonicalized to 1 before scaling
  // size to num_replicas.
  SmallVector<DimTile> strided_dims(tile.dim_tiles());
  strided_dims[1].stride = CreateSymbolicConstant(2, &symbolic_expr_context_);
  EXPECT_THAT(
      PropagateTileToInput(*tiling_space, *root,
                           tile.CloneWithNewDims(std::move(strided_dims)), 0),
      IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2)
      -> offsets [0, tid_1 * 2 + tid_2 * 128]
         sizes [128, 2]
         strides [1, 1]
         upper bounds [128, 256]
  )")));
}

TEST_F(TilePropagationTest,
       ReduceScatterSingleReplicaCanonicalizesStrideForSizeOneTile) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }
    ENTRY e {
      p0 = f32[128,128] parameter(0)
      ROOT reduce_scatter = f32[128,128] reduce-scatter(p0), replica_groups={{0}}, dimensions={1}, to_apply=add
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({128, 1}));
  OpTile tile = tiling_space->tiled_roots()[0];
  SmallVector<DimTile> strided_dims(tile.dim_tiles());
  strided_dims[1].stride = CreateSymbolicConstant(2, &symbolic_expr_context_);
  EXPECT_THAT(
      PropagateTileToInput(*tiling_space, *root,
                           tile.CloneWithNewDims(std::move(strided_dims)), 0),
      IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1)
      -> offsets [0, tid_1]
         sizes [128, 1]
         strides [1, 1]
         upper bounds [128, 128]
  )")));
}

TEST_F(TilePropagationTest,
       ReduceScatterSymbolicStrideAddsSizeOneOrStrideOneConstraint) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }
    ENTRY e {
      p0 = f32[128,256] parameter(0)
      ROOT reduce_scatter = f32[128,128] reduce-scatter(p0), replica_groups={{0,1}}, dimensions={1}, to_apply=add
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  OpTile tile = tiling_space->tiled_roots()[0];
  SmallVector<DimTile> dim_tiles(tile.dim_tiles());
  // Use `ts_0` as a symbolic stride on the scatter dimension (whose size is
  // `ts_1`).
  dim_tiles[1].stride = CreateSymbolExpr(
      /*symbol_id=*/0, &symbolic_expr_context_);
  EXPECT_THAT(
      PropagateTileToInput(*tiling_space, *root,
                           tile.CloneWithNewDims(std::move(dim_tiles)), 0),
      IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2)
      -> offsets [tid_0 * ts_0, tid_1 * ts_1 * 2 + tid_2 * 128]
         sizes [ts_0, ts_1 * 2]
         strides [1, 1]
         upper bounds [128, 256]
  )")));

  EXPECT_TRUE(tiling_space->IsSatisfiedBy({1, 64}));
  EXPECT_TRUE(tiling_space->IsSatisfiedBy({2, 1}));
  EXPECT_FALSE(tiling_space->IsSatisfiedBy({2, 64}));
}

TEST_F(TilePropagationTest,
       ReduceScatterSymbolicCanonicalizesStrideForSizeOneTile) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }
    ENTRY e {
      p0 = f32[128,256] parameter(0)
      ROOT reduce_scatter = f32[128,128] reduce-scatter(p0), replica_groups={{0,1}}, dimensions={1}, to_apply=add
    }
  )");
  // Constant size == 1 with constant stride > 1 canonicalizes stride to 1
  // before scaling size to num_replicas, without adding any constraint.
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<TilingSpace> tiling_space,
        TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                            &symbolic_expr_context_));
    OpTile tile = tiling_space->tiled_roots()[0];
    SmallVector<DimTile> dim_tiles(tile.dim_tiles());
    dim_tiles[1].size = CreateSymbolicConstant(1, &symbolic_expr_context_);
    dim_tiles[1].stride = CreateSymbolicConstant(2, &symbolic_expr_context_);
    EXPECT_THAT(
        PropagateTileToInput(*tiling_space, *root,
                             tile.CloneWithNewDims(std::move(dim_tiles)), 0),
        IsOkAndHolds(MatchToString(R"(
      0) (tid_0, tid_1, tid_2)
        -> offsets [tid_0 * ts_0, tid_1 * ts_1 * 2 + tid_2 * ts_1 + tid_2 * 127]
           sizes [ts_0, 2]
           strides [1, 1]
           upper bounds [128, 256]
    )")));
    EXPECT_TRUE(tiling_space->IsSatisfiedBy({128, 64}));
  }
  // Constant size == 1 with non-remappable stride (depends on tid_0) also
  // canonicalizes stride to 1 without adding any constraint.
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<TilingSpace> tiling_space,
        TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                            &symbolic_expr_context_));
    OpTile tile = tiling_space->tiled_roots()[0];
    SmallVector<DimTile> dim_tiles(tile.dim_tiles());
    dim_tiles[1].size = CreateSymbolicConstant(1, &symbolic_expr_context_);
    dim_tiles[1].stride = CreateDimExpr(0, &symbolic_expr_context_);
    EXPECT_THAT(
        PropagateTileToInput(*tiling_space, *root,
                             tile.CloneWithNewDims(std::move(dim_tiles)), 0),
        IsOkAndHolds(MatchToString(R"(
      0) (tid_0, tid_1, tid_2)
        -> offsets [tid_0 * ts_0, tid_1 * ts_1 * 2 + tid_2 * ts_1 + tid_2 * 127]
           sizes [ts_0, 2]
           strides [1, 1]
           upper bounds [128, 256]
    )")));
    EXPECT_TRUE(tiling_space->IsSatisfiedBy({128, 64}));
  }
}

TEST_F(TilePropagationTest,
       ReduceScatterSymbolicSkipsConstraintForNonRemappableExprs) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }
    ENTRY e {
      p0 = f32[128,256] parameter(0)
      ROOT reduce_scatter = f32[128,128] reduce-scatter(p0), replica_groups={{0,1}}, dimensions={1}, to_apply=add
    }
  )");
  // Non-remappable size (depends on tid_0) with remappable stride (ts_0):
  // no constraint is added.
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<TilingSpace> tiling_space,
        TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                            &symbolic_expr_context_));
    OpTile tile = tiling_space->tiled_roots()[0];
    SmallVector<DimTile> dim_tiles(tile.dim_tiles());
    dim_tiles[1].size = CreateDimExpr(0, &symbolic_expr_context_);
    dim_tiles[1].stride = CreateSymbolExpr(
        /*symbol_id=*/0, &symbolic_expr_context_);
    ASSERT_OK(PropagateTileToInput(
        *tiling_space, *root, tile.CloneWithNewDims(std::move(dim_tiles)), 0));
    EXPECT_TRUE(tiling_space->IsSatisfiedBy({2, 64}));
  }
  // Non-remappable stride (depends on tid_0): no constraint is added.
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<TilingSpace> tiling_space,
        TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                            &symbolic_expr_context_));
    OpTile tile = tiling_space->tiled_roots()[0];
    SmallVector<DimTile> dim_tiles(tile.dim_tiles());
    dim_tiles[1].stride = CreateDimExpr(0, &symbolic_expr_context_);
    ASSERT_OK(PropagateTileToInput(
        *tiling_space, *root, tile.CloneWithNewDims(std::move(dim_tiles)), 0));
    EXPECT_TRUE(tiling_space->IsSatisfiedBy({128, 64}));
  }
}

TEST_F(TilePropagationTest, ReduceScatterRejectsTileCrossingShards) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }
    ENTRY e {
      p0 = f32[192,256] parameter(0)
      ROOT reduce_scatter = f32[96,256] reduce-scatter(p0), replica_groups={{0,1}}, dimensions={0}, to_apply=add
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  // Operand tile 32 * 2 = 64: block 1 reads rows [64, 128), crossing 96.
  ASSERT_OK(tiling_space->AssignTileSizes({32, 256}));
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root,
                                   tiling_space->tiled_roots()[0], 0),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST_F(TilePropagationTest, CanPropagateToInputsOfVariadicReduceScatterOp) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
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
      p0 = f32[4,64] parameter(0)
      p1 = f32[4,1] parameter(1)
      ROOT fusion = (f32[2,64], f32[2,1]) fusion(p0, p1), kind=kCustom,
        calls=f
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  const HloInstruction* rs =
      root->fused_instructions_computation()->GetInstructionWithName("rs");
  ASSERT_EQ(tiling_space->tiled_roots().size(), 2);
  EXPECT_THAT(
      PropagateTileToInput(*tiling_space, *rs, tiling_space->tiled_roots()[0],
                           /*output_index=*/0),
      IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2, tid_3, tid_4, tid_5)
      -> offsets [tid_0 * ts_0 * 2 + tid_4 * 2, tid_1 * ts_1]
         sizes [ts_0 * 2, ts_1]
         strides [1, 1]
         upper bounds [4, 64]
  )")));

  EXPECT_THAT(
      PropagateTileToInput(*tiling_space, *rs, tiling_space->tiled_roots()[1],
                           /*output_index=*/1),
      IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2, tid_3, tid_4, tid_5)
      -> offsets [tid_2 * ts_2 * 2 + tid_5 * 2, tid_3 * ts_3]
         sizes [ts_2 * 2, ts_3]
         strides [1, 1]
         upper bounds [4, 1]
  )")));
}

TEST_F(TilePropagationTest, CanPropagateFromVariadicReduceScatterToDotOps) {
  HloInstruction* fusion = ParseAndGetRoot(R"(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }
    fusion {
      lhs0 = f32[128,256] parameter(0)
      rhs0 = f32[256,512] parameter(1)
      lhs1 = f32[64,128] parameter(2)
      rhs1 = f32[128,256] parameter(3)
      dot0 = f32[128,512] dot(lhs0, rhs0),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
      dot1 = f32[64,256] dot(lhs1, rhs1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
      rs = (f32[64,512], f32[32,256]) reduce-scatter(dot0, dot1),
        replica_groups={{0,1}}, dimensions={0}, to_apply=add
      gte0 = f32[64,512] get-tuple-element(rs), index=0
      gte1 = f32[32,256] get-tuple-element(rs), index=1
      ROOT t = (f32[64,512], f32[32,256]) tuple(gte0, gte1)
    }
    ENTRY e {
      lhs0 = f32[128,256] parameter(0)
      rhs0 = f32[256,512] parameter(1)
      lhs1 = f32[64,128] parameter(2)
      rhs1 = f32[128,256] parameter(3)
      ROOT fusion = (f32[64,512], f32[32,256])
        fusion(lhs0, rhs0, lhs1, rhs1), kind=kCustom, calls=fusion
    }
  )");
  const HloInstruction* rs =
      fusion->fused_instructions_computation()->GetInstructionWithName("rs");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(fusion),
                          &symbolic_expr_context_));
  ASSERT_OK_AND_ASSIGN(
      Tiles rs_operand_0,
      PropagateTileToInput(*tiling_space, *rs, tiling_space->tiled_roots()[0],
                           /*output_index=*/0));
  EXPECT_THAT(
      PropagateTileToInput(*tiling_space, *rs->operand(0), rs_operand_0[0], 0),
      IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2, tid_3, tid_4, tid_5, tid_6, tid_7)
      -> offsets [tid_0 * ts_0 * 2 + tid_4 * 64, tid_7 * ts_7]
         sizes [ts_0 * 2, ts_7]
         strides [1, 1]
         upper bounds [128, 256]
    1) (tid_0, tid_1, tid_2, tid_3, tid_4, tid_5, tid_6, tid_7)
      -> offsets [tid_7 * ts_7, tid_1 * ts_1]
         sizes [ts_7, ts_1]
         strides [1, 1]
         upper bounds [256, 512]
  )")));

  ASSERT_OK_AND_ASSIGN(
      Tiles rs_operand_1,
      PropagateTileToInput(*tiling_space, *rs, tiling_space->tiled_roots()[1],
                           /*output_index=*/1));
  EXPECT_THAT(
      PropagateTileToInput(*tiling_space, *rs->operand(1), rs_operand_1[0], 0),
      IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2, tid_3, tid_4, tid_5, tid_6, tid_7)
      -> offsets [tid_2 * ts_2 * 2 + tid_5 * 32, tid_6 * ts_6]
         sizes [ts_2 * 2, ts_6]
         strides [1, 1]
         upper bounds [64, 128]
    1) (tid_0, tid_1, tid_2, tid_3, tid_4, tid_5, tid_6, tid_7)
      -> offsets [tid_6 * ts_6, tid_3 * ts_3]
         sizes [ts_6, ts_3]
         strides [1, 1]
         upper bounds [128, 256]
  )")));
}

TEST_F(TilePropagationTest, VariadicReduceScatterRejectsOutOfRangeOutputIndex) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }
    f {
      p0 = f32[4,8] parameter(0)
      p1 = f32[4,8] parameter(1)
      rs = (f32[2,8], f32[2,8]) reduce-scatter(p0, p1),
        replica_groups={{0,1}}, dimensions={0}, to_apply=add
      gte0 = f32[2,8] get-tuple-element(rs), index=0
      gte1 = f32[2,8] get-tuple-element(rs), index=1
      ROOT t = (f32[2,8], f32[2,8]) tuple(gte0, gte1)
    }

    ENTRY e {
      p0 = f32[4,8] parameter(0)
      p1 = f32[4,8] parameter(1)
      ROOT fusion = (f32[2,8], f32[2,8]) fusion(p0, p1), kind=kCustom, calls=f
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  const HloInstruction* rs =
      root->fused_instructions_computation()->GetInstructionWithName("rs");
  EXPECT_THAT(
      PropagateTileToInput(*tiling_space, *rs, tiling_space->tiled_roots()[0],
                           /*output_index=*/2),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(TilePropagationTest, VariadicReduceScatterChecksShardBoundaryPerOutput) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }
    f {
      p0 = f32[192,256] parameter(0)
      p1 = f32[192,8] parameter(1)
      rs = (f32[96,256], f32[96,8]) reduce-scatter(p0, p1),
        replica_groups={{0,1}}, dimensions={0}, to_apply=add
      gte0 = f32[96,256] get-tuple-element(rs), index=0
      gte1 = f32[96,8] get-tuple-element(rs), index=1
      ROOT t = (f32[96,256], f32[96,8]) tuple(gte0, gte1)
    }

    ENTRY e {
      p0 = f32[192,256] parameter(0)
      p1 = f32[192,8] parameter(1)
      ROOT fusion = (f32[96,256], f32[96,8]) fusion(p0, p1), kind=kCustom,
        calls=f
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  const HloInstruction* rs =
      root->fused_instructions_computation()->GetInstructionWithName("rs");
  // Output 0: operand tile 32 * 2 = 64 rows; block 1 reads rows [64, 128),
  // crossing the shard boundary at 96. Output 1: operand tile 48 * 2 = 96
  // rows is exactly one shard and is fine.
  ASSERT_OK(tiling_space->AssignTileSizes({32, 256, 48, 8}));
  EXPECT_THAT(
      PropagateTileToInput(*tiling_space, *rs, tiling_space->tiled_roots()[0],
                           /*output_index=*/0),
      StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_OK(PropagateTileToInput(*tiling_space, *rs,
                                 tiling_space->tiled_roots()[1],
                                 /*output_index=*/1));
}

TEST_F(TilePropagationTest, CanPropagateToInputOfBroadcastOp) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[10,30] parameter(0)
      ROOT broadcast = f32[10,20,30] broadcast(p0), dimensions={0,2}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  EXPECT_THAT(PropagateTileToInput(
                  *tiling_space, *root,
                  GetTestTile(*tiling_space, root->shape().dimensions()), 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2)
      -> offsets [tid_0 * ts_0, tid_2 * ts_2]
         sizes [ts_0, ts_2]
         strides [1, 3]
         upper bounds [10, 30]
  )")));
}

TEST_F(TilePropagationTest, CanPropagateToOutputOfBroadcastOp) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[10,30] parameter(0)
      ROOT broadcast = f32[10,20,30] broadcast(p0), dimensions={0,2}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  EXPECT_THAT(
      PropagateTileToOutput(
          *tiling_space, *root,
          GetTestTile(*tiling_space, root->operand(0)->shape().dimensions()),
          0),
      IsOkAndHolds(MatchToString(R"(
      0) (tid_0, tid_1, tid_2)
         -> offsets [tid_0 * ts_0, 0, tid_1 * ts_1]
            sizes [ts_0, 32, ts_1]
            strides [1, 1, 2]
            upper bounds [10, 20, 30]
  )")));
}

TEST_F(TilePropagationTest, CanPropagateThroughBitcastTransposeOp) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[3, 12288, 6, 128] parameter(0)
      ROOT bitcast = f32[3, 6, 128, 12288] {2, 1, 3, 0} bitcast(p0)
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  EXPECT_THAT(PropagateTileToInput(
                  *tiling_space, *root,
                  GetTestTile(*tiling_space, root->shape().dimensions()), 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2, tid_3)
      -> offsets [tid_0 * ts_0, tid_3 * ts_3, tid_1 * ts_1, tid_2 * ts_2]
         sizes [ts_0, ts_3, ts_1, ts_2]
         strides [1, 4, 2, 3]
         upper bounds [3, 12288, 6, 128]
  )")));
  EXPECT_THAT(
      PropagateTileToOutput(
          *tiling_space, *root,
          GetTestTile(*tiling_space, root->operand(0)->shape().dimensions()),
          0),
      IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2, tid_3)
      -> offsets [tid_0 * ts_0, tid_2 * ts_2, tid_3 * ts_3, tid_1 * ts_1]
         sizes [ts_0, ts_2, ts_3, ts_1]
         strides [1, 3, 4, 2]
         upper bounds [3, 6, 128, 12288]
  )")));
}

TEST_F(TilePropagationTest, CanNotPropagateThroughBitcastReshapeOp) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[4, 32] parameter(0)
      ROOT bitcast = f32[4, 8, 4] bitcast(p0)
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({2, 2, 2}));
  EXPECT_THAT(PropagateTileToInput(
                  *tiling_space, *root,
                  GetTestTile(*tiling_space, root->shape().dimensions()), 0),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST_F(TilePropagationTest, CanNotPropagateThroughBitcastTrtInput) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = bf16[16, 4096, 8, 256]{3, 2, 1, 0} parameter(0)
      ROOT bitcast = bf16[16, 2048, 4096]{1, 2, 0} bitcast(p0)
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({2, 2, 2}));
  EXPECT_THAT(PropagateTileToInput(
                  *tiling_space, *root,
                  GetTestTile(*tiling_space, root->shape().dimensions()), 0),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST_F(TilePropagationTest, AllowSymbolicTilingOfRehsapeButRejectsConcrete) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[4, 4, 4, 4] parameter(0)
      ROOT bitcast = f32[256] bitcast(p0)
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));

  EXPECT_OK(PropagateTileToInput(*tiling_space, *root,
                                 tiling_space->tiled_roots()[0], 0));
  EXPECT_FALSE(tiling_space->IsSatisfiedBy({10}));
  EXPECT_TRUE(tiling_space->IsSatisfiedBy({16}));
  EXPECT_THAT(tiling_space->AssignTileSizes({10}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("do not satisfy constraint")));

  // Without symbolic constraints, concrete propagation rejects tile size 10
  // as "Multiple dimensions are partially tiled".
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> concrete_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  ASSERT_OK(concrete_space->AssignTileSizes({10}));
  OpTile input_tile = concrete_space->tiled_roots()[0];
  input_tile.Simplify();
  EXPECT_THAT(PropagateTileToInput(*concrete_space, *root, input_tile, 0),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST_F(TilePropagationTest, CanPropagateToInputsOfConcatenateOp) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[10] parameter(0)
      p1 = f32[20] parameter(1)
      p2 = f32[30] parameter(2)
      ROOT concatenate = f32[60] concatenate(p0, p1, p2), dimensions={0}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  EXPECT_THAT(PropagateTileToInput(
                  *tiling_space, *root,
                  GetTestTile(*tiling_space, root->shape().dimensions()), 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0)
      -> offsets [tid_0 * ts_0]
         sizes [ts_0]
         strides [1]
         upper bounds [10]
         constraints {tid_0 * ts_0 in [0, 9]}
    1) (tid_0)
      -> offsets [tid_0 * ts_0 - 10]
         sizes [ts_0]
         strides [1]
         upper bounds [20]
         constraints {tid_0 * ts_0 - 10 in [0, 19]}
    2) (tid_0)
      -> offsets [tid_0 * ts_0 - 30]
         sizes [ts_0]
         strides [1]
         upper bounds [30]
         constraints {tid_0 * ts_0 - 30 in [0, 29]}
  )")));
  EXPECT_OK(tiling_space->AssignTileSizes({10}));
  ASSERT_OK_AND_ASSIGN(Tiles concrete_tiled_operands,
                       PropagateTileToInput(*tiling_space, *root,
                                            tiling_space->tiled_roots()[0], 0));
  for (auto& tile : concrete_tiled_operands) {
    tile.Simplify();
  }
  EXPECT_THAT(concrete_tiled_operands, MatchToString(R"(
    0) (tid_0)
      -> offsets [0]
         sizes [10]
         strides [1]
         upper bounds [10]
         constraints {tid_0 * 10 in [0, 9]}
    1) (tid_0)
      -> offsets [tid_0 * 10 - 10]
         sizes [10]
         strides [1]
         upper bounds [20]
         constraints {tid_0 * 10 - 10 in [0, 19]}
    2) (tid_0)
      -> offsets [tid_0 * 10 - 30]
         sizes [10]
         strides [1]
         upper bounds [30]
         constraints {tid_0 * 10 - 30 in [0, 29]}
  )"));
}

TEST_F(TilePropagationTest, CanPropagateToOutputsOfConcatenateOp) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[10, 5] parameter(0)
      p1 = f32[10, 8] parameter(1)
      p2 = f32[10, 2] parameter(2)
      ROOT concatenate = f32[10, 15] concatenate(p0, p1, p2), dimensions={1}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));

  // Operand 0
  EXPECT_THAT(
      PropagateTileToOutput(
          *tiling_space, *root,
          GetTestTile(*tiling_space, root->operand(0)->shape().dimensions()),
          0),
      IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1)
      -> offsets [tid_0 * ts_0, tid_1 * ts_1]
         sizes [ts_0, ts_1]
         strides [1, 2]
         upper bounds [10, 5]
  )")));

  // Operand 1
  EXPECT_THAT(
      PropagateTileToOutput(
          *tiling_space, *root,
          GetTestTile(*tiling_space, root->operand(1)->shape().dimensions()),
          1),
      IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1)
      -> offsets [tid_0 * ts_0, tid_1 * ts_1 + 5]
         sizes [ts_0, ts_1]
         strides [1, 2]
         upper bounds [10, 13]
  )")));

  // Operand 2
  EXPECT_THAT(
      PropagateTileToOutput(
          *tiling_space, *root,
          GetTestTile(*tiling_space, root->operand(2)->shape().dimensions()),
          2),
      IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1)
      -> offsets [tid_0 * ts_0, tid_1 * ts_1 + 13]
         sizes [ts_0, ts_1]
         strides [1, 2]
         upper bounds [10, 15]
  )")));
}

TEST_F(TilePropagationTest,
       CanPropagateToInputsOfConcatenateOpWithNonDefaultUpperBound) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[10] parameter(0)
      p1 = f32[20] parameter(1)
      p2 = f32[30] parameter(2)
      ROOT concatenate = f32[60] concatenate(p0, p1, p2), dimensions={0}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  OpTile tile = GetTestTile(*tiling_space, root->shape().dimensions());
  llvm::SmallVector<SymbolicExpr, 1> upper_bounds{
      CreateSymbolicConstant(25, &symbolic_expr_context_)};
  tile = OpTile{*tiling_space, tile.offsets(), tile.sizes(), tile.strides(),
                upper_bounds};
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root, tile, 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0)
      -> offsets [tid_0 * ts_0]
         sizes [ts_0]
         strides [1]
         upper bounds [10]
         constraints {tid_0 * ts_0 in [0, 9]}
    1) (tid_0)
      -> offsets [tid_0 * ts_0 - 10]
         sizes [ts_0]
         strides [1]
         upper bounds [15]
         constraints {tid_0 * ts_0 - 10 in [0, 19]}
    2) (tid_0)
      -> offsets [tid_0 * ts_0 - 30]
         sizes [ts_0]
         strides [1]
         upper bounds [0]
         constraints {tid_0 * ts_0 - 30 in [0, 29]}
  )")));
}

TEST_F(TilePropagationTest,
       CanPropagateToInputsOfConcatenateOpWithNonConstantUpperBound) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[10] parameter(0)
      p1 = f32[20] parameter(1)
      p2 = f32[30] parameter(2)
      ROOT concatenate = f32[60] concatenate(p0, p1, p2), dimensions={0}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  OpTile tile = GetTestTile(*tiling_space, root->shape().dimensions());
  llvm::SmallVector<SymbolicExpr, 1> upper_bounds{
      CreateDimExpr(0, &symbolic_expr_context_) * 30};
  tile = OpTile{*tiling_space, tile.offsets(), tile.sizes(), tile.strides(),
                upper_bounds};
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root, tile, 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0)
      -> offsets [tid_0 * ts_0]
         sizes [ts_0]
         strides [1]
         upper bounds [max(min(tid_0 * 30, 10), 0)]
         constraints {tid_0 * ts_0 in [0, 9]}
    1) (tid_0)
      -> offsets [tid_0 * ts_0 - 10]
         sizes [ts_0]
         strides [1]
         upper bounds [max(min(tid_0 * 30 - 10, 20), 0)]
         constraints {tid_0 * ts_0 - 10 in [0, 19]}
    2) (tid_0)
      -> offsets [tid_0 * ts_0 - 30]
         sizes [ts_0]
         strides [1]
         upper bounds [max(min(tid_0 * 30 - 30, 30), 0)]
         constraints {tid_0 * ts_0 - 30 in [0, 29]}
  )")));
}

TEST_F(TilePropagationTest, CanPropagateToInputsOfPadOpWithEdgePadding) {
  auto root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[4,4] parameter(0)
      p1 = f32[] parameter(1)
      ROOT pad = f32[12,13] pad(p0, p1), padding=1_7x0_9
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  EXPECT_THAT(PropagateTileToInput(
                  *tiling_space, *root,
                  GetTestTile(*tiling_space, root->shape().dimensions()),
                  /*output_index=*/0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1)
      -> offsets [tid_0 * ts_0 - 1, tid_1 * ts_1]
         sizes [ts_0, ts_1]
         strides [1, 2]
         upper bounds [4, 4]
    1) (tid_0, tid_1)
      -> offsets [] sizes [] strides [] upper bounds []
  )")));
}

TEST_F(TilePropagationTest, CanNotPropagateToInputsOfPadOpWithInteriorPadding) {
  auto root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[4,4] parameter(0)
      p1 = f32[] parameter(1)
      ROOT pad = f32[30,13] pad(p0, p1), padding=1_4_7x0_9
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  EXPECT_THAT(PropagateTileToInput(
                  *tiling_space, *root,
                  GetTestTile(*tiling_space, root->shape().dimensions()),
                  /*output_index=*/0),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST_F(TilePropagationTest,
       CanPropagateToInputsOfPadOpWithNegativeEdgePadding) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[10,10] parameter(0)
      p1 = f32[] parameter(1)
      ROOT pad = f32[8,7] pad(p0, p1), padding=-2_0x1_-4
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  EXPECT_THAT(PropagateTileToInput(
                  *tiling_space, *root,
                  GetTestTile(*tiling_space, root->shape().dimensions()),
                  /*output_index=*/0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1)
      -> offsets [tid_0 * ts_0 + 2, tid_1 * ts_1 - 1]
         sizes [ts_0, ts_1]
         strides [1, 2]
         upper bounds [10, 6]
    1) (tid_0, tid_1)
      -> offsets [] sizes [] strides [] upper bounds []
  )")));
}

TEST_F(TilePropagationTest,
       PadOpWithNegativeHighPaddingClampsSymbolicUpperBound) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[10] parameter(0)
      p1 = f32[] parameter(1)
      ROOT pad = f32[7] pad(p0, p1), padding=1_-4
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  OpTile output_tile = GetTestTile(*tiling_space, root->shape().dimensions());
  SmallVector<DimTile> dim_tiles(output_tile.dim_tiles().begin(),
                                 output_tile.dim_tiles().end());
  dim_tiles[0].upper_bound = CreateDimExpr(0, &symbolic_expr_context_) * 10;
  OpTile symbolic_ub_tile = output_tile.CloneWithNewDims(std::move(dim_tiles));

  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root, symbolic_ub_tile,
                                   /*output_index=*/0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0)
      -> offsets [tid_0 * ts_0 - 1]
         sizes [ts_0]
         strides [1]
         upper bounds [max(min(tid_0 * 10 - 1, 6), 0)]
    1) (tid_0)
      -> offsets [] sizes [] strides [] upper bounds []
  )")));
}

TEST_F(TilePropagationTest, PadOpPreservesTighterConsumerUpperBound) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[10,10] parameter(0)
      p1 = f32[] parameter(1)
      ROOT pad = f32[16,14] pad(p0, p1), padding=4_2x4_0
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  OpTile output_tile = GetTestTile(*tiling_space, root->shape().dimensions());
  SmallVector<DimTile> dim_tiles(output_tile.dim_tiles().begin(),
                                 output_tile.dim_tiles().end());
  // Dim 0: upper bound 8 - low_pad 4 = 4 (< operand_dim 10).
  dim_tiles[0].upper_bound = CreateSymbolicConstant(8, &symbolic_expr_context_);
  // Dim 1: upper bound 2 - low_pad 4 = -2 -> clamped to 0.
  dim_tiles[1].upper_bound = CreateSymbolicConstant(2, &symbolic_expr_context_);
  OpTile tighter_tile = output_tile.CloneWithNewDims(std::move(dim_tiles));

  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root, tighter_tile,
                                   /*output_index=*/0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1)
      -> offsets [tid_0 * ts_0 - 4, tid_1 * ts_1 - 4]
         sizes [ts_0, ts_1]
         strides [1, 2]
         upper bounds [4, 0]
    1) (tid_0, tid_1)
      -> offsets [] sizes [] strides [] upper bounds []
  )")));
}

TEST_F(TilePropagationTest, PadOpCanonicalizesChainedOffsets) {
  HloInstruction* fusion = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = f32[8] parameter(0)
      c0 = f32[] constant(0)
      pad1 = f32[10] pad(p0, c0), padding=2_0
      ROOT pad2 = f32[13] pad(pad1, c0), padding=3_0
    }
    ENTRY e {
      p0 = f32[8] parameter(0)
      ROOT fusion = f32[13] fusion(p0), kind=kCustom, calls=f
    }
  )");
  const HloComputation* fused = fusion->fused_instructions_computation();
  const HloInstruction* pad2 = fused->root_instruction();
  const HloInstruction* pad1 = pad2->operand(0);
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK_AND_ASSIGN(Tiles pad2_operands,
                       PropagateTileToInput(*tiling_space, *pad2,
                                            tiling_space->tiled_roots()[0], 0));
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *pad1, pad2_operands[0], 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0)
      -> offsets [tid_0 * ts_0 - 5]
         sizes [ts_0]
         strides [1]
         upper bounds [8]
    1) (tid_0)
      -> offsets [] sizes [] strides [] upper bounds []
  )")));
}

TEST_F(TilePropagationTest, CanPropagateToInputsOfTransposeOp) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[2,5,1,3] parameter(0)
      ROOT transpose = f32[1,2,3,5] transpose(p0), dimensions={2,0,3,1}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  EXPECT_THAT(PropagateTileToInput(
                  *tiling_space, *root,
                  GetTestTile(*tiling_space, root->shape().dimensions()), 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2, tid_3)
      -> offsets [tid_1 * ts_1, tid_3 * ts_3, tid_0 * ts_0, tid_2 * ts_2]
         sizes [ts_1, ts_3, ts_0, ts_2]
         strides [2, 4, 1, 3]
         upper bounds [2, 5, 1, 3]
  )")));
}

TEST_F(TilePropagationTest, CanPropagateToOutputOfTransposeOp) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[2,5,1,3] parameter(0)
      ROOT transpose = f32[1,2,3,5] transpose(p0), dimensions={2,0,3,1}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  EXPECT_THAT(
      PropagateTileToOutput(
          *tiling_space, *root,
          GetTestTile(*tiling_space, root->operand(0)->shape().dimensions()),
          0),
      IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2, tid_3)
      -> offsets [tid_2 * ts_2, tid_0 * ts_0, tid_3 * ts_3, tid_1 * ts_1]
         sizes [ts_2, ts_0, ts_3, ts_1]
         strides [3, 1, 4, 2]
         upper bounds [1, 2, 3, 5]
  )")));
}

TEST_F(TilePropagationTest, CanPropagateToInputsOfSliceOp) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[5,7,13] parameter(0)
      ROOT slice = f32[2,7,4] slice(p0), slice={[1:5:2], [0:7], [5:13:2]}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  EXPECT_THAT(PropagateTileToInput(
                  *tiling_space, *root,
                  GetTestTile(*tiling_space, root->shape().dimensions()), 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2)
      -> offsets [tid_0 * ts_0 * 2 + 1, tid_1 * ts_1, tid_2 * ts_2 * 2 + 5]
         sizes [ts_0, ts_1, ts_2]
         strides [2, 2, 6]
         upper bounds [5, 7, 13]
  )")));
}

TEST_F(TilePropagationTest, CanPropagateToInputsOfDynSliceOp) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = s32[20,2,258] parameter(0)
      c4 = s32[] constant(4)
      p1 = s32[] parameter(1)
      p2 = s32[] parameter(2)
      ROOT ds = s32[1,2,32] dynamic-slice(p0, c4, p1, p2),
        dynamic_slice_sizes={1, 2, 32}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  OpTile tile = GetTestTile(*tiling_space, root->shape().dimensions());
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root, tile, 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2){rt_0, rt_1, rt_2}
      -> offsets [tid_0 * ts_0 + 4, rt_1 + tid_1 * ts_1, rt_2 + tid_2 * ts_2]
         sizes [ts_0, ts_1, ts_2]
         strides [1, 2, 3]
         upper bounds [5, rt_1 + 2, rt_2 + 32]
    1) (tid_0, tid_1, tid_2){rt_0, rt_1, rt_2}
      -> offsets [] sizes [] strides [] upper bounds []
    2) (tid_0, tid_1, tid_2){rt_0, rt_1, rt_2}
      -> offsets [] sizes [] strides [] upper bounds []
    3) (tid_0, tid_1, tid_2){rt_0, rt_1, rt_2}
      -> offsets [] sizes [] strides [] upper bounds []
  )")));
}

TEST_F(TilePropagationTest, CanPropagateToInputsOfDynUpdateSliceOp) {
  HloInstruction* fusion = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = s32[20,2,258] parameter(0)
      base = s32[20,2,258] negate(p0)
      p1 = s32[4,2,32] parameter(1)
      c4 = s32[] constant(4)
      p2 = s32[] parameter(2)
      p3 = s32[] parameter(3)
      ROOT dus = s32[20,2,258] dynamic-update-slice(base, p1, c4, p2, p3)
    }
    ENTRY e {
      p0 = s32[20,2,258] parameter(0)
      p1 = s32[4,2,32] parameter(1)
      p2 = s32[] parameter(2)
      p3 = s32[] parameter(3)
      ROOT fusion = s32[20,2,258] fusion(p0, p1, p2, p3), kind=kCustom, calls=f
    }
  )");
  const HloInstruction* root = fusion->fused_expression_root();
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(fusion),
                          &symbolic_expr_context_));
  OpTile tile = GetTestTile(*tiling_space, root->shape().dimensions());
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root, tile, 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2){rt_0, rt_1, rt_2}
      -> offsets [tid_0 * ts_0, tid_1 * ts_1, tid_2 * ts_2]
         sizes [ts_0, ts_1, ts_2]
         strides [1, 2, 3]
         upper bounds [20, 2, 258]
    1) (tid_0, tid_1, tid_2){rt_0, rt_1, rt_2}
      -> offsets [tid_0 * ts_0 - 4, tid_1 * ts_1 - rt_1, tid_2 * ts_2 - rt_2]
         sizes [ts_0, ts_1, ts_2]
         strides [1, 2, 3]
         upper bounds [4, 2, 32]
    2) (tid_0, tid_1, tid_2){rt_0, rt_1, rt_2}
      -> offsets [] sizes [] strides [] upper bounds []
    3) (tid_0, tid_1, tid_2){rt_0, rt_1, rt_2}
      -> offsets [] sizes [] strides [] upper bounds []
    4) (tid_0, tid_1, tid_2){rt_0, rt_1, rt_2}
      -> offsets [] sizes [] strides [] upper bounds []
  )")));

  // Assigning concrete tile sizes simplifies rt_1 (bounds [0, 0]) to 0.
  ASSERT_OK(tiling_space->AssignTileSizes({4, 2, 32}));
  ASSERT_OK_AND_ASSIGN(Tiles concrete_tiles,
                       PropagateTileToInput(*tiling_space, *root,
                                            tiling_space->tiled_roots()[0], 0));
  for (OpTile& operand_tile : concrete_tiles) {
    operand_tile.Simplify();
  }
  EXPECT_THAT(concrete_tiles, MatchToString(R"(
    0) (tid_0, tid_1, tid_2){rt_0, rt_1, rt_2}
      -> offsets [tid_0 * 4, 0, tid_2 * 32]
         sizes [4, 2, 32]
         strides [1, 1, 1]
         upper bounds [20, 2, 258]
    1) (tid_0, tid_1, tid_2){rt_0, rt_1, rt_2}
      -> offsets [tid_0 * 4 - 4, 0, tid_2 * 32 - rt_2]
         sizes [4, 2, 32]
         strides [1, 1, 1]
         upper bounds [4, 2, 32]
    2) (tid_0, tid_1, tid_2){rt_0, rt_1, rt_2}
      -> offsets [] sizes [] strides [] upper bounds []
    3) (tid_0, tid_1, tid_2){rt_0, rt_1, rt_2}
      -> offsets [] sizes [] strides [] upper bounds []
    4) (tid_0, tid_1, tid_2){rt_0, rt_1, rt_2}
      -> offsets [] sizes [] strides [] upper bounds []
  )"));
}

TEST_F(TilePropagationTest, CanPropagateToInputsOfInPlaceDynUpdateSliceOp) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = s32[20,2,258] parameter(0)
      p1 = s32[4,2,32] parameter(1)
      c4 = s32[] constant(4)
      p2 = s32[] parameter(2)
      p3 = s32[] parameter(3)
      ROOT dus = s32[20,2,258] dynamic-update-slice(p0, p1, c4, p2, p3)
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root,
                                   tiling_space->tiled_roots()[0], 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2){rt_0, rt_1, rt_2}
      -> offsets [tid_0 * ts_0 + 4, tid_1 * ts_1 + rt_1, tid_2 * ts_2 + rt_2]
         sizes [ts_0, ts_1, ts_2]
         strides [1, 1, 1]
         upper bounds [20, 2, 258]
    1) (tid_0, tid_1, tid_2){rt_0, rt_1, rt_2}
      -> offsets [tid_0 * ts_0, tid_1 * ts_1, tid_2 * ts_2]
         sizes [ts_0, ts_1, ts_2]
         strides [1, 1, 1]
         upper bounds [4, 2, 32]
    2) (tid_0, tid_1, tid_2){rt_0, rt_1, rt_2}
      -> offsets [] sizes [] strides [] upper bounds []
    3) (tid_0, tid_1, tid_2){rt_0, rt_1, rt_2}
      -> offsets [] sizes [] strides [] upper bounds []
    4) (tid_0, tid_1, tid_2){rt_0, rt_1, rt_2}
      -> offsets [] sizes [] strides [] upper bounds []
  )")));

  ASSERT_OK(tiling_space->AssignTileSizes({4, 2, 32}));
  ASSERT_OK_AND_ASSIGN(Tiles concrete_tiles,
                       PropagateTileToInput(*tiling_space, *root,
                                            tiling_space->tiled_roots()[0], 0));
  for (OpTile& operand_tile : concrete_tiles) {
    operand_tile.Simplify();
  }
  EXPECT_THAT(concrete_tiles, MatchToString(R"(
    0) (tid_0, tid_1, tid_2){rt_0, rt_1, rt_2}
      -> offsets [4, 0, rt_2]
         sizes [4, 2, 32]
         strides [1, 1, 1]
         upper bounds [20, 2, 258]
    1) (tid_0, tid_1, tid_2){rt_0, rt_1, rt_2}
      -> offsets [0, 0, 0]
         sizes [4, 2, 32]
         strides [1, 1, 1]
         upper bounds [4, 2, 32]
    2) (tid_0, tid_1, tid_2){rt_0, rt_1, rt_2}
      -> offsets [] sizes [] strides [] upper bounds []
    3) (tid_0, tid_1, tid_2){rt_0, rt_1, rt_2}
      -> offsets [] sizes [] strides [] upper bounds []
    4) (tid_0, tid_1, tid_2){rt_0, rt_1, rt_2}
      -> offsets [] sizes [] strides [] upper bounds []
  )"));
}

TEST_F(TilePropagationTest,
       CanPropagateToInputsOfDynUpdateSliceOpClampsConstantOffsets) {
  HloInstruction* fusion = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = s32[20,30] parameter(0)
      base = s32[20,30] negate(p0)
      p1 = s32[4,10] parameter(1)
      c_neg = s32[] constant(-5)
      c_big = s32[] constant(100)
      ROOT dus = s32[20,30] dynamic-update-slice(base, p1, c_neg, c_big)
    }
    ENTRY e {
      p0 = s32[20,30] parameter(0)
      p1 = s32[4,10] parameter(1)
      ROOT fusion = s32[20,30] fusion(p0, p1), kind=kCustom, calls=f
    }
  )");
  const HloInstruction* root = fusion->fused_expression_root();
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(fusion),
                          &symbolic_expr_context_));
  OpTile tile = GetTestTile(*tiling_space, root->shape().dimensions());
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root, tile, 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1){rt_0, rt_1}
      -> offsets [tid_0 * ts_0, tid_1 * ts_1]
         sizes [ts_0, ts_1]
         strides [1, 2]
         upper bounds [20, 30]
    1) (tid_0, tid_1){rt_0, rt_1}
      -> offsets [tid_0 * ts_0, tid_1 * ts_1 - 20]
         sizes [ts_0, ts_1]
         strides [1, 2]
         upper bounds [4, 10]
    2) (tid_0, tid_1){rt_0, rt_1}
      -> offsets [] sizes [] strides [] upper bounds []
    3) (tid_0, tid_1){rt_0, rt_1}
      -> offsets [] sizes [] strides [] upper bounds []
  )")));
}

TEST_F(TilePropagationTest,
       CanPropagateToInputsOfDynUpdateSliceOpWithTighterUpperBound) {
  HloInstruction* fusion = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = s32[20,30,40] parameter(0)
      base = s32[20,30,40] negate(p0)
      p1 = s32[8,8,8] parameter(1)
      c6 = s32[] constant(6)
      c15 = s32[] constant(15)
      p2 = s32[] parameter(2)
      ROOT dus = s32[20,30,40] dynamic-update-slice(base, p1, c6, c15, p2)
    }
    ENTRY e {
      p0 = s32[20,30,40] parameter(0)
      p1 = s32[8,8,8] parameter(1)
      p2 = s32[] parameter(2)
      ROOT fusion = s32[20,30,40] fusion(p0, p1, p2), kind=kCustom, calls=f
    }
  )");
  const HloInstruction* root = fusion->fused_expression_root();
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(fusion),
                          &symbolic_expr_context_));
  OpTile base_tile = GetTestTile(*tiling_space, root->shape().dimensions());
  llvm::SmallVector<DimTile> dim_tiles(base_tile.dim_tiles());
  // Tighter consumer upper bounds than base_dim:
  // dim 0: ub=10, offset=6 -> min(10 - 6, 8) = 4
  // dim 1: ub=10, offset=15 -> max(min(10 - 15, 8), 0) = 0
  // dim 2: ub=25, offset=rt_2 -> max(min(25 - rt_2, 8), 0)
  dim_tiles[0].upper_bound =
      CreateSymbolicConstant(10, &symbolic_expr_context_);
  dim_tiles[1].upper_bound =
      CreateSymbolicConstant(10, &symbolic_expr_context_);
  dim_tiles[2].upper_bound =
      CreateSymbolicConstant(25, &symbolic_expr_context_);
  OpTile tight_tile = base_tile.CloneWithNewDims(std::move(dim_tiles));
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root, tight_tile, 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2){rt_0, rt_1, rt_2}
      -> offsets [tid_0 * ts_0, tid_1 * ts_1, tid_2 * ts_2]
         sizes [ts_0, ts_1, ts_2]
         strides [1, 2, 3]
         upper bounds [10, 10, 25]
    1) (tid_0, tid_1, tid_2){rt_0, rt_1, rt_2}
      -> offsets [tid_0 * ts_0 - 6, tid_1 * ts_1 - 15, tid_2 * ts_2 - rt_2]
         sizes [ts_0, ts_1, ts_2]
         strides [1, 2, 3]
         upper bounds [4, 0, max(min(-rt_2 + 25, 8), 0)]
    2) (tid_0, tid_1, tid_2){rt_0, rt_1, rt_2}
      -> offsets [] sizes [] strides [] upper bounds []
    3) (tid_0, tid_1, tid_2){rt_0, rt_1, rt_2}
      -> offsets [] sizes [] strides [] upper bounds []
    4) (tid_0, tid_1, tid_2){rt_0, rt_1, rt_2}
      -> offsets [] sizes [] strides [] upper bounds []
  )")));
}

TEST_F(TilePropagationTest,
       CanPropagateToInputsOfDynUpdateSliceOpWithNonConstantUpperBound) {
  HloInstruction* fusion = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = s32[20] parameter(0)
      base = s32[20] negate(p0)
      p1 = s32[8] parameter(1)
      c6 = s32[] constant(6)
      ROOT dus = s32[20] dynamic-update-slice(base, p1, c6)
    }
    ENTRY e {
      p0 = s32[20] parameter(0)
      p1 = s32[8] parameter(1)
      ROOT fusion = s32[20] fusion(p0, p1), kind=kCustom, calls=f
    }
  )");
  const HloInstruction* root = fusion->fused_expression_root();
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(fusion),
                          &symbolic_expr_context_));
  OpTile base_tile = GetTestTile(*tiling_space, root->shape().dimensions());
  llvm::SmallVector<DimTile> dim_tiles(base_tile.dim_tiles());
  dim_tiles[0].upper_bound = CreateDimExpr(0, &symbolic_expr_context_) * 10;
  OpTile sym_ub_tile = base_tile.CloneWithNewDims(std::move(dim_tiles));
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root, sym_ub_tile, 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0){rt_0}
      -> offsets [tid_0 * ts_0]
         sizes [ts_0]
         strides [1]
         upper bounds [tid_0 * 10]
    1) (tid_0){rt_0}
      -> offsets [tid_0 * ts_0 - 6]
         sizes [ts_0]
         strides [1]
         upper bounds [max(min(tid_0 * 10 - 6, 8), 0)]
    2) (tid_0){rt_0}
      -> offsets [] sizes [] strides [] upper bounds []
  )")));
}

TEST_F(TilePropagationTest, CanPropagateToInputsOfDynUpdateSliceOpRankZero) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = s32[] parameter(0)
      p1 = s32[] parameter(1)
      ROOT dus = s32[] dynamic-update-slice(p0, p1)
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root,
                                   tiling_space->tiled_roots()[0], 0),
              IsOkAndHolds(MatchToString(R"(
    0) ()
      -> offsets [] sizes [] strides [] upper bounds []
    1) ()
      -> offsets [] sizes [] strides [] upper bounds []
  )")));
}

TEST_F(TilePropagationTest, CanPropagateToInputsOfDotOp) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[4,38,17,11,18,10] parameter(0)
      p1 = f32[17,10,16,18,22,38] parameter(1)
      ROOT dot = f32[10,38,4,11,16,22] dot(p0, p1),
        lhs_batch_dims={5,1}, rhs_batch_dims={1,5},
        lhs_contracting_dims={4,2}, rhs_contracting_dims={3,0}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  OpTile tile = GetTestTile(*tiling_space, root->shape().dimensions());
  tile = OpTile{*tiling_space, tile.offsets(), tile.sizes(), tile.strides(),
                tile.upper_bounds()};
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root, tile, 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2, tid_3, tid_4, tid_5, tid_6, tid_7)
         -> offsets [tid_2 * ts_2, tid_1 * ts_1, tid_7 * ts_7,
                     tid_3 * ts_3, tid_6 * ts_6, tid_0 * ts_0]
            sizes [ts_2, ts_1, ts_7, ts_3, ts_6, ts_0]
            strides [3, 2, 1, 4, 1, 1]
            upper bounds [4, 38, 17, 11, 18, 10]
    1) (tid_0, tid_1, tid_2, tid_3, tid_4, tid_5, tid_6, tid_7)
         -> offsets [tid_7 * ts_7, tid_0 * ts_0, tid_4 * ts_4,
                     tid_6 * ts_6, tid_5 * ts_5, tid_1 * ts_1]
            sizes [ts_7, ts_0, ts_4, ts_6, ts_5, ts_1]
            strides [1, 1, 5, 1, 6, 2]
            upper bounds [17, 10, 16, 18, 22, 38]
  )")));

  EXPECT_OK(tiling_space->AssignTileSizes({16, 16, 16, 16, 16, 16, 16, 16}));
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root,
                                   tiling_space->tiled_roots()[0], 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2, tid_3, tid_4, tid_5, tid_6, tid_7)
         -> offsets [0, tid_1 * 16, tid_7 * 16, 0, tid_6 * 16, 0]
            sizes [16, 16, 16, 16, 16, 16]
            strides [1, 1, 1, 1, 1, 1]
            upper bounds [4, 38, 17, 11, 18, 10]
    1) (tid_0, tid_1, tid_2, tid_3, tid_4, tid_5, tid_6, tid_7)
         -> offsets [tid_7 * 16, 0, 0, tid_6 * 16, tid_5 * 16, tid_1 * 16]
            sizes [16, 16, 16, 16, 16, 16]
            strides [1, 1, 1, 1, 1, 1]
            upper bounds [17, 10, 16, 18, 22, 38]
  )")));
}

TEST_F(TilePropagationTest, CanPropagateToInputsForScaledDotOp) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule module

      ENTRY main {
        lhs = f32[1024,512] parameter(0)
        rhs = f32[64,512] parameter(1)
        lhs_scale = f32[32,2] parameter(2)
        rhs_scale = f32[64,512] parameter(3)
        ROOT dot = f32[1024,64] scaled-dot(lhs, rhs, lhs_scale, rhs_scale),
          lhs_contracting_dims={1},
          rhs_contracting_dims={1}
      }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  OpTile tile = GetTestTile(*tiling_space, root->shape().dimensions());
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root, tile, 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2)
      -> offsets [tid_0 * ts_0, tid_2 * ts_2]
         sizes [ts_0, ts_2]
         strides [1, 1]
         upper bounds [1024, 512]
    1) (tid_0, tid_1, tid_2)
      -> offsets [tid_1 * ts_1, tid_2 * ts_2]
         sizes [ts_1, ts_2]
         strides [2, 1]
         upper bounds [64, 512]
    2) (tid_0, tid_1, tid_2)
      -> offsets [(tid_0 * ts_0) / 32, (tid_2 * ts_2) / 256]
         sizes [(tid_0 * ts_0 + ts_0 - 1) / 32 - (tid_0 * ts_0) / 32 + 1, (tid_2 * ts_2 + ts_2 - 1) / 256 - (tid_2 * ts_2) / 256 + 1]
         strides [1, 1]
         upper bounds [32, 2]
    3) (tid_0, tid_1, tid_2)
      -> offsets [tid_1 * ts_1, tid_2 * ts_2]
         sizes [ts_1, ts_2]
         strides [2, 1]
         upper bounds [64, 512]
  )")));
}

TEST_F(TilePropagationTest, CanPropagateReplicaIdThroughBroadcast) {
  // Pick an arbitrary op that is a bit more complicated than elementwise
  // and test that replica_id is propagated correctly for fused ops.
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[10, 32] parameter(0)
      broadcast = f32[10, 32, 5] broadcast(p0), dimensions={0, 1}
      ROOT all_gather = f32[10, 64, 5] all-gather(broadcast), replica_groups={{0,1}}, dimensions={1}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));

  ASSERT_OK_AND_ASSIGN(
      auto tiled_ag_operands,
      PropagateTileToInput(
          *tiling_space, *root,
          GetTestTile(*tiling_space, root->shape().dimensions()), 0));

  EXPECT_THAT(tiled_ag_operands, MatchToString(R"(
    0) (tid_0, tid_1, tid_2)
      -> offsets [tid_0 * ts_0, (tid_1 * ts_1) mod 32 + ((tid_1 * ts_1) / 64) * 32, tid_2 * ts_2]
         sizes [ts_0, ts_1, ts_2]
         strides [1, 2, 3]
         upper bounds [10, 32, 5]
         replica ids {
           offsets [(tid_1 * ts_1) / 32]
           sizes [1]
           strides [1]
           upper bounds [2]
         }
  )"));
  // operand(0) is the broadcast, tile_ag_operands[0] is its output tile.
  // This should preserve the replica_id and drop dimension 2.
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root->operand(0),
                                   tiled_ag_operands[0], 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2)
      -> offsets [tid_0 * ts_0, (tid_1 * ts_1) mod 32 + ((tid_1 * ts_1) / 64) * 32]
         sizes [ts_0, ts_1]
         strides [1, 2]
         upper bounds [10, 32]
         replica ids {
           offsets [(tid_1 * ts_1) / 32]
           sizes [1]
           strides [1]
           upper bounds [2]
         }
  )")));
}

TEST_F(TilePropagationTest, AllGatherTwoShotPropagatesIdentityShardTile) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = f32[2,16] parameter(0)
      ROOT ag = f32[8,16] all-gather(p0),
        replica_groups={{0,1,2,3}}, dimensions={0},
        backend_config={"collective_backend_config":{"kernel_strategy":"KERNEL_STRATEGY_TRITON_TWO_SHOT"}}
    }
    ENTRY e {
      p0 = f32[2,16] parameter(0)
      ROOT fusion = f32[8,16] fusion(p0), kind=kCustom, calls=f
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  const HloInstruction* ag =
      root->fused_instructions_computation()->GetInstructionWithName("ag");
  ASSERT_EQ(tiling_space->tiled_roots().size(), 1);
  EXPECT_EQ(tiling_space->tiled_roots()[0].num_replica_ids(), 0);
  EXPECT_THAT(
      PropagateTileToInput(*tiling_space, *ag, tiling_space->tiled_roots()[0],
                           /*output_index=*/0),
      IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2)
      -> offsets [tid_0 * ts_0, tid_1 * ts_1]
         sizes [ts_0, ts_1]
         strides [1, 1]
         upper bounds [2, 16]
  )")));
}

TEST_F(TilePropagationTest, CanPropagateToInputOfAllToAllOp) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[10, 64, 5] parameter(0)
      ROOT all_to_all = f32[10, 64, 5] all-to-all(p0), replica_groups={{0,1}}, dimensions={1}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));

  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root,
                                   tiling_space->tiled_roots()[0], 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2)
      -> offsets [tid_0 * ts_0, (tid_1 * ts_1) mod 32, tid_2 * ts_2]
         sizes [ts_0, ts_1, ts_2]
         strides [1, 1, 1]
         upper bounds [10, 32, 5]
         replica ids {
           offsets [(tid_1 * ts_1) / 32]
           sizes [1]
           strides [1]
           upper bounds [2]
         }
  )")));

  ASSERT_OK(tiling_space->AssignTileSizes({10, 16, 5}));
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root,
                                   tiling_space->tiled_roots()[0], 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2)
      -> offsets [0, (tid_1 mod 2) * 16, 0]
         sizes [10, 16, 5]
         strides [1, 1, 1]
         upper bounds [10, 32, 5]
         replica ids {
           offsets [tid_1 / 2]
           sizes [1]
           strides [1]
           upper bounds [2]
         }
  )")));
}

TEST_F(TilePropagationTest, AllToAllRejectsNonUnitSplitStride) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[10, 64, 5] parameter(0)
      ROOT all_to_all = f32[10, 64, 5] all-to-all(p0), replica_groups={{0,1}}, dimensions={1}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  // GetTestTile assigns stride = index + 1 = 2 on dimension 1. Symbolic
  // propagation records `ts_1 == 1` and canonicalizes the split dimension's
  // stride to 1, since any valid tiling under that constraint has unit stride.
  EXPECT_THAT(PropagateTileToInput(
                  *tiling_space, *root,
                  GetTestTile(*tiling_space, root->shape().dimensions()), 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2)
      -> offsets [tid_0 * ts_0, (tid_1 * ts_1) mod 32, tid_2 * ts_2]
         sizes [ts_0, ts_1, ts_2]
         strides [1, 1, 3]
         upper bounds [10, 32, 5]
         replica ids {
           offsets [(tid_1 * ts_1) / 32]
           sizes [1]
           strides [1]
           upper bounds [2]
         }
  )")));
  // Symbolic propagation records `ts_1 == 1` for constant stride 2.
  EXPECT_TRUE(tiling_space->IsSatisfiedBy({10, 1, 5}));
  EXPECT_FALSE(tiling_space->IsSatisfiedBy({10, 16, 5}));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> concrete_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  ASSERT_OK(concrete_space->AssignTileSizes({10, 16, 5}));
  OpTile strided_tile = concrete_space->tiled_roots()[0];
  SmallVector<DimTile> dim_tiles(strided_tile.dim_tiles());
  dim_tiles[1].stride = CreateSymbolicConstant(2, &symbolic_expr_context_);
  EXPECT_THAT(
      PropagateTileToInput(*concrete_space, *root,
                           strided_tile.CloneWithNewDims(std::move(dim_tiles)),
                           0),
      StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("Non-unit stride")));
}

TEST_F(TilePropagationTest, AllToAllCanonicalizesStrideForSizeOneTile) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[10, 64, 5] parameter(0)
      ROOT all_to_all = f32[10, 64, 5] all-to-all(p0), replica_groups={{0,1}}, dimensions={1}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({10, 1, 5}));
  OpTile tile = tiling_space->tiled_roots()[0];

  // Positive stride > 1 on a size-1 tile is canonicalized to 1.
  SmallVector<DimTile> strided_dims(tile.dim_tiles());
  strided_dims[1].stride = CreateSymbolicConstant(2, &symbolic_expr_context_);
  EXPECT_THAT(
      PropagateTileToInput(*tiling_space, *root,
                           tile.CloneWithNewDims(std::move(strided_dims)), 0),
      IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2)
      -> offsets [0, tid_1 mod 32, 0]
         sizes [10, 1, 5]
         strides [1, 1, 1]
         upper bounds [10, 32, 5]
         replica ids {
           offsets [tid_1 / 32]
           sizes [1]
           strides [1]
           upper bounds [2]
         }
  )")));
}

TEST_F(TilePropagationTest, AllToAllSymbolicCanonicalizesStrideForSizeOneTile) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[10, 64, 5] parameter(0)
      ROOT all_to_all = f32[10, 64, 5] all-to-all(p0), replica_groups={{0,1}}, dimensions={1}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  OpTile tile = tiling_space->tiled_roots()[0];
  SmallVector<DimTile> strided_dims(tile.dim_tiles());
  strided_dims[1].size = CreateSymbolicConstant(1, &symbolic_expr_context_);
  strided_dims[1].stride = CreateSymbolicConstant(2, &symbolic_expr_context_);
  EXPECT_THAT(
      PropagateTileToInput(*tiling_space, *root,
                           tile.CloneWithNewDims(std::move(strided_dims)), 0),
      IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2)
      -> offsets [tid_0 * ts_0, (tid_1 * ts_1) mod 32, tid_2 * ts_2]
         sizes [ts_0, 1, ts_2]
         strides [1, 1, 1]
         upper bounds [10, 32, 5]
         replica ids {
           offsets [(tid_1 * ts_1) / 32]
           sizes [1]
           strides [1]
           upper bounds [2]
         }
  )")));
  EXPECT_TRUE(tiling_space->IsSatisfiedBy({10, 16, 5}));
}

TEST_F(TilePropagationTest, AllToAllRejectsTileCrossingShards) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[10, 64, 5] parameter(0)
      ROOT all_to_all = f32[10, 64, 5] all-to-all(p0), replica_groups={{0,1}}, dimensions={1}
    }
  )");
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<TilingSpace> tiling_space,
        TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                            &symbolic_expr_context_));
    // Shard size on dimension 1 is 32, which is not divisible by tile size 24.
    ASSERT_OK(tiling_space->AssignTileSizes({10, 24, 5}));
    EXPECT_THAT(PropagateTileToInput(*tiling_space, *root,
                                     tiling_space->tiled_roots()[0], 0),
                StatusIs(absl::StatusCode::kUnimplemented));
  }
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<TilingSpace> tiling_space,
        TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                            &symbolic_expr_context_));
    ASSERT_OK(tiling_space->AssignTileSizes({10, 16, 5}));
    OpTile unaligned_tile = tiling_space->tiled_roots()[0];
    SmallVector<DimTile> dim_tiles(unaligned_tile.dim_tiles());
    // Offset tid_1 * 16 + 8 is not a multiple of tile size 16.
    dim_tiles[1].offset = dim_tiles[1].offset + 8;
    EXPECT_THAT(PropagateTileToInput(
                    *tiling_space, *root,
                    unaligned_tile.CloneWithNewDims(std::move(dim_tiles)), 0),
                StatusIs(absl::StatusCode::kUnimplemented));
  }
}

TEST_F(TilePropagationTest, CanPropagateToInputsOfReduceOp) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    max {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT max = f32[] maximum(p0, p1)
    }
    ENTRY e {
      p0 = f32[150, 20, 10, 50] parameter(0)
      p0_init = f32[] constant(-inf)
      ROOT reduce = f32[150, 10] reduce(p0, p0_init),
        dimensions={3, 1}, to_apply=max
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));

  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root,
                                   tiling_space->tiled_roots()[0], 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2, tid_3)
      -> offsets [tid_0 * ts_0, tid_3 * ts_3, tid_1 * ts_1, tid_2 * ts_2]
        sizes [ts_0, ts_3, ts_1, ts_2]
        strides [1, 1, 1, 1]
        upper bounds [150, 20, 10, 50]
    1) (tid_0, tid_1, tid_2, tid_3)
      -> offsets [] sizes [] strides [] upper bounds []
  )")));

  EXPECT_OK(tiling_space->AssignTileSizes({8, 16, 32, 64}));
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root,
                                   tiling_space->tiled_roots()[0], 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2, tid_3)
      -> offsets [tid_0 * 8, 0, 0, tid_2 * 32]
        sizes [8, 64, 16, 32]
        strides [1, 1, 1, 1]
        upper bounds [150, 20, 10, 50]
    1) (tid_0, tid_1, tid_2, tid_3)
      -> offsets [] sizes [] strides [] upper bounds []
  )")));
}

TEST_F(TilePropagationTest, CanPropagateToOutputOfReduceOp) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    max {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT max = f32[] maximum(p0, p1)
    }
    ENTRY e {
      p0 = f32[150, 20, 10, 50] parameter(0)
      p0_init = f32[] constant(-inf)
      ROOT reduce = f32[150, 10] reduce(p0, p0_init),
        dimensions={3, 1}, to_apply=max
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  EXPECT_THAT(
      PropagateTileToOutput(
          *tiling_space, *root,
          GetTestTile(*tiling_space, root->operand(0)->shape().dimensions()),
          0),
      IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2, tid_3)
      -> offsets [tid_0 * ts_0, tid_2 * ts_2]
        sizes [ts_0, ts_2]
        strides [1, 3]
        upper bounds [150, 10]
  )")));
}

TEST_F(TilePropagationTest, CanPropagateToInputsOfVariadicReduceOp) {
  HloInstruction* root = ParseAndGetRoot(R"(
   HloModule m
    min {
      tmp_0 = f32[] parameter(0)
      tmp_1 = f32[] parameter(2)
      tmp_2 = s32[] parameter(1)
      tmp_3 = s32[] parameter(3)
      cmp = pred[] compare(tmp_0, tmp_1), direction=GE
      select1 = f32[] select(cmp, tmp_0, tmp_1)
      select2 = s32[] select(cmp, tmp_2, tmp_3)
      ROOT tmp_4 = (f32[], s32[]) tuple(select1, select2)
    }
    ENTRY e {
      p0 = f32[256,10] parameter(0)
      p0_init = f32[] constant(-inf)
      p1 = s32[256,10] parameter(1)
      p1_init = s32[] constant(0)
      ROOT reduce = (f32[10], s32[10]) reduce(p0, p1, p0_init, p1_init),
        dimensions={0}, to_apply=min
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  OpTile tile = GetTestTile(*tiling_space, GetFirstShape(root).dimensions());
  tile = OpTile{*tiling_space, tile.offsets(), tile.sizes(), tile.strides(),
                tile.upper_bounds()};
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root, tile, 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1) -> offsets [tid_1 * ts_1, tid_0 * ts_0]
      sizes [ts_1, ts_0] strides [1, 1] upper bounds [256, 10]
    1) (tid_0, tid_1) -> offsets [tid_1 * ts_1, tid_0 * ts_0]
      sizes [ts_1, ts_0] strides [1, 1] upper bounds [256, 10]
    2) (tid_0, tid_1)
      -> offsets [] sizes [] strides [] upper bounds []
    3) (tid_0, tid_1)
      -> offsets [] sizes [] strides [] upper bounds []
  )")));
}

TEST_F(TilePropagationTest, ConcatenateOpSupportsShiftedConstantBaseOffset) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[10] parameter(0)
      p1 = f32[20] parameter(1)
      p2 = f32[30] parameter(2)
      concat = f32[60] concatenate(p0, p1, p2), dimensions={0}
      ROOT slice = f32[30] slice(concat), slice={[13:43]}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  OpTile tile = GetTestTile(*tiling_space, root->shape().dimensions());

  // Symbolic tiling.
  ASSERT_OK_AND_ASSIGN(auto operands_of_slice,
                       PropagateTileToInput(*tiling_space, *root, tile, 0));
  const OpTile& concat_tile = operands_of_slice[0];
  const HloInstruction* concat = root->operand(0);
  ASSERT_OK_AND_ASSIGN(
      auto operands_of_concat,
      PropagateTileToInput(*tiling_space, *concat, concat_tile, 0));

  EXPECT_OK(tiling_space->AssignTileSizes({17}));
  const OpTile& root_tile = tiling_space->tiled_roots()[0];
  ASSERT_OK_AND_ASSIGN(
      auto operands_of_slice2,
      PropagateTileToInput(*tiling_space, *root, root_tile, 0));
  const OpTile& concat_tile_17 = operands_of_slice2[0];
  ASSERT_OK(
      PropagateTileToInput(*tiling_space, *concat, concat_tile_17, 0).status());
}

TEST_F(TilePropagationTest,
       ConcatenateOpRejectsShiftedOffsetWhenRemainingSizeNotDivisible) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[10] parameter(0)
      p1 = f32[20] parameter(1)
      p2 = f32[30] parameter(2)
      concat = f32[60] concatenate(p0, p1, p2), dimensions={0}
      ROOT slice = f32[30] slice(concat), slice={[13:43]}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  EXPECT_OK(tiling_space->AssignTileSizes({5}));

  const OpTile& root_tile = tiling_space->tiled_roots()[0];

  ASSERT_OK_AND_ASSIGN(
      auto operands_of_slice,
      PropagateTileToInput(*tiling_space, *root, root_tile, 0));
  const OpTile& concat_tile = operands_of_slice[0];
  const HloInstruction* concat = root->operand(0);

  EXPECT_THAT(
      PropagateTileToInput(*tiling_space, *concat, concat_tile, 0).status(),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               ::testing::HasSubstr(
                   "The remaining operand size 2 (in concatenate operand 1) is "
                   "not divisible by the selected tile size 5")));
}

// Regression test for b/491092362. A concatenate nested below an op whose tile
// propagation substracts a constant from the offset (e.g. a pad's
// `edge_padding_low`, or an outer concat) produces a concat-dim offset
// expression of the form `tid_0 * ts_0 - C`. Evaluated at tid_0 = 0 this gives
// the constant part `-C`, which is a legitimate (negative) base_offset: it only
// means the first tile(s) reach before the concatenated tensor begins, which is
// masked when the tile is materialized.
//
// Here the offset is `tid_0 * 16 - 16`. The constant part is -16 (a multiple of
// the tile size 16), and the non-last operand sizes (16, 32) are multiples of
// 16, so no tile straddles an operand boundary. This tiling is valid and must
// be accepted.
TEST_F(TilePropagationTest, ConcatenateAcceptsNegativeAlignedOperandZero) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[16] parameter(0)
      p1 = f32[32] parameter(1)
      p2 = f32[48] parameter(2)
      ROOT concatenate = f32[96] concatenate(p0, p1, p2), dimensions={0}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  EXPECT_OK(tiling_space->AssignTileSizes({16}));

  const OpTile& root_tile = tiling_space->tiled_roots()[0];
  SymbolicExpr shifted_offset =
      CreateDimExpr(0, &symbolic_expr_context_) * 16 - 16;
  llvm::SmallVector<SymbolicExpr, 1> offsets{shifted_offset};
  OpTile shifted_tile{*tiling_space, offsets, root_tile.sizes(),
                      root_tile.strides(), root_tile.upper_bounds()};

  ASSERT_OK(
      PropagateTileToInput(*tiling_space, *root, shifted_tile, 0).status());
}

// A negative base_offset spanning several whole tiles below zero is still
// accepted, as long as operand 0's start lands on a tile boundary: the entire
// out-of-range prefix (here two full tiles) is masked tile-by-tile. Operand
// sizes [16, 32, 48], tile_size = 16, offset `tid_0 * 16 - 32` (base_offset =
// -32, a multiple of 16).
TEST_F(TilePropagationTest, ConcatenateAcceptsNegativeMultiTileAlignedOffset) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[16] parameter(0)
      p1 = f32[32] parameter(1)
      p2 = f32[48] parameter(2)
      ROOT concatenate = f32[96] concatenate(p0, p1, p2), dimensions={0}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  EXPECT_OK(tiling_space->AssignTileSizes({16}));

  const OpTile& root_tile = tiling_space->tiled_roots()[0];
  SymbolicExpr shifted_offset =
      CreateDimExpr(0, &symbolic_expr_context_) * 16 - 32;
  llvm::SmallVector<SymbolicExpr, 1> offsets{shifted_offset};
  OpTile shifted_tile{*tiling_space, offsets, root_tile.sizes(),
                      root_tile.strides(), root_tile.upper_bounds()};

  ASSERT_OK(
      PropagateTileToInput(*tiling_space, *root, shifted_tile, 0).status());
}

// A negative base_offset that does not align operand 0's start with a tile
// boundary is REJECTED: it would need an unsupported low-side (left) mask on
// operand 0. Here tile_size = 16 and the offset is `tid_0 * 16 - 4`, so
// base_offset = -4 and base_offset mod tile_size = 12 != 0.
TEST_F(TilePropagationTest, ConcatenateRejectsNegativeMisalignedOffset) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[16] parameter(0)
      p1 = f32[32] parameter(1)
      p2 = f32[48] parameter(2)
      ROOT concatenate = f32[96] concatenate(p0, p1, p2), dimensions={0}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  EXPECT_OK(tiling_space->AssignTileSizes({16}));

  const OpTile& root_tile = tiling_space->tiled_roots()[0];
  SymbolicExpr shifted_offset =
      CreateDimExpr(0, &symbolic_expr_context_) * 16 - 4;
  llvm::SmallVector<SymbolicExpr, 1> offsets{shifted_offset};
  OpTile shifted_tile{*tiling_space, offsets, root_tile.sizes(),
                      root_tile.strides(), root_tile.upper_bounds()};

  EXPECT_THAT(
      PropagateTileToInput(*tiling_space, *root, shifted_tile, 0).status(),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               ::testing::HasSubstr(
                   "The negative base offset -4 is not aligned to the tile "
                   "size 16 ; operand 0 would require an unsupported low-side "
                   "(left) mask.")));
}

// The verdict for a negative base_offset is invariant under shifting it by a
// multiple of the tile size: `tid_0 * 16 - 20` has the same verdict as
// `tid_0 * 16 - 4` (both -4 and -20 give base_offset mod tile_size = 12, so
// both are rejected as unaligned to operand 0's start), even though the -20
// anchor's first tile is fully masked. This documents that the anchor choice is
// immaterial.
TEST_F(TilePropagationTest, ConcatenateNegativeOffsetVerdictIsPeriodic) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[16] parameter(0)
      p1 = f32[32] parameter(1)
      p2 = f32[48] parameter(2)
      ROOT concatenate = f32[96] concatenate(p0, p1, p2), dimensions={0}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  EXPECT_OK(tiling_space->AssignTileSizes({16}));

  const OpTile& root_tile = tiling_space->tiled_roots()[0];
  SymbolicExpr shifted_offset =
      CreateDimExpr(0, &symbolic_expr_context_) * 16 - 20;
  llvm::SmallVector<SymbolicExpr, 1> offsets{shifted_offset};
  OpTile shifted_tile{*tiling_space, offsets, root_tile.sizes(),
                      root_tile.strides(), root_tile.upper_bounds()};

  EXPECT_THAT(
      PropagateTileToInput(*tiling_space, *root, shifted_tile, 0).status(),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               ::testing::HasSubstr(
                   "The negative base offset -20 is not aligned to the tile "
                   "size 16 ; operand 0 would require an unsupported low-side "
                   "(left) mask.")));
}

// A negative, tile-aligned base_offset is still rejected if an interior
// (non-last) operand size is not a multiple of the tile size, since a tile
// would then straddle that operand's boundary. Here operand sizes are
// [16, 20, 48], tile_size = 16, offset `tid_0 * 16 - 16` (aligned). Operand 1
// size 20 is not a multiple of 16 -> reject.
TEST_F(TilePropagationTest, ConcatenateRejectsNegativeAlignedBadInteriorSize) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[16] parameter(0)
      p1 = f32[20] parameter(1)
      p2 = f32[48] parameter(2)
      ROOT concatenate = f32[84] concatenate(p0, p1, p2), dimensions={0}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  EXPECT_OK(tiling_space->AssignTileSizes({16}));

  const OpTile& root_tile = tiling_space->tiled_roots()[0];
  SymbolicExpr shifted_offset =
      CreateDimExpr(0, &symbolic_expr_context_) * 16 - 16;
  llvm::SmallVector<SymbolicExpr, 1> offsets{shifted_offset};
  OpTile shifted_tile{*tiling_space, offsets, root_tile.sizes(),
                      root_tile.strides(), root_tile.upper_bounds()};

  EXPECT_THAT(
      PropagateTileToInput(*tiling_space, *root, shifted_tile, 0).status(),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               ::testing::HasSubstr("must be a multiple of the tile size 16")));
}

TEST_F(TilePropagationTest, ConcatenateRejectsNonPositiveTileSize) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[16] parameter(0)
      p1 = f32[32] parameter(1)
      ROOT concatenate = f32[48] concatenate(p0, p1), dimensions={0}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  EXPECT_OK(tiling_space->AssignTileSizes({16}));

  const OpTile& root_tile = tiling_space->tiled_roots()[0];
  SmallVector<SymbolicExpr, 1> sizes{
      CreateSymbolicConstant(0, &symbolic_expr_context_)};
  OpTile zero_size_tile{*tiling_space, root_tile.offsets(), sizes,
                        root_tile.strides(), root_tile.upper_bounds()};

  EXPECT_THAT(
      PropagateTileToInput(*tiling_space, *root, zero_size_tile, 0).status(),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               HasSubstr("The tile size 0 must be positive.")));
}

TEST_F(TilePropagationTest, ConcatenateRejectsNonPositiveTileSizeSymbolic) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[16] parameter(0)
      p1 = f32[32] parameter(1)
      ROOT concatenate = f32[48] concatenate(p0, p1), dimensions={0}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  ASSERT_TRUE(tiling_space->IsSymbolic());

  const OpTile& root_tile = tiling_space->tiled_roots()[0];
  for (int64_t bad_size : {0, -4}) {
    SmallVector<SymbolicExpr, 1> sizes{
        CreateSymbolicConstant(bad_size, &symbolic_expr_context_)};
    OpTile bad_size_tile{*tiling_space, root_tile.offsets(), sizes,
                         root_tile.strides(), root_tile.upper_bounds()};
    EXPECT_THAT(
        PropagateTileToInput(*tiling_space, *root, bad_size_tile, 0).status(),
        StatusIs(absl::StatusCode::kFailedPrecondition,
                 HasSubstr(absl::StrCat("The tile size ", bad_size,
                                        " must be positive."))));
  }
}

TEST_F(TilePropagationTest, ConcatenateRejectsInvalidStride) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[16] parameter(0)
      p1 = f32[32] parameter(1)
      ROOT concatenate = f32[48] concatenate(p0, p1), dimensions={0}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({4}));
  const OpTile& root_tile = tiling_space->tiled_roots()[0];

  auto make_tile_with_stride = [&](SymbolicExpr stride) {
    return OpTile{*tiling_space, root_tile.offsets(), root_tile.sizes(),
                  SmallVector<SymbolicExpr, 1>{stride},
                  root_tile.upper_bounds()};
  };

  EXPECT_THAT(
      PropagateTileToInput(
          *tiling_space, *root,
          make_tile_with_stride(CreateDimExpr(0, &symbolic_expr_context_)), 0),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               HasSubstr("is not a constant.")));

  for (int64_t bad_stride : {0, -2}) {
    EXPECT_THAT(
        PropagateTileToInput(*tiling_space, *root,
                             make_tile_with_stride(CreateSymbolicConstant(
                                 bad_stride, &symbolic_expr_context_)),
                             0),
        StatusIs(absl::StatusCode::kFailedPrecondition,
                 HasSubstr(absl::StrCat("The tile stride ", bad_stride,
                                        " must be positive."))));
  }

  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root,
                                   make_tile_with_stride(CreateSymbolicConstant(
                                       std::numeric_limits<int64_t>::max(),
                                       &symbolic_expr_context_)),
                                   0),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("overflows int64_t.")));
}

constexpr absl::string_view kConcatStride2Hlo = R"(
  HloModule m
  ENTRY e {
    p0 = f32[4] parameter(0)
    p1 = f32[4] parameter(1)
    cat = f32[8] concatenate(p0, p1), dimensions={0}
    ROOT s = f32[4] slice(cat), slice={[0:8:2]}
  }
)";

TEST_F(TilePropagationTest,
       ConcatenateStride2SymbolicRequiresTileSpanAlignment) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> space,
                       PropagateToConcat(kConcatStride2Hlo));
  EXPECT_TRUE(space->IsSatisfiedBy({1}));
  EXPECT_TRUE(space->IsSatisfiedBy({2}));
  EXPECT_FALSE(space->IsSatisfiedBy({4}));
}

TEST_F(TilePropagationTest, ConcatenateStride2AllowsAlignedTileSpan) {
  EXPECT_OK(PropagateToConcat(kConcatStride2Hlo, {2}));
}

TEST_F(TilePropagationTest, ConcatenateStride2RejectsMisalignedTileSpan) {
  EXPECT_THAT(PropagateToConcat(kConcatStride2Hlo, {4}),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("tile span 8 (size 4 * stride 2)")));
}

constexpr absl::string_view kConcatStride3Hlo = R"(
  HloModule m
  ENTRY e {
    p0 = f32[4] parameter(0)
    p1 = f32[4] parameter(1)
    cat = f32[8] concatenate(p0, p1), dimensions={0}
    ROOT s = f32[3] slice(cat), slice={[0:8:3]}
  }
)";

// Size 1 is still valid when stride does not divide operand size because a
// 1-element tile cannot cross an operand boundary.
TEST_F(TilePropagationTest, ConcatenateStride3SymbolicAllowsOnlyUnitTileSize) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> space,
                       PropagateToConcat(kConcatStride3Hlo));
  EXPECT_TRUE(space->IsSatisfiedBy({1}));
  EXPECT_FALSE(space->IsSatisfiedBy({2}));
}

TEST_F(TilePropagationTest, ConcatenateStride3AllowsUnitTileSize) {
  EXPECT_OK(PropagateToConcat(kConcatStride3Hlo, {1}));
}

TEST_F(TilePropagationTest, ConcatenateStride3RejectsMisalignedTileSpan) {
  EXPECT_THAT(PropagateToConcat(kConcatStride3Hlo, {2}),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("tile span 6 (size 2 * stride 3)")));
}

TEST_F(TilePropagationTest, ConcatenateUnalignedRejectsInvalidSizeAndStride) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[5] parameter(0)
      p1 = f32[11] parameter(1)
      ROOT concatenate = f32[16] concatenate(p0, p1), dimensions={0}
    }
  )");
  module_->mutable_config()
      .mutable_debug_options()
      .add_xla_experimental_tiling_options(
          DebugOptions::EXPERIMENTAL_TILING_OPTION_UNALIGNED_CONCATENATE);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({4}));
  const OpTile& root_tile = tiling_space->tiled_roots()[0];

  auto make_tile = [&](SymbolicExpr size, SymbolicExpr stride) {
    return OpTile{
        *tiling_space, root_tile.offsets(), SmallVector<SymbolicExpr, 1>{size},
        SmallVector<SymbolicExpr, 1>{stride}, root_tile.upper_bounds()};
  };
  SymbolicExpr c4 = CreateSymbolicConstant(4, &symbolic_expr_context_);
  SymbolicExpr c1 = CreateSymbolicConstant(1, &symbolic_expr_context_);
  SymbolicExpr dim0 = CreateDimExpr(0, &symbolic_expr_context_);

  EXPECT_THAT(
      PropagateTileToInput(*tiling_space, *root, make_tile(dim0, c1), 0),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               HasSubstr("must be a positive constant.")));
  EXPECT_THAT(
      PropagateTileToInput(
          *tiling_space, *root,
          make_tile(CreateSymbolicConstant(0, &symbolic_expr_context_), c1), 0),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               HasSubstr("The tile size 0 must be a positive constant.")));
  EXPECT_THAT(
      PropagateTileToInput(*tiling_space, *root, make_tile(c4, dim0), 0),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               HasSubstr("must be a positive constant.")));
  EXPECT_THAT(
      PropagateTileToInput(
          *tiling_space, *root,
          make_tile(c4, CreateSymbolicConstant(0, &symbolic_expr_context_)), 0),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               HasSubstr("The tile stride 0 must be a positive constant.")));
  EXPECT_THAT(PropagateTileToInput(
                  *tiling_space, *root,
                  make_tile(c4, CreateSymbolicConstant(
                                    std::numeric_limits<int64_t>::max(),
                                    &symbolic_expr_context_)),
                  0),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("overflows int64_t.")));
}

TEST_F(TilePropagationTest,
       ConcatenateUnalignedSymbolicDefersOffsetConstraint) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[5] parameter(0)
      p1 = f32[11] parameter(1)
      ROOT concatenate = f32[16] concatenate(p0, p1), dimensions={0}
    }
  )");
  module_->mutable_config()
      .mutable_debug_options()
      .add_xla_experimental_tiling_options(
          DebugOptions::EXPERIMENTAL_TILING_OPTION_UNALIGNED_CONCATENATE);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  ASSERT_TRUE(tiling_space->IsSymbolic());
  ASSERT_OK_AND_ASSIGN(
      Tiles operands,
      PropagateTileToInput(
          *tiling_space, *root,
          GetTestTile(*tiling_space, root->shape().dimensions()), 0));
  ASSERT_EQ(operands.size(), 2);
  EXPECT_THAT(operands[0].constraints(), IsEmpty());
  EXPECT_THAT(operands[1].constraints(), IsEmpty());
}

TEST_F(TilePropagationTest, CanPropagateToInputOfScanOp) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m

    scan_add {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      add1 = f32[] add(p0, p1)
      ROOT tuple = (f32[], f32[]) tuple(add1, add1)
    }

    ENTRY e {
      p0 = f32[4] parameter(0)
      p1 = f32[] parameter(1)
      scan = (f32[4], f32[]) scan(p0, p1), dimensions={0}, num_carries=1, to_apply=scan_add
      ROOT gte = f32[4] get-tuple-element(scan), index=0
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  const HloInstruction* scan = root->operand(0);

  // Create a tile for an array output (output_index = 0)
  OpTile tile_arr = GetTestTile(*tiling_space, {4});
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *scan, tile_arr, 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0)
         -> offsets [tid_0 * ts_0]
            sizes [ts_0]
            strides [1]
            upper bounds [4]
    1) (tid_0)
         -> offsets []
            sizes []
            strides []
            upper bounds []
  )")));

  // Create a tile for a scalar carry output (output_index = 1)
  OpTile tile_carry = GetTestTile(*tiling_space, {});
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *scan, tile_carry, 1),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(TilePropagationTest, CanPropagateToInputOfScanOp2D) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m

    scan_add {
      p0 = f32[4] parameter(0)
      p1 = f32[4] parameter(1)
      add1 = f32[4] add(p0, p1)
      ROOT tuple = (f32[4], f32[4]) tuple(add1, add1)
    }

    ENTRY e {
      p0 = f32[4, 8] parameter(0)
      p1 = f32[4] parameter(1)
      scan = (f32[4, 8], f32[4]) scan(p0, p1), dimensions={1}, num_carries=1, to_apply=scan_add
      ROOT gte = f32[4, 8] get-tuple-element(scan), index=0
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  const HloInstruction* scan = root->operand(0);

  // Create a tile for a 2D array output (output_index = 0)
  OpTile tile_arr = GetTestTile(*tiling_space, {4, 8});
  // operand 0 gets the full 2D tile, operand 1 (carry) gets a 1D tile with
  // the scan dimension (dim 1) sliced away.
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *scan, tile_arr, 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1)
         -> offsets [tid_0 * ts_0, tid_1 * ts_1]
            sizes [ts_0, ts_1]
            strides [1, 2]
            upper bounds [4, 8]
    1) (tid_0, tid_1)
         -> offsets [tid_0 * ts_0]
            sizes [ts_0]
            strides [1]
            upper bounds [4]
  )")));
}

TEST_F(TilePropagationTest, CanPropagateToOutputOfScanOp) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m

    scan_add {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      add1 = f32[] add(p0, p1)
      ROOT tuple = (f32[], f32[]) tuple(add1, add1)
    }

    ENTRY e {
      p0 = f32[4] parameter(0)
      p1 = f32[] parameter(1)
      scan = (f32[4], f32[]) scan(p0, p1), dimensions={0}, num_carries=1, to_apply=scan_add
      ROOT gte = f32[4] get-tuple-element(scan), index=0
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  const HloInstruction* scan = root->operand(0);

  // Create a tile for an array input (input_index = 0)
  OpTile tile_arr = GetTestTile(*tiling_space, {4});
  EXPECT_THAT(PropagateTileToOutput(*tiling_space, *scan, tile_arr, 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0)
         -> offsets [tid_0 * ts_0]
            sizes [ts_0]
            strides [1]
            upper bounds [4]
    1) (tid_0)
         -> offsets []
            sizes []
            strides []
            upper bounds []
  )")));

  // Create a tile for a scalar carry input (input_index = 1)
  OpTile tile_carry = GetTestTile(*tiling_space, {});
  EXPECT_THAT(PropagateTileToOutput(*tiling_space, *scan, tile_carry, 1),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(TilePropagationTest, CanPropagateToOutputOfScanOp2D) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m

    scan_add {
      p0 = f32[4] parameter(0)
      p1 = f32[4] parameter(1)
      add1 = f32[4] add(p0, p1)
      ROOT tuple = (f32[4], f32[4]) tuple(add1, add1)
    }

    ENTRY e {
      p0 = f32[4, 8] parameter(0)
      p1 = f32[4] parameter(1)
      scan = (f32[4, 8], f32[4]) scan(p0, p1), dimensions={1}, num_carries=1, to_apply=scan_add
      ROOT gte = f32[4, 8] get-tuple-element(scan), index=0
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  const HloInstruction* scan = root->operand(0);

  // Create a tile for a 2D array input (input_index = 0)
  OpTile tile_arr = GetTestTile(*tiling_space, {4, 8});
  // output 0 gets the full 2D tile, output 1 (carry) gets a 1D tile with
  // the scan dimension (dim 1) sliced away.
  EXPECT_THAT(PropagateTileToOutput(*tiling_space, *scan, tile_arr, 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1)
         -> offsets [tid_0 * ts_0, tid_1 * ts_1]
            sizes [ts_0, ts_1]
            strides [1, 2]
            upper bounds [4, 8]
    1) (tid_0, tid_1)
         -> offsets [tid_0 * ts_0]
            sizes [ts_0]
            strides [1]
            upper bounds [4]
  )")));
}

TEST_F(TilePropagationTest, CanPropagateToGetTupleElementOp) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = (f32[4], f32[]) parameter(0)
      ROOT gte = f32[4] get-tuple-element(p0), index=0
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));

  OpTile tile = GetTestTile(*tiling_space, {4});
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root, tile, 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0)
         -> offsets [tid_0 * ts_0]
            sizes [ts_0]
            strides [1]
            upper bounds [4]
  )")));

  EXPECT_THAT(PropagateTileToOutput(*tiling_space, *root, tile, 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0)
         -> offsets [tid_0 * ts_0]
            sizes [ts_0]
            strides [1]
            upper bounds [4]
  )")));
}

TEST_F(TilePropagationTest, FailsToPropagateToConcatenateThroughBitcast) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[10, 512] parameter(0)
      p1 = f32[10, 2, 512] parameter(1)
      reshape = f32[10, 1024] bitcast(p1)
      ROOT concatenate = f32[10, 1536] concatenate(p0, reshape), dimensions={1}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));

  std::vector<int64_t> test_sizes(tiling_space->num_dimensions(), 1);
  test_sizes[1] = 2;
  ASSERT_OK(tiling_space->AssignTileSizes(test_sizes));

  auto root_tile = tiling_space->tiled_roots()[0];
  root_tile.Simplify();

  ASSERT_OK_AND_ASSIGN(
      auto tiled_operands,
      PropagateTileToInput(*tiling_space, *root, root_tile, 0));

  ASSERT_EQ(tiled_operands.size(), 2);

  // The concatenate constraint on the tile ids is kept through the bitcast.
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *(root->operand(1)),
                                   tiled_operands[1], 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1)
         -> offsets [tid_0, tid_1 / 256 - 1, (tid_1 mod 256) * 2]
            sizes [1, 1, 2]
            strides [1, 1, 1]
            upper bounds [10, tid_1 / 256, (tid_1 mod 256) * 2 + 2]
            constraints {tid_1 * 2 - 512 in [0, 1023]}
  )")));
}

// ============================================================
// kRaggedDot tile propagation tests
// ============================================================

// kRaggedNonContracting: LHS (M=256,K=128) × RHS (G=8,K=128,N=64)
//   × group_sizes (G=8) → output (M=256, N=64).
// lhs_ragged_dims={0}, rhs_group_dims={0},
// lhs_contracting_dims={1}, rhs_contracting_dims={1}.
//
// TilingSpace dimensions (ids 0..3):
//   dim 0: M=256 kParallel   (output dim 0)
//   dim 1: N=64  kParallel   (output dim 1)
//   dim 2: G=8   kSequential (ProcessRaggedDot, outer group loop)
//   dim 3: K=128 kSequential (ProcessRaggedDot, inner K contraction)
// RTVars:
//   rt_0: group_size[g], bounds=[0,256]
TEST_F(TilePropagationTest, CanPropagateToInputsOfRaggedDotOpNonContracting) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      lhs = f32[256,128] parameter(0)
      rhs = f32[8,128,64] parameter(1)
      gs  = s32[8] parameter(2)
      ROOT rd = f32[256,64] ragged-dot(lhs, rhs, gs),
          lhs_contracting_dims={1}, rhs_contracting_dims={1},
          lhs_ragged_dims={0}, rhs_group_dims={0}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));

  // Verify TilingSpace structure.
  EXPECT_EQ(tiling_space->num_dimensions(), 4);
  EXPECT_EQ(tiling_space->num_parallel_dimensions(), 2);
  EXPECT_EQ(tiling_space->num_rt_vars(), 1);

  // Symbolic propagation using the root tile.
  const OpTile& root_tile = tiling_space->tiled_roots()[0];
  ASSERT_OK_AND_ASSIGN(
      auto tiled_operands,
      PropagateTileToInput(*tiling_space, *root, root_tile, 0));
  ASSERT_EQ(tiled_operands.size(), 3);  // lhs, rhs, group_sizes

  // Symbolic case: tile sizes are still symbols (ts_i), RTVar is rt_0.
  EXPECT_THAT(tiled_operands, MatchToString(R"(
    0) (tid_0, tid_1, tid_2, tid_3){rt_0}
         -> offsets [tid_0 * ts_0, tid_3 * ts_3]
            sizes [ts_0, ts_3]
            strides [1, 1]
            upper bounds [rt_0, 128]
    1) (tid_0, tid_1, tid_2, tid_3){rt_0}
         -> offsets [tid_2 * ts_2, tid_3 * ts_3, tid_1 * ts_1]
            sizes [ts_2, ts_3, ts_1]
            strides [1, 1, 1]
            upper bounds [8, 128, 64]
    2) (tid_0, tid_1, tid_2, tid_3){rt_0}
         -> offsets [tid_2 * ts_2]
            sizes [ts_2]
            strides [1]
            upper bounds [8]
  )"));

  // Concrete case: tile_M=32, tile_N=32, tile_G=1 (one group/iter), tile_K=32.
  ASSERT_OK(tiling_space->AssignTileSizes({32, 32, 1, 32}));
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root,
                                   tiling_space->tiled_roots()[0], 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2, tid_3){rt_0}
         -> offsets [tid_0 * 32, tid_3 * 32]
            sizes [32, 32]
            strides [1, 1]
            upper bounds [rt_0, 128]
    1) (tid_0, tid_1, tid_2, tid_3){rt_0}
         -> offsets [tid_2, tid_3 * 32, tid_1 * 32]
            sizes [1, 32, 32]
            strides [1, 1, 1]
            upper bounds [8, 128, 64]
    2) (tid_0, tid_1, tid_2, tid_3){rt_0}
         -> offsets [tid_2]
            sizes [1]
            strides [1]
            upper bounds [8]
  )")));
}

// kRaggedContracting: LHS (K=128,M=256) × RHS (M=256,N=64)
//   × group_sizes (G=8) → output (G=8, K=128, N=64).
// lhs_ragged_dims={1} (M, contracting), lhs_contracting_dims={1},
// rhs_contracting_dims={0}.
//
// TilingSpace dimensions (ids 0..3):
//   dim 0: G=8   kParallel   (output dim 0)
//   dim 1: K=128 kParallel   (output dim 1)
//   dim 2: N=64  kParallel   (output dim 2)
//   dim 3: M=256 kSequential (ProcessRaggedDot, inner M accumulation)
// RTVars:
//   rt_0: group_size[g], bounds=[0,256]  (operand_id=2)
//   rt_1: start_m[g],    bounds=[0,256]  (sentinel operand_id=-1)
TEST_F(TilePropagationTest, CanPropagateToInputsOfRaggedDotOpContracting) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      lhs = f32[128,256] parameter(0)
      rhs = f32[256,64] parameter(1)
      gs  = s32[8] parameter(2)
      ROOT rd = f32[8,128,64] ragged-dot(lhs, rhs, gs),
          lhs_contracting_dims={1}, rhs_contracting_dims={0},
          lhs_ragged_dims={1}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));

  // Verify TilingSpace structure.
  EXPECT_EQ(tiling_space->num_dimensions(), 4);
  EXPECT_EQ(tiling_space->num_parallel_dimensions(), 3);  // G, K, N
  EXPECT_EQ(tiling_space->num_rt_vars(), 2);  // group_size + start_m

  // Symbolic propagation using the root tile.
  const OpTile& root_tile = tiling_space->tiled_roots()[0];
  ASSERT_OK_AND_ASSIGN(
      auto tiled_operands,
      PropagateTileToInput(*tiling_space, *root, root_tile, 0));
  ASSERT_EQ(tiled_operands.size(), 3);  // lhs, rhs, group_sizes

  // Symbolic case: M offset is relative (d[m]*BLOCK_M, no start_m).
  // The tile header shows {rt_0, rt_1} because Tile::ToString lists all RTVars
  // in the tiling space regardless of whether they appear in the expressions.
  // rt_1 (start_m) is a synthetic prefix-sum RTVar added manually by the
  // emitter via ExtractTileOp. The upper_bound = rt_0 (group_size only).
  EXPECT_THAT(tiled_operands, MatchToString(R"(
    0) (tid_0, tid_1, tid_2, tid_3){rt_0, rt_1}
         -> offsets [tid_1 * ts_1, tid_3 * ts_3]
            sizes [ts_1, ts_3]
            strides [1, 1]
            upper bounds [128, rt_0]
    1) (tid_0, tid_1, tid_2, tid_3){rt_0, rt_1}
         -> offsets [tid_3 * ts_3, tid_2 * ts_2]
            sizes [ts_3, ts_2]
            strides [1, 1]
            upper bounds [rt_0, 64]
    2) (tid_0, tid_1, tid_2, tid_3){rt_0, rt_1}
         -> offsets [tid_0 * ts_0]
            sizes [ts_0]
            strides [1]
            upper bounds [8]
  )"));

  // Concrete case: tile_G=1, tile_K=32, tile_N=32, tile_M=32.
  ASSERT_OK(tiling_space->AssignTileSizes({1, 32, 32, 32}));
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root,
                                   tiling_space->tiled_roots()[0], 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2, tid_3){rt_0, rt_1}
         -> offsets [tid_1 * 32, tid_3 * 32]
            sizes [32, 32]
            strides [1, 1]
            upper bounds [128, rt_0]
    1) (tid_0, tid_1, tid_2, tid_3){rt_0, rt_1}
         -> offsets [tid_3 * 32, tid_2 * 32]
            sizes [32, 32]
            strides [1, 1]
            upper bounds [rt_0, 64]
    2) (tid_0, tid_1, tid_2, tid_3){rt_0, rt_1}
         -> offsets [tid_0]
            sizes [1]
            strides [1]
            upper bounds [8]
  )")));
}

TEST_F(TilePropagationTest, CanPropagateTileThroughGatherOp) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      operand = bf16[200,4096] parameter(0)
      indices = s32[128,1] parameter(1)
      ROOT gather = bf16[128,8,1024] gather(operand, indices),
        offset_dims={1,2}, collapsed_slice_dims={}, start_index_map={0},
        index_vector_dim=1, slice_sizes={8,1024}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  EXPECT_EQ(tiling_space->num_dimensions(), 3);
  EXPECT_EQ(tiling_space->num_rt_vars(), 1);

  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root,
                                   tiling_space->tiled_roots()[0], 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2){rt_0}
         -> offsets [rt_0 + tid_1 * ts_1, tid_2 * ts_2]
            sizes [ts_1, ts_2]
            strides [1, 1]
            upper bounds [rt_0 + 8, 1024]
    1) (tid_0, tid_1, tid_2){rt_0}
         -> offsets [tid_0 * ts_0, 0]
            sizes [ts_0, 1]
            strides [1, 1]
            upper bounds [128, 1]
  )")));

  ASSERT_OK(tiling_space->AssignTileSizes({1, 4, 256}));
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root,
                                   tiling_space->tiled_roots()[0], 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2){rt_0}
         -> offsets [rt_0 + tid_1 * 4, tid_2 * 256]
            sizes [4, 256]
            strides [1, 1]
            upper bounds [rt_0 + 8, 1024]
    1) (tid_0, tid_1, tid_2){rt_0}
         -> offsets [tid_0, 0]
            sizes [1, 1]
            strides [1, 1]
            upper bounds [128, 1]
  )")));
}

TEST_F(TilePropagationTest, GatherBatchVarTileSizeGreaterThanOneProducesBatch) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      operand = bf16[200,4096] parameter(0)
      indices = s32[128,1] parameter(1)
      ROOT gather = bf16[128,8,1024] gather(operand, indices),
        offset_dims={1,2}, collapsed_slice_dims={}, start_index_map={0},
        index_vector_dim=1, slice_sizes={8,1024}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({4, 4, 256}));
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root,
                                   tiling_space->tiled_roots()[0], 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2){rt_0}
         -> offsets [rt_0 + tid_1 * 4, tid_2 * 256]
            sizes [4, 256]
            strides [1, 1]
            upper bounds [rt_0 + 8, 1024]
    1) (tid_0, tid_1, tid_2){rt_0}
         -> offsets [tid_0 * 4, 0]
            sizes [4, 1]
            strides [1, 1]
            upper bounds [128, 1]
  )")));
}

TEST_F(TilePropagationTest, GatherUnsignedIndicesIsRejected) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      operand = bf16[200,4096] parameter(0)
      indices = u32[128,1] parameter(1)
      ROOT gather = bf16[128,8,1024] gather(operand, indices),
        offset_dims={1,2}, collapsed_slice_dims={}, start_index_map={0},
        index_vector_dim=1, slice_sizes={8,1024}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({1, 4, 256}));
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root,
                                   tiling_space->tiled_roots()[0], 0),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("Sub-byte types and unsigned index types "
                                 "are not supported for gather")));
}

TEST_F(TilePropagationTest, GatherSubByteOperandIsRejected) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      operand = s4[200,4096] parameter(0)
      indices = s32[128,1] parameter(1)
      ROOT gather = s4[128,8,1024] gather(operand, indices),
        offset_dims={1,2}, collapsed_slice_dims={}, start_index_map={0},
        index_vector_dim=1, slice_sizes={8,1024}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({1, 4, 256}));
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root,
                                   tiling_space->tiled_roots()[0], 0),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("Sub-byte types and unsigned index types "
                                 "are not supported for gather")));
}

TEST_F(TilePropagationTest, GatherSubByteIndicesIsRejected) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      operand = bf16[8,4096] parameter(0)
      indices = s4[128,1] parameter(1)
      ROOT gather = bf16[128,4,1024] gather(operand, indices),
        offset_dims={1,2}, collapsed_slice_dims={}, start_index_map={0},
        index_vector_dim=1, slice_sizes={4,1024}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({1, 2, 256}));
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root,
                                   tiling_space->tiled_roots()[0], 0),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("Sub-byte types and unsigned index types "
                                 "are not supported for gather")));
}

TEST_F(TilePropagationTest, CanPropagateTileThroughGatherWithCollapsedDim) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      operand = bf16[200,4096] parameter(0)
      indices = s32[128,1] parameter(1)
      ROOT gather = bf16[128,1024] gather(operand, indices),
        offset_dims={1}, collapsed_slice_dims={0}, start_index_map={0},
        index_vector_dim=1, slice_sizes={1,1024}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({1, 256}));
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root,
                                   tiling_space->tiled_roots()[0], 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1){rt_0}
         -> offsets [rt_0, tid_1 * 256]
            sizes [1, 256]
            strides [1, 1]
            upper bounds [rt_0 + 1, 1024]
    1) (tid_0, tid_1){rt_0}
         -> offsets [tid_0, 0]
            sizes [1, 1]
            strides [1, 1]
            upper bounds [128, 1]
  )")));
}

TEST_F(TilePropagationTest, CanPropagateTileThroughMultiIndexGatherOp) {
  HloInstruction* root = ParseAndGetRoot(R"hlo(
    HloModule m
    ENTRY e {
      operand = bf16[128,64,32] parameter(0)
      indices = s32[2,32] parameter(1)
      ROOT gather = bf16[32,16,4] gather(operand, indices),
        offset_dims={1,2}, collapsed_slice_dims={0}, start_index_map={2,0},
        index_vector_dim=0, slice_sizes={1,16,4}
    }
  )hlo");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({4, 8, 2}));
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root,
                                   tiling_space->tiled_roots()[0], 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2){rt_0, rt_1}
         -> offsets [rt_1, tid_1 * 8, rt_0 + tid_2 * 2]
            sizes [1, 8, 2]
            strides [1, 1, 1]
            upper bounds [rt_1 + 1, 16, rt_0 + 4]
    1) (tid_0, tid_1, tid_2){rt_0, rt_1}
         -> offsets [0, tid_0 * 4]
            sizes [2, 4]
            strides [1, 1]
            upper bounds [2, 32]
  )")));
}

TEST_F(TilePropagationTest,
       CanPropagateTileThroughGatherWithNonZeroIndexedDim) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      operand = bf16[64,200] parameter(0)
      indices = s32[32,1] parameter(1)
      ROOT gather = bf16[32,16,32] gather(operand, indices),
        offset_dims={1,2}, collapsed_slice_dims={}, start_index_map={1},
        index_vector_dim=1, slice_sizes={16,32}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({1, 4, 8}));
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root,
                                   tiling_space->tiled_roots()[0], 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2){rt_0}
         -> offsets [tid_1 * 4, rt_0 + tid_2 * 8]
            sizes [4, 8]
            strides [1, 1]
            upper bounds [16, rt_0 + 32]
    1) (tid_0, tid_1, tid_2){rt_0}
         -> offsets [tid_0, 0]
            sizes [1, 1]
            strides [1, 1]
            upper bounds [32, 1]
  )")));
}

TEST_F(TilePropagationTest,
       CanPropagateTileThroughGatherWithStridedSizeOneBatchDim) {
  HloInstruction* fusion = ParseAndGetRoot(R"(
    HloModule m
    f {
      operand = bf16[200,4096] parameter(0)
      indices = s32[128,1] parameter(1)
      gather = bf16[128,8,1024] gather(operand, indices),
        offset_dims={1,2}, collapsed_slice_dims={}, start_index_map={0},
        index_vector_dim=1, slice_sizes={8,1024}
      ROOT slice = bf16[64,8,1024] slice(gather),
        slice={[0:128:2], [0:8], [0:1024]}
    }
    ENTRY e {
      operand = bf16[200,4096] parameter(0)
      indices = s32[128,1] parameter(1)
      ROOT fusion = bf16[64,8,1024] fusion(operand, indices),
        kind=kCustom, calls=f
    }
  )");
  const HloComputation* fused = fusion->fused_instructions_computation();
  const HloInstruction* slice = fused->root_instruction();
  const HloInstruction* gather = slice->operand(0);
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({1, 4, 256}));
  ASSERT_OK_AND_ASSIGN(Tiles slice_operands,
                       PropagateTileToInput(*tiling_space, *slice,
                                            tiling_space->tiled_roots()[0], 0));
  EXPECT_THAT(
      PropagateTileToInput(*tiling_space, *gather, slice_operands[0], 0),
      IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2){rt_0}
         -> offsets [rt_0 + tid_1 * 4, tid_2 * 256]
            sizes [4, 256]
            strides [1, 1]
            upper bounds [rt_0 + 8, 1024]
    1) (tid_0, tid_1, tid_2){rt_0}
         -> offsets [tid_0 * 2, 0]
            sizes [1, 1]
            strides [1, 1]
            upper bounds [128, 1]
  )")));
}

TEST_F(TilePropagationTest,
       CanPropagateTileThroughGatherSimplifiesConstrainedBatchDim) {
  HloInstruction* fusion = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = bf16[16,8,1024] parameter(0)
      operand = bf16[200,4096] parameter(1)
      indices = s32[1,1] parameter(2)
      gather = bf16[1,8,1024] gather(operand, indices),
        offset_dims={1,2}, collapsed_slice_dims={}, start_index_map={0},
        index_vector_dim=1, slice_sizes={8,1024}
      ROOT cat = bf16[17,8,1024] concatenate(p0, gather), dimensions={0}
    }
    ENTRY e {
      p0 = bf16[16,8,1024] parameter(0)
      operand = bf16[200,4096] parameter(1)
      indices = s32[1,1] parameter(2)
      ROOT fusion = bf16[17,8,1024] fusion(p0, operand, indices),
        kind=kCustom, calls=f
    }
  )");
  const HloComputation* fused = fusion->fused_instructions_computation();
  const HloInstruction* cat = fused->root_instruction();
  const HloInstruction* gather = cat->operand(1);
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({1, 4, 256}));
  ASSERT_OK_AND_ASSIGN(Tiles cat_operands,
                       PropagateTileToInput(*tiling_space, *cat,
                                            tiling_space->tiled_roots()[0], 0));
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *gather, cat_operands[1], 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2){rt_0}
         -> offsets [rt_0 + tid_1 * 4, tid_2 * 256]
            sizes [4, 256]
            strides [1, 1]
            upper bounds [rt_0 + 8, 1024]
            constraints {tid_0 - 16 in [0, 0]}
    1) (tid_0, tid_1, tid_2){rt_0}
         -> offsets [0, 0]
            sizes [1, 1]
            strides [1, 1]
            upper bounds [1, 1]
            constraints {tid_0 - 16 in [0, 0]}
  )")));
}

TEST_F(TilePropagationTest, GatherBatchedProducersTransposeCwiseBroadcast) {
  HloInstruction* fusion = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = f32[64,200] parameter(0)
      bias = f32[64] parameter(1)
      indices = s32[16,8,1] parameter(2)
      tr = f32[200,64] transpose(p0), dimensions={1,0}
      bcast = f32[200,64] broadcast(bias), dimensions={1}
      add = f32[200,64] add(tr, bcast)
      ROOT gather = f32[16,8,64] gather(add, indices),
        offset_dims={2}, collapsed_slice_dims={0}, start_index_map={0},
        index_vector_dim=2, slice_sizes={1,64}
    }
    ENTRY e {
      p0 = f32[64,200] parameter(0)
      bias = f32[64] parameter(1)
      indices = s32[16,8,1] parameter(2)
      ROOT fusion = f32[16,8,64] fusion(p0, bias, indices),
        kind=kCustom, calls=f
    }
  )");
  const HloComputation* fused = fusion->fused_instructions_computation();
  const HloInstruction* gather = fused->root_instruction();
  const HloInstruction* add = gather->operand(0);
  const HloInstruction* tr = add->operand(0);
  const HloInstruction* bcast = add->operand(1);
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({4, 2, 32}));

  ASSERT_OK_AND_ASSIGN(Tiles gather_operands,
                       PropagateTileToInput(*tiling_space, *gather,
                                            tiling_space->tiled_roots()[0], 0));
  EXPECT_TRUE(gather_operands[0].HasIndexTensorRTVars());
  EXPECT_FALSE(gather_operands[1].HasIndexTensorRTVars());

  // Elementwise preserves batch_dims.
  ASSERT_OK_AND_ASSIGN(
      Tiles add_operands,
      PropagateTileToInput(*tiling_space, *add, gather_operands[0], 0));
  EXPECT_EQ(add_operands[0], gather_operands[0]);
  EXPECT_EQ(add_operands[1], gather_operands[0]);

  // Transpose permutes spatial dim_tiles and preserves batch_dims.
  ASSERT_OK_AND_ASSIGN(
      Tiles tr_operands,
      PropagateTileToInput(*tiling_space, *tr, add_operands[0], 0));
  EXPECT_THAT(tr_operands, MatchToString(R"(
    0) (tid_0, tid_1, tid_2){rt_0}
         -> offsets [tid_2 * 32, rt_0]
            sizes [32, 1]
            strides [1, 1]
            upper bounds [64, rt_0 + 1]
  )"));

  // Broadcast along dim 1 drops dim 0 (the rt_0-indexed dim), so batch_dims
  // are dropped on `bias`!
  ASSERT_OK_AND_ASSIGN(
      Tiles bcast_operands,
      PropagateTileToInput(*tiling_space, *bcast, add_operands[1], 0));
  EXPECT_FALSE(bcast_operands[0].HasIndexTensorRTVars());
  EXPECT_THAT(bcast_operands, MatchToString(R"(
    0) (tid_0, tid_1, tid_2){rt_0}
         -> offsets [tid_2 * 32]
            sizes [32]
            strides [1]
            upper bounds [64]
  )"));
}

TEST_F(TilePropagationTest,
       MultiTilePropagatesThroughMergeReshapeOnIndexedDim) {
  HloInstruction* fusion = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = f32[20,10,64] parameter(0)
      indices = s32[16,1] parameter(1)
      reshape = f32[200,64] reshape(p0)
      ROOT gather = f32[16,64] gather(reshape, indices),
        offset_dims={1}, collapsed_slice_dims={0}, start_index_map={0},
        index_vector_dim=1, slice_sizes={1,64}
    }
    ENTRY e {
      p0 = f32[20,10,64] parameter(0)
      indices = s32[16,1] parameter(1)
      ROOT fusion = f32[16,64] fusion(p0, indices), kind=kCustom, calls=f
    }
  )");
  const HloComputation* fused = fusion->fused_instructions_computation();
  const HloInstruction* gather = fused->root_instruction();
  const HloInstruction* reshape = gather->operand(0);
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({4, 32}));
  ASSERT_OK_AND_ASSIGN(Tiles gather_operands,
                       PropagateTileToInput(*tiling_space, *gather,
                                            tiling_space->tiled_roots()[0], 0));
  ASSERT_OK_AND_ASSIGN(
      Tiles reshape_operands,
      PropagateTileToInput(*tiling_space, *reshape, gather_operands[0], 0));
  ASSERT_EQ(reshape_operands.size(), 1);
  EXPECT_TRUE(reshape_operands[0].HasIndexTensorRTVars());
  EXPECT_THAT(reshape_operands, MatchToString(R"(
    0) (tid_0, tid_1){rt_0}
         -> offsets [rt_0 / 10, rt_0 mod 10, tid_1 * 32]
            sizes [1, 1, 32]
            strides [1, 1, 1]
            upper bounds [rt_0 / 10 + 1, rt_0 mod 10 + 1, 64]
  )"));
}

TEST_F(TilePropagationTest,
       MultiTilePropagatesThroughSplitReshapeOnIndexedDim) {
  HloInstruction* fusion = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = f32[200,64] parameter(0)
      indices = s32[16,1] parameter(1)
      reshape = f32[20,10,64] reshape(p0)
      ROOT gather = f32[16,10,64] gather(reshape, indices),
        offset_dims={1,2}, collapsed_slice_dims={0}, start_index_map={0},
        index_vector_dim=1, slice_sizes={1,10,64}
    }
    ENTRY e {
      p0 = f32[200,64] parameter(0)
      indices = s32[16,1] parameter(1)
      ROOT fusion = f32[16,10,64] fusion(p0, indices), kind=kCustom, calls=f
    }
  )");
  const HloComputation* fused = fusion->fused_instructions_computation();
  const HloInstruction* gather = fused->root_instruction();
  const HloInstruction* reshape = gather->operand(0);
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({4, 10, 32}));
  ASSERT_OK_AND_ASSIGN(Tiles gather_operands,
                       PropagateTileToInput(*tiling_space, *gather,
                                            tiling_space->tiled_roots()[0], 0));
  ASSERT_OK_AND_ASSIGN(
      Tiles reshape_operands,
      PropagateTileToInput(*tiling_space, *reshape, gather_operands[0], 0));
  ASSERT_EQ(reshape_operands.size(), 1);
  EXPECT_TRUE(reshape_operands[0].HasIndexTensorRTVars());
  EXPECT_THAT(reshape_operands, MatchToString(R"(
    0) (tid_0, tid_1, tid_2){rt_0}
         -> offsets [rt_0 * 10, tid_2 * 32]
            sizes [10, 32]
            strides [1, 1]
            upper bounds [rt_0 * 10 + 10, 64]
  )"));
}

TEST_F(TilePropagationTest, MultiTilePropagatesThroughMergeReshapeOnOffsetDim) {
  HloInstruction* fusion = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = f32[200,8,8] parameter(0)
      indices = s32[16,1] parameter(1)
      reshape = f32[200,64] reshape(p0)
      ROOT gather = f32[16,64] gather(reshape, indices),
        offset_dims={1}, collapsed_slice_dims={0}, start_index_map={0},
        index_vector_dim=1, slice_sizes={1,64}
    }
    ENTRY e {
      p0 = f32[200,8,8] parameter(0)
      indices = s32[16,1] parameter(1)
      ROOT fusion = f32[16,64] fusion(p0, indices), kind=kCustom, calls=f
    }
  )");
  const HloComputation* fused = fusion->fused_instructions_computation();
  const HloInstruction* gather = fused->root_instruction();
  const HloInstruction* reshape = gather->operand(0);
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({4, 32}));
  ASSERT_OK_AND_ASSIGN(Tiles gather_operands,
                       PropagateTileToInput(*tiling_space, *gather,
                                            tiling_space->tiled_roots()[0], 0));
  ASSERT_OK_AND_ASSIGN(
      Tiles reshape_operands,
      PropagateTileToInput(*tiling_space, *reshape, gather_operands[0], 0));
  ASSERT_EQ(reshape_operands.size(), 1);
  EXPECT_TRUE(reshape_operands[0].HasIndexTensorRTVars());
  EXPECT_THAT(reshape_operands, MatchToString(R"(
    0) (tid_0, tid_1){rt_0}
         -> offsets [rt_0, tid_1 * 4, 0]
            sizes [1, 4, 8]
            strides [1, 1, 1]
            upper bounds [rt_0 + 1, tid_1 * 4 + 4, 8]
  )"));
}

TEST_F(TilePropagationTest,
       MultiTilePropagatesThroughDegenerateUnitDimReshape) {
  HloInstruction* fusion = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = f32[1,200,1,64] parameter(0)
      indices = s32[16,1] parameter(1)
      reshape = f32[200,64] reshape(p0)
      ROOT gather = f32[16,64] gather(reshape, indices),
        offset_dims={1}, collapsed_slice_dims={0}, start_index_map={0},
        index_vector_dim=1, slice_sizes={1,64}
    }
    ENTRY e {
      p0 = f32[1,200,1,64] parameter(0)
      indices = s32[16,1] parameter(1)
      ROOT fusion = f32[16,64] fusion(p0, indices), kind=kCustom, calls=f
    }
  )");
  const HloComputation* fused = fusion->fused_instructions_computation();
  const HloInstruction* gather = fused->root_instruction();
  const HloInstruction* reshape = gather->operand(0);
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({4, 32}));
  ASSERT_OK_AND_ASSIGN(Tiles gather_operands,
                       PropagateTileToInput(*tiling_space, *gather,
                                            tiling_space->tiled_roots()[0], 0));
  ASSERT_OK_AND_ASSIGN(
      Tiles reshape_operands,
      PropagateTileToInput(*tiling_space, *reshape, gather_operands[0], 0));
  ASSERT_EQ(reshape_operands.size(), 1);
  EXPECT_TRUE(reshape_operands[0].HasIndexTensorRTVars());
  EXPECT_THAT(reshape_operands, MatchToString(R"(
    0) (tid_0, tid_1){rt_0}
         -> offsets [0, rt_0, 0, tid_1 * 32]
            sizes [1, 1, 1, 32]
            strides [1, 1, 1, 1]
            upper bounds [1, rt_0 + 1, 1, 64]
  )"));
}

TEST_F(TilePropagationTest,
       MultiTilePropagatesThroughReshapeOnIndicesProducer) {
  HloInstruction* fusion = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = f32[200,64] parameter(0)
      idx_raw = s32[4,4] parameter(1)
      indices = s32[16,1] reshape(idx_raw)
      ROOT gather = f32[16,64] gather(p0, indices),
        offset_dims={1}, collapsed_slice_dims={0}, start_index_map={0},
        index_vector_dim=1, slice_sizes={1,64}
    }
    ENTRY e {
      p0 = f32[200,64] parameter(0)
      idx_raw = s32[4,4] parameter(1)
      ROOT fusion = f32[16,64] fusion(p0, idx_raw), kind=kCustom, calls=f
    }
  )");
  const HloComputation* fused = fusion->fused_instructions_computation();
  const HloInstruction* gather = fused->root_instruction();
  const HloInstruction* indices_reshape = gather->operand(1);
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({4, 32}));
  ASSERT_OK_AND_ASSIGN(Tiles gather_operands,
                       PropagateTileToInput(*tiling_space, *gather,
                                            tiling_space->tiled_roots()[0], 0));
  ASSERT_OK_AND_ASSIGN(Tiles idx_operands,
                       PropagateTileToInput(*tiling_space, *indices_reshape,
                                            gather_operands[1], 0));
  ASSERT_EQ(idx_operands.size(), 1);
  EXPECT_FALSE(idx_operands[0].HasIndexTensorRTVars());
  EXPECT_THAT(idx_operands, MatchToString(R"(
    0) (tid_0, tid_1){rt_0}
         -> offsets [tid_0, 0]
            sizes [1, 4]
            strides [1, 1]
            upper bounds [tid_0 + 1, 4]
  )"));
}

TEST_F(TilePropagationTest,
       MultiTileNonUnitSliceThroughMergeReshapeOnIndexedDim) {
  HloInstruction* fusion = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = f32[20,10,64] parameter(0)
      indices = s32[16,1] parameter(1)
      reshape = f32[200,64] reshape(p0)
      ROOT gather = f32[16,4,64] gather(reshape, indices),
        offset_dims={1,2}, collapsed_slice_dims={}, start_index_map={0},
        index_vector_dim=1, slice_sizes={4,64}
    }
    ENTRY e {
      p0 = f32[20,10,64] parameter(0)
      indices = s32[16,1] parameter(1)
      ROOT fusion = f32[16,4,64] fusion(p0, indices), kind=kCustom, calls=f
    }
  )");
  const HloComputation* fused = fusion->fused_instructions_computation();
  const HloInstruction* gather = fused->root_instruction();
  const HloInstruction* reshape = gather->operand(0);
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({4, 4, 32}));
  ASSERT_OK_AND_ASSIGN(Tiles gather_operands,
                       PropagateTileToInput(*tiling_space, *gather,
                                            tiling_space->tiled_roots()[0], 0));
  EXPECT_FALSE(
      PropagateTileToInput(*tiling_space, *reshape, gather_operands[0], 0)
          .ok());
}

TEST_F(TilePropagationTest,
       CanPropagateSymbolicTileThroughGatherWithSizeOneStridedBatchDim) {
  HloInstruction* fusion = ParseAndGetRoot(R"(
    HloModule m
    f {
      operand = bf16[200,4096] parameter(0)
      indices = s32[1,1] parameter(1)
      gather = bf16[1,8,1024] gather(operand, indices),
        offset_dims={1,2}, collapsed_slice_dims={}, start_index_map={0},
        index_vector_dim=1, slice_sizes={8,1024}
      slice = bf16[1,8,1024] slice(gather),
        slice={[0:1:2], [0:8], [0:1024]}
      ROOT reshape = bf16[8,1024] reshape(slice)
    }
    ENTRY e {
      operand = bf16[200,4096] parameter(0)
      indices = s32[1,1] parameter(1)
      ROOT fusion = bf16[8,1024] fusion(operand, indices),
        kind=kCustom, calls=f
    }
  )");
  const HloComputation* fused = fusion->fused_instructions_computation();
  const HloInstruction* reshape = fused->root_instruction();
  const HloInstruction* slice = reshape->operand(0);
  const HloInstruction* gather = slice->operand(0);
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK_AND_ASSIGN(Tiles reshape_operands,
                       PropagateTileToInput(*tiling_space, *reshape,
                                            tiling_space->tiled_roots()[0], 0));
  ASSERT_OK_AND_ASSIGN(
      Tiles slice_operands,
      PropagateTileToInput(*tiling_space, *slice, reshape_operands[0], 0));
  EXPECT_THAT(
      PropagateTileToInput(*tiling_space, *gather, slice_operands[0], 0),
      IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1){rt_0}
         -> offsets [rt_0 + tid_0 * ts_0, tid_1 * ts_1]
            sizes [ts_0, ts_1]
            strides [1, 1]
            upper bounds [rt_0 + 8, 1024]
    1) (tid_0, tid_1){rt_0}
         -> offsets [0, 0]
            sizes [1, 1]
            strides [1, 1]
            upper bounds [2, 1]
  )")));
}

TEST_F(TilePropagationTest,
       CanPropagateSymbolicAndConcreteTileThroughReduceWindow) {
  HloInstruction* root = ParseAndGetRoot(R"hlo(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }
    ENTRY e {
      operand = f32[15,11] parameter(0)
      init = f32[] constant(0)
      ROOT rw = f32[7,11] reduce-window(operand, init),
        window={size=3x2 stride=2x1 pad=1_1x0_1 rhs_dilate=2x1}, to_apply=add
    }
  )hlo");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> symbolic_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  EXPECT_THAT(PropagateTileToInput(*symbolic_space, *root,
                                   symbolic_space->tiled_roots()[0], 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2, tid_3)
         -> offsets [tid_0 * ts_0 * 2 + tid_2 * 2 - 1, tid_1 * ts_1 + tid_3]
            sizes [ts_0, ts_1]
            strides [2, 1]
            upper bounds [15, 11]
    1) (tid_0, tid_1, tid_2, tid_3)
         -> offsets []
            sizes []
            strides []
            upper bounds []
  )")));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> concrete_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(concrete_space->AssignTileSizes({4, 8}));
  EXPECT_THAT(PropagateTileToInput(*concrete_space, *root,
                                   concrete_space->tiled_roots()[0], 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2, tid_3)
         -> offsets [tid_0 * 8 + tid_2 * 2 - 1, tid_1 * 8 + tid_3]
            sizes [4, 8]
            strides [2, 1]
            upper bounds [15, 11]
    1) (tid_0, tid_1, tid_2, tid_3)
         -> offsets []
            sizes []
            strides []
            upper bounds []
  )")));
}

TEST_F(TilePropagationTest,
       CanPropagateTileThroughReduceWindowWithNegativePadding) {
  HloInstruction* root = ParseAndGetRoot(R"hlo(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }
    ENTRY e {
      operand = f32[16,10] parameter(0)
      init = f32[] constant(0)
      ROOT rw = f32[12,11] reduce-window(operand, init),
        window={size=2x1 pad=-1_-2x0_1}, to_apply=add
    }
  )hlo");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({4, 8}));
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root,
                                   tiling_space->tiled_roots()[0], 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2)
         -> offsets [tid_0 * 4 + tid_2 + 1, tid_1 * 8]
            sizes [4, 8]
            strides [1, 1]
            upper bounds [14, 10]
    1) (tid_0, tid_1, tid_2)
         -> offsets []
            sizes []
            strides []
            upper bounds []
  )")));
}

TEST_F(TilePropagationTest,
       CanPropagateTileThroughReduceWindowOverReshapeAndGather) {
  HloInstruction* fusion = ParseAndGetRoot(R"hlo(
    HloModule m
    max_fn {
      lhs = bf16[] parameter(0)
      rhs = bf16[] parameter(1)
      ROOT res = bf16[] maximum(lhs, rhs)
    }
    f {
      operand = bf16[200,4096] parameter(0)
      indices = s32[1,1] parameter(1)
      init = bf16[] constant(-inf)
      gather = bf16[1,8,4096] gather(operand, indices),
        offset_dims={1,2}, collapsed_slice_dims={}, start_index_map={0},
        index_vector_dim=1, slice_sizes={8,4096}
      reshape = bf16[1,8,8,512] reshape(gather)
      ROOT rw = bf16[1,4,4,512] reduce-window(reshape, init),
        window={size=1x2x2x1 stride=1x2x2x1}, to_apply=max_fn
    }
    ENTRY e {
      operand = bf16[200,4096] parameter(0)
      indices = s32[1,1] parameter(1)
      ROOT fusion = bf16[1,4,4,512] fusion(operand, indices),
        kind=kCustom, calls=f
    }
  )hlo");
  const HloComputation* fused = fusion->fused_instructions_computation();
  const HloInstruction* rw = fused->root_instruction();
  const HloInstruction* reshape = rw->operand(0);
  const HloInstruction* gather = reshape->operand(0);

  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({1, 4, 1, 512}));
  ASSERT_OK_AND_ASSIGN(Tiles rw_operands,
                       PropagateTileToInput(*tiling_space, *rw,
                                            tiling_space->tiled_roots()[0], 0));
  ASSERT_OK_AND_ASSIGN(
      Tiles reshape_operands,
      PropagateTileToInput(*tiling_space, *reshape, rw_operands[0], 0));
  ASSERT_OK_AND_ASSIGN(
      Tiles gather_operands,
      PropagateTileToInput(*tiling_space, *gather, reshape_operands[0], 0));
  ASSERT_EQ(gather_operands.size(), 2);
  EXPECT_TRUE(gather_operands[0].HasWindowDims());
  EXPECT_FALSE(gather_operands[1].HasWindowDims());
}

TEST_F(TilePropagationTest,
       ReduceWindowBatchedProducersTransposeCwiseBroadcast) {
  HloInstruction* fusion = ParseAndGetRoot(R"hlo(
    HloModule m
    add_fn {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }
    f {
      p0 = f32[10,16] parameter(0)
      bias = f32[10] parameter(1)
      tr = f32[16,10] transpose(p0), dimensions={1,0}
      bcast = f32[16,10] broadcast(bias), dimensions={1}
      add = f32[16,10] add(tr, bcast)
      init = f32[] constant(0)
      ROOT rw = f32[14,10] reduce-window(add, init),
        window={size=3x1 stride=1x1}, to_apply=add_fn
    }
    ENTRY e {
      p0 = f32[10,16] parameter(0)
      bias = f32[10] parameter(1)
      ROOT fusion = f32[14,10] fusion(p0, bias), kind=kCustom, calls=f
    }
  )hlo");
  const HloComputation* fused = fusion->fused_instructions_computation();
  const HloInstruction* rw = fused->root_instruction();
  const HloInstruction* add = rw->operand(0);
  const HloInstruction* tr = add->operand(0);
  const HloInstruction* bcast = add->operand(1);

  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({4, 8}));
  ASSERT_OK_AND_ASSIGN(Tiles rw_operands,
                       PropagateTileToInput(*tiling_space, *rw,
                                            tiling_space->tiled_roots()[0], 0));
  ASSERT_OK_AND_ASSIGN(
      Tiles add_operands,
      PropagateTileToInput(*tiling_space, *add, rw_operands[0], 0));
  ASSERT_OK_AND_ASSIGN(
      Tiles tr_operands,
      PropagateTileToInput(*tiling_space, *tr, add_operands[0], 0));
  EXPECT_TRUE(tr_operands[0].HasWindowDims());

  // `bias` broadcasts along dim 1 (window size 1), so tid_2 is dropped!
  ASSERT_OK_AND_ASSIGN(
      Tiles bcast_operands,
      PropagateTileToInput(*tiling_space, *bcast, add_operands[1], 0));
  EXPECT_FALSE(bcast_operands[0].HasWindowDims());
}

TEST_F(TilePropagationTest, CanPropagateTileThroughScatterOp) {
  HloInstruction* root = ParseAndGetRoot(R"hlo(
    HloModule m
    add_fn {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }
    ENTRY e {
      operand = f32[200,64] parameter(0)
      indices = s32[16,1] parameter(1)
      updates = f32[16,1,64] parameter(2)
      ROOT scatter = f32[200,64] scatter(operand, indices, updates),
        update_window_dims={1,2}, inserted_window_dims={},
        scatter_dims_to_operand_dims={0}, index_vector_dim=1, to_apply=add_fn
    }
  )hlo");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({4, 1, 32}));
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root,
                                   tiling_space->tiled_roots()[0], 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2){rt_0}
         -> offsets [rt_0, tid_2 * 32]
            sizes [1, 32]
            strides [1, 1]
            upper bounds [rt_0 + 1, 64]
    1) (tid_0, tid_1, tid_2){rt_0}
         -> offsets [tid_0 * 4, 0]
            sizes [4, 1]
            strides [1, 1]
            upper bounds [16, 1]
    2) (tid_0, tid_1, tid_2){rt_0}
         -> offsets [tid_0 * 4, 0, tid_2 * 32]
            sizes [4, 1, 32]
            strides [1, 1, 1]
            upper bounds [16, 1, 64]
  )")));
}

TEST_F(TilePropagationTest, CanPropagateTileThroughVariadicScatterOp) {
  HloInstruction* root = ParseAndGetRoot(R"hlo(
    HloModule m
    add_pair {
      a0 = f32[] parameter(0)
      a1 = s32[] parameter(1)
      b0 = f32[] parameter(2)
      b1 = s32[] parameter(3)
      sum0 = f32[] add(a0, b0)
      sum1 = s32[] add(a1, b1)
      ROOT pair = (f32[], s32[]) tuple(sum0, sum1)
    }
    ENTRY e {
      op0 = f32[200,64] parameter(0)
      op1 = s32[200,64] parameter(1)
      indices = s32[16,1] parameter(2)
      upd0 = f32[16,1,64] parameter(3)
      upd1 = s32[16,1,64] parameter(4)
      ROOT scatter = (f32[200,64], s32[200,64]) scatter(
          op0, op1, indices, upd0, upd1),
        update_window_dims={1,2}, inserted_window_dims={},
        scatter_dims_to_operand_dims={0}, index_vector_dim=1, to_apply=add_pair
    }
  )hlo");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({4, 1, 32}));
  EXPECT_THAT(
      PropagateTilesToInputs(*tiling_space, *root, tiling_space->tiled_roots()),
      IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2){rt_0}
         -> offsets [rt_0, tid_2 * 32]
            sizes [1, 32]
            strides [1, 1]
            upper bounds [rt_0 + 1, 64]
    1) (tid_0, tid_1, tid_2){rt_0}
         -> offsets [rt_0, tid_2 * 32]
            sizes [1, 32]
            strides [1, 1]
            upper bounds [rt_0 + 1, 64]
    2) (tid_0, tid_1, tid_2){rt_0}
         -> offsets [tid_0 * 4, 0]
            sizes [4, 1]
            strides [1, 1]
            upper bounds [16, 1]
    3) (tid_0, tid_1, tid_2){rt_0}
         -> offsets [tid_0 * 4, 0, tid_2 * 32]
            sizes [4, 1, 32]
            strides [1, 1, 1]
            upper bounds [16, 1, 64]
    4) (tid_0, tid_1, tid_2){rt_0}
         -> offsets [tid_0 * 4, 0, tid_2 * 32]
            sizes [4, 1, 32]
            strides [1, 1, 1]
            upper bounds [16, 1, 64]
  )")));
}

TEST_F(TilePropagationTest,
       CanPropagateSizeOneOutputTileThroughDilatedReduceWindow) {
  HloInstruction* root = ParseAndGetRoot(R"hlo(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }
    ENTRY e {
      operand = f32[16] parameter(0)
      init = f32[] constant(0)
      ROOT rw = f32[12] reduce-window(operand, init),
        window={size=3 rhs_dilate=2}, to_apply=add
    }
  )hlo");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({1}));
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root,
                                   tiling_space->tiled_roots()[0], 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1)
         -> offsets [tid_1 * 2 + tid_0]
            sizes [1]
            strides [1]
            upper bounds [16]
    1) (tid_0, tid_1)
         -> offsets []
            sizes []
            strides []
            upper bounds []
  )")));
}

TEST_F(TilePropagationTest,
       CanPropagateTileThroughReduceWindowWithNonConstantStride) {
  HloInstruction* root = ParseAndGetRoot(R"hlo(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }
    ENTRY e {
      operand = f32[15] parameter(0)
      init = f32[] constant(0)
      ROOT rw = f32[7] reduce-window(operand, init),
        window={size=3 stride=2 pad=1_1 rhs_dilate=2}, to_apply=add
    }
  )hlo");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  OpTile output_tile = tiling_space->tiled_roots()[0];
  SmallVector<DimTile> dim_tiles(output_tile.dim_tiles());
  dim_tiles[0].stride = CreateDimExpr(0, &symbolic_expr_context_) + 1;
  EXPECT_THAT(PropagateTileToInput(
                  *tiling_space, *root,
                  output_tile.CloneWithNewDims(std::move(dim_tiles)), 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1)
         -> offsets [tid_0 * ts_0 * 2 + tid_1 * 2 - 1]
            sizes [ts_0]
            strides [tid_0 * 2 + 2]
            upper bounds [15]
    1) (tid_0, tid_1)
         -> offsets []
            sizes []
            strides []
            upper bounds []
  )")));
}

TEST_F(TilePropagationTest, ReduceWindowNestedWindowDimsPropagates) {
  HloInstruction* fusion = ParseAndGetRoot(R"hlo(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }
    f {
      operand = f32[16] parameter(0)
      init = f32[] constant(0)
      rw0 = f32[14] reduce-window(operand, init), window={size=3}, to_apply=add
      ROOT rw1 = f32[12] reduce-window(rw0, init), window={size=3}, to_apply=add
    }
    ENTRY e {
      operand = f32[16] parameter(0)
      ROOT fusion = f32[12] fusion(operand), kind=kCustom, calls=f
    }
  )hlo");
  const HloComputation* fused = fusion->fused_instructions_computation();
  const HloInstruction* rw1 = fused->root_instruction();
  const HloInstruction* rw0 = rw1->operand(0);
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK_AND_ASSIGN(Tiles rw1_operands,
                       PropagateTileToInput(*tiling_space, *rw1,
                                            tiling_space->tiled_roots()[0], 0));
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *rw0, rw1_operands[0], 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2)
         -> offsets [tid_0 * ts_0 + tid_1 + tid_2]
            sizes [ts_0]
            strides [1]
            upper bounds [16]
    1) (tid_0, tid_1, tid_2)
         -> offsets []
            sizes []
            strides []
            upper bounds []
  )")));
}

TEST_F(TilePropagationTest, ReduceWindowWithIndexTensorRTVarPropagates) {
  HloInstruction* root = ParseAndGetRoot(R"hlo(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }
    ENTRY e {
      operand = f32[16] parameter(0)
      indices = s32[4,1] parameter(1)
      init = f32[] constant(0)
      ROOT rw = f32[14] reduce-window(operand, init), window={size=3},
        to_apply=add
    }
  )hlo");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_EQ(tiling_space->num_dimensions(), 2);
  const HloInstruction* indices =
      module_->entry_computation()->GetInstructionWithName("indices");
  tiling_space->AppendRTVar(
      nullptr, /*operand_id=*/0, indices, /*upper_bound=*/10,
      TilingSpace::RTVarInfo::IndexVectorSlice{/*dim=*/1, /*index=*/0});
  OpTile output_tile = tiling_space->tiled_roots()[0];
  SmallVector<DimTile> dim_tiles(output_tile.dim_tiles());
  // D = 2 (tid_0 parallel, tid_1 window), so rt_0 is symbol index 2.
  dim_tiles[0].offset =
      CreateSymbolExpr(/*symbol_id=*/2, &symbolic_expr_context_);
  EXPECT_THAT(PropagateTileToInput(
                  *tiling_space, *root,
                  output_tile.CloneWithNewDims(std::move(dim_tiles)), 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1){rt_0}
         -> offsets [tid_1 + rt_0]
            sizes [ts_0]
            strides [1]
            upper bounds [16]
    1) (tid_0, tid_1){rt_0}
         -> offsets []
            sizes []
            strides []
            upper bounds []
  )")));
}

TEST_F(TilePropagationTest, ReduceWindowVariadicIsRejected) {
  HloInstruction* root = ParseAndGetRoot(R"hlo(
    HloModule m
    add_pair {
      a0 = f32[] parameter(0)
      a1 = f32[] parameter(1)
      b0 = f32[] parameter(2)
      b1 = f32[] parameter(3)
      sum0 = f32[] add(a0, b0)
      sum1 = f32[] add(a1, b1)
      ROOT t = (f32[], f32[]) tuple(sum0, sum1)
    }
    ENTRY e {
      p0 = f32[8] parameter(0)
      p1 = f32[8] parameter(1)
      c0 = f32[] constant(0)
      ROOT rw = (f32[7], f32[7]) reduce-window(p0, p1, c0, c0),
        window={size=2}, to_apply=add_pair
    }
  )hlo");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root,
                                   tiling_space->tiled_roots()[0], 0),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("Variadic reduce-window is not supported")));
}

TEST_F(TilePropagationTest, ReduceWindowBaseDilationIsRejected) {
  HloInstruction* root = ParseAndGetRoot(R"hlo(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }
    ENTRY e {
      operand = f32[8,8] parameter(0)
      init = f32[] constant(0)
      ROOT rw = f32[14,7] reduce-window(operand, init),
        window={size=2x2 lhs_dilate=2x1}, to_apply=add
    }
  )hlo");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  EXPECT_THAT(
      PropagateTileToInput(*tiling_space, *root, tiling_space->tiled_roots()[0],
                           0),
      StatusIs(
          absl::StatusCode::kUnimplemented,
          HasSubstr("Reduce-window with base dilation != 1 is not supported")));
}

TEST_F(TilePropagationTest, ReduceWindowReversalIsRejected) {
  HloInstruction* root = ParseAndGetRoot(R"hlo(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }
    ENTRY e {
      operand = f32[8,8] parameter(0)
      init = f32[] constant(0)
      ROOT rw = f32[7,7] reduce-window(operand, init),
        window={size=2x2 rhs_reversal=1x0}, to_apply=add
    }
  )hlo");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  EXPECT_THAT(
      PropagateTileToInput(*tiling_space, *root, tiling_space->tiled_roots()[0],
                           0),
      StatusIs(
          absl::StatusCode::kUnimplemented,
          HasSubstr("Reduce-window with window reversal is not supported")));
}

TEST_F(TilePropagationTest, CanPropagateToInputsOfReverseOp) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[10,20,30] parameter(0)
      ROOT reverse0 = f32[10,20,30] reverse(p0), dimensions={0,2}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  EXPECT_THAT(PropagateTileToInput(
                  *tiling_space, *root,
                  GetTestTile(*tiling_space, root->shape().dimensions()), 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1, tid_2)
      -> offsets [-tid_0 * ts_0 - ts_0 + 10, tid_1 * ts_1, -tid_2 * ts_2 - ts_2 * 3 + 32]
         sizes [ts_0, ts_1, ts_2]
         strides [1, 2, 3]
         upper bounds [10, 20, 30]
  )")));
}

TEST_F(TilePropagationTest, CanPropagateToOutputsOfReverseOp) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[10,20] parameter(0)
      ROOT reverse0 = f32[10,20] reverse(p0), dimensions={1}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  OpTile input_tile = GetTestTile(*tiling_space, root->shape().dimensions());
  ASSERT_OK_AND_ASSIGN(
      Tiles output_tiles,
      PropagateTileToOutput(*tiling_space, *root, input_tile, 0));
  EXPECT_THAT(output_tiles, MatchToString(R"(
    0) (tid_0, tid_1)
      -> offsets [tid_0 * ts_0, -tid_1 * ts_1 - ts_1 * 2 + 21]
         sizes [ts_0, ts_1]
         strides [1, 2]
         upper bounds [10, 20]
  )"));
  // Propagating back through reverse restores the original offset.
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root, output_tiles[0], 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1)
      -> offsets [tid_0 * ts_0, tid_1 * ts_1]
         sizes [ts_0, ts_1]
         strides [1, 2]
         upper bounds [10, 20]
  )")));
}

TEST_F(TilePropagationTest, ReverseOfConcatenateRejectsMisalignedInteriorOp) {
  HloInstruction* fusion = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = f32[5] parameter(0)
      p1 = f32[7] parameter(1)
      p2 = f32[8] parameter(2)
      cat = f32[20] concatenate(p0, p1, p2), dimensions={0}
      ROOT rev = f32[20] reverse(cat), dimensions={0}
    }
    ENTRY e {
      p0 = f32[5] parameter(0)
      p1 = f32[7] parameter(1)
      p2 = f32[8] parameter(2)
      ROOT fusion = f32[20] fusion(p0, p1, p2), kind=kCustom, calls=f
    }
  )");
  const HloComputation* fused = fusion->fused_instructions_computation();
  const HloInstruction* rev = fused->root_instruction();
  const HloInstruction* cat = rev->operand(0);
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({8}));
  ASSERT_OK_AND_ASSIGN(Tiles rev_operands,
                       PropagateTileToInput(*tiling_space, *rev,
                                            tiling_space->tiled_roots()[0], 0));
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *cat, rev_operands[0], 0),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("must be a multiple of the tile size 8")));
}

TEST_F(TilePropagationTest, ReverseOfConcatenateRejectsMisalignedBaseOperand) {
  HloInstruction* fusion = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = f32[5] parameter(0)
      p1 = f32[10] parameter(1)
      cat = f32[15] concatenate(p0, p1), dimensions={0}
      ROOT rev = f32[15] reverse(cat), dimensions={0}
    }
    ENTRY e {
      p0 = f32[5] parameter(0)
      p1 = f32[10] parameter(1)
      ROOT fusion = f32[15] fusion(p0, p1), kind=kCustom, calls=f
    }
  )");
  const HloComputation* fused = fusion->fused_instructions_computation();
  const HloInstruction* rev = fused->root_instruction();
  const HloInstruction* cat = rev->operand(0);
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({8}));
  ASSERT_OK_AND_ASSIGN(Tiles rev_operands,
                       PropagateTileToInput(*tiling_space, *rev,
                                            tiling_space->tiled_roots()[0], 0));
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *cat, rev_operands[0], 0),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("not divisible by the selected tile size 8")));
}

TEST_F(TilePropagationTest,
       ReverseOfConcatenateAcceptsNonDivisibleFirstOperand) {
  HloInstruction* fusion = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = f32[5] parameter(0)
      p1 = f32[8] parameter(1)
      cat = f32[13] concatenate(p0, p1), dimensions={0}
      ROOT rev = f32[13] reverse(cat), dimensions={0}
    }
    ENTRY e {
      p0 = f32[5] parameter(0)
      p1 = f32[8] parameter(1)
      ROOT fusion = f32[13] fusion(p0, p1), kind=kCustom, calls=f
    }
  )");
  const HloComputation* fused = fusion->fused_instructions_computation();
  const HloInstruction* rev = fused->root_instruction();
  const HloInstruction* cat = rev->operand(0);
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({8}));
  ASSERT_OK_AND_ASSIGN(Tiles rev_operands,
                       PropagateTileToInput(*tiling_space, *rev,
                                            tiling_space->tiled_roots()[0], 0));
  ASSERT_OK_AND_ASSIGN(
      Tiles cat_operands,
      PropagateTileToInput(*tiling_space, *cat, rev_operands[0], 0));
  for (OpTile& tile : cat_operands) {
    tile.Simplify();
  }
  EXPECT_THAT(cat_operands, MatchToString(R"(
    0) (tid_0)
      -> offsets [-3]
         sizes [8]
         strides [1]
         upper bounds [5]
         constraints {tid_0 * -8 + 5 in [-7, 4]}
    1) (tid_0)
      -> offsets [0]
         sizes [8]
         strides [1]
         upper bounds [8]
         constraints {tid_0 * -8 + 5 - 5 in [0, 7]}
  )"));
}

TEST_F(TilePropagationTest,
       StridedSliceOfReverseOfConcatenateAllowsStridedNegativeOffset) {
  HloInstruction* fusion = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = f32[6] parameter(0)
      p1 = f32[16] parameter(1)
      cat = f32[22] concatenate(p0, p1), dimensions={0}
      rev = f32[22] reverse(cat), dimensions={0}
      ROOT s = f32[10] slice(rev), slice={[1:21:2]}
    }
    ENTRY e {
      p0 = f32[6] parameter(0)
      p1 = f32[16] parameter(1)
      ROOT fusion = f32[10] fusion(p0, p1), kind=kCustom, calls=f
    }
  )");
  const HloComputation* fused = fusion->fused_instructions_computation();
  const HloInstruction* slice = fused->root_instruction();
  const HloInstruction* rev = slice->operand(0);
  const HloInstruction* cat = rev->operand(0);
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({8}));
  ASSERT_OK_AND_ASSIGN(Tiles slice_operands,
                       PropagateTileToInput(*tiling_space, *slice,
                                            tiling_space->tiled_roots()[0], 0));
  ASSERT_OK_AND_ASSIGN(
      Tiles rev_operands,
      PropagateTileToInput(*tiling_space, *rev, slice_operands[0], 0));
  ASSERT_OK_AND_ASSIGN(
      Tiles cat_operands,
      PropagateTileToInput(*tiling_space, *cat, rev_operands[0], 0));
  for (OpTile& tile : cat_operands) {
    tile.Simplify();
  }
  EXPECT_THAT(cat_operands, MatchToString(R"(
    0) (tid_0)
      -> offsets [-10]
         sizes [8]
         strides [2]
         upper bounds [6]
         constraints {tid_0 * -16 + 6 in [-14, 5]}
    1) (tid_0)
      -> offsets [0]
         sizes [8]
         strides [2]
         upper bounds [16]
         constraints {tid_0 * -16 + 6 - 6 in [0, 15]}
  )"));
}

TEST_F(TilePropagationTest,
       ReverseOfReshapeRejectsNonContiguousNegativeOffset) {
  HloInstruction* fusion = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = f32[3,5] parameter(0)
      r = f32[15] reshape(p0)
      ROOT rev = f32[15] reverse(r), dimensions={0}
    }
    ENTRY e {
      p0 = f32[3,5] parameter(0)
      ROOT fusion = f32[15] fusion(p0), kind=kCustom, calls=f
    }
  )");
  const HloComputation* fused = fusion->fused_instructions_computation();
  const HloInstruction* rev = fused->root_instruction();
  const HloInstruction* reshape = rev->operand(0);
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({8}));
  ASSERT_OK_AND_ASSIGN(Tiles rev_operands,
                       PropagateTileToInput(*tiling_space, *rev,
                                            tiling_space->tiled_roots()[0], 0));
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *reshape, rev_operands[0], 0),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("Reshape is non-contiguous")));
}

TEST_F(TilePropagationTest, ReverseOfCollapseReshapeAllowsNegativeInnerOffset) {
  HloInstruction* fusion = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = f32[15] parameter(0)
      r = f32[3,5] reshape(p0)
      ROOT rev = f32[3,5] reverse(r), dimensions={1}
    }
    ENTRY e {
      p0 = f32[15] parameter(0)
      ROOT fusion = f32[3,5] fusion(p0), kind=kCustom, calls=f
    }
  )");
  const HloComputation* fused = fusion->fused_instructions_computation();
  const HloInstruction* rev = fused->root_instruction();
  const HloInstruction* reshape = rev->operand(0);
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({1, 8}));
  ASSERT_OK_AND_ASSIGN(Tiles rev_operands,
                       PropagateTileToInput(*tiling_space, *rev,
                                            tiling_space->tiled_roots()[0], 0));
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *reshape, rev_operands[0], 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1)
      -> offsets [tid_0 * 5 - 3]
         sizes [8]
         strides [1]
         upper bounds [tid_0 * 5 + 5]
  )")));
}

TEST_F(TilePropagationTest,
       PadOfCollapseReshapeAllowsNegativeInnerOffsetMultiRow) {
  HloInstruction* fusion = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = f32[8] parameter(0)
      c0 = f32[] constant(0)
      r = f32[2,4] reshape(p0)
      ROOT pad = f32[2,7] pad(r, c0), padding=0_0x3_0
    }
    ENTRY e {
      p0 = f32[8] parameter(0)
      ROOT fusion = f32[2,7] fusion(p0), kind=kCustom, calls=f
    }
  )");
  const HloComputation* fused = fusion->fused_instructions_computation();
  const HloInstruction* pad = fused->root_instruction();
  const HloInstruction* reshape = pad->operand(0);
  std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
      HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({2, 4}));
  ASSERT_OK_AND_ASSIGN(Tiles pad_operands,
                       PropagateTileToInput(*tiling_space, *pad,
                                            tiling_space->tiled_roots()[0], 0));
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *reshape, pad_operands[0], 0),
              IsOkAndHolds(MatchToString(R"(
    0) (tid_0, tid_1)
      -> offsets [tid_1 * 4 - 3]
         sizes [8]
         strides [1]
         upper bounds [min(tid_1 * 4, 3) + 5]
  )")));
}

TEST_F(TilePropagationTest, PadOfExpandReshapeAllowsNegativeOffsetUnitTile) {
  ASSERT_OK_AND_ASSIGN(
      PadOfExpandReshapeResult result,
      PropagatePadOfExpandReshape(/*outer_dim=*/3, /*inner_dim=*/5,
                                  /*pad_low=*/1, /*tile_size=*/1));
  EXPECT_THAT(result.tiles, MatchToString(R"(
    0) (tid_0)
      -> offsets [(tid_0 + 4) / 5 - 1, (tid_0 + 4) mod 5]
         sizes [1, 1]
         strides [1, 1]
         upper bounds [(tid_0 + 4) / 5, (tid_0 + 4) mod 5 + 1]
  )"));
}

TEST_F(TilePropagationTest, PadOfExpandReshapeAllowsNegativeOffsetMultiRow) {
  ASSERT_OK_AND_ASSIGN(
      PadOfExpandReshapeResult result,
      PropagatePadOfExpandReshape(/*outer_dim=*/4, /*inner_dim=*/8,
                                  /*pad_low=*/8, /*tile_size=*/16));
  EXPECT_THAT(result.tiles, MatchToString(R"(
    0) (tid_0)
      -> offsets [tid_0 * 2 - 1, 0]
         sizes [2, 8]
         strides [1, 1]
         upper bounds [tid_0 * 2 + 1, 8]
  )"));
}

TEST_F(TilePropagationTest, PadOfExpandReshapeRejectsUnalignedNegativeOffset) {
  EXPECT_THAT(PropagatePadOfExpandReshape(/*outer_dim=*/4, /*inner_dim=*/8,
                                          /*pad_low=*/1, /*tile_size=*/4),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("Reshape is non-contiguous")));
}

TEST_F(TilePropagationTest, DynamicSliceOfReverseOfReshapeUsesRtVarBounds) {
  HloInstruction* fusion = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = f32[4,8] parameter(0)
      off = s32[] parameter(1)
      r = f32[32] reshape(p0)
      rev = f32[32] reverse(r), dimensions={0}
      ROOT ds = f32[16] dynamic-slice(rev, off), dynamic_slice_sizes={16}
    }
    ENTRY e {
      p0 = f32[4,8] parameter(0)
      off = s32[] parameter(1)
      ROOT fusion = f32[16] fusion(p0, off), kind=kCustom, calls=f
    }
  )");
  const HloComputation* fused = fusion->fused_instructions_computation();
  const HloInstruction* ds = fused->root_instruction();
  const HloInstruction* rev = ds->operand(0);
  const HloInstruction* reshape = rev->operand(0);
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({1}));
  ASSERT_OK_AND_ASSIGN(Tiles ds_operands,
                       PropagateTileToInput(*tiling_space, *ds,
                                            tiling_space->tiled_roots()[0], 0));
  ASSERT_OK_AND_ASSIGN(
      Tiles rev_operands,
      PropagateTileToInput(*tiling_space, *rev, ds_operands[0], 0));
  EXPECT_OK(PropagateTileToInput(*tiling_space, *reshape, rev_operands[0], 0));
}

TEST_F(TilePropagationTest,
       ConcatenateOfReverseOfReshapeSimplifiesConstraints) {
  HloInstruction* fusion = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = f32[2,8] parameter(0)
      p1 = f32[8] parameter(1)
      r = f32[16] reshape(p0)
      rev = f32[16] reverse(r), dimensions={0}
      ROOT cat = f32[24] concatenate(rev, p1), dimensions={0}
    }
    ENTRY e {
      p0 = f32[2,8] parameter(0)
      p1 = f32[8] parameter(1)
      ROOT fusion = f32[24] fusion(p0, p1), kind=kCustom, calls=f
    }
  )");
  const HloComputation* fused = fusion->fused_instructions_computation();
  const HloInstruction* cat = fused->root_instruction();
  const HloInstruction* rev = cat->operand(0);
  const HloInstruction* reshape = rev->operand(0);
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({8}));
  ASSERT_OK_AND_ASSIGN(Tiles cat_operands,
                       PropagateTileToInput(*tiling_space, *cat,
                                            tiling_space->tiled_roots()[0], 0));
  ASSERT_OK_AND_ASSIGN(
      Tiles rev_operands,
      PropagateTileToInput(*tiling_space, *rev, cat_operands[0], 0));
  EXPECT_OK(PropagateTileToInput(*tiling_space, *reshape, rev_operands[0], 0));
}

TEST_F(TilePropagationTest,
       SliceOfConcatenateOfReverseOfReshapeHandlesEmptyDomain) {
  HloInstruction* fusion = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = f32[2,8] parameter(0)
      p1 = f32[8] parameter(1)
      r = f32[16] reshape(p0)
      rev = f32[16] reverse(r), dimensions={0}
      cat = f32[24] concatenate(rev, p1), dimensions={0}
      ROOT s = f32[8] slice(cat), slice={[16:24:1]}
    }
    ENTRY e {
      p0 = f32[2,8] parameter(0)
      p1 = f32[8] parameter(1)
      ROOT fusion = f32[8] fusion(p0, p1), kind=kCustom, calls=f
    }
  )");
  const HloComputation* fused = fusion->fused_instructions_computation();
  const HloInstruction* slice = fused->root_instruction();
  const HloInstruction* cat = slice->operand(0);
  const HloInstruction* rev = cat->operand(0);
  const HloInstruction* reshape = rev->operand(0);
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({8}));
  ASSERT_OK_AND_ASSIGN(Tiles slice_operands,
                       PropagateTileToInput(*tiling_space, *slice,
                                            tiling_space->tiled_roots()[0], 0));
  ASSERT_OK_AND_ASSIGN(
      Tiles cat_operands,
      PropagateTileToInput(*tiling_space, *cat, slice_operands[0], 0));
  ASSERT_OK_AND_ASSIGN(
      Tiles rev_operands,
      PropagateTileToInput(*tiling_space, *rev, cat_operands[0], 0));
  EXPECT_OK(PropagateTileToInput(*tiling_space, *reshape, rev_operands[0], 0));
}

struct CollectiveNegativeOffsetCase {
  std::string name;
  absl::string_view hlo;
};

class CollectivesRejectNegativeOffsetTest
    : public TilePropagationTest,
      public ::testing::WithParamInterface<CollectiveNegativeOffsetCase> {};

TEST_P(CollectivesRejectNegativeOffsetTest, RejectsNegativeOffset) {
  HloInstruction* root = ParseAndGetRoot(GetParam().hlo);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({4}));
  OpTile output_tile = tiling_space->tiled_roots()[0];
  SmallVector<DimTile> dim_tiles(output_tile.dim_tiles().begin(),
                                 output_tile.dim_tiles().end());
  dim_tiles[0].offset = (dim_tiles[0].offset - 4).Canonicalize();
  OpTile negative_tile = output_tile.CloneWithNewDims(std::move(dim_tiles));
  EXPECT_THAT(PropagateTileToInput(*tiling_space, *root, negative_tile, 0),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("Negative output tile offset")));
}

INSTANTIATE_TEST_SUITE_P(
    Collectives, CollectivesRejectNegativeOffsetTest,
    ::testing::Values(CollectiveNegativeOffsetCase{"AllGather",
                                                   R"(
              HloModule m
              ENTRY e {
                p0 = f32[8] parameter(0)
                ROOT ag = f32[16] all-gather(p0), dimensions={0},
                    replica_groups={{0,1}}
              }
            )"},
                      CollectiveNegativeOffsetCase{"AllToAll",
                                                   R"(
              HloModule m
              ENTRY e {
                p0 = f32[16] parameter(0)
                ROOT a2a = f32[16] all-to-all(p0), dimensions={0},
                    replica_groups={{0,1}}
              }
            )"},
                      CollectiveNegativeOffsetCase{"ReduceScatter",
                                                   R"(
              HloModule m
              add {
                a = f32[] parameter(0)
                b = f32[] parameter(1)
                ROOT sum = f32[] add(a, b)
              }
              ENTRY e {
                p0 = f32[16] parameter(0)
                ROOT rs = f32[8] reduce-scatter(p0), dimensions={0},
                    replica_groups={{0,1}}, to_apply=add
              }
            )"}),
    [](const ::testing::TestParamInfo<CollectiveNegativeOffsetCase>& info) {
      return info.param.name;
    });

struct SplitMergeReshapeCase {
  std::string name;
  int64_t tile_width;
  int64_t split_row_length;
  absl::string_view expected_split;
  absl::string_view expected_merge;
};

class SplitMergeReshapeTest
    : public TilePropagationTest,
      public ::testing::WithParamInterface<SplitMergeReshapeCase> {};

TEST_P(SplitMergeReshapeTest,
       CanPropagateToOutputsThroughSplitAndMergeReshapes) {
  const SplitMergeReshapeCase& test_case = GetParam();
  const int64_t n = 32 * test_case.tile_width;
  const int64_t num_split_rows = n / test_case.split_row_length;
  HloInstruction* merge = ParseAndGetRoot(absl::Substitute(
      R"hlo(
        HloModule m
        ENTRY e {
          lhs = f32[128, 64] parameter(0)
          rhs = f32[64, $0] parameter(1)
          dot = f32[128, $0] dot(lhs, rhs),
            lhs_contracting_dims={1}, rhs_contracting_dims={0}
          split = f32[128, $1, $2] reshape(dot)
          ROOT merge = f32[128, $0] reshape(split)
        }
      )hlo",
      n, num_split_rows, test_case.split_row_length));
  const HloInstruction* split = merge->operand(0);
  const HloInstruction* dot = split->operand(0);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(dot),
                          &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({64, test_case.tile_width, 64}));

  ASSERT_OK_AND_ASSIGN(
      Tiles split_tiles,
      PropagateTileToOutput(*tiling_space, *split,
                            tiling_space->tiled_roots()[0], 0));
  ASSERT_EQ(split_tiles.size(), 1);
  EXPECT_THAT(split_tiles, MatchToString(test_case.expected_split));

  EXPECT_THAT(PropagateTileToOutput(*tiling_space, *merge, split_tiles[0], 0),
              IsOkAndHolds(MatchToString(test_case.expected_merge)));
}

INSTANTIATE_TEST_SUITE_P(
    SplitMergeReshapes, SplitMergeReshapeTest,
    ::testing::Values(SplitMergeReshapeCase{
                          /*name=*/"TileWidthDivisibleBySplitRow",
                          /*tile_width=*/64,
                          /*split_row_length=*/16,
                          /*expected_split=*/R"(
              0) (tid_0, tid_1, tid_2)
                -> offsets [tid_0 * 64, tid_1 * 4, 0]
                   sizes [64, 4, 16]
                   strides [1, 1, 1]
                   upper bounds [128, tid_1 * 4 + 4, 16]
            )",
                          /*expected_merge=*/R"(
              0) (tid_0, tid_1, tid_2)
                -> offsets [tid_0 * 64, tid_1 * 64]
                   sizes [64, 64]
                   strides [1, 1]
                   upper bounds [128, tid_1 * 64 + 64]
            )"},
                      SplitMergeReshapeCase{/*name=*/"TileWidthDividesSplitRow",
                                            /*tile_width=*/128,
                                            /*split_row_length=*/1024,
                                            /*expected_split=*/R"(
              0) (tid_0, tid_1, tid_2)
                -> offsets [tid_0 * 64, tid_1 / 8, (tid_1 mod 8) * 128]
                   sizes [64, 1, 128]
                   strides [1, 1, 1]
                   upper bounds [128, tid_1 / 8 + 1, (tid_1 mod 8) * 128 + 128]
            )",
                                            /*expected_merge=*/R"(
              0) (tid_0, tid_1, tid_2)
                -> offsets [tid_0 * 64, tid_1 * 128]
                   sizes [64, 128]
                   strides [1, 1]
                   upper bounds [128, tid_1 * 128 + 128]
            )"}),
    [](const ::testing::TestParamInfo<SplitMergeReshapeCase>& info) {
      return info.param.name;
    });

}  // namespace
}  // namespace xla
