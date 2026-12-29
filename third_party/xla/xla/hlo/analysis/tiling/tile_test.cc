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

#include "xla/hlo/analysis/tiling/tile.h"

#include <cstdint>
#include <memory>
#include <optional>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/hash/hash.h"
#include "absl/strings/str_cat.h"
#include "llvm/ADT/DenseMap.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/indexing_test_utils.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/symbolic_map.h"
#include "xla/hlo/analysis/tiling/tiling_space.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/hlo/utils/hlo_traversal.h"

namespace xla {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;

class TileTest : public HloHardwareIndependentTestBase {
 public:
  SymbolicExprContext symbolic_expr_context_;
};

std::unique_ptr<TilingSpace> GetFakeTilingSpace(int64_t num_dims,
                                                int64_t num_rt_vars) {
  auto tiling_space = std::make_unique<TilingSpace>();
  for (int64_t i = 0; i < num_dims; ++i) {
    tiling_space->AppendDimension(nullptr, i, 1,
                                  TilingSpace::DimensionSemantics::kParallel);
  }
  for (int64_t i = 0; i < num_rt_vars; ++i) {
    tiling_space->AppendRTVar(nullptr, i, nullptr, 1);
  }
  return tiling_space;
}

TEST_F(TileTest, StringFormat) {
  std::unique_ptr<TilingSpace> tiling_space =
      GetFakeTilingSpace(/*num_dims=*/2, /*num_rt_vars=*/1);

  SymbolicExpr tid0 = CreateDimExpr(0, &symbolic_expr_context_);
  SymbolicExpr tid1 = CreateDimExpr(1, &symbolic_expr_context_);
  SymbolicExpr ts0 = CreateSymbolExpr(0, &symbolic_expr_context_);
  SymbolicExpr ts1 = CreateSymbolExpr(1, &symbolic_expr_context_);
  SymbolicExpr rt = CreateSymbolExpr(2, &symbolic_expr_context_);
  auto c1 = CreateSymbolicConstant(1, &symbolic_expr_context_);
  auto c16 = CreateSymbolicConstant(16, &symbolic_expr_context_);
  auto c32 = CreateSymbolicConstant(32, &symbolic_expr_context_);

  OpTile tile{*tiling_space,
              {DimTile{tid0 * ts0, ts0, c1, c16},
               DimTile{rt + tid1 * ts1, ts1, c1, c32}}};

  EXPECT_THAT(tile.ToString(), MatchIndexingString(R"(
    (tid_0, tid_1){rt_0} ->
      offsets [tid_0 * ts_0, rt_0 + tid_1 * ts_1]
      sizes [ts_0, ts_1]
      strides [1, 1]
      upper bounds [16, 32]
  )"));
}

TEST_F(TileTest, DimTileToString) {
  auto c0 = CreateSymbolicConstant(0, &symbolic_expr_context_);
  auto c4 = CreateSymbolicConstant(4, &symbolic_expr_context_);
  auto c1 = CreateSymbolicConstant(1, &symbolic_expr_context_);
  auto c12 = CreateSymbolicConstant(12, &symbolic_expr_context_);

  DimTile dim_tile{c0, c4, c1, c12};
  EXPECT_EQ(dim_tile.ToString(),
            "offset [0], size [4], stride [1], upper bound [12]");
  EXPECT_EQ(absl::StrCat(dim_tile),
            "offset [0], size [4], stride [1], upper bound [12]");
}

TEST_F(TileTest, CloneWithNewTilingSpaceWorksCorrectly) {
  std::unique_ptr<TilingSpace> space1 =
      GetFakeTilingSpace(/*num_dims=*/1, /*num_rt_vars=*/0);
  std::unique_ptr<TilingSpace> space2 =
      GetFakeTilingSpace(/*num_dims=*/1, /*num_rt_vars=*/0);

  auto c0 = CreateSymbolicConstant(0, &symbolic_expr_context_);
  auto c8 = CreateSymbolicConstant(8, &symbolic_expr_context_);
  auto c1 = CreateSymbolicConstant(1, &symbolic_expr_context_);
  auto c16 = CreateSymbolicConstant(16, &symbolic_expr_context_);

  OpTile tile{*space1, {DimTile{c0, c8, c1, c16}}};
  tile.AddConstraint(CreateDimExpr(0, &symbolic_expr_context_),
                     Interval{0, 10});
  EXPECT_EQ(&tile.tiling_space(), space1.get());

  OpTile cloned_tile = tile.CloneWithNewTilingSpace(*space2);
  EXPECT_EQ(&cloned_tile.tiling_space(), space2.get());
  EXPECT_EQ(cloned_tile.dim_tiles(), tile.dim_tiles());
  EXPECT_EQ(cloned_tile.replica_ids(), tile.replica_ids());
  EXPECT_EQ(cloned_tile.constraints(), tile.constraints());
}

TEST_F(TileTest, ConstraintsAreUsedInEqualityAndHash) {
  std::unique_ptr<TilingSpace> space =
      GetFakeTilingSpace(/*num_dims=*/1, /*num_rt_vars=*/0);
  SymbolicExpr tid0 = CreateDimExpr(0, &symbolic_expr_context_);
  auto c0 = CreateSymbolicConstant(0, &symbolic_expr_context_);
  auto c8 = CreateSymbolicConstant(8, &symbolic_expr_context_);
  auto c1 = CreateSymbolicConstant(1, &symbolic_expr_context_);
  auto c16 = CreateSymbolicConstant(16, &symbolic_expr_context_);

  OpTile tile{*space, {DimTile{c0, c8, c1, c16}}};
  EXPECT_EQ(tile.num_constraints(), 0);
  EXPECT_TRUE(tile.constraints().empty());

  tile.AddConstraint(tid0, Interval{0, 10});
  EXPECT_EQ(tile.num_constraints(), 1);
  EXPECT_EQ(tile.constraints().size(), 1);
  EXPECT_EQ(tile.constraints()[0].first, tid0);
  EXPECT_EQ(tile.constraints()[0].second, (Interval{0, 10}));

  // Intersects existing constraint.
  tile.AddConstraint(tid0, Interval{5, 15});
  EXPECT_EQ(tile.num_constraints(), 1);
  EXPECT_EQ(tile.constraints()[0].second, (Interval{5, 10}));

  // CloneWithNewDims preserves constraints.
  OpTile cloned = tile.CloneWithNewDims({DimTile{c0, c8, c1, c16}});
  EXPECT_EQ(cloned.num_constraints(), 1);
  EXPECT_EQ(cloned.constraints()[0], tile.constraints()[0]);

  // Constraints are taken into account for equality and hash.
  OpTile unconstrained_tile{*space, {DimTile{c0, c8, c1, c16}}};
  EXPECT_NE(tile, unconstrained_tile);
  EXPECT_NE(absl::HashOf(tile), absl::HashOf(unconstrained_tile));

  OpTile same_constrained_tile{*space, {DimTile{c0, c8, c1, c16}}};
  same_constrained_tile.AddConstraint(tid0, Interval{5, 10});
  EXPECT_EQ(tile, same_constrained_tile);
  EXPECT_EQ(absl::HashOf(tile), absl::HashOf(same_constrained_tile));

  OpTile different_constrained_tile{*space, {DimTile{c0, c8, c1, c16}}};
  different_constrained_tile.AddConstraint(tid0, Interval{0, 5});
  EXPECT_NE(tile, different_constrained_tile);
  EXPECT_NE(absl::HashOf(tile), absl::HashOf(different_constrained_tile));
}

TEST_F(TileTest, ReplaceWithConstraints) {
  std::unique_ptr<TilingSpace> space =
      GetFakeTilingSpace(/*num_dims=*/1, /*num_rt_vars=*/0);
  SymbolicExpr tid0 = CreateDimExpr(0, &symbolic_expr_context_);
  SymbolicExpr ts0 = CreateSymbolExpr(0, &symbolic_expr_context_);
  auto c1 = CreateSymbolicConstant(1, &symbolic_expr_context_);
  auto c16 = CreateSymbolicConstant(16, &symbolic_expr_context_);
  auto c10 = CreateSymbolicConstant(10, &symbolic_expr_context_);

  OpTile tile{*space, {DimTile{tid0 * ts0, ts0, c1, c16}}};
  tile.AddConstraint(tid0 * ts0, Interval{0, 9});

  llvm::DenseMap<SymbolicExpr, SymbolicExpr> map;
  map[ts0] = c10;
  tile.Replace(map);

  EXPECT_EQ(tile.dim_tiles()[0].offset, tid0 * c10);
  EXPECT_EQ(tile.dim_tiles()[0].size, c10);
  ASSERT_EQ(tile.num_constraints(), 1);
  EXPECT_EQ(tile.constraints()[0].first, tid0 * c10);
  EXPECT_EQ(tile.constraints()[0].second, (Interval{0, 9}));
}

TEST_F(TileTest, DependsOnVariablesIncludesConstraints) {
  std::unique_ptr<TilingSpace> space =
      GetFakeTilingSpace(/*num_dims=*/2, /*num_rt_vars=*/1);
  SymbolicExpr tid0 = CreateDimExpr(0, &symbolic_expr_context_);
  SymbolicExpr tid1 = CreateDimExpr(1, &symbolic_expr_context_);
  SymbolicExpr ts0 = CreateSymbolExpr(0, &symbolic_expr_context_);
  SymbolicExpr ts1 = CreateSymbolExpr(1, &symbolic_expr_context_);
  SymbolicExpr rt0 = CreateSymbolExpr(2, &symbolic_expr_context_);
  auto c1 = CreateSymbolicConstant(1, &symbolic_expr_context_);
  auto c16 = CreateSymbolicConstant(16, &symbolic_expr_context_);

  OpTile tile{*space, {DimTile{tid0 * ts0, ts0, c1, c16}}};
  EXPECT_FALSE(tile.DependsOnVariables({}));
  EXPECT_TRUE(tile.DependsOnVariables({tid0.GetValue()}));
  EXPECT_TRUE(tile.DependsOnVariables({ts0.GetValue()}));
  EXPECT_FALSE(tile.DependsOnVariables({tid1.GetValue(), rt0.GetValue()}));
  EXPECT_TRUE(tile.DependsOnVariables({tid1.GetValue(), ts0.GetValue()}));

  tile.AddConstraint(tid1 + rt0, Interval{0, 10});
  EXPECT_TRUE(tile.DependsOnVariables({tid1.GetValue()}));
  EXPECT_TRUE(tile.DependsOnVariables({rt0.GetValue()}));
  EXPECT_FALSE(tile.DependsOnVariables({ts1.GetValue()}));
}

TEST_F(TileTest, ToStringWithMultipleConstraints) {
  std::unique_ptr<TilingSpace> space =
      GetFakeTilingSpace(/*num_dims=*/2, /*num_rt_vars=*/0);
  SymbolicExpr tid0 = CreateDimExpr(0, &symbolic_expr_context_);
  SymbolicExpr tid1 = CreateDimExpr(1, &symbolic_expr_context_);
  auto c0 = CreateSymbolicConstant(0, &symbolic_expr_context_);
  auto c8 = CreateSymbolicConstant(8, &symbolic_expr_context_);
  auto c1 = CreateSymbolicConstant(1, &symbolic_expr_context_);
  auto c16 = CreateSymbolicConstant(16, &symbolic_expr_context_);

  OpTile tile{*space, {DimTile{c0, c8, c1, c16}}};
  tile.AddConstraint(tid0, Interval{0, 5});
  tile.AddConstraint(tid1, Interval{0, 10});

  EXPECT_EQ(tile.ToString(/*print_variables=*/false),
            " offsets [0] sizes [8] strides [1] upper bounds [16] "
            "constraints {tid_0 in [0, 5]\ntid_1 in [0, 10]}");
}

TEST_F(TileTest, ConvertTileExprToTileSizeExpr) {
  std::unique_ptr<TilingSpace> space =
      GetFakeTilingSpace(/*num_dims=*/2, /*num_rt_vars=*/1);
  SymbolicExpr tid0 = CreateDimExpr(0, &symbolic_expr_context_);
  SymbolicExpr ts0 = CreateSymbolExpr(0, &symbolic_expr_context_);
  SymbolicExpr ts1 = CreateSymbolExpr(1, &symbolic_expr_context_);
  SymbolicExpr rt0 = CreateSymbolExpr(2, &symbolic_expr_context_);
  SymbolicExpr v0 = CreateSymbolicVariable(0, &symbolic_expr_context_);
  SymbolicExpr v1 = CreateSymbolicVariable(1, &symbolic_expr_context_);
  SymbolicExpr c16 = CreateSymbolicConstant(16, &symbolic_expr_context_);

  EXPECT_EQ(ConvertTileExprToTileSizeExpr(ts0, *space), v0);
  EXPECT_EQ(ConvertTileExprToTileSizeExpr(ts0 * 2 + ts1, *space), v0 * 2 + v1);
  EXPECT_EQ(ConvertTileExprToTileSizeExpr(c16, *space), c16);
  EXPECT_EQ(ConvertTileExprToTileSizeExpr(tid0 * 0 + ts1, *space), v1);

  EXPECT_EQ(ConvertTileExprToTileSizeExpr(SymbolicExpr{}, *space),
            std::nullopt);
  EXPECT_EQ(ConvertTileExprToTileSizeExpr(tid0, *space), std::nullopt);
  EXPECT_EQ(ConvertTileExprToTileSizeExpr(tid0 * ts0, *space), std::nullopt);
  EXPECT_EQ(ConvertTileExprToTileSizeExpr(rt0, *space), std::nullopt);
  EXPECT_EQ(ConvertTileExprToTileSizeExpr(ts0 + rt0, *space), std::nullopt);
}

TEST_F(TileTest, SimplifyCanonicalizesStrideForSizeOne) {
  std::unique_ptr<TilingSpace> space =
      GetFakeTilingSpace(/*num_dims=*/1, /*num_rt_vars=*/0);
  SymbolicExpr tid0 = CreateDimExpr(0, &symbolic_expr_context_);
  SymbolicExpr ts0 = CreateSymbolExpr(0, &symbolic_expr_context_);
  SymbolicExpr c0 = CreateSymbolicConstant(0, &symbolic_expr_context_);
  SymbolicExpr c1 = CreateSymbolicConstant(1, &symbolic_expr_context_);
  SymbolicExpr c2 = CreateSymbolicConstant(2, &symbolic_expr_context_);
  SymbolicExpr c4 = CreateSymbolicConstant(4, &symbolic_expr_context_);
  SymbolicExpr c16 = CreateSymbolicConstant(16, &symbolic_expr_context_);

  // DimTile::Simplify normalizes positive stride > 1 to 1 when size == 1.
  DimTile dim_tile{tid0 * c2, c1, c4, c16};
  dim_tile.Simplify(*space);
  EXPECT_EQ(dim_tile.offset, tid0 * c2);
  EXPECT_EQ(dim_tile.size, c1);
  EXPECT_EQ(dim_tile.stride, c1);
  EXPECT_EQ(dim_tile.upper_bound, c16);

  // Tile::Simplify normalizes both positive constant and symbolic strides to 1
  // when size == 1, and preserves stride when size > 1 or size is symbolic.
  OpTile tile{*space,
              {
                  DimTile{c0, c1, c4, c16},
                  DimTile{c0, c1, ts0, c16},
                  DimTile{c0, c2, c4, c16},
                  DimTile{c0, ts0, c4, c16},
              }};
  tile.Simplify();
  EXPECT_EQ(tile.dim_tiles()[0].stride, c1);
  EXPECT_EQ(tile.dim_tiles()[1].stride, c1);
  EXPECT_EQ(tile.dim_tiles()[2].stride, c4);
  EXPECT_EQ(tile.dim_tiles()[3].stride, c4);
}

TEST_F(TileTest, SimplifyCanonicalizesStrideForSizeOneWhenDomainIsEmpty) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
    HloModule m
    ENTRY e {
      p0 = f32[16] parameter(0)
      ROOT neg = f32[16] negate(p0)
    }
  )"));
  HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  // Concrete tiling space: tid_0 is in [0, 3].
  ASSERT_OK(space->AssignTileSizes({4}));

  SymbolicExpr tid0 = CreateDimExpr(0, &symbolic_expr_context_);
  SymbolicExpr c1 = CreateSymbolicConstant(1, &symbolic_expr_context_);
  SymbolicExpr c2 = CreateSymbolicConstant(2, &symbolic_expr_context_);
  SymbolicExpr c4 = CreateSymbolicConstant(4, &symbolic_expr_context_);
  SymbolicExpr c16 = CreateSymbolicConstant(16, &symbolic_expr_context_);

  // Constraint `tid_0 in [10, 20]` is infeasible with `tid_0 in [0, 3]`, so
  // `SimplifyExpressions` returns `is_known_empty == true` and leaves
  // expressions unsimplified. Stride must still be canonicalized to 1 for
  // size-1 tiles.
  OpTile tile{*space, {DimTile{tid0 * c2, c1, c4, c16}}};
  tile.AddConstraint(tid0, Interval{10, 20});
  ASSERT_TRUE(space->SimplifyExpressions({tid0 * c2}, tile.constraints())
                  .is_known_empty);

  tile.Simplify();
  EXPECT_EQ(tile.dim_tiles()[0].offset, tid0 * c2);
  EXPECT_EQ(tile.dim_tiles()[0].size, c1);
  EXPECT_EQ(tile.dim_tiles()[0].stride, c1);
  EXPECT_EQ(tile.dim_tiles()[0].upper_bound, c16);
}

TEST_F(TileTest, WindowDimIdsDerivedFromTilingSpace) {
  std::unique_ptr<TilingSpace> space =
      GetFakeTilingSpace(/*num_dims=*/2, /*num_rt_vars=*/0);
  space->AppendDimension(nullptr, /*dim_position=*/2, /*dim_size=*/3,
                         TilingSpace::DimensionSemantics::kWindowIndex);

  SymbolicExpr tid1 = CreateDimExpr(1, &symbolic_expr_context_);
  SymbolicExpr tid2 = CreateDimExpr(2, &symbolic_expr_context_);
  SymbolicExpr ts1 = CreateSymbolExpr(1, &symbolic_expr_context_);
  SymbolicExpr c1 = CreateSymbolicConstant(1, &symbolic_expr_context_);
  SymbolicExpr c4 = CreateSymbolicConstant(4, &symbolic_expr_context_);
  SymbolicExpr c16 = CreateSymbolicConstant(16, &symbolic_expr_context_);

  // Flat variable IDs: tid_0=0, tid_1=1, tid_2=2 (window).
  constexpr VariableID kWindowDimId = 2;

  DimTile spatial_0{tid2, c4, c1, c16};
  DimTile spatial_1{tid1 * ts1, ts1, c1, c16};
  EXPECT_TRUE(spatial_0.DependsOnVariable(kWindowDimId));
  EXPECT_FALSE(spatial_1.DependsOnVariable(kWindowDimId));

  OpTile multi_tile{*space, {spatial_0, spatial_1}};
  EXPECT_TRUE(multi_tile.HasWindowDims());
  EXPECT_THAT(multi_tile.GetWindowDimIds(), ElementsAre(kWindowDimId));

  OpTile single_tile = multi_tile.CloneWithNewDims({spatial_1});
  EXPECT_FALSE(single_tile.HasWindowDims());
  EXPECT_THAT(single_tile.GetWindowDimIds(), IsEmpty());
}

TEST_F(TileTest, IndexTensorRTVarIdsDerivedFromTilingSpace) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    ENTRY e {
      ROOT indices = s32[16,1] parameter(0)
    }
  )hlo"));
  const HloInstruction* indices =
      module->entry_computation()->root_instruction();

  // rt_0 is a non-index RTVar; rt_1 and rt_2 are index-tensor RTVars.
  std::unique_ptr<TilingSpace> space =
      GetFakeTilingSpace(/*num_dims=*/2, /*num_rt_vars=*/1);
  space->AppendRTVar(
      nullptr, /*operand_id=*/1, indices, /*upper_bound=*/10,
      TilingSpace::RTVarInfo::IndexVectorSlice{/*dim=*/1, /*index=*/0});
  space->AppendRTVar(
      nullptr, /*operand_id=*/2, indices, /*upper_bound=*/10,
      TilingSpace::RTVarInfo::IndexVectorSlice{/*dim=*/1, /*index=*/0});

  SymbolicExpr tid1 = CreateDimExpr(1, &symbolic_expr_context_);
  SymbolicExpr ts1 = CreateSymbolExpr(1, &symbolic_expr_context_);
  SymbolicExpr rt0 = CreateSymbolExpr(2, &symbolic_expr_context_);
  SymbolicExpr rt1 = CreateSymbolExpr(3, &symbolic_expr_context_);
  SymbolicExpr rt2 = CreateSymbolExpr(4, &symbolic_expr_context_);
  SymbolicExpr c1 = CreateSymbolicConstant(1, &symbolic_expr_context_);
  SymbolicExpr c4 = CreateSymbolicConstant(4, &symbolic_expr_context_);
  SymbolicExpr c16 = CreateSymbolicConstant(16, &symbolic_expr_context_);

  DimTile spatial_0{rt0 + rt2, c4, c1, c16};
  DimTile spatial_1{rt1 + tid1 * ts1, ts1, c1, c16};
  DimTile non_index_only{rt0, c4, c1, c16};
  EXPECT_TRUE(spatial_0.DependsOnVariable(rt2.GetValue()));
  EXPECT_FALSE(non_index_only.DependsOnVariable(rt1.GetValue()));

  // Reference rt_2 before rt_1 (and repeat rt_1) to verify rt_vars_ ordering,
  // deduplication, and exclusion of non-index rt_0.
  OpTile multi_tile{*space, {spatial_0, spatial_1, spatial_1}};
  EXPECT_TRUE(multi_tile.HasIndexTensorRTVars());
  EXPECT_THAT(multi_tile.GetIndexTensorRTVarIds(),
              ElementsAre(rt1.GetValue(), rt2.GetValue()));

  OpTile single_tile = multi_tile.CloneWithNewDims({non_index_only});
  EXPECT_FALSE(single_tile.HasIndexTensorRTVars());
  EXPECT_THAT(single_tile.GetIndexTensorRTVarIds(), IsEmpty());

  // Index-tensor RTVars only in replica_ids_ or constraints_ are ignored.
  OpTile non_dim_only{*space, /*dim_tiles=*/{non_index_only},
                      /*replica_ids=*/{spatial_0}};
  non_dim_only.AddConstraint(rt1, Interval{0, 10});
  EXPECT_FALSE(non_dim_only.HasIndexTensorRTVars());
  EXPECT_THAT(non_dim_only.GetIndexTensorRTVarIds(), IsEmpty());
}
}  // namespace
}  // namespace xla
