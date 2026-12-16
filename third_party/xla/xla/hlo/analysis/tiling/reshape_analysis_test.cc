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

#include "xla/hlo/analysis/tiling/reshape_analysis.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/status/statusor.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/symbolic_map.h"
#include "xla/hlo/analysis/tiling/tile.h"
#include "xla/hlo/analysis/tiling/tiling_space.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

using ::testing::Eq;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::Pointwise;

struct ReshapeTestCase {
  std::string name;
  std::vector<int64_t> input_dims;
  std::vector<int64_t> output_dims;
  std::vector<MinimalReshape> expected;
};

class ReshapeAnalysisTest : public ::testing::TestWithParam<ReshapeTestCase> {};

TEST_P(ReshapeAnalysisTest, AnalyzesMinimalReshapes) {
  const auto& param = GetParam();
  Shape input_shape = ShapeUtil::MakeShape(F32, param.input_dims);
  Shape output_shape = ShapeUtil::MakeShape(F32, param.output_dims);
  auto result = GetMinimalReshapes(input_shape, output_shape);
  EXPECT_THAT(result, Pointwise(Eq(), param.expected)) << param.name;
}

INSTANTIATE_TEST_SUITE_P(
    ReshapeAnalysisTests, ReshapeAnalysisTest,
    ::testing::ValuesIn<ReshapeTestCase>({
        {"Identity",
         {10, 20},
         {10, 20},
         {{{0, 1}, {0, 1}, MinimalReshapeCategory::kIdentity},
          {{1, 1}, {1, 1}, MinimalReshapeCategory::kIdentity}}},
        {"IncreaseRank",
         {10},
         {1, 10, 1},
         {{{0, 1}, {0, 3}, MinimalReshapeCategory::kIncreaseRank}}},
        {"DecreaseRank",
         {1, 10, 1},
         {10},
         {{{0, 3}, {0, 1}, MinimalReshapeCategory::kDecreaseRank}}},
        {"IdentityAndDecreaseRank",
         {10, 1, 10, 1},
         {10, 10},
         {{{0, 1}, {0, 1}, MinimalReshapeCategory::kIdentity},
          {{1, 3}, {1, 1}, MinimalReshapeCategory::kDecreaseRank}}},
        {"ExpandShape",
         {12},
         {3, 4},
         {{{0, 1}, {0, 2}, MinimalReshapeCategory::kExpandShape}}},
        {"CollapseShape",
         {3, 4},
         {12},
         {{{0, 2}, {0, 1}, MinimalReshapeCategory::kCollapseShape}}},
        {"Permutation",
         {2, 5, 7},
         {7, 5, 2},
         {{{0, 3}, {0, 3}, MinimalReshapeCategory::kGeneric}}},
        {"Generic",
         {8, 16},
         {4, 32},
         {{{0, 2}, {0, 2}, MinimalReshapeCategory::kGeneric}}},
        {"CollapseShapeAndExpandShape",
         {2, 4, 8},
         {8, 4, 2},
         {{{0, 2}, {0, 1}, MinimalReshapeCategory::kCollapseShape},
          {{2, 1}, {1, 2}, MinimalReshapeCategory::kExpandShape}}},
        {"CollapseShapeAndDecreaseRank",
         {3, 5, 1, 7},
         {15, 7},
         {{{0, 2}, {0, 1}, MinimalReshapeCategory::kCollapseShape},
          {{2, 2}, {1, 1}, MinimalReshapeCategory::kDecreaseRank}}},
        {"CollapseShapeIncludeOne",
         {3, 1, 5},
         {15},
         {{{0, 3}, {0, 1}, MinimalReshapeCategory::kCollapseShape}}},
        {"ExpandShapeIncludeOne",
         {15},
         {3, 1, 5},
         {{{0, 1}, {0, 3}, MinimalReshapeCategory::kExpandShape}}},
        {"SplitsAtSizeOneDimensions",
         {1, 10},
         {1, 10},
         {{{0, 1}, {0, 1}, MinimalReshapeCategory::kIdentity},
          {{1, 1}, {1, 1}, MinimalReshapeCategory::kIdentity}}},
        {"ScalarToTensor",
         {},
         {1, 1},
         {{{0, 0}, {0, 2}, MinimalReshapeCategory::kIncreaseRank}}},
    }),
    [](const ::testing::TestParamInfo<ReshapeAnalysisTest::ParamType>& info) {
      return info.param.name;
    });

class CollapseReshapeConstraintTest : public HloHardwareIndependentTestBase {
 public:
  CollapseReshapeConstraintTest() {
    RegisterSymbolicExprStorage(&mlir_context_);
  }

  std::unique_ptr<TilingSpace> CreateTwoDimTilingSpace() {
    absl::StatusOr<std::unique_ptr<VerifiedHloModule>> module =
        ParseAndReturnVerifiedModule(R"(
      HloModule m
      ENTRY e {
        p0 = f32[8, 4] parameter(0)
        ROOT a0 = f32[8, 4] exponential(p0)
      }
    )");
    CHECK_OK(module);
    module_ = *std::move(module);
    auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
        module_->entry_computation()->root_instruction());
    absl::StatusOr<std::unique_ptr<TilingSpace>> tiling_space =
        TilingSpace::Create(*fusion_adaptor, &mlir_context_);
    CHECK_OK(tiling_space);
    return *std::move(tiling_space);
  }

  DimTile MakeDimTile(SymbolicExpr size, int64_t upper_bound,
                      int64_t stride = 1) {
    return DimTile{
        /*offset=*/CreateSymbolicConstant(0, &mlir_context_),
        /*size=*/size,
        /*stride=*/CreateSymbolicConstant(stride, &mlir_context_),
        /*upper_bound=*/CreateSymbolicConstant(upper_bound, &mlir_context_),
    };
  }

  mlir::MLIRContext mlir_context_;
  std::unique_ptr<VerifiedHloModule> module_;
};

TEST_F(CollapseReshapeConstraintTest, PositiveConstantInnerDimMatchesFullDim) {
  std::unique_ptr<TilingSpace> tiling_space = CreateTwoDimTilingSpace();
  // Tile size variable for dim 0 is var_id = num_dims + 0 = 2.
  SymbolicExpr ts0 = CreateSymbolicVariable(2, &mlir_context_);
  SymbolicExpr const4 = CreateSymbolicConstant(4, &mlir_context_);
  std::vector<DimTile> source_tiles = {MakeDimTile(ts0, 8),
                                       MakeDimTile(const4, 4)};

  AddCollapseReshapeConstraint(*tiling_space, /*source_dims=*/{8, 4},
                               source_tiles);

  EXPECT_THAT(tiling_space->constraints(), IsEmpty());
  EXPECT_TRUE(tiling_space->IsSatisfiedBy({1, 4}));
  EXPECT_TRUE(tiling_space->IsSatisfiedBy({2, 4}));
  EXPECT_TRUE(tiling_space->IsSatisfiedBy({8, 4}));
}

TEST_F(CollapseReshapeConstraintTest, PositiveConstantInnerDimIsPartial) {
  std::unique_ptr<TilingSpace> tiling_space = CreateTwoDimTilingSpace();
  SymbolicExpr ts0 = CreateSymbolicVariable(2, &mlir_context_);
  SymbolicExpr const2 = CreateSymbolicConstant(2, &mlir_context_);
  std::vector<DimTile> source_tiles = {MakeDimTile(ts0, 8),
                                       MakeDimTile(const2, 4)};

  AddCollapseReshapeConstraint(*tiling_space, /*source_dims=*/{8, 4},
                               source_tiles);

  EXPECT_THAT(tiling_space->constraints(), Not(IsEmpty()));
  EXPECT_TRUE(tiling_space->IsSatisfiedBy({1, 2}));
  EXPECT_FALSE(tiling_space->IsSatisfiedBy({2, 2}));
  EXPECT_FALSE(tiling_space->IsSatisfiedBy({8, 2}));
}

TEST_F(CollapseReshapeConstraintTest, PositiveConstantOuterDimIsPartial) {
  std::unique_ptr<TilingSpace> tiling_space = CreateTwoDimTilingSpace();
  SymbolicExpr const2 = CreateSymbolicConstant(2, &mlir_context_);
  // Tile size variable for dim 1 is var_id = num_dims + 1 = 3.
  SymbolicExpr ts1 = CreateSymbolicVariable(3, &mlir_context_);
  std::vector<DimTile> source_tiles = {MakeDimTile(const2, 8),
                                       MakeDimTile(ts1, 4)};

  AddCollapseReshapeConstraint(*tiling_space, /*source_dims=*/{8, 4},
                               source_tiles);

  EXPECT_THAT(tiling_space->constraints(), Not(IsEmpty()));
  EXPECT_TRUE(tiling_space->IsSatisfiedBy({2, 1}));
  EXPECT_FALSE(tiling_space->IsSatisfiedBy({2, 2}));
  EXPECT_TRUE(tiling_space->IsSatisfiedBy({2, 4}));
}

TEST_F(CollapseReshapeConstraintTest, SkipsWhenOuterDimHasNonUnitStride) {
  std::unique_ptr<TilingSpace> tiling_space = CreateTwoDimTilingSpace();
  SymbolicExpr ts0 = CreateSymbolicVariable(2, &mlir_context_);
  SymbolicExpr ts1 = CreateSymbolicVariable(3, &mlir_context_);
  std::vector<DimTile> source_tiles = {
      MakeDimTile(ts0, /*upper_bound=*/8, /*stride=*/2),
      MakeDimTile(ts1, /*upper_bound=*/4)};

  AddCollapseReshapeConstraint(*tiling_space, /*source_dims=*/{8, 4},
                               source_tiles);

  EXPECT_THAT(tiling_space->constraints(), IsEmpty());
}

class ExpandReshapeConstraintTest : public HloHardwareIndependentTestBase {
 public:
  ExpandReshapeConstraintTest() { RegisterSymbolicExprStorage(&mlir_context_); }

  std::unique_ptr<TilingSpace> CreateOneDimTilingSpace() {
    absl::StatusOr<std::unique_ptr<VerifiedHloModule>> module =
        ParseAndReturnVerifiedModule(R"(
      HloModule m
      ENTRY e {
        p0 = f32[12] parameter(0)
        ROOT a0 = f32[12] exponential(p0)
      }
    )");
    CHECK_OK(module);
    module_ = *std::move(module);
    auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
        module_->entry_computation()->root_instruction());
    absl::StatusOr<std::unique_ptr<TilingSpace>> tiling_space =
        TilingSpace::Create(*fusion_adaptor, &mlir_context_);
    CHECK_OK(tiling_space);
    return *std::move(tiling_space);
  }

  mlir::MLIRContext mlir_context_;
  std::unique_ptr<VerifiedHloModule> module_;
};

TEST_F(ExpandReshapeConstraintTest, SkipsWhenStrideIsNonUnit) {
  std::unique_ptr<TilingSpace> tiling_space = CreateOneDimTilingSpace();
  SymbolicExpr tid0 = CreateDimExpr(0, &mlir_context_);
  SymbolicExpr ts0 = CreateSymbolicVariable(1, &mlir_context_);
  DimTile source_dt{
      /*offset=*/tid0 * ts0,
      /*size=*/ts0,
      /*stride=*/CreateSymbolicConstant(2, &mlir_context_),
      /*upper_bound=*/CreateSymbolicConstant(12, &mlir_context_),
  };

  AddExpandReshapeConstraint(*tiling_space, /*source_dim_size=*/12, source_dt,
                             /*source_constraints=*/{},
                             /*target_dims=*/{3, 4});

  EXPECT_THAT(tiling_space->constraints(), IsEmpty());
}

TEST_F(ExpandReshapeConstraintTest, SkipsWhenOffsetIsNonCanonical) {
  std::unique_ptr<TilingSpace> tiling_space = CreateOneDimTilingSpace();
  SymbolicExpr tid0 = CreateDimExpr(0, &mlir_context_);
  SymbolicExpr ts0 = CreateSymbolicVariable(1, &mlir_context_);
  DimTile source_dt{
      /*offset=*/tid0 * ts0 + CreateSymbolicConstant(1, &mlir_context_),
      /*size=*/ts0,
      /*stride=*/CreateSymbolicConstant(1, &mlir_context_),
      /*upper_bound=*/CreateSymbolicConstant(12, &mlir_context_),
  };

  AddExpandReshapeConstraint(*tiling_space, /*source_dim_size=*/12, source_dt,
                             /*source_constraints=*/{},
                             /*target_dims=*/{3, 4});

  EXPECT_THAT(tiling_space->constraints(), IsEmpty());
}

TEST_F(ExpandReshapeConstraintTest, SkipsWhenSourceConstraintRestrictsDomain) {
  std::unique_ptr<TilingSpace> tiling_space = CreateOneDimTilingSpace();
  SymbolicExpr tid0 = CreateDimExpr(0, &mlir_context_);
  SymbolicExpr ts0 = CreateSymbolicVariable(1, &mlir_context_);
  DimTile source_dt{
      /*offset=*/tid0 * ts0,
      /*size=*/ts0,
      /*stride=*/CreateSymbolicConstant(1, &mlir_context_),
      /*upper_bound=*/CreateSymbolicConstant(12, &mlir_context_),
  };
  std::vector<std::pair<SymbolicExpr, Interval>> source_constraints = {
      {tid0 * ts0, Interval{0, 5}}};

  AddExpandReshapeConstraint(*tiling_space, /*source_dim_size=*/12, source_dt,
                             source_constraints, /*target_dims=*/{3, 4});

  EXPECT_THAT(tiling_space->constraints(), IsEmpty());
}

}  // namespace
}  // namespace xla
