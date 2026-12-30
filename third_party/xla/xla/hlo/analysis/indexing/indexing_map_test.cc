/* Copyright 2023 The OpenXLA Authors.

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

#include "xla/hlo/analysis/indexing/indexing_map.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/hash/hash_testing.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallVector.h"
#include "xla/hlo/analysis/indexing/indexing_map_serialization.h"
#include "xla/hlo/analysis/indexing/indexing_test_utils.h"
#include "xla/hlo/analysis/indexing/symbolic_expr.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/indexing/symbolic_map.h"
#include "xla/hlo/analysis/indexing/symbolic_map_serialization.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"

namespace xla {
namespace {

using ::testing::AnyOf;
using ::testing::ElementsAre;

class IndexingMapTest : public HloHardwareIndependentTestBase {
 public:
  IndexingMap Parse(absl::string_view indexing_map_str) {
    auto indexing_map =
        ParseIndexingMap(indexing_map_str, &symbolic_expr_context_);
    EXPECT_TRUE(indexing_map.has_value());
    return *indexing_map;
  }

  SymbolicExprContext symbolic_expr_context_;
};

std::vector<bool> ConvertToSTL(const llvm::SmallBitVector& bit_vector) {
  std::vector<bool> result;
  result.reserve(bit_vector.size());
  for (int i = 0; i < bit_vector.size(); ++i) {
    result.push_back(bit_vector[i]);
  }
  return result;
}

TEST_F(IndexingMapTest, VariableKind) {
  EXPECT_EQ(ToVariableType("default"), VariableKind::kDefault);
  EXPECT_EQ(ToVariableType("th_x"), VariableKind::kThreadX);
  EXPECT_EQ(ToVariableType("th_y"), VariableKind::kThreadY);
  EXPECT_EQ(ToVariableType("th_z"), VariableKind::kThreadZ);
  EXPECT_EQ(ToVariableType("bl_x"), VariableKind::kBlockX);
  EXPECT_EQ(ToVariableType("bl_y"), VariableKind::kBlockY);
  EXPECT_EQ(ToVariableType("bl_z"), VariableKind::kBlockZ);
  EXPECT_EQ(ToVariableType("warp"), VariableKind::kWarp);
  EXPECT_EQ(ToVariableType("th_w"), VariableKind::kWarpThread);

  EXPECT_EQ(ToVariableName(VariableKind::kDefault), "default");
  EXPECT_EQ(ToVariableName(VariableKind::kThreadX), "th_x");
  EXPECT_EQ(ToVariableName(VariableKind::kThreadY), "th_y");
  EXPECT_EQ(ToVariableName(VariableKind::kThreadZ), "th_z");
  EXPECT_EQ(ToVariableName(VariableKind::kBlockX), "bl_x");
  EXPECT_EQ(ToVariableName(VariableKind::kBlockY), "bl_y");
  EXPECT_EQ(ToVariableName(VariableKind::kBlockZ), "bl_z");
  EXPECT_EQ(ToVariableName(VariableKind::kWarp), "warp");
  EXPECT_EQ(ToVariableName(VariableKind::kWarpThread), "th_w");
}

TEST_F(IndexingMapTest, ContextAccessors) {
  IndexingMap undefined = IndexingMap::GetUndefined();
  EXPECT_EQ(undefined.GetSymbolicExprContext(), nullptr);

  IndexingMap map = Parse("(d0) -> (d0), domain: d0 in [0, 3]");
  EXPECT_EQ(map.GetSymbolicExprContext(), &symbolic_expr_context_);
}

TEST_F(IndexingMapTest, VerifyDimensions) {
  auto indexing_map = IndexingMap::FromTensorSizes(
      ParseSymbolicMap("(d0) -> (d0)", &symbolic_expr_context_),
      /*dim_upper_bounds=*/{10, 10}, /*symbol_upper_bounds=*/{});

  std::stringstream ss;
  EXPECT_FALSE(indexing_map.Verify(ss));
  EXPECT_EQ(ss.str(),
            "number of dim vars (2) must match the number of dimensions in the "
            "symbolic map (1)");
}

TEST_F(IndexingMapTest, VerifySymbols) {
  auto indexing_map = IndexingMap::FromTensorSizes(
      ParseSymbolicMap("(d0) -> (d0)", &symbolic_expr_context_),
      /*dim_upper_bounds=*/{10}, /*symbol_upper_bounds=*/{10});

  std::stringstream ss;
  EXPECT_FALSE(indexing_map.Verify(ss));
  EXPECT_EQ(ss.str(),
            "number of range (1) + runtime (0) variables must match the number "
            "of symbols in the symbolic map (0)");
}

TEST_F(IndexingMapTest, RTVar) {
  IndexingMap indexing_map(
      ParseSymbolicMap(
          "(d0, d1)[range, rt0, rt1] -> (d1, d0, range + rt0, rt1)",
          &symbolic_expr_context_),
      {IndexingMap::Variable{0, 99, "d0"}, IndexingMap::Variable{0, 43, "d1"}},
      {IndexingMap::Variable{-99, 99, "range"}},
      {IndexingMap::Variable{Interval{0, 2}},
       IndexingMap::Variable({Interval{0, 7}})});
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
                (d0, d1)[range]{rt0, rt1} -> (d1, d0, range + rt0, rt1),
                domain:
                d0 in [0, 99],
                d1 in [0, 43],
                range in [-99, 99],
                rt0 in [0, 2],
                rt1 in [0, 7]
              )"));
}

TEST_F(IndexingMapTest, EvaluateIgnoresDomainRanges) {
  IndexingMap indexing_map = Parse(R"(
    (d0, d1)[s0, s1] -> (d1, d0, s1, s0),
    domain:
      d0 in [0, 3],
      d1 in [0, 3],
      s0 in [0, 1],
      s1 in [0, 1]
  )");

  auto results = indexing_map.Evaluate(
      CreateSymbolicConstantExprs({1, 2}, &symbolic_expr_context_),
      CreateSymbolicConstantExprs({3, 4}, &symbolic_expr_context_));

  EXPECT_THAT(results, ElementsAre(2, 1, 4, 3));
}

TEST_F(IndexingMapTest, ConstraintsSatisfied) {
  IndexingMap indexing_map = Parse(R"(
     (d0, d1)[s0, s1] -> (d1, d0, s1, s0),
     domain:
     d0 in [0, 3],
     d1 in [0, 3],
     s0 in [0, 1],
     s1 in [0, 1]
  )");

  auto feasible = indexing_map.ConstraintsSatisfied(
      CreateSymbolicConstantExprs({1, 2}, &symbolic_expr_context_),
      CreateSymbolicConstantExprs({3, 4}, &symbolic_expr_context_));
  EXPECT_TRUE(feasible);

  indexing_map.AddConstraint(
      ParseSymbolicExpr("s0 mod 4", &symbolic_expr_context_, /*num_dims=*/2),
      Interval{0, 0});

  auto infeasible = indexing_map.ConstraintsSatisfied(
      CreateSymbolicConstantExprs({1, 2}, &symbolic_expr_context_),
      CreateSymbolicConstantExprs({5, 4}, &symbolic_expr_context_));
  EXPECT_FALSE(infeasible);
}

TEST_F(IndexingMapTest, Composition_Permutation) {
  IndexingMap producer = Parse(R"(
     (d0, d1)[s0, s1] -> (d1, d0, s1, s0),
     domain:
     d0 in [0, 3],
     d1 in [0, 3],
     s0 in [0, 1],
     s1 in [0, 1]
  )");
  IndexingMap consumer = Parse(R"(
     (d0)[s0] -> (d0, s0),
     domain:
     d0 in [0, 3],
     s0 in [0, 3]
  )");
  auto composed = ComposeIndexingMaps(consumer, producer);
  EXPECT_THAT(composed, MatchIndexingMap(R"(
                          (d0)[s0, s1, s2] -> (s2, d0, s1, s0),
                          domain:
                          d0 in [0, 3],
                          s0 in [0, 1],
                          s1 in [0, 1],
                          s2 in [0, 3]
                        )"));
}

TEST_F(IndexingMapTest, Composition_RestrictedInterval) {
  IndexingMap producer = Parse(R"(
     (d0, d1)[s0, s1] -> (d1, d0, s1, s0),
     domain:
     d0 in [0, 4],
     d1 in [0, 5],
     s0 in [0, 6],
     s1 in [0, 1]
  )");

  IndexingMap consumer = Parse(R"(
     (d0)[s0] -> (d0, s0),
     domain:
     d0 in [0, 9],
     s0 in [0, 7]
  )");

  auto composed = ComposeIndexingMaps(consumer, producer);
  EXPECT_THAT(composed, MatchIndexingMap(R"(
                          (d0)[s0, s1, s2] -> (s2, d0, s1, s0),
                          domain:
                          d0 in [0, 4],
                          s0 in [0, 6],
                          s1 in [0, 1],
                          s2 in [0, 5]
                        )"));
}

TEST_F(IndexingMapTest, Composition_ProducerAndConsumerHaveConstraints) {
  IndexingMap producer = Parse(R"(
     (d0, d1)[s0, s1] -> (d1, d0, s1, s0),
     domain:
     d0 in [0, 49],
     d1 in [0, 59],
     s0 in [0, 69],
     s1 in [0, 19],
     d0 mod 8 in [0, 0],
     s0 mod 3 in [1, 1]
  )");

  IndexingMap consumer = Parse(R"(
     (d0)[s0] -> (d0, s0),
     domain:
     d0 in [0, 9],
     s0 in [0, 7],
     d0 + s0 in [0, 20],
     s0 mod 4 in [0, 0]
  )");

  auto composed = ComposeIndexingMaps(consumer, producer);
  EXPECT_THAT(composed, MatchIndexingMap(R"(
                          (d0)[s0, s1, s2] -> (s2, d0, s1, s0),
                          domain:
                          d0 in [0, 9],
                          s0 in [0, 69],
                          s1 in [0, 19],
                          s2 in [0, 7],
                          d0 + s2 in [0, 20],
                          d0 mod 8 in [0, 0],
                          s0 mod 3 in [1, 1],
                          s2 mod 4 in [0, 0]
                        )"));
  EXPECT_TRUE(composed.Simplify());
  EXPECT_THAT(composed, MatchIndexingMap(R"(
                          (d0)[s0, s1, s2] -> (s2, d0, s1, s0),
                          domain:
                          d0 in [0, 8],
                          s0 in [1, 67],
                          s1 in [0, 19],
                          s2 in [0, 4],
                          d0 mod 8 in [0, 0],
                          s0 mod 3 in [1, 1],
                          s2 mod 4 in [0, 0]
                        )"));
}

TEST_F(IndexingMapTest, Composition_RTVar) {
  std::vector<IndexingMap::Variable> rt_vars{
      IndexingMap::Variable{Interval{0, 0}},
      IndexingMap::Variable({Interval{0, 1}}),
      IndexingMap::Variable({Interval{0, 226}})};

  IndexingMap producer(
      ParseSymbolicMap(
          "(d0, d1, d2)[rt0, rt1, rt2] -> (d0 + rt0, d1 + rt1, d2 + rt2)",
          &symbolic_expr_context_),
      {IndexingMap::Variable{{0, 0}}, IndexingMap::Variable{{0, 1}},
       IndexingMap::Variable{{0, 226}}},
      {}, std::move(rt_vars));

  IndexingMap consumer(
      ParseSymbolicMap("(d0, d1)[s] -> (0, d1, s)", &symbolic_expr_context_),
      {IndexingMap::Variable{0, 0}, IndexingMap::Variable{0, 1}},
      {IndexingMap::Variable{0, 31, "s"}}, {});

  auto composed = ComposeIndexingMaps(consumer, producer);
  EXPECT_THAT(ToString(composed), MatchIndexingString(R"(
    (d0, d1)[s]{rt0, rt1, rt2} -> (rt0, d1 + rt1, s + rt2),
    domain:
    d0 in [0, 0],
    d1 in [0, 1],
    s in [0, 31],
    rt0 in [0, 0],
    rt1 in [0, 1],
    rt2 in [0, 226]
  )"));
}

TEST_F(IndexingMapTest, Composition_OnlyRTVars) {
  IndexingMap producer(
      ParseSymbolicMap("(d0, d1)[s0, s1] -> (d0 + s0, d1 + 4 * s1)",
                       &symbolic_expr_context_),
      {IndexingMap::Variable{0, 24}, IndexingMap::Variable{0, 15}}, {},
      {IndexingMap::Variable{Interval{0, 2}, "ps_0"},
       IndexingMap::Variable{Interval{0, 1}, "ps_1"}});

  std::vector<IndexingMap::Variable> consumer_rt_vars;
  IndexingMap consumer(
      ParseSymbolicMap("(d0, d1)[s0, s1] -> (d0 + 2 * s0, d1 + 3 * s1)",
                       &symbolic_expr_context_),
      {IndexingMap::Variable{0, 24}, IndexingMap::Variable{0, 15}}, {},
      {IndexingMap::Variable{Interval{0, 25}, "cs_0"},
       IndexingMap::Variable{Interval{0, 16}, "cs_1"}});

  auto composed = ComposeIndexingMaps(consumer, producer);
  EXPECT_THAT(ToString(composed), MatchIndexingString(R"(
    (d0, d1){ps_0, ps_1, cs_0, cs_1} ->
      (d0 + cs_0 * 2 + ps_0, d1 + cs_1 * 3 + ps_1 * 4),
    domain:
    d0 in [0, 24],
    d1 in [0, 15],
    ps_0 in [0, 2],
    ps_1 in [0, 1],
    cs_0 in [0, 25],
    cs_1 in [0, 16],
    d0 + cs_0 * 2 in [0, 24],
    d1 + cs_1 * 3 in [0, 15]
  )"));
}

TEST_F(IndexingMapTest, ComposeIndexingMapsComputationPartitionerTestCrash) {
  // This is a simplification of a test case taken from ComputationPartitioner
  // that used to crash when calling ComposeIndexingMaps.
  auto indexing_map_identity_7_variables = Parse(R"(
    (d0, d1, d2, d3, d4, d5, d6)->(d0, d1, d2, d3, d4, d5, d6),
        domain : d0 in[0, 3],
                d1 in[0, 3],
                d2 in[0, 3],
                d3 in[0, 3],
                d4 in[0, 3],
                d5 in[0, 3],
                d6 in[0, 3]
  )");
  auto composed = ComposeIndexingMaps(indexing_map_identity_7_variables,
                                      indexing_map_identity_7_variables);
  EXPECT_EQ(composed, indexing_map_identity_7_variables);
}

TEST_F(IndexingMapTest, KnownEmpty_CreatingIndexingMapWithInfeasibleRange) {
  auto indexing_map = Parse(R"(
    (d0) -> (d0),
    domain:
    d0 in [10, 0]
  )");
  EXPECT_THAT(indexing_map, MatchIndexingMap("KNOWN EMPTY"));
}

TEST_F(IndexingMapTest, KnownEmpty_AddingConstraintOutOfRange) {
  auto indexing_map = Parse(R"(
    (d0) -> (d0),
    domain:
    d0 in [0, 49],
    0 in [10, 15]
  )");
  // Addition of this constraint makes the domain empty.
  EXPECT_THAT(indexing_map, MatchIndexingMap("KNOWN EMPTY"));
}

TEST_F(IndexingMapTest, KnownEmpty_Composition) {
  auto indexing_map = Parse("(d0) -> (d0), domain: d0 in [0, 49]");
  auto known_empty = Parse("(d0) -> (d0), domain: d0 in [0, -1]");
  EXPECT_THAT(known_empty, MatchIndexingMap("KNOWN EMPTY"));
  EXPECT_THAT(indexing_map * known_empty, MatchIndexingMap("KNOWN EMPTY"));
  EXPECT_THAT(known_empty * indexing_map, MatchIndexingMap("KNOWN EMPTY"));
  EXPECT_EQ((indexing_map * known_empty).GetSymbolicMap().GetNumResults(), 1);
  EXPECT_EQ((known_empty * indexing_map).GetSymbolicMap().GetNumResults(), 1);
}

TEST_F(IndexingMapTest,
       KnownEmpty_AddingConstraintOutOfRangeAfterSimplification) {
  auto indexing_map = Parse(R"(
    (d0, d1)[s0, s1] -> (d1, d0, s1),
    domain:
    d0 in [0, 49],
    d1 in [0, 59],
    s0 in [0, 69],
    s1 in [0, 19],
    s1 / 20 in [2, 2]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(indexing_map, MatchIndexingMap("KNOWN EMPTY"));
}

TEST_F(IndexingMapTest, MapVectorConstructorUnsatisfiableConstraints) {
  llvm::MapVector<SymbolicExpr, Interval> constraints;
  // Add unsatisfiable constraint.
  constraints.insert(
      {CreateSymbolicConstant(-1, &symbolic_expr_context_), Interval{0, 1}});
  IndexingMap indexing_map(
      ParseSymbolicMap("(d0) -> (d0)", &symbolic_expr_context_),
      /*dimensions=*/{IndexingMap::Variable{0, 0}},
      /*range_vars=*/{}, /*rt_vars=*/{}, constraints);
  EXPECT_THAT(indexing_map, MatchIndexingMap("KNOWN EMPTY"));
}

TEST_F(IndexingMapTest, MapVectorConstructorOneOfConstraintsIsUnsatisfiable) {
  llvm::MapVector<SymbolicExpr, Interval> constraints;
  constraints.insert(
      {CreateSymbolicConstant(-1, &symbolic_expr_context_), Interval{0, 1}});
  constraints.insert(
      {CreateDimExpr(0, &symbolic_expr_context_), Interval{0, 5}});
  IndexingMap indexing_map(
      ParseSymbolicMap("(d0) -> (d0)", &symbolic_expr_context_),
      /*dimensions=*/{IndexingMap::Variable{0, 10}},
      /*range_vars=*/{}, /*rt_vars=*/{}, constraints);
  EXPECT_THAT(indexing_map, MatchIndexingMap("KNOWN EMPTY"));
  EXPECT_TRUE(indexing_map.GetSymbolicConstraints().empty());
}

TEST_F(IndexingMapTest, MapVectorConstructorConstraintAffectsSimplification) {
  llvm::MapVector<SymbolicExpr, Interval> constraints;
  constraints.insert(
      {CreateDimExpr(0, &symbolic_expr_context_), Interval{0, 7}});
  IndexingMap indexing_map(
      ParseSymbolicMap("(d0) -> (d0 mod 16)", &symbolic_expr_context_),
      /*dimensions=*/{IndexingMap::Variable{0, 31}},
      /*range_vars=*/{}, /*rt_vars=*/{}, constraints);
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(indexing_map, MatchIndexingMap(R"(
                              (d0) -> (d0),
                              domain:
                              d0 in [0, 7]
                            )"));
}

TEST_F(IndexingMapTest, RemoveUnusedVars_ConstraintUsesDim) {
  // This constraint cannot be removed, because it contains a dimension.
  auto indexing_map = Parse(R"(
    (d0, d1)[s0, s1] -> (d1, s0, s1),
    domain:
    d0 in [0, 49],
    d1 in [0, 59],
    s0 in [0, 69],
    s1 in [0, 19],
    d0 + s0 in [1, 100],
    s0 mod 3 in [0, 0]
  )");
  indexing_map.RemoveUnusedVars();
  EXPECT_THAT(indexing_map, MatchIndexingMap(R"(
                          (d0, d1)[s0, s1] -> (d1, s0, s1),
                          domain:
                          d0 in [0, 49],
                          d1 in [0, 59],
                          s0 in [0, 69],
                          s1 in [0, 19],
                          d0 + s0 in [1, 100],
                          s0 mod 3 in [0, 0]
                        )"));
}

TEST_F(IndexingMapTest, RemoveUnusedVars_ConstraintUsesOnlyUnusedDim) {
  // This constraint can be removed, because it contains only the unused dim.
  auto indexing_map = Parse(R"(
    (d0, d1)[s0, s1] -> (s0, d1, s1),
    domain:
    d0 in [0, 49],
    d1 in [0, 59],
    s0 in [0, 69],
    s1 in [0, 19],
    d0 mod 3 in [0, 0]
  )");
  indexing_map.RemoveUnusedVars();
  EXPECT_THAT(indexing_map, MatchIndexingMap(R"(
                          (d0)[s0, s1] -> (s0, d0, s1),
                          domain:
                          d0 in [0, 59],
                          s0 in [0, 69],
                          s1 in [0, 19]
                        )"));
}

TEST_F(IndexingMapTest, RemoveUnusedSymbols_ConstraintUsesOnlyUnusedSym) {
  // This constraint can be removed, because it contains only the unused symbol.
  auto indexing_map = Parse(R"(
    (d0, d1)[s0, s1] -> (d0, d1, s1),
    domain:
    d0 in [0, 49],
    d1 in [0, 59],
    s0 in [0, 69],
    s1 in [0, 19],
    s0 mod 3 in [0, 0]
  )");
  indexing_map.RemoveUnusedSymbols();
  EXPECT_THAT(indexing_map, MatchIndexingMap(R"(
                          (d0, d1)[s0] -> (d0, d1, s0),
                          domain:
                          d0 in [0, 49],
                          d1 in [0, 59],
                          s0 in [0, 19]
                        )"));
}

TEST_F(IndexingMapTest, RemoveUnusedSymbols_ConstraintsWithManySymbols) {
  auto indexing_map = Parse(R"(
    (d0)[s0, s1, s2, s3, s4] -> (d0 * 4 + s1 + s3 - 42),
    domain:
    d0 in [0, 31],
    s0 in [0, 0],
    s1 in [0, 1],
    s2 in [0, 2],
    s3 in [0, 3],
    s4 in [0, 4],
    d0 * 4 + s1 + s3 in [24, 459]
  )");
  indexing_map.RemoveUnusedSymbols();
  // Symbols s0, s2, s4 will be removed and s1 and s3 will become s0 and s1.
  EXPECT_THAT(indexing_map, MatchIndexingMap(R"(
                              (d0)[s0, s1] -> (d0 * 4 + s0 + s1 - 42),
                              domain:
                              d0 in [0, 31],
                              s0 in [0, 1],
                              s1 in [0, 3],
                              d0 * 4 + s0 + s1 in [24, 459]
                            )"));
}

TEST_F(IndexingMapTest, RemoveUnusedSymbols_ConstraintsWithRTVars) {
  IndexingMap indexing_map(
      ParseSymbolicMap("(d0)[s0, s1, s2, s3, s4] -> (d0 * 4 + s1 + s3 - 42)",
                       &symbolic_expr_context_),
      {IndexingMap::Variable{{0, 31}}},
      {IndexingMap::Variable{{0, 0}}, IndexingMap::Variable{{0, 1}},
       IndexingMap::Variable{{0, 2}}},
      {IndexingMap::Variable{Interval{0, 3}},
       IndexingMap::Variable{Interval{0, 4}}});
  indexing_map.AddConstraint(
      ParseSymbolicExpr("d0 * 4 + s1 + s3", &symbolic_expr_context_,
                        /*num_dims=*/1),
      Interval{24, 459});
  indexing_map.RemoveUnusedSymbols();
  // Symbols s0, s2, s4 will be removed and s1 and s3 will become s0 and s1.
  EXPECT_THAT(indexing_map, MatchIndexingMap(R"(
                              (d0)[s0]{rt0} -> (d0 * 4 + s0 + rt0 - 42),
                              domain:
                              d0 in [0, 31],
                              s0 in [0, 1],
                              rt0 in [0, 3],
                              d0 * 4 + s0 + rt0 in [24, 459]
                            )"));
};

TEST_F(IndexingMapTest, RemoveUnusedVars_ConstraintsWithManyDims) {
  auto indexing_map = Parse(R"(
    (d0, d1, d2, d3, d4)[s0, s1, s2] -> (s0 * 4 + d1 + d3 - 42),
    domain:
    d0 in [0, 0],
    d1 in [0, 1],
    d2 in [0, 2],
    d3 in [0, 3],
    d4 in [0, 4],
    s0 in [0, 31],
    s1 in [0, 63],
    s2 in [0, 95],
    s0 * 4 + d1 + d3 in [24, 459],
    s0 + s2 in [0, 512]
  )");
  // dimensions d0, d2, d4 and symbol s1 will be removed.
  auto unused_vars = indexing_map.RemoveUnusedVars();
  EXPECT_THAT(indexing_map, MatchIndexingMap(R"(
                              (d0, d1)[s0, s1] -> (s0 * 4 + d0 + d1 - 42),
                              domain:
                              d0 in [0, 1],
                              d1 in [0, 3],
                              s0 in [0, 31],
                              s1 in [0, 95],
                              s0 * 4 + d0 + d1 in [24, 459],
                              s0 + s1 in [0, 512]
                            )"));
  EXPECT_THAT(ConvertToSTL(unused_vars),
              ::testing::ElementsAreArray(
                  {true, false, true, false, true, false, true, false}));
}

TEST_F(IndexingMapTest,
       RemoveUnusedVars_OnlyDimsRemovedShiftsSymbolsInConstraints) {
  auto indexing_map = Parse(R"(
    (d0, d1)[s0] -> (d1 + s0),
    domain:
    d0 in [0, 10],
    d1 in [0, 20],
    s0 in [0, 30],
    d1 + s0 in [0, 25]
  )");
  auto unused_vars = indexing_map.RemoveUnusedVars();
  EXPECT_THAT(indexing_map, MatchIndexingMap(R"(
                              (d0)[s0] -> (d0 + s0),
                              domain:
                              d0 in [0, 20],
                              s0 in [0, 30],
                              d0 + s0 in [0, 25]
                            )"));
  EXPECT_THAT(ConvertToSTL(unused_vars),
              ::testing::ElementsAreArray({true, false, false}));
  EXPECT_TRUE(indexing_map.RemoveUnusedVars().empty());
}

TEST_F(IndexingMapTest, RemoveUnusedSymbols_ConstraintUsesSymbol) {
  auto indexing_map = Parse(R"(
    (d0, d1)[s0, s1] -> (d1, d0, s1),
    domain:
    d0 in [0, 49],
    d1 in [0, 59],
    s0 in [0, 69],
    s1 in [0, 19],
    s0 + s1 in [1, 100],
    s0 mod 3 in [0, 0]
  )");
  // This constraint cannot be removed, because it contains a "used symbol".
  indexing_map.RemoveUnusedSymbols();
  EXPECT_THAT(indexing_map, MatchIndexingMap(R"(
                          (d0, d1)[s0, s1] -> (d1, d0, s1),
                          domain:
                          d0 in [0, 49],
                          d1 in [0, 59],
                          s0 in [0, 69],
                          s1 in [0, 19],
                          s0 + s1 in [1, 100],
                          s0 mod 3 in [0, 0]
                        )"));
}

TEST_F(IndexingMapTest, RemoveUnusedSymbols_ConstraintIsAConstantWithinRange) {
  auto indexing_map = Parse(R"(
    (d0) -> (d0),
    domain:
    d0 in [0, 49],
    0 in [-10, 5]
  )");
  EXPECT_THAT(indexing_map, MatchIndexingMap(R"(
                          (d0) -> (d0),
                          domain:
                          d0 in [0, 49]
                        )"));
}

TEST_F(IndexingMapTest, ConvertSymbolsToDimensions) {
  IndexingMap indexing_map(
      ParseSymbolicMap(
          "(d0)[s0, s1, s2, s3] -> (d0 * 4 + s0 + s1 + 2 * s2 + 3 * s3 - 42)",
          &symbolic_expr_context_),
      {IndexingMap::Variable{{0, 31}}},
      {IndexingMap::Variable{{0, 0}}, IndexingMap::Variable{{0, 1}}},
      {IndexingMap::Variable{Interval{0, 3}},
       IndexingMap::Variable{Interval{0, 4}}});
  indexing_map.AddConstraint(
      ParseSymbolicExpr("d0 * 4 + s0 + 2 * s2", &symbolic_expr_context_,
                        /*num_dims=*/1),
      Interval{24, 459});
  EXPECT_THAT(indexing_map.ConvertSymbolsToDimensions(), MatchIndexingMap(R"(
      (d0, d1, d2, d3, d4) -> (d0 * 4 + d1 + d2 + d3 * 2 + d4 * 3 - 42),
      domain:
      d0 in [0, 31],
      d1 in [0, 0],
      d2 in [0, 1],
      d3 in [0, 3],
      d4 in [0, 4],
      d0 * 4 + d1 + d3 * 2 in [24, 459]
    )"));
}

TEST_F(IndexingMapTest, ConstraintIntervalSimplification_Sum) {
  auto indexing_map = Parse(R"(
    (d0) -> (d0),
    domain:
    d0 in [0, 99],
    d0 mod 8 + 5 in [6, 10]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
                          (d0) -> (d0),
                          domain:
                          d0 in [0, 99],
                          d0 mod 8 in [1, 5]
                        )"));
}

TEST_F(IndexingMapTest, ConstraintIntervalSimplification_SumInfeasible) {
  auto indexing_map = Parse(R"(
    (d0) -> (d0),
    domain:
    d0 in [0, 99],
    d0 mod 8 + 5 in [50, 54]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(indexing_map, MatchIndexingMap("KNOWN EMPTY"));
}

TEST_F(IndexingMapTest, Simplifier_Mod1) {
  auto indexing_map = Parse(R"(
    (d0) -> (d0),
    domain:
    d0 in [0, 99]
  )");

  SymbolicExpr dim_expr = CreateDimExpr(0, &symbolic_expr_context_);
  indexing_map.AddConstraint((dim_expr - 5) % 1, {0, 0});

  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
                          (d0) -> (d0),
                          domain:
                          d0 in [0, 99]
                        )"));
}

TEST_F(IndexingMapTest,
       ConstraintIntervalSimplification_Sum_IndependentOfSymbol) {
  auto indexing_map = Parse(R"(
    (d0)[s0, s1] -> (d0 * 6 + s0 * 3 + s1),
    domain:
    d0 in [0, 1999],
    s0 in [0, 1],
    s1 in [0, 2],
    d0 * 6 + s0 * 3 + s1 in [0, 599]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
                          (d0)[s0, s1] -> (d0 * 6 + s0 * 3 + s1),
                          domain:
                          d0 in [0, 99],
                          s0 in [0, 1],
                          s1 in [0, 2]
                        )"));
}

TEST_F(IndexingMapTest,
       ConstraintIntervalSimplification_Sum_NotIndependentOfSymbol) {
  auto indexing_map = Parse(R"(
    (d0)[s0, s1] -> (d0 * 6 + s0 * 3 + s1),
    domain:
    d0 in [0, 1999],
    s0 in [0, 1],
    s1 in [0, 2],
    d0 * 6 + s0 * 3 + s1 in [0, 598]
  )");
  // TODO: b/459357586 - This should be simplified to
  // (d0)[s0, s1] -> (d0 * 6 + s0 * 3 + s1),
  // domain:
  // d0 in [0, 99],
  // s0 in [0, 1],
  // s1 in [0, 2],
  // d0 * 6 + s0 * 3 + s1 in [0, 598]
  EXPECT_FALSE(indexing_map.Simplify());
}

TEST_F(IndexingMapTest,
       ConstraintIntervalSimplification_Sum_NonZeroLowerBoundRemainder) {
  auto indexing_map = Parse(R"(
    (d0)[s0] -> (d0 * 4 + s0),
    domain:
    d0 in [0, 10],
    s0 in [1, 2],
    d0 * 4 + s0 in [0, 4]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
                          (d0)[s0] -> (s0),
                          domain:
                          d0 in [0, 0],
                          s0 in [1, 2]
                        )"));
}

TEST_F(IndexingMapTest,
       ConstraintIntervalSimplification_Sum_NegativeMultiplierOrShiftedRange) {
  auto neg_multiplier_map = Parse(R"(
    (d0)[s0] -> (d0, s0),
    domain:
    d0 in [0, 10],
    s0 in [0, 1],
    d0 * -4 + s0 in [0, 0]
  )");
  EXPECT_TRUE(neg_multiplier_map.Simplify());
  EXPECT_THAT(ToString(neg_multiplier_map), MatchIndexingString(R"(
                          (d0)[s0] -> (0, 0),
                          domain:
                          d0 in [0, 0],
                          s0 in [0, 0]
                        )"));

  auto shifted_remainder_map = Parse(R"(
    (d0)[s0] -> (d0 * 4 + s0),
    domain:
    d0 in [0, 10],
    s0 in [-4, -3],
    d0 * 4 + s0 in [0, 3]
  )");
  EXPECT_TRUE(shifted_remainder_map.Simplify());
  EXPECT_THAT(ToString(shifted_remainder_map), MatchIndexingString(R"(
                          (d0)[s0] -> (s0 + 4),
                          domain:
                          d0 in [1, 1],
                          s0 in [-4, -3]
                        )"));

  // Here `d0` could be partially narrowed to `[0, 1]`, which
  // `SimplifyAddConstraint` currently leaves unsimplified when multiple
  // multiples of `|gcd|` (`q in [-1, 0]`) are feasible.
  auto multiple_candidates_map = Parse(R"(
    (d0)[s0] -> (d0, s0),
    domain:
    d0 in [0, 10],
    s0 in [0, 2],
    d0 * -4 + s0 in [-4, 0]
  )");
  std::string multiple_before = ToString(multiple_candidates_map);
  EXPECT_FALSE(multiple_candidates_map.Simplify());
  EXPECT_EQ(ToString(multiple_candidates_map), multiple_before);
}

TEST_F(IndexingMapTest,
       ConstraintIntervalSimplification_FloorDivPositiveDivisorPositiveBounds) {
  auto indexing_map = Parse(R"(
    (d0) -> (d0),
    domain:
    d0 in [0, 99],
    d0 / 8 in [5, 11]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
                          (d0) -> (d0),
                          domain:
                          d0 in [40, 95]
                        )"));
}

TEST_F(IndexingMapTest,
       ConstraintIntervalSimplification_FloorDivPositiveDivisorNegativeBounds) {
  auto indexing_map = Parse(R"(
    (d0)[s0] -> (d0),
    domain:
    d0 in [0, 99],
    s0 in [-99, 99],
    s0 / 3 in [-11, -5]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
                          (d0)[s0] -> (d0),
                          domain:
                          d0 in [0, 99],
                          s0 in [-33, -13]
                        )"));
}

TEST_F(IndexingMapTest,
       ConstraintIntervalSimplification_FloorDivNegativeDivisorNegativeBounds) {
  auto indexing_map = Parse(R"(
    (d0)[s0] -> (d0),
    domain:
    d0 in [0, 99],
    s0 in [-99, 99],
    s0 / -3 in [-11, -5]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
                          (d0)[s0] -> (d0),
                          domain:
                          d0 in [0, 99],
                          s0 in [15, 35]
                        )"));
}

TEST_F(IndexingMapTest,
       ConstraintIntervalSimplification_MulPositiveMultiplierPositiveBounds) {
  auto indexing_map = Parse(R"(
    (d0) -> (d0),
    domain:
    d0 in [0, 99],
    d0 * 8 in [14, 33]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
                          (d0) -> (d0),
                          domain:
                          d0 in [2, 4]
                        )"));
}

TEST_F(IndexingMapTest,
       ConstraintIntervalSimplification_MulPositiveMultiplierNegativeBounds) {
  auto indexing_map = Parse(R"(
    (d0)[s0] -> (d0),
    domain:
    d0 in [0, 99],
    s0 in [-99, 99],
    s0 * 3 in [-11, -5]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
                          (d0)[s0] -> (d0),
                          domain:
                          d0 in [0, 99],
                          s0 in [-3, -2]
                        )"));
}

TEST_F(IndexingMapTest,
       ConstraintIntervalSimplification_MulNegativeMultiplierNegativeBounds) {
  auto indexing_map = Parse(R"(
    (d0)[s0] -> (d0),
    domain:
    d0 in [0, 99],
    s0 in [-99, 99],
    s0 * -3 in [-11, -5]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
                          (d0)[s0] -> (d0),
                          domain:
                          d0 in [0, 99],
                          s0 in [2, 3]
                        )"));
}

TEST_F(IndexingMapTest, ConstraintMerge_Mod) {
  auto indexing_map = Parse(R"(
    (d0)[s0, s1] -> (d0, s1, s0),
    domain:
    d0 in [0, 3],
    s0 in [-21, -2],
    s1 in [0, 10],
    d0 mod 3 in [0, 0],
    s0 mod 2 in [0, 0],
    s0 mod 3 in [0, 0],
    s1 mod 5 in [1, 1]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
                          (d0)[s0, s1] -> (d0, s1, s0),
                          domain:
                          d0 in [0, 3],
                          s0 in [-18, -6],
                          s1 in [1, 6],
                          d0 mod 3 in [0, 0],
                          s0 mod 6 in [0, 0],
                          s1 mod 5 in [1, 1]
                        )"));
}

TEST_F(IndexingMapTest, ConstraintMerge_ModNegativeBoundsNonZeroRemainder) {
  auto indexing_map = Parse(R"(
    (d0)[s0] -> (d0, s0),
    domain:
    d0 in [0, 3],
    s0 in [-14, -2],
    s0 mod 3 in [2, 2]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
                          (d0)[s0] -> (d0, s0),
                          domain:
                          d0 in [0, 3],
                          s0 in [-13, -4],
                          s0 mod 3 in [2, 2]
                        )"));
}

TEST_F(IndexingMapTest, ConstraintMerge_ModEmptyInterval) {
  auto empty_map = Parse(R"(
    (d0)[s0] -> (d0, s0),
    domain:
    d0 in [0, 3],
    s0 in [-13, -12],
    s0 mod 3 in [1, 1]
  )");
  EXPECT_TRUE(empty_map.Simplify());
  EXPECT_THAT(ToString(empty_map), MatchIndexingString("KNOWN EMPTY"));
}

TEST_F(IndexingMapTest, SymbolicMapSimplification_ConstantDims) {
  auto indexing_map = Parse(R"(
    (d0) -> (d0),
    domain:
    d0 in [5, 5]
  )");
  EXPECT_FALSE(
      indexing_map.Simplify(IndexingMap::SimplifyPointDimensions::kPreserve));
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
                                                  (d0) -> (5),
                                                  domain:
                                                  d0 in [5, 5]
                                                )"));
}

TEST_F(IndexingMapTest, SymbolicMapSimplification_SumOrderRegression) {
  // This is a regression test for a bug where we didn't canonicalize the order
  // of summands correctly, leading to `Simplify` not being idempotent.
  auto indexing_map = Parse(R"(
    (d0, d1)[s0, s1] -> (((((d0 + (d0 mod 3)) / 3)
      + (s0 + ((s0 + s0) mod 3))) + (((d0 + s0) mod 3) + 0))),
    domain:
    d0 in [0, 9],
    d1 in [0, 19],
    s0 in [0, 29],
    s1 in [0, 39]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_FALSE(indexing_map.Simplify());
}

TEST_F(IndexingMapTest, SymbolicMapSimplification_SumOrderRegression2) {
  // This is a regression test for a bug where we didn't simplify the affine
  // expression fully after a single iteration.
  auto indexing_map = Parse(R"(
    (d0)[s0] -> ((((s0 + d0) + d0) / 2)),
    domain:
    d0 in [0, 9],
    s0 in [0, 19]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_FALSE(indexing_map.Simplify());
}

TEST_F(IndexingMapTest, SymbolicMapSimplification_FloorDivRegression) {
  auto indexing_map = Parse(R"(
    (d0, d1) -> (((d0 / 3) * 3 + d1 / 2) / 6),
    domain:
    d0 in [0, 11],
    d1 in [0, 5]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
                                                 (d0, d1) -> (d0 / 6),
                                                 domain:
                                                 d0 in [0, 11],
                                                 d1 in [0, 5]
                                               )"));
}

TEST_F(IndexingMapTest, SymbolicMapSimplification_ModIsSub) {
  auto indexing_map = Parse(R"(
    (d0) -> (d0 mod 42),
    domain:
    d0 in [53, 71]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
                                                 (d0) -> (d0 - 42),
                                                 domain:
                                                 d0 in [53, 71]
                                               )"));
}

TEST_F(IndexingMapTest, SymbolicMapSimplification_ModIsAdd) {
  auto indexing_map = Parse(R"(
    (d0) -> (d0 mod 5),
    domain:
    d0 in [-5, -1]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
                                                 (d0) -> (d0 + 5),
                                                 domain:
                                                 d0 in [-5, -1]
                                               )"));
}

TEST_F(IndexingMapTest, SymbolicMapSimplification_ModIsNotAdd) {
  auto indexing_map1 = Parse("(d0) -> (d0 mod 5), domain: d0 in [-4, 0]");
  EXPECT_FALSE(indexing_map1.Simplify());
  auto indexing_map2 = Parse("(d0) -> (d0 mod 5), domain: d0 in [-6, -1]");
  EXPECT_FALSE(indexing_map2.Simplify());
}

TEST_F(IndexingMapTest, SymbolicMapSimplification_SubIsMod) {
  auto indexing_map = Parse(R"(
    (d0)[s0] -> (d0 - (s0 / 3) * 3 + s0),
    domain:
    d0 in [0, 1],
    s0 in [0, 3]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
                                                 (d0)[s0] -> (s0 mod 3 + d0),
                                                 domain:
                                                 d0 in [0, 1],
                                                 s0 in [0, 3]
                                               )"));
}

TEST_F(IndexingMapTest, SymbolicMapSimplification_SubIsModMultiplied) {
  auto indexing_map = Parse(R"(
    (d0)[s0] -> (d0 - (s0 / 3) * 12 + s0 * 7),
    domain:
    d0 in [0, 1],
    s0 in [0, 3]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
                (d0)[s0] -> ((s0 mod 3) * 4 + s0 * 3 + d0),
                domain:
                d0 in [0, 1],
                s0 in [0, 3]
              )"));
}

TEST_F(IndexingMapTest, SymbolicMapSimplification_SubIsModSum) {
  auto indexing_map = Parse(R"(
    (d0)[s0] ->  (1 + d0 - ((s0 + 1) / 3) * 3 + s0),
    domain:
    d0 in [0, 1],
    s0 in [0, 3]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
                (d0)[s0] -> ((s0 + 1) mod 3 + d0),
                domain:
                d0 in [0, 1],
                s0 in [0, 3]
              )"));
}

TEST_F(IndexingMapTest,
       SymbolicMapSimplification_DivsAndModsIfSmallerThanDivisor) {
  auto indexing_map = Parse(R"(
    (d0, d1) -> (d0 + d1 / 16, d1 mod 16),
    domain:
    d0 in [0, 7],
    d1 in [0, 15]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
                                                  (d0, d1) -> (d0, d1),
                                                  domain:
                                                  d0 in [0, 7],
                                                  d1 in [0, 15]
                                                )"));
}

TEST_F(IndexingMapTest, SymbolicMapSimplification_DivsAndModsWithMultipliers) {
  auto indexing_map = Parse(R"(
    (d0, d1, d2) -> ((d0 * 100 + d1 * 10 + d2) / 100,
                     ((d0 * 100 + d1 * 10 + d2) mod 100) / 10,
                     d2 mod 10),
    domain:
    d0 in [0, 8],
    d1 in [0, 8],
    d2 in [0, 8]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
                                                  (d0, d1, d2) -> (d0, d1, d2),
                                                  domain:
                                                  d0 in [0, 8],
                                                  d1 in [0, 8],
                                                  d2 in [0, 8]
                                                )"));
}

TEST_F(IndexingMapTest,
       SymbolicMapSimplification_DivsAndModsWithDivisibleMultipliers) {
  auto indexing_map = Parse(R"(
    (d0, d1, d2) -> ((d0 * 16 + d1 * 4 + d2) / 8,
                     (d0 * 16 + d1 * 4 + d2) mod 8),
    domain:
    d0 in [0, 9],
    d1 in [0, 9],
    d2 in [0, 9]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
    (d0, d1, d2) -> (d0 * 2 + (d1 * 4 + d2) / 8,
                     (d1 * 4 + d2) mod 8),
    domain:
    d0 in [0, 9],
    d1 in [0, 9],
    d2 in [0, 9]
  )"));
}

TEST_F(IndexingMapTest, SymbolicMapSimplification_DivsAndModsWithReverse) {
  auto indexing_map = Parse(R"(
    (d0, d1) -> (-((d0 * -11 - d1 + 109) / 11) + 9,
                 d0 * 11 + d1 + ((d0 * -11 - d1 + 109) / 11) * 11 - 99),
    domain:
    d0 in [0, 7],
    d1 in [0, 8]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
                                                 (d0, d1) -> (d0, d1),
                                                 domain:
                                                 d0 in [0, 7],
                                                 d1 in [0, 8]
                                               )"));
}

TEST_F(IndexingMapTest, SymbolicMapSimplification_SimplifyReshape) {
  auto indexing_map = Parse(R"(
    ()[s0] -> ((s0 * 128) mod 715 + ((s0 * 128) / 715) * 715),
    domain:
    s0 in [0, 127]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
      ()[s0] -> (s0 * 128),
      domain:
      s0 in [0, 127]
  )"));
}

TEST_F(IndexingMapTest, SymbolicMapSimplification_SimplifyReshape2) {
  auto indexing_map = Parse(R"(
    (d0, d1) -> ((d0 mod 8) * 128 + d1 + (d0 / 8) * 1024),
    domain:
    d0 in [0, 1023],
    d1 in [0, 127]
  )");
  ;
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
      (d0, d1) -> (d0 * 128 + d1),
      domain:
      d0 in [0, 1023],
      d1 in [0, 127]
  )"));
}

TEST_F(IndexingMapTest, SymbolicMapSimplification_SimplifyReshape3) {
  auto indexing_map = Parse(R"(
    (d0, d1) -> (((d1 * 2 + d0 / 64) mod 3) * 256 + (d0 mod 64) * 4
      + ((d1 * 128 + d0) / 192) * 768),
    domain:
    d0 in [0, 127],
    d1 in [0, 3071]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
      (d0, d1) -> (d0 * 4 + d1 * 512),
      domain:
      d0 in [0, 127],
      d1 in [0, 3071]
  )"));
}

TEST_F(
    IndexingMapTest,
    SymbolicMapSimplification_ModWithNegativeMultiplierDoesNotGetSimplified) {
  auto indexing_map = Parse(R"(
    (d0) -> ((-d0) mod 2),
    domain:
    d0 in [0, 127]
  )");
  EXPECT_FALSE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
      (d0) -> (-d0 mod 2),
      domain:
      d0 in [0, 127]
  )"));
}

TEST_F(IndexingMapTest, SymbolicMapSimplification_SimplifyBitcastAndBack) {
  // `d0 / 1536` is the result of simplifying this:
  // `((d0 * 2 + d1 / 64) / 3) / 1024`.
  // This test verifies that we can still simplify the map after the
  // simplification of the /.
  auto indexing_map = Parse(R"(
    (d0, d1) -> ((d0 / 1536) * 786432
      + (((d0 * 2 + d1 / 64) / 3) mod 1024) * 768
      + ((d0 * 2 + d1 / 64) mod 3) * 256 + (d1 mod 64) * 4),
    domain:
    d0 in [0, 3071],
    d1 in [0, 127]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
      (d0, d1) -> (d0 * 512 + d1 * 4),
      domain:
      d0 in [0, 3071],
      d1 in [0, 127]
  )"));
}

TEST_F(IndexingMapTest, SymbolicMapSimplification_SimplifyReshape_Regression) {
  // We have s0 * 128 in the mod, but s0 * 64 in the floordiv *.
  auto indexing_map = Parse(R"(
    ()[s0] -> ((s0 * 128) mod 715 + ((s0 * 64) / 715) * 715),
    domain:
    s0 in [0, 127]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
      ()[s0] -> (((s0 * 64) / 715) * 715 + (s0 * 128) mod 715),
      domain:
      s0 in [0, 127]
  )"));
}

TEST_F(IndexingMapTest, SymbolicMapSimplification_TilingOffsetCancellation) {
  auto indexing_map = Parse(R"(
    ()[s0] -> (-(s0 / 144) + (s0 * 32 + 4639) / 4608),
    domain:
    s0 in [0, 10000]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
      ()[s0] -> (1),
      domain:
      s0 in [0, 10000]
    )"));
}

TEST_F(IndexingMapTest,
       SymbolicMapSimplification_NegativeTilingOffsetCancellation) {
  auto indexing_map = Parse(R"(
    ()[s0] -> (-(s0 / 315) + (s0 * 2 - 40319) / 630 + 65),
    domain:
    s0 in [0, 10000]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
      ()[s0] -> (1),
      domain:
      s0 in [0, 10000]
    )"));
}

TEST_F(IndexingMapTest, SymbolicMapSimplification_DivsInSequence) {
  auto indexing_map = Parse(R"(
    ()[s0] -> (s0 - ((s0 / 2) / 7) * 14 + (s0 / 14) * 14),
    domain:
    s0 in [0, 1233]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
                                                 ()[s0] -> (s0),
                                                 domain:
                                                 s0 in [0, 1233]
                                               )"));
}

TEST_F(IndexingMapTest, SymbolicMapSimplification_ModAddDistributive) {
  auto indexing_map = Parse(R"(
    (d0, d1) -> ((d0 * 2 + d1) mod 2),
    domain:
    d0 in [0, 99],
    d1 in [0, 99]
  )");
  indexing_map.Simplify();
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
      (d0, d1) -> (d1 mod 2),
      domain:
      d0 in [0, 99],
      d1 in [0, 99]
  )"));
}

TEST_F(IndexingMapTest, SymbolicMapSimplification_FloorDivModLinear) {
  auto indexing_map = Parse(R"(
    (d0) -> ((d0 / 16) * 16 + (d0 mod 16)),
    domain:
    d0 in [0, 99]
  )");
  indexing_map.Simplify();
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
      (d0) -> (d0),
      domain:
      d0 in [0, 99]
  )"));
}

TEST_F(IndexingMapTest, SymbolicMapSimplification_DivDiv) {
  auto indexing_map = Parse(R"(
    ()[s0, s1] -> ((s0 * 2 + s1 / 64) / 3),
    domain:
    s0 in [0, 1233],
    s1 in [0, 127]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
      ()[s0, s1] -> ((s0 * 128 + s1) / 192),
      domain:
      s0 in [0, 1233],
      s1 in [0, 127]
    )"));
}

TEST_F(IndexingMapTest, SymbolicMapSimplification_DivSumConstant) {
  auto indexing_map = Parse(R"(
    ()[s0] -> ((s0 * 6 + 9) / 18),
    domain:
    s0 in [0, 1233]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
      ()[s0] -> ((s0 * 2 + 3) / 6),
      domain:
      s0 in [0, 1233]
    )"));
}

TEST_F(IndexingMapTest, SymbolicMapSimplification_DivSumDiv) {
  auto indexing_map = Parse(R"(
    ()[s0, s1] -> ((s0 / 3 + s1 / 3) / 6),
    domain:
    s0 in [0, 1233],
    s1 in [0, 127]
  )");
  // The rewrite tested in SymbolicMapSimplification_DivDiv must not trigger
  // here.
  EXPECT_FALSE(indexing_map.Simplify());
}

TEST_F(IndexingMapTest, SymbolicMapSimplification_SumDivToNegativeOne) {
  auto indexing_map = Parse(R"(
    ()[s0] -> ((s0 * 16 - 497) / 512),
    domain:
    s0 in [0, 4]
  )");
  // s0 * 16 is in [0, 64], thus (s0 * 16 - 497) is in [-497, -448],
  // making the floordiv result in [-1, -1].
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
      ()[s0] -> (-1),
      domain:
      s0 in [0, 4]
    )"));
}

TEST_F(IndexingMapTest, SymbolicMapSimplification_NegativeDiv) {
  // (s0 floordiv 2) floordiv -7 is not s0 floordiv -14:
  // 15 // 2 // -7 = -1
  // 15 // -14 = -2
  auto indexing_map = Parse(R"(
    ()[s0] -> ((s0 / 2) / -7),
    domain:
    s0 in [0, 1233]
  )");
  EXPECT_FALSE(indexing_map.Simplify());
}

TEST_F(IndexingMapTest, SymbolicMapSimplification_ExtractFromMod) {
  auto indexing_map = Parse(R"(
    ()[s0, s1, s2, s3] -> ((s0 * 458752 + s1 + s2 * 4 + s3 * 512) mod 20000),
    domain:
    s0 in [0, 871],
    s1 in [0, 3],
    s2 in [0, 127],
    s3 in [0, 895]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
      ()[s0, s1, s2, s3] -> (
        ((s0 * 114688 + s3 * 128 + s2) mod 5000) * 4 + s1
      ),
      domain:
      s0 in [0, 871],
      s1 in [0, 3],
      s2 in [0, 127],
      s3 in [0, 895]
    )"));
}

TEST_F(IndexingMapTest,
       SymbolicMapSimplification_ExtractFromDiv_NegativeMultiplier) {
  auto indexing_map = Parse(R"(
    ()[s0, s1] -> ((s0 * 16 - (s1 / 4) / 2 + (s1 / 8) * 2)
      / 4),
    domain:
    s0 in [0, 1],
    s1 in [0, 127]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
      ()[s0, s1] -> (
        s0 * 4 + s1 / 32
      ),
      domain:
      s0 in [0, 1],
      s1 in [0, 127]
    )"));
}

TEST_F(IndexingMapTest, RescaleSymbols_Simple) {
  auto indexing_map = Parse(R"(
    (d0)[s0, s1, s2] -> (s2, d0, s1, s0 / 6),
    domain:
    d0 in [0, 3],
    s0 in [0, 6],
    s1 in [0, 1],
    s2 in [0, 5],
    s0 mod 6 in [0, 0]
  )");
  EXPECT_TRUE(indexing_map.RescaleSymbols());
  // Simplify is needed to reduce expressions `(s0 * 6) / 6` to `s0`.
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
      (d0)[s0, s1, s2] -> (s2, d0, s1, s0),
      domain:
        d0 in [0, 3],
        s0 in [0, 1],
        s1 in [0, 1],
        s2 in [0, 5]
    )"));
}

TEST_F(IndexingMapTest, RescaleSymbols_WithShift) {
  auto indexing_map = Parse(R"(
    (d0)[s0, s1, s2] -> (s2, d0, s1, s0),
    domain:
    d0 in [0, 3],
    s0 in [0, 41],
    s1 in [0, 1],
    s2 in [0, 5],
    s0 mod 6 in [3, 3]
  )");
  // [BEFORE] Allowed values for s0: 3, 9, 15, ..., 39 = (6 * 6 + 3)
  // [AFTER] Allowed values for s0: 0, 1, 2, ..., 6
  EXPECT_TRUE(indexing_map.RescaleSymbols());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
      (d0)[s0, s1, s2] -> (s2, d0, s1, s0 * 6 + 3),
      domain:
        d0 in [0, 3],
        s0 in [0, 6],
        s1 in [0, 1],
        s2 in [0, 5]
    )"));
}

TEST_F(IndexingMapTest, RescaleSymbols_TwoModConstraints) {
  auto indexing_map = Parse(R"(
    (d0)[s0, s1, s2] -> (s2, d0, s1, s0 / 6),
    domain:
    d0 in [0, 3],
    s0 in [0, 7],
    s1 in [0, 1],
    s2 in [0, 5],
    s0 mod 2 in [0, 0],
    s0 mod 3 in [0, 0]
  )");
  EXPECT_TRUE(indexing_map.RescaleSymbols());
  // Simplify is needed to reduce  `(s0 * 6) / 6` to `s0`.
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
      (d0)[s0, s1, s2] -> (s2, d0, s1, s0),
      domain:
        d0 in [0, 3],
        s0 in [0, 1],
        s1 in [0, 1],
        s2 in [0, 5]
    )"));
}

TEST_F(IndexingMapTest, RescaleSymbols_RescaledSymbolInOtherNonModConstraint) {
  auto indexing_map = Parse(R"(
    (d0)[s0, s1, s2] -> (s2, d0, s1, s0),
    domain:
    d0 in [0, 3],
    s0 in [0, 9],
    s1 in [0, 1],
    s2 in [0, 5],
    s0 * s2 in [0, 28],
    s0 mod 6 in [3, 3]
  )");
  EXPECT_TRUE(indexing_map.RescaleSymbols());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
      (d0)[s0, s1, s2] -> (s2, d0, s1, s0 * 6 + 3),
      domain:
        d0 in [0, 3],
        s0 in [0, 1],
        s1 in [0, 1],
        s2 in [0, 5],
        (s0 * 6 + 3) * s2 in [0, 28]
    )"));
}

TEST_F(IndexingMapTest,
       RescaleSymbols_TwoModConstraintsForTheSameSymbolWhichCannotBeMerged) {
  auto indexing_map = Parse(R"(
    (d0)[s0, s1, s2] -> (s2, d0, s1, s0),
    domain:
    d0 in [0, 3],
    s0 in [0, 99],
    s1 in [0, 1],
    s2 in [0, 5],
    s0 mod 6 in [3, 3],
    s0 mod 7 in [5, 5]
  )");
  EXPECT_TRUE(indexing_map.RescaleSymbols());

  const SymbolicExpr result3 = indexing_map.GetSymbolicMap().GetResult(3);
  ASSERT_THAT(indexing_map.GetSymbolicConstraints(), ::testing::SizeIs(1));
  const SymbolicExpr constraint_expr =
      indexing_map.GetSymbolicConstraints().begin()->first;
  const Interval constraint_interval =
      indexing_map.GetSymbolicConstraints().begin()->second;

  // TODO(b/347240603): This case is not yet fully supported, because the
  // resulting indexing map depends on the hashmap iteration order, so it can
  // have different values randomly. Also the range of s0 can depend on the
  // iteration order and how many times we simplify. Maybe this case is not so
  // important for now.
  EXPECT_THAT(
      std::make_tuple(result3, constraint_expr, constraint_interval),
      AnyOf(std::make_tuple(
                ParseSymbolicExpr("s0 * 6 + 3", &symbolic_expr_context_,
                                  /*num_dims=*/1),
                ParseSymbolicExpr("(s0 * 6 + 3) mod 7", &symbolic_expr_context_,
                                  /*num_dims=*/1),
                Interval{5, 5}),
            std::make_tuple(
                ParseSymbolicExpr("s0 * 7 + 5", &symbolic_expr_context_,
                                  /*num_dims=*/1),
                ParseSymbolicExpr("(s0 * 7 + 5) mod 6", &symbolic_expr_context_,
                                  /*num_dims=*/1),
                Interval{3, 3})));
}

TEST_F(IndexingMapTest, RescaleSymbolsKeepsHashmapConsistent) {
  auto indexing_map = Parse(R"(
    (d0)[s0, s1, s2] -> (s2, d0, s0, s0 / 6),
    domain:
    d0 in [0, 3],
    s0 in [0, 6],
    s1 in [0, 1],
    s2 in [0, 5],
    s0 mod 6 in [0, 0],
    s0 * s1 in [0, 100]
  )");
  EXPECT_TRUE(indexing_map.RescaleSymbols());

  for (auto& [expr, interval] : indexing_map.GetSymbolicConstraints()) {
    EXPECT_TRUE(indexing_map.GetSymbolicConstraints().contains(expr))
        << "Don't modify the *keys* of the hashmap.";
  }
}

TEST_F(IndexingMapTest, RangeEvaluatorTest) {
  auto indexing_map = Parse(R"(
    (d0, d1, d2, d3)[] -> (0),
    domain:
    d0 in [0, 9],
    d1 in [-10, -1],
    d2 in [-1, 2],
    d3 in [0, 0]
  )");
  RangeEvaluator range_evaluator(indexing_map, &symbolic_expr_context_);
  SymbolicExpr d0 = CreateDimExpr(0, &symbolic_expr_context_);
  SymbolicExpr d1 = CreateDimExpr(1, &symbolic_expr_context_);
  SymbolicExpr d2 = CreateDimExpr(2, &symbolic_expr_context_);
  SymbolicExpr d3 = CreateDimExpr(3, &symbolic_expr_context_);

  // d0 is always positive.
  EXPECT_TRUE(range_evaluator.IsAlwaysPositiveOrZero(d0));

  // d1 is always negative.
  EXPECT_FALSE(range_evaluator.IsAlwaysPositiveOrZero(d1));

  // d2 is sometimes positive and sometimes negative.
  EXPECT_FALSE(range_evaluator.IsAlwaysPositiveOrZero(d2));

  // d3 is always 0.
  EXPECT_TRUE(range_evaluator.IsAlwaysPositiveOrZero(d3));

  // d0 * 2 + d1 between [-10, 17].
  EXPECT_EQ(range_evaluator.ComputeExpressionRange(d0 * 2 + d1),
            (Interval{-10, 17}));

  // min(d0, d1) between [-10, -1].
  EXPECT_EQ(range_evaluator.ComputeExpressionRange(d0.min(d1)),
            (Interval{-10, -1}));

  // max(d0, d1) between [0, 9].
  EXPECT_EQ(range_evaluator.ComputeExpressionRange(d0.max(d1)),
            (Interval{0, 9}));
}

template <typename T>
void ExpectSupportsAbslHashAndEqAndNe(absl::Span<const T> values) {
  EXPECT_TRUE(absl::VerifyTypeImplementsAbslHashCorrectly(values));

  for (const T& a : values) {
    for (const T& b : values) {
      EXPECT_EQ(a != b, !(a == b));
    }
  }
}

TEST_F(IndexingMapTest, IntervalSupportsAbslHashAndEqAndNe) {
  ExpectSupportsAbslHashAndEqAndNe<Interval>(
      {Interval{1, 1}, Interval{0, 1}, Interval{1, 2}});
}

TEST_F(IndexingMapTest, IntervalSupportsLlvmStyleHashingAndEqAndNe) {
  auto check_consistent = [](const Interval& a, const Interval& b) {
    if (a == b) {
      EXPECT_EQ(hash_value(a), hash_value(b));
    }
    if (hash_value(a) != hash_value(b)) {
      EXPECT_NE(a, b);
    }
    // Some LLVM containers use "!=".
    EXPECT_EQ(a != b, !(a == b));
  };

  std::vector<Interval> intervals = {Interval{1, 1}, Interval{0, 1},
                                     Interval{1, 2}};
  for (const auto& a : intervals) {
    for (const auto& b : intervals) {
      check_consistent(a, b);
    }
  }
}

TEST_F(IndexingMapTest, DimVarSupportsAbslHashAndEqAndNe) {
  ExpectSupportsAbslHashAndEqAndNe<IndexingMap::Variable>(
      {IndexingMap::Variable{1, 1}, IndexingMap::Variable{0, 1},
       IndexingMap::Variable{1, 2}});
}

TEST_F(IndexingMapTest, RangeVarSupportsAbslHashAndEqAndNe) {
  ExpectSupportsAbslHashAndEqAndNe<IndexingMap::Variable>(
      {IndexingMap::Variable{1, 1}, IndexingMap::Variable{0, 1},
       IndexingMap::Variable{1, 2}});
}

TEST_F(IndexingMapTest, RTVarSupportsAbslHashAndEqAndNe) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> hlo_module,
                       ParseAndReturnVerifiedModule(R"(
                            HloModule m
                            ENTRY e {
                              ROOT %constant = s64[] constant(42)
                            }
                          )"));
  ASSERT_NE(hlo_module, nullptr);

  ExpectSupportsAbslHashAndEqAndNe<IndexingMap::Variable>(
      {IndexingMap::Variable{Interval{1, 1}},
       IndexingMap::Variable{Interval{1, 2}},
       IndexingMap::Variable{Interval{1, 2}},
       IndexingMap::Variable{Interval{1, 2}}});
}

TEST_F(IndexingMapTest, IndexingMapSupportsAbslHashAndEqAndNe) {
  ExpectSupportsAbslHashAndEqAndNe<IndexingMap>(
      {Parse(R"(
        (d0, d1)[s0, s1] -> (d1, d0, s1, s0),
        domain:
        d0 in [0, 49],
        d1 in [0, 59],
        s0 in [0, 69],
        s1 in [0, 79]
       )"),
       Parse(R"(
        (d0, d1)[s0, s1] -> (d1 * 2, d0, s1, s0),
        domain:
        d0 in [0, 49],
        d1 in [0, 59],
        s0 in [0, 69],
        s1 in [0, 79]
       )"),
       Parse(R"(
        (d0, d1)[s0, s1] -> (d1, d0, s1, s0),
        domain:
        d0 in [0, 50],
        d1 in [0, 59],
        s0 in [0, 69],
        s1 in [0, 79]
       )"),
       Parse(R"(
        (d0, d1)[s0, s1] -> (d1, d0, s1, s0),
        domain:
        d0 in [0, 49],
        d1 in [0, 59],
        s0 in [0, 69],
        s1 in [0, 79]
       )"),
       Parse(R"(
        (d0, d1)[s0, s1] -> (d1, d0, s1, s0),
        domain:
        d0 in [0, 49],
        d1 in [0, 59],
        s0 in [0, 69],
        s1 in [0, 79],
        d0 mod 8 in [0, 0],
        d0 mod 16 in [0, 0]
       )"),
       Parse(R"(
        (d0, d1)[s0, s1] -> (d1, d0, s1, s0),
        domain:
        d0 in [0, 49],
        d1 in [0, 59],
        s0 in [0, 69],
        s1 in [0, 79],
        d0 mod 8 in [0, 0],
        d0 mod 32 in [0, 0]
      )"),
       IndexingMap(
           ParseSymbolicMap(
               "(d0)[s0, s1, s2, s3, s4] -> (d0 * 4 + s1 + s3 - 42)",
               &symbolic_expr_context_),
           {IndexingMap::Variable{{0, 31}}},
           {IndexingMap::Variable{{0, 0}}, IndexingMap::Variable{{0, 1}},
            IndexingMap::Variable{{0, 2}}},
           {IndexingMap::Variable{Interval{0, 3}},
            IndexingMap::Variable{Interval{0, 4}}}),
       IndexingMap(
           ParseSymbolicMap(
               "(d0)[s0, s1, s2, s3, s4] -> (d0 * 4 + s1 + s3 - 42)",
               &symbolic_expr_context_),
           {IndexingMap::Variable{{0, 31}}},
           {IndexingMap::Variable{{0, 0}}, IndexingMap::Variable{{0, 1}},
            IndexingMap::Variable{{0, 2}}},
           {IndexingMap::Variable{Interval{0, 3}},
            IndexingMap::Variable{Interval{0, 5}}})});
}

TEST_F(IndexingMapTest, ConvertRangeVariablesToDimensions) {
  IndexingMap indexing_map = Parse(R"(
     (d0, d1)[to_convert_0, range, to_convert_1]
       -> (d1, d0, range + to_convert_1, to_convert_0),
     domain:
     d0 in [0, 3],
     d1 in [0, 3],
     to_convert_0 in [0, 2],
     range in [0, 1],
     to_convert_1 in [0, 3],
     d0 + d1 * 2 + to_convert_0 * 3 + to_convert_1 * 4 + range * 5 in [0, 100]
  )");
  EXPECT_THAT(ConvertRangeVariablesToDimensions(indexing_map, {0, 2}),
              MatchIndexingMap(R"(
     (d0, d1, to_convert_0, to_convert_1)[range]
        -> (d1, d0, range + to_convert_1, to_convert_0),
     domain:
     d0 in [0, 3],
     d1 in [0, 3],
     to_convert_0 in [0, 2],
     to_convert_1 in [0, 3],
     range in [0, 1],
     d0 + d1 * 2 + to_convert_0 * 3 + to_convert_1 * 4 + range * 5 in [0, 100]
  )"));
}

TEST_F(IndexingMapTest, ConvertRangeVariablesToDimensionsWithRuntimeVars) {
  IndexingMap indexing_map = Parse(R"(
     (d0, d1)[to_convert_0, range, to_convert_1]{rt0, rt1}
       -> (d1, d0, range + to_convert_1 + rt0, to_convert_0),
     domain:
     d0 in [0, 3],
     d1 in [0, 3],
     to_convert_0 in [0, 2],
     range in [0, 1],
     to_convert_1 in [0, 3],
     rt0 in [0, 0],
     rt1 in [0, 1]
  )");
  EXPECT_THAT(ConvertRangeVariablesToDimensions(indexing_map, {0, 2}),
              MatchIndexingMap(R"(
     (d0, d1, to_convert_0, to_convert_1)[range]{rt0, rt1}
        -> (d1, d0, range + to_convert_1 + rt0, to_convert_0),
     domain:
     d0 in [0, 3],
     d1 in [0, 3],
     to_convert_0 in [0, 2],
     to_convert_1 in [0, 3],
     range in [0, 1],
     rt0 in [0, 0],
     rt1 in [0, 1]
  )"));
}

TEST_F(IndexingMapTest, SymbolicMapGetResultsLvalueIteration) {
  // Related to b/498518750. This test ensures we can safely iterate over its
  // GetResults(). Before fixing it, the SymbolicMap temporary was destroyed,
  // leading to a use-after-free when accessing the ArrayRef view.
  IndexingMap indexing_map = Parse(R"(
    (d0) -> (d0),
    domain:
      d0 in [0, 3]
  )");

  std::vector<SymbolicExpr> results;
  for (const auto& expr : indexing_map.GetSymbolicMap().GetResults()) {
    results.push_back(expr);
  }

  ASSERT_EQ(results.size(), 1);
}

TEST_F(IndexingMapTest, GetUsedParameters) {
  auto dim0 = CreateDimExpr(0, &symbolic_expr_context_);
  auto dim1 = CreateDimExpr(1, &symbolic_expr_context_);
  auto sym0 = CreateSymbolExpr(0, &symbolic_expr_context_);
  auto sym1 = CreateSymbolExpr(1, &symbolic_expr_context_);
  auto const42 = CreateSymbolicConstant(42, &symbolic_expr_context_);

  // Test with only dimensions.
  UsedParameters used_params = GetUsedParameters({dim0, dim1}, /*num_dims=*/2);
  EXPECT_THAT(used_params.dimension_ids, ElementsAre(0, 1));
  EXPECT_TRUE(used_params.symbol_ids.empty());

  // Test with only symbols.
  used_params = GetUsedParameters({sym0, sym1}, /*num_dims=*/2);
  EXPECT_TRUE(used_params.dimension_ids.empty());
  EXPECT_THAT(used_params.symbol_ids, ElementsAre(0, 1));

  // Test with both dimensions and symbols.
  used_params = GetUsedParameters({dim0 + sym0, dim1 * sym1}, /*num_dims=*/2);
  EXPECT_THAT(used_params.dimension_ids, ElementsAre(0, 1));
  EXPECT_THAT(used_params.symbol_ids, ElementsAre(0, 1));

  // Test with constants and operations.
  used_params =
      GetUsedParameters({dim0 * 2 + const42, sym1 - 10}, /*num_dims=*/2);
  EXPECT_THAT(used_params.dimension_ids, ElementsAre(0));
  EXPECT_THAT(used_params.symbol_ids, ElementsAre(1));

  // Test with multiple expressions.
  used_params = GetUsedParameters({dim0, sym0, dim1 + sym1}, /*num_dims=*/2);
  EXPECT_THAT(used_params.dimension_ids, ElementsAre(0, 1));
  EXPECT_THAT(used_params.symbol_ids, ElementsAre(0, 1));

  // Test with expressions not using any dims or symbols.
  used_params = GetUsedParameters({const42, const42 + const42}, /*num_dims=*/2);
  EXPECT_TRUE(used_params.dimension_ids.empty());
  EXPECT_TRUE(used_params.symbol_ids.empty());

  // Test with duplicate variables.
  used_params = GetUsedParameters({dim0, dim0, sym1, sym1}, /*num_dims=*/2);
  EXPECT_THAT(used_params.dimension_ids, ElementsAre(0));
  EXPECT_THAT(used_params.symbol_ids, ElementsAre(1));

  // Test with mixed types.
  used_params = GetUsedParameters({dim0 * sym0 + const42, dim1 % 3},
                                  /*num_dims=*/2);
  EXPECT_THAT(used_params.dimension_ids, ElementsAre(0, 1));
  EXPECT_THAT(used_params.symbol_ids, ElementsAre(0));
}

TEST_F(IndexingMapTest, SimplifyMin_Adjacent) {
  auto indexing_map = Parse(R"(
    (d0) -> (min(d0, d0 + 1)),
    domain:
    d0 in [0, 10]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
      (d0) -> (d0),
      domain:
      d0 in [0, 10]
  )"));
}

TEST_F(IndexingMapTest, SimplifyMin_Constant) {
  auto indexing_map = Parse(R"(
    (d0) -> (min(10, d0)),
    domain:
    d0 in [0, 5]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
      (d0) -> (d0),
      domain:
      d0 in [0, 5]
  )"));
}

TEST_F(IndexingMapTest, SimplifyMax_Adjacent) {
  auto indexing_map = Parse(R"(
    (d0) -> (max(d0, d0 - 1)),
    domain:
    d0 in [0, 10]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
      (d0) -> (d0),
      domain:
      d0 in [0, 10]
  )"));
}

TEST_F(IndexingMapTest, SimplifyMax_Constant) {
  auto indexing_map = Parse(R"(
    (d0) -> (max(10, d0)),
    domain:
    d0 in [0, 5]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
      (d0) -> (10),
      domain:
      d0 in [0, 5]
  )"));
}

TEST_F(IndexingMapTest, SimplifyMin_Complex) {
  auto indexing_map = Parse(R"(
    (d0, d1) -> (min(128, d0 * 32 + d1 / 64 + 1)),
    domain:
    d0 in [0, 3],
    d1 in [0, 2047]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
      (d0, d1) -> (d0 * 32 + d1 / 64 + 1),
      domain:
      d0 in [0, 3],
      d1 in [0, 2047]
  )"));
}

TEST_F(IndexingMapTest, SimplifyMax_Complex) {
  auto indexing_map = Parse(R"(
    (d0, d1) -> (max(128, d0 * 32 + d1 / 64 + 1)),
    domain:
    d0 in [0, 3],
    d1 in [0, 2047]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(ToString(indexing_map), MatchIndexingString(R"(
      (d0, d1) -> (128),
      domain:
      d0 in [0, 3],
      d1 in [0, 2047]
  )"));
}

TEST_F(IndexingMapTest, IsUndefined) {
  IndexingMap undefined_map = IndexingMap::GetUndefined();
  EXPECT_TRUE(undefined_map.IsUndefined());

  IndexingMap defined_map = IndexingMap::FromTensorSizes(
      ParseSymbolicMap("(d0) -> (d0)", &symbolic_expr_context_),
      /*dim_upper_bounds=*/{10}, /*symbol_upper_bounds=*/{});
  EXPECT_FALSE(defined_map.IsUndefined());
}

TEST_F(IndexingMapTest, ComputeResultRanges) {
  IndexingMap indexing_map = Parse(R"(
    (d0, d1) -> ((d0 * 86 + d1) floordiv 64, (d0 * 86 + d1) mod 64),
    domain:
    d0 in [0, 11],
    d1 in [0, 85],
    d0 * 86 + d1 in [0, 1023]
  )");
  EXPECT_THAT(indexing_map.ComputeResultRanges(),
              ElementsAre(Interval{0, 15}, Interval{0, 63}));

  indexing_map.ClearConstraints();
  EXPECT_THAT(indexing_map.ComputeResultRanges(),
              ElementsAre(Interval{0, 16}, Interval{0, 63}));
}

TEST_F(IndexingMapTest, RescaleSymbols_SkipsRTVars) {
  SymbolicExpr d0 = CreateDimExpr(0, &symbolic_expr_context_);
  SymbolicExpr s0 = CreateSymbolExpr(0, &symbolic_expr_context_);
  SymbolicExpr rt0 = CreateSymbolExpr(1, &symbolic_expr_context_);
  IndexingMap map(
      SymbolicMap::Get(&symbolic_expr_context_, 1, 2, {d0 + s0 + rt0}),
      {IndexingMap::Variable{0, 7}}, {IndexingMap::Variable{0, 8}},
      {IndexingMap::Variable{0, 8}},
      {{s0 % 4, Interval{0, 0}}, {rt0 % 4, Interval{0, 0}}});
  EXPECT_TRUE(map.RescaleSymbols());
  // TODO(majnemer): Clarify whether RTVars should also be rescaled (updating
  // any bound runtime operand) or rename `RescaleSymbols` to
  // `RescaleRangeVars`.
  EXPECT_THAT(map, MatchIndexingMap(R"(
    (d0)[s0]{rt0} -> (d0 + s0 * 4 + rt0),
    domain:
    d0 in [0, 7],
    s0 in [0, 2],
    rt0 in [0, 8],
    rt0 mod 4 in [0, 0]
  )"));
}

TEST_F(IndexingMapTest, RescaleSymbols_MultipleRangeVars) {
  IndexingMap map = Parse(R"(
    (d0)[s0, s1] -> (d0 + s0 + s1),
    domain:
    d0 in [0, 7],
    s0 in [0, 8],
    s1 in [1, 13],
    s0 mod 4 in [0, 0],
    s1 mod 3 in [1, 1],
    s0 + s1 in [0, 20]
  )");
  EXPECT_TRUE(map.RescaleSymbols());
  EXPECT_THAT(map, MatchIndexingMap(R"(
    (d0)[s0, s1] -> (d0 + s0 * 4 + s1 * 3 + 1),
    domain:
    d0 in [0, 7],
    s0 in [0, 2],
    s1 in [0, 4],
    s0 * 4 + s1 * 3 + 1 in [0, 20]
  )"));
}

TEST_F(IndexingMapTest, RangeEvaluatorClearCache) {
  IndexingMap map = Parse(R"(
    (d0) -> (d0),
    domain:
    d0 in [0, 9]
  )");
  SymbolicExpr d0 = CreateDimExpr(0, &symbolic_expr_context_);
  SymbolicExpr expr = d0 * 2;
  RangeEvaluator evaluator(map, &symbolic_expr_context_);
  EXPECT_EQ(evaluator.ComputeExpressionRange(expr), (Interval{0, 18}));

  map.AddConstraint(d0, Interval{0, 4});
  evaluator.ClearCache();
  EXPECT_EQ(evaluator.ComputeExpressionRange(expr), (Interval{0, 8}));

  map.AddConstraint(expr, Interval{2, 6});
  evaluator.ClearCache();
  EXPECT_EQ(evaluator.ComputeExpressionRange(expr), (Interval{2, 6}));
}

TEST_F(IndexingMapTest, SimplifyInvalidatesCachesAfterBoundUpdates) {
  IndexingMap indexing_map = Parse(R"(
    (d0) -> (d0),
    domain:
    d0 in [0, 100],
    d0 * 2 in [0, 20],
    d0 mod 16 in [0, 3],
    (d0 + 1) mod 8 in [0, 2]
  )");
  EXPECT_TRUE(indexing_map.Simplify());
  EXPECT_THAT(indexing_map, MatchIndexingMap(R"(
    (d0) -> (d0),
    domain:
    d0 in [0, 1]
  )"));
}

TEST_F(IndexingMapTest, MemoizesSharedDagSimplification) {
  SymbolicExpr d0 = CreateDimExpr(0, &symbolic_expr_context_);
  SymbolicExpr s0 = CreateSymbolExpr(0, &symbolic_expr_context_);
  // Two distinct moduli per level keep both diamond branches intact through
  // `Canonicalize`, exercising `GetUsedParameters`, `RangeEvaluator`, and
  // `SymbolicExprSimplifier` DAG memoization without unfolding 2^50 paths.
  SymbolicExpr dag = d0 + s0;
  for (int i = 0; i < 50; ++i) {
    dag = (dag % (100 + i)) + (dag % (200 + i));
  }
  UsedParameters used = GetUsedParameters({dag}, /*num_dims=*/1);
  EXPECT_THAT(used.dimension_ids, ElementsAre(0));
  EXPECT_THAT(used.symbol_ids, ElementsAre(0));

  IndexingMap dag_map = IndexingMap::FromTensorSizes(
      SymbolicMap::Get(&symbolic_expr_context_, 1, 1, {dag, dag % 4096}),
      /*dim_upper_bounds=*/{1000}, /*symbol_upper_bounds=*/{1000});
  EXPECT_EQ(dag_map.GetRangeEvaluator().ComputeExpressionRange(dag),
            (Interval{0, 396}));
  EXPECT_TRUE(dag_map.Simplify());
  EXPECT_EQ(dag_map.GetSymbolicMap().GetResult(0), dag);
  EXPECT_EQ(dag_map.GetSymbolicMap().GetResult(1), dag);
}

TEST_F(IndexingMapTest, IsSymbolConstrained) {
  SymbolicExpr d0 = CreateDimExpr(0, &symbolic_expr_context_);
  SymbolicExpr s0 = CreateSymbolExpr(0, &symbolic_expr_context_);
  SymbolicExpr s1 = CreateSymbolExpr(1, &symbolic_expr_context_);
  SymbolicExpr dag = d0 + s0;
  for (int i = 0; i < 50; ++i) {
    dag = (dag % (100 + i)) + (dag % (200 + i));
  }

  IndexingMap map = IndexingMap::FromTensorSizes(
      SymbolicMap::Get(&symbolic_expr_context_, 1, 2, {d0, s0, s1}),
      /*dim_upper_bounds=*/{1000}, /*symbol_upper_bounds=*/{1000, 1000});
  // A constraint mentioning only `d0` must not match `s0`.
  map.AddConstraint(d0 % 2, Interval{0, 0});
  EXPECT_FALSE(map.IsSymbolConstrained(0));
  EXPECT_FALSE(map.IsSymbolConstrained(1));

  // Exercises DAG memoization for present (`s0`) and absent (`s1`) symbols
  // without unfolding 2^50 paths.
  map.AddConstraint(dag, Interval{0, 100});
  EXPECT_TRUE(map.IsSymbolConstrained(0));
  EXPECT_FALSE(map.IsSymbolConstrained(1));

  // Sharing `visited` across constraints must still find `s1` in a later
  // constraint that reuses `dag`.
  map.AddConstraint(dag + s1, Interval{0, 200});
  EXPECT_TRUE(map.IsSymbolConstrained(1));
}

TEST_F(IndexingMapTest, SplitSumForDivisorPeelsSuffixAndSignedCancellingTail) {
  // `(d0 * 2^47 + d1 * 2^46 + ... + d47) // (3 * 2^45)` peels all 45 trailing
  // dimensions in one step to `(d0 * 4 + d1 * 2 + d2) // 3`.
  constexpr int kRank = 48;
  std::vector<int64_t> dim_sizes(kRank, 2);
  dim_sizes[0] = 3;
  SymbolicExpr linear = CreateSymbolicConstant(0, &symbolic_expr_context_);
  for (int i = 0; i < kRank; ++i) {
    linear = linear + CreateDimExpr(i, &symbolic_expr_context_) *
                          (int64_t{1} << (kRank - 1 - i));
  }
  constexpr int64_t kDiv = int64_t{3} * (int64_t{1} << (kRank - 3));
  IndexingMap suffix_map = IndexingMap::FromTensorSizes(
      SymbolicMap::Get(&symbolic_expr_context_, kRank, 0,
                       {linear.floorDiv(kDiv), linear % 24}),
      /*dim_upper_bounds=*/dim_sizes, /*symbol_upper_bounds=*/{});
  EXPECT_TRUE(suffix_map.Simplify());
  SymbolicExpr d0 = CreateDimExpr(0, &symbolic_expr_context_);
  SymbolicExpr d1 = CreateDimExpr(1, &symbolic_expr_context_);
  SymbolicExpr d2 = CreateDimExpr(2, &symbolic_expr_context_);
  EXPECT_EQ(suffix_map.GetSymbolicMap().GetResult(0),
            (d0 * 4 + d1 * 2 + d2).floorDiv(3));

  std::vector<int64_t> sample(kRank, 1);
  sample[0] = 2;
  EXPECT_EQ(suffix_map.GetSymbolicMap().Evaluate(sample, {}),
            (llvm::SmallVector<int64_t>{3, 23}));

  // Signed tail summands whose partial ranges exceed `[0, 5]` (or dip below 0)
  // still split when the complete tail range cancels into `[0, 5]`:
  // - `d1 * 2 - d2 * 2` in `[0, 4]` for `d1 in [2, 3], d2 in [1, 2]` (first
  //   summand `[4, 6]`).
  // - `d2 * -2 + d3 * 2` in `[0, 4]` for `d2 in [1, 2], d3 in [2, 3]` (first
  //   summand `[-4, -2]`).
  SymbolicExpr d3 = CreateDimExpr(3, &symbolic_expr_context_);
  SymbolicExpr pos_first = d0 * 6 + d1 * 2 - d2 * 2;
  SymbolicExpr neg_first = d0 * 6 - d2 * 2 + d3 * 2;
  IndexingMap signed_tail_map(
      SymbolicMap::Get(&symbolic_expr_context_, 4, 0,
                       {pos_first.floorDiv(12), pos_first % 12,
                        neg_first.floorDiv(12), neg_first % 12}),
      {IndexingMap::Variable{0, 7}, IndexingMap::Variable{2, 3},
       IndexingMap::Variable{1, 2}, IndexingMap::Variable{2, 3}},
      /*range_vars=*/{}, /*rt_vars=*/{});
  EXPECT_TRUE(signed_tail_map.Simplify());
  EXPECT_THAT(signed_tail_map.GetSymbolicMap().GetResults(),
              ElementsAre(d0.floorDiv(2), (d0 % 2) * 6 + d1 * 2 - d2 * 2,
                          d0.floorDiv(2), (d0 % 2) * 6 - d2 * 2 + d3 * 2));
}

TEST_F(IndexingMapTest,
       Simplify_DivAndModGcdFactoringForPointVariableProducts) {
  IndexingMap pos_point = Parse(R"(
    (d0, d1) -> ((d0 * d1) floordiv 9, (d0 * d1) mod 9),
    domain:
    d0 in [0, 10],
    d1 in [6, 6]
  )");
  EXPECT_TRUE(pos_point.Simplify());
  EXPECT_THAT(pos_point, MatchIndexingMap(R"(
    (d0, d1) -> ((d0 * 2) / 3, ((d0 * 2) mod 3) * 3),
    domain:
    d0 in [0, 10],
    d1 in [6, 6]
  )"));

  IndexingMap neg_point = Parse(R"(
    (d0, d1) -> ((d0 * d1) floordiv 9, (d0 * d1) mod 12),
    domain:
    d0 in [0, 10],
    d1 in [-6, -6]
  )");
  EXPECT_TRUE(neg_point.Simplify());
  EXPECT_THAT(neg_point, MatchIndexingMap(R"(
    (d0, d1) -> ((d0 * -2) / 3, (-d0 mod 2) * 6),
    domain:
    d0 in [0, 10],
    d1 in [-6, -6]
  )"));

  IndexingMap preserved = Parse(R"(
    (d0, d1) -> ((d0 * d1) floordiv 9, (d0 * d1) mod 12),
    domain:
    d0 in [0, 10],
    d1 in [-6, -6]
  )");
  EXPECT_TRUE(
      preserved.Simplify(IndexingMap::SimplifyPointDimensions::kPreserve));
  EXPECT_THAT(preserved, MatchIndexingMap(R"(
    (d0, d1) -> ((d0 * -2) / 3, (-d0 mod 2) * 6),
    domain:
    d0 in [0, 10],
    d1 in [-6, -6]
  )"));
}

TEST_F(IndexingMapTest, Simplify_DivAndModConstrainedMultiSummandTail) {
  IndexingMap constrained_tail = Parse(R"(
    (d0, d1, d2) -> ((d0 * 4 + d1 + d2) floordiv 8, (d0 * 4 + d1 + d2) mod 8),
    domain:
    d0 in [0, 10],
    d1 in [0, 3],
    d2 in [0, 3],
    d1 + d2 in [0, 3]
  )");
  EXPECT_TRUE(constrained_tail.Simplify());
  EXPECT_THAT(constrained_tail, MatchIndexingMap(R"(
    (d0, d1, d2) -> (d0 / 2, (d0 mod 2) * 4 + d1 + d2),
    domain:
    d0 in [0, 10],
    d1 in [0, 3],
    d2 in [0, 3],
    d1 + d2 in [0, 3]
  )"));

  IndexingMap shifted_tail = Parse(R"(
    (d0, d1, d2) -> (
      (d0 * 4 + d1 + d2 + 1) floordiv 8,
      (d0 * 4 + d1 + d2 + 1) mod 8
    ),
    domain:
    d0 in [0, 10],
    d1 in [0, 2],
    d2 in [0, 2],
    d1 + d2 in [0, 2]
  )");
  EXPECT_TRUE(shifted_tail.Simplify());
  EXPECT_THAT(shifted_tail, MatchIndexingMap(R"(
    (d0, d1, d2) -> (d0 / 2, (d0 mod 2) * 4 + d1 + d2 + 1),
    domain:
    d0 in [0, 10],
    d1 in [0, 2],
    d2 in [0, 2],
    d1 + d2 in [0, 2]
  )"));

  IndexingMap zero_tail = Parse(R"(
    (d0, d1, d2) -> ((d0 * 4 + d1 + d2) mod 8),
    domain:
    d0 in [0, 10],
    d1 in [0, 1],
    d2 in [0, 1],
    d1 + d2 in [0, 0]
  )");
  EXPECT_TRUE(zero_tail.Simplify());
  EXPECT_THAT(zero_tail, MatchIndexingMap(R"(
    (d0, d1, d2) -> ((d0 mod 2) * 4),
    domain:
    d0 in [0, 10],
    d1 in [0, 1],
    d2 in [0, 1],
    d1 + d2 in [0, 0]
  )"));

  IndexingMap nonzero_point_tail = Parse(R"(
    (d0, d1, d2) -> ((d0 * 6 + d1 + d2) floordiv 9),
    domain:
    d0 in [0, 10],
    d1 in [0, 3],
    d2 in [0, 3],
    d1 + d2 in [3, 3]
  )");
  EXPECT_TRUE(nonzero_point_tail.Simplify());
  EXPECT_THAT(nonzero_point_tail, MatchIndexingMap(R"(
    (d0, d1, d2) -> ((d0 * 2 + 1) / 3),
    domain:
    d0 in [0, 10],
    d1 in [0, 3],
    d2 in [0, 3],
    d1 + d2 in [3, 3]
  )"));
}

TEST_F(IndexingMapTest, ConstraintsSatisfiedRejectsOverflow) {
  constexpr int64_t kTwoPow40 = int64_t{1} << 40;
  IndexingMap map = Parse(R"(
    (d0) -> (d0), domain: d0 in [0, 1099511627776],
    d0 * 1099511627776 in [0, 100])");
  EXPECT_TRUE(map.ConstraintsSatisfied(
      {CreateSymbolicConstant(0, &symbolic_expr_context_)}, {}));
  // As `int64_t`, `2^40 * 2^40` wraps to 0.
  EXPECT_FALSE(map.ConstraintsSatisfied(
      {CreateSymbolicConstant(kTwoPow40, &symbolic_expr_context_)}, {}));
}

TEST_F(IndexingMapTest, SimplifyKeepsOverflowingExpressionWithCeilDiv) {
  IndexingMap map = Parse(R"(
    (d0, d1) -> (d0 * 4611686018427387904 + d0 * 4611686018427387904
                 + d1 ceildiv 2),
    domain: d0 in [0, 5], d1 in [0, 9],
    d0 * 4611686018427387904 + d0 * 4611686018427387904
      + d1 ceildiv 2 in [1, 5])");
  SymbolicExpr expr = map.GetSymbolicMap().GetResult(0);
  map.Simplify();
  EXPECT_EQ(map.GetSymbolicMap().GetResult(0), expr);
  // The constraint holds only for `d0 = 0` and `d1 ceildiv 2 >= 1`.
  EXPECT_EQ(map.GetDimensionBound(0), (Interval{0, 0}));
  EXPECT_EQ(map.GetDimensionBound(1), (Interval{1, 9}));
}

TEST_F(IndexingMapTest, RangeEvaluatorCeilDiv) {
  constexpr int64_t kInt64Min = std::numeric_limits<int64_t>::min();
  constexpr int64_t kInt64Max = std::numeric_limits<int64_t>::max();
  IndexingMap map = Parse(R"(
    (d0, d1, d2) -> (d0), domain: d0 in [-7, 9], d1 in [-8, 8],
    d2 in [-9223372036854775807, -9223372036854775807])");
  RangeEvaluator range_evaluator(map, &symbolic_expr_context_);
  SymbolicExpr d0 = CreateDimExpr(0, &symbolic_expr_context_);
  SymbolicExpr d1 = CreateDimExpr(1, &symbolic_expr_context_);
  SymbolicExpr d2 = CreateDimExpr(2, &symbolic_expr_context_);
  SymbolicExpr min = CreateSymbolicConstant(kInt64Min, &symbolic_expr_context_);
  EXPECT_EQ(range_evaluator.ComputeExpressionRange(d0.ceilDiv(4)),
            (Interval{-1, 3}));
  EXPECT_EQ(range_evaluator.ComputeExpressionRange(d0.ceilDiv(-4)),
            (Interval{-2, 2}));
  EXPECT_EQ(range_evaluator.ComputeExpressionRange(d1.ceilDiv(4)),
            (Interval{-2, 2}));
  EXPECT_EQ(range_evaluator.ComputeExpressionRange(d1.ceilDiv(-4)),
            (Interval{-2, 2}));
  EXPECT_EQ(range_evaluator.ComputeExpressionRange(d2.ceilDiv(2)),
            (Interval{kInt64Min, kInt64Min / 2 + 1}));
  EXPECT_EQ(range_evaluator.ComputeExpressionRange(min.ceilDiv(-1)),
            (Interval{kInt64Max, kInt64Max}));
}

TEST_F(IndexingMapTest, SimplifyOverflowingFloorDivByMinusOne) {
  // The dividend is `d0 * INT64_MIN`.
  IndexingMap map = Parse(R"(
    (d0) -> (d0), domain: d0 in [0, 1],
    (d0 * -4611686018427387904 * 2) floordiv -1 in [0, 9223372036854775807])");
  EXPECT_EQ(map.GetConstraintsCount(), 1);
  map.Simplify();
  EXPECT_FALSE(map.IsKnownEmpty());
  EXPECT_EQ(map.GetConstraintsCount(), 0);
}

}  // namespace
}  // namespace xla
