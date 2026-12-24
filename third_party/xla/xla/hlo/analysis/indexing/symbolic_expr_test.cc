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

#include "xla/hlo/analysis/indexing/symbolic_expr.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_set.h"
#include "absl/strings/string_view.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/hlo/analysis/indexing/indexing_test_utils.h"
#include "xla/hlo/analysis/indexing/symbolic_map.h"
#include "xla/hlo/analysis/indexing/symbolic_map_serialization.h"

namespace xla {
namespace {
using ::testing::Combine;
using ::testing::ElementsAre;
using ::testing::UnorderedElementsAre;
using ::testing::Values;

// Test fixture to hold the context for all tests.
struct SymbolicExprTest : public ::testing::Test {
 protected:
  SymbolicExprTest() {
    RegisterSymbolicExprStorage(&ctx);
    v0 = CreateSymbolicVariable(0, &ctx);
    v1 = CreateSymbolicVariable(1, &ctx);
    c0 = CreateSymbolicConstant(0, &ctx);
    c1 = CreateSymbolicConstant(1, &ctx);
    c3 = CreateSymbolicConstant(3, &ctx);
    c2 = CreateSymbolicConstant(2, &ctx);
    c5 = CreateSymbolicConstant(5, &ctx);
  }

  mlir::MLIRContext ctx;
  SymbolicExpr v0;
  SymbolicExpr v1;
  SymbolicExpr c0;
  SymbolicExpr c1;
  SymbolicExpr c3;
  SymbolicExpr c2;
  SymbolicExpr c5;
};

TEST_F(SymbolicExprTest, CreateAndPrint) {
  SymbolicExpr expr = (((v0 + 42) * v1.min(2).max(0)) / 2).ceilDiv(2);

  ASSERT_NE(expr, nullptr);
  EXPECT_THAT(
      expr.ToString(),
      MatchIndexingString("(((v0 + 42) * max(min(v1, 2), 0)) / 2) ceildiv 2"));
}

TEST_F(SymbolicExprTest, PrintWithVariableNames) {
  SymbolicExpr expr = v0 + v1;
  EXPECT_THAT(expr.ToString({"foo", "bar"}), MatchIndexingString("foo + bar"));
}

TEST_F(SymbolicExprTest, PrintWithDimAndSymbolNames) {
  SymbolicExpr expr = v0 + v1;
  EXPECT_THAT(expr.ToString({"foo"}, {"bar"}),
              MatchIndexingString("foo + bar"));
}

TEST_F(SymbolicExprTest, ConstantFolding) {
  // Expressions are simplified at creation if possible.
  EXPECT_EQ(c2 + c3, c5);
  EXPECT_EQ(c5 - c2, c3);
  EXPECT_EQ(c2 * c3, CreateSymbolicConstant(6, &ctx));
  EXPECT_EQ(c5 / c2, c2);
  EXPECT_EQ(c5 % c2, c1);
  EXPECT_EQ((-c2) / c5, -c1);
  EXPECT_EQ(c5.ceilDiv(c2), c3);
  EXPECT_EQ((-c2).ceilDiv(c5), c0);
  EXPECT_EQ(c2.min(c5), c2);
  EXPECT_EQ(c5.min(c2), c2);
  EXPECT_EQ(c2.max(c5), c5);
  EXPECT_EQ(c5.max(c2), c5);
  EXPECT_EQ(((c2 + c3) * c2).ceilDiv(c5), c2);
}

TEST_F(SymbolicExprTest, Evaluate) {
  SymbolicExpr expr = (((v0 + 42) * v1.min(2).max(0)) / 2).ceilDiv(2);

  // ((((5 + 42) * max(min(1, 2), 0)) / 2) ceildiv 2) = 23 ceildiv 2 = 12
  EXPECT_EQ(expr.Evaluate({5, 1}), 12);
}

TEST_F(SymbolicExprTest, SafeEvaluate) {
  SymbolicExpr expr = (((v0 + 42) * v1.min(2).max(0)) / 2).ceilDiv(2);

  // Normal execution.
  EXPECT_EQ(expr.SafeEvaluate({5, 1}), 12);

  // Division by zero.
  SymbolicExpr div_by_zero = v0 / 0;
  EXPECT_EQ(div_by_zero.SafeEvaluate({5}), std::nullopt);

  // Overflow in multiplication.
  SymbolicExpr overflow_mul = v0 * 2;
  EXPECT_EQ(overflow_mul.SafeEvaluate({std::numeric_limits<int64_t>::max()}),
            std::nullopt);
}

TEST_F(SymbolicExprTest, Evaluate_Invalid) {
  SymbolicExpr add = v0 + v1;

  EXPECT_DEATH(add.Evaluate({5}),
               "Evaluate has not provided a value for VariableID 1.");
}

using SymbolicExprDeathTest = SymbolicExprTest;

TEST_F(SymbolicExprDeathTest, SafeEvaluateInvalid) {
  SymbolicExpr add = v0 + v1;

  EXPECT_DEATH(add.SafeEvaluate({5}),
               "SafeEvaluate has not provided a value for VariableID 1.");
  EXPECT_DEATH(CreateSymbolicVariable(-1, &ctx).SafeEvaluate({5}),
               "SafeEvaluate has not provided a value for VariableID -1.");
  EXPECT_DEATH(((v0 / 0) + v1).SafeEvaluate({5}),
               "SafeEvaluate has not provided a value for VariableID 1.");
}

class SymbolicExprEvaluateDivModTest
    : public SymbolicExprTest,
      public ::testing::WithParamInterface<std::tuple<int64_t, int64_t>> {};

TEST_P(SymbolicExprEvaluateDivModTest, EvaluateDivMod) {
  const auto& params = GetParam();
  const int64_t numerator_val = std::get<0>(params);
  const int64_t denominator_val = std::get<1>(params);
  SymbolicExpr numerator = CreateSymbolicConstant(numerator_val, &ctx);
  SymbolicExpr denominator = CreateSymbolicConstant(denominator_val, &ctx);

  if (numerator_val % denominator_val == 0) {
    EXPECT_EQ((numerator % denominator).Evaluate({}), 0);
    EXPECT_EQ((numerator / denominator).Evaluate({}),
              numerator.ceilDiv(denominator).Evaluate({}));
  } else {
    EXPECT_GT((numerator % denominator).Evaluate({}), 0);
    EXPECT_EQ((numerator / denominator).Evaluate({}) + 1,
              numerator.ceilDiv(denominator).Evaluate({}));
  }
}

INSTANTIATE_TEST_SUITE_P(PositiveAndNegative, SymbolicExprEvaluateDivModTest,
                         Combine(Values(5, -5, 4, -4), Values(2, -2)));

TEST_F(SymbolicExprTest, ReplaceVariables) {
  SymbolicExpr expr_to_sub = ParseSymbolicExpr("(v0 + v1)", &ctx);
  std::vector<SymbolicExpr> substitutions{{},
                                          ParseSymbolicExpr("(v2 * 10)", &ctx)};
  SymbolicExpr result = expr_to_sub.ReplaceVariables(substitutions);
  EXPECT_EQ(result.ToString(), "v0 + v2 * 10");
}

TEST_F(SymbolicExprTest, ReplaceDims) {
  SymbolicExpr d0 = CreateDimExpr(0, &ctx);
  SymbolicExpr s0 = CreateSymbolExpr(0, /*num_dims=*/1, &ctx);
  SymbolicExpr s1 = CreateSymbolExpr(2, /*num_dims=*/1, &ctx);
  SymbolicExpr expr_to_sub = (d0 + s0 * 2) * s1;

  EXPECT_EQ(expr_to_sub.ReplaceDimsAndSymbols({d0 + s1}),
            ((d0 + s1) + s0 * 2) * s1);
  EXPECT_EQ(expr_to_sub.ReplaceDimsAndSymbols({d0 + s1}, {},
                                              /*num_old_dims=*/1,
                                              /*num_new_dims=*/1),
            ((d0 + s1) + s0 * 2) * s1);
}

TEST_F(SymbolicExprTest, ReplaceDimsWithShiftedSymbols) {
  SymbolicExpr d0 = CreateDimExpr(0, &ctx);
  SymbolicExpr s0 = CreateSymbolExpr(0, /*num_dims=*/1, &ctx);
  SymbolicExpr s1 = CreateSymbolExpr(1, /*num_dims=*/1, &ctx);
  SymbolicExpr c7 = CreateSymbolicConstant(7, &ctx);
  SymbolicExpr expr_to_sub = (s0 * 2 + d0) * s1;
  SymbolicExpr result = expr_to_sub.ReplaceDimsAndSymbols(
      {c7}, {}, /*num_old_dims=*/1, /*num_new_dims=*/0);
  // Dimensions are replaced and symbols are shifted.
  SymbolicExpr new_s0 = CreateSymbolExpr(0, /*num_dims=*/0, &ctx);
  SymbolicExpr new_s1 = CreateSymbolExpr(1, /*num_dims=*/0, &ctx);
  EXPECT_EQ(result, (new_s0 * 2 + c7) * new_s1);

  // Unreplaced dimensions are preserved and symbols are shifted.
  SymbolicExpr expanded_s0 = CreateSymbolExpr(0, /*num_dims=*/2, &ctx);
  SymbolicExpr expanded_s1 = CreateSymbolExpr(1, /*num_dims=*/2, &ctx);
  EXPECT_EQ(expr_to_sub.ReplaceDimsAndSymbols({}, {}, /*num_old_dims=*/1,
                                              /*num_new_dims=*/2),
            (expanded_s0 * 2 + d0) * expanded_s1);
}

TEST_F(SymbolicExprTest, ReplaceSymbols) {
  SymbolicExpr d0 = CreateDimExpr(0, &ctx);
  SymbolicExpr s0 = CreateSymbolExpr(0, /*num_dims=*/1, &ctx);
  SymbolicExpr s1 = CreateSymbolExpr(1, /*num_dims=*/1, &ctx);
  SymbolicExpr c7 = CreateSymbolicConstant(7, &ctx);
  SymbolicExpr expr_to_sub = (d0 + s0 * 2) * s1;
  SymbolicExpr result =
      expr_to_sub.ReplaceDimsAndSymbols({}, {d0, c7}, /*num_old_dims=*/1);
  EXPECT_EQ(result, (d0 + (d0 * 2)) * c7);
}

TEST_F(SymbolicExprTest, ReplaceDimsAndSymbols) {
  SymbolicExpr d0 = CreateDimExpr(0, &ctx);
  SymbolicExpr s0 = CreateSymbolExpr(0, /*num_dims=*/1, &ctx);
  SymbolicExpr s1 = CreateSymbolExpr(1, /*num_dims=*/1, &ctx);
  SymbolicExpr c7 = CreateSymbolicConstant(7, &ctx);
  SymbolicExpr expr_to_sub = (d0 + s0 * 2) * s1;
  SymbolicExpr result = expr_to_sub.ReplaceDimsAndSymbols({s0}, {d0, c7});
  EXPECT_EQ(result, (s0 + (d0 * 2)) * c7);
}

TEST_F(SymbolicExprTest, UniquingWorks) {
  SymbolicExpr c1 = CreateSymbolicConstant(42, &ctx);
  SymbolicExpr c2 = CreateSymbolicConstant(42, &ctx);
  EXPECT_EQ(c1, c2);
  SymbolicExpr c3 = CreateSymbolicConstant(99, &ctx);
  EXPECT_NE(c1, c3);

  SymbolicExpr add1 = v0 + 42;
  SymbolicExpr add2 = v0 + 42;
  EXPECT_EQ(add1, add2);
  SymbolicExpr add3 = v0 + 99;
  EXPECT_NE(add1, add3);
}

TEST_F(SymbolicExprTest, UniquingDoesNotCrashWithCombinedAffineExpr) {
  mlir::AffineExpr affine_expr = mlir::getAffineDimExpr(0, &ctx);
  SymbolicExpr c1 = CreateSymbolicConstant(42, &ctx);
  EXPECT_EQ(affine_expr, mlir::getAffineDimExpr(0, &ctx));
  EXPECT_EQ(c1, CreateSymbolicConstant(42, &ctx));
}

TEST_F(SymbolicExprTest, Replace) {
  SymbolicExpr d0 = CreateSymbolicVariable(0, &ctx);
  SymbolicExpr d1 = CreateSymbolicVariable(1, &ctx);
  SymbolicExpr c2 = CreateSymbolicConstant(2, &ctx);
  SymbolicExpr c5 = CreateSymbolicConstant(5, &ctx);

  SymbolicExpr expr = (d0 + c2) * (d1 + c2);
  EXPECT_EQ(expr.Replace(d0 + c2, d0 + c5), ((d0 + c5) * (d1 + c2)));
  EXPECT_EQ(expr.Replace(d1, d0), (d0 + c2) * (d0 + c2));
  EXPECT_EQ(expr.Replace(c2, c5), (d0 + c5) * (d1 + c5));
  EXPECT_EQ(expr.Replace(expr, c2), c2);
  EXPECT_EQ(expr.Replace(d1, d1), expr);
  EXPECT_EQ(expr.Replace(CreateSymbolicConstant(42, &ctx), d1), expr);
}

TEST_F(SymbolicExprTest, ReplaceWithMap) {
  SymbolicExpr d0 = CreateSymbolicVariable(0, &ctx);
  SymbolicExpr d1 = CreateSymbolicVariable(1, &ctx);
  SymbolicExpr c2 = CreateSymbolicConstant(2, &ctx);
  SymbolicExpr c5 = CreateSymbolicConstant(5, &ctx);

  SymbolicExpr expr = (d0 + c2) * (d1 + c2);

  llvm::DenseMap<SymbolicExpr, SymbolicExpr> replace_expression;
  replace_expression[d0 + c2] = (d0 + c5);
  replace_expression[d1] = d0;
  EXPECT_EQ(expr.Replace(replace_expression), (d0 + c5) * (d0 + c2));

  llvm::DenseMap<SymbolicExpr, SymbolicExpr> replace_constant;
  replace_constant[c2] = d0;
  EXPECT_EQ(expr.Replace(replace_constant), (d0 + d0) * (d1 + d0));

  llvm::DenseMap<SymbolicExpr, SymbolicExpr> swap_variables;
  swap_variables[d0] = d1;
  swap_variables[d1] = d0;
  EXPECT_EQ(expr.Replace(swap_variables), (d1 + c2) * (d0 + c2));

  llvm::DenseMap<SymbolicExpr, SymbolicExpr> no_change;
  no_change[CreateSymbolicVariable(99, &ctx)] = c5;
  EXPECT_EQ(expr.Replace(no_change), expr);
}

TEST_F(SymbolicExprTest, BasicSimplificationsAtCreationTime) {
  auto c0 = CreateSymbolicConstant(0, &ctx);
  auto c1 = CreateSymbolicConstant(1, &ctx);
  auto c3 = CreateSymbolicConstant(3, &ctx);

  // x + 0 = x
  EXPECT_EQ(v0 + 0, v0);
  EXPECT_EQ(0 + v0, v0);
  EXPECT_EQ(2 + c1, c3);

  // x * 0 = 0
  EXPECT_EQ(v0 * c0, c0);
  EXPECT_EQ(c0 * v0, c0);
  EXPECT_EQ(c2 * c0, c0);

  // v1 + v0 is not automatically canonicalized to v0 + v1.
  EXPECT_NE(v1 + v0, v0 + v1);

  // x * 1 = x
  EXPECT_EQ(v0 * c1, v0);
  EXPECT_EQ(c1 * v0, v0);
  EXPECT_EQ(c2 * c1, c2);

  // Associativity: (X * C1) * C2 = X * (C1 * C2)
  EXPECT_EQ(((v0 * 2) * 3), v0 * 6);

  // x / 1 = x
  EXPECT_EQ(v0 / c1, v0);

  // Mod 1 simplification.
  EXPECT_EQ(v0 % 1, c0);
}

TEST_F(SymbolicExprTest, Canonicalization_Basic) {
  SymbolicExpr constants = (c2 * 3) + 5;
  EXPECT_EQ(constants.Canonicalize().ToString(), "11");

  SymbolicExpr constants_div_mod = (c5 / c2) % -3;
  EXPECT_EQ(constants_div_mod.Canonicalize().ToString(), "2");

  SymbolicExpr add_commutativity = c2 + v0;
  EXPECT_EQ(add_commutativity.Canonicalize().ToString(), "v0 + 2");

  SymbolicExpr neutral_element = (v0 + 0) * 1 + (v1 * 0);
  EXPECT_EQ(neutral_element.Canonicalize().ToString(), "v0");

  SymbolicExpr add_combining_constants = (c2 + v0) + 3;
  EXPECT_EQ(add_combining_constants.Canonicalize().ToString(), "v0 + 5");

  SymbolicExpr mul_combining_constants = (c2 * v0) * -1;
  EXPECT_EQ(mul_combining_constants.Canonicalize().ToString(), "v0 * -2");

  SymbolicExpr combination = (v0 * 3) + (v0 * 2);
  EXPECT_EQ(combination.Canonicalize().ToString(), "v0 * 5");

  SymbolicExpr subtraction = (v0 * 5) - (v0 * 2);
  EXPECT_EQ(subtraction.Canonicalize().ToString(), "v0 * 3");

  SymbolicExpr subtraction_with_zero = (v0 * 5) - 0;
  EXPECT_EQ(subtraction_with_zero.Canonicalize().ToString(), "v0 * 5");

  SymbolicExpr equal_subtraction = (v0 * 5) - (v0 * 5);
  EXPECT_EQ(equal_subtraction.Canonicalize().ToString(), "0");

  SymbolicExpr distribute_mul_over_add = (v0 + 2) * 3;
  EXPECT_EQ(distribute_mul_over_add.Canonicalize().ToString(), "v0 * 3 + 6");

  SymbolicExpr term_sorting = (v1 * 3) + (v0 * 2);
  EXPECT_EQ(term_sorting.Canonicalize().ToString(), "v0 * 2 + v1 * 3");

  SymbolicExpr add_associativity_and_commutativity = v0 + v1 + v0 + v1;
  EXPECT_EQ(add_associativity_and_commutativity.Canonicalize().ToString(),
            "v0 * 2 + v1 * 2");

  SymbolicExpr mul_constants_to_right = v0 * 2 * v1;
  EXPECT_EQ(mul_constants_to_right.Canonicalize().ToString(), "v0 * v1 * 2");

  SymbolicExpr complex_expression = ((v1 * 2) + 5) + ((v0 - v1) * 3);
  EXPECT_EQ(complex_expression.Canonicalize().ToString(), "v0 * 3 - v1 + 5");

  SymbolicExpr nested_dist = (c2 * (v0 + 1) + 3) * 4;
  EXPECT_EQ(nested_dist.Canonicalize().ToString(), "v0 * 8 + 20");
}

TEST_F(SymbolicExprTest, Canonicalization_MinMax) {
  // Min - Max
  EXPECT_EQ((c2.min(5) + c2.max(7)).Canonicalize().ToString(), "9");
  EXPECT_EQ((v0.max(v0)).Canonicalize().ToString(), "v0");
  EXPECT_EQ((v0.min(v0)).Canonicalize().ToString(), "v0");
  EXPECT_EQ((v0.max(v0 + 1)).Canonicalize().ToString(), "v0 + 1");
  EXPECT_EQ((v0.min(v0 - 1)).Canonicalize().ToString(), "v0 - 1");
  EXPECT_EQ((v0.min(v1) + v0.min(v1)).Canonicalize().ToString(),
            "min(v0, v1) * 2");

  constexpr int64_t kMin = std::numeric_limits<int64_t>::min();
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
  EXPECT_EQ(((v0 - 2).min(v0 + kMax)).Canonicalize(), (v0 - 2).Canonicalize());
  EXPECT_EQ(((v0 - 2).max(v0 + kMax)).Canonicalize(),
            (v0 + kMax).Canonicalize());
  EXPECT_EQ(((v0 + kMin).min(v0 + 1)).Canonicalize(),
            (v0 + kMin).Canonicalize());
  EXPECT_EQ(((v0 + kMin).max(v0 + 1)).Canonicalize(), (v0 + 1).Canonicalize());
}

TEST_F(SymbolicExprTest, Canonicalization_DivMod) {
  // FloorDiv, CeilDiv, and Mod simplifications.
  EXPECT_EQ((v0 / 1).Canonicalize().ToString(), "v0");
  EXPECT_EQ((v0.ceilDiv(1)).Canonicalize().ToString(), "v0");
  EXPECT_EQ((v0 % 1).Canonicalize().ToString(), "0");

  EXPECT_EQ(((v0 * 8) / 4).Canonicalize().ToString(), "v0 * 2");
  EXPECT_EQ(((v0 * 8).ceilDiv(4)).Canonicalize().ToString(), "v0 * 2");
  EXPECT_EQ(((v0 * 8 + 3) / 4).Canonicalize().ToString(), "v0 * 2");
  EXPECT_EQ(((v0 * 8 + 3).ceilDiv(4)).Canonicalize().ToString(), "v0 * 2 + 1");

  EXPECT_EQ(((v0 * 8 + 4) / 4).Canonicalize().ToString(), "v0 * 2 + 1");
  EXPECT_EQ(((v0 * 8 + 4).ceilDiv(4)).Canonicalize().ToString(), "v0 * 2 + 1");

  EXPECT_EQ(((v0 * 8) % 4).Canonicalize().ToString(), "0");
  EXPECT_EQ(((v0 * 8 + 3) % 4).Canonicalize().ToString(), "3");
  EXPECT_EQ(((v0 * 2 + v1) % 2).Canonicalize().ToString(), "v1 mod 2");

  // Mod of Mod simplification
  EXPECT_EQ(((v0 % 21) % 7).Canonicalize().ToString(), "v0 mod 7");
  EXPECT_EQ(((v0 % 20) % 7).Canonicalize().ToString(), "v0 mod 20 mod 7");

  // Pattern: (X floordiv C) * C + X mod C -> X
  EXPECT_EQ(((v0 / 16 * 16) + (v0 % 16)).Canonicalize().ToString(), "v0");

  // Common-factor division and remainder (mul < divisor).
  EXPECT_EQ(((v0 * 128) / 1024).Canonicalize().ToString(), "v0 / 8");
  EXPECT_EQ(((v0 * 128) % 1024).Canonicalize().ToString(), "(v0 mod 8) * 128");

  // Pattern: (X floordiv C) * (C * Y) + (X mod C) * Y -> X * Y (Y > 1).
  EXPECT_EQ((((v0 / 8) * 1024) + ((v0 % 8) * 128)).Canonicalize().ToString(),
            "v0 * 128");

  // Test ceilDiv with negative divisor.
  EXPECT_EQ((v0.ceilDiv(-1)).Canonicalize().ToString(), "-v0");
  EXPECT_EQ((v0.ceilDiv(-2)).Canonicalize().ToString(), "-(v0 / 2)");
  EXPECT_EQ(((v0 * 6) / -3).Canonicalize().ToString(), "v0 * -2");
  EXPECT_EQ(((v0 * 6).ceilDiv(-3)).Canonicalize().ToString(), "v0 * -2");

  // (x + c)/d = x/d + c/d, c < gcd(x, d).
  EXPECT_EQ(((v0 * 4 + 3) / 8).Canonicalize().ToString(), "v0 / 2");
  // TODO: goncharov - (x * a + c * a) / b should be simplified to
  // (x + c) * a / b.
  EXPECT_EQ(((v0 * 4 + 4) / 8).Canonicalize().ToString(), "(v0 * 4 + 4) / 8");
  EXPECT_EQ(((v0 * 4 + 5) / 8).Canonicalize().ToString(), "(v0 * 4 + 5) / 8");
  // -5 % 8 == 3.
  EXPECT_EQ(((v0 * 4 - 5) / 8).Canonicalize().ToString(), "v0 / 2 - 1");
  EXPECT_EQ(((v0 * 4 + 3 + 8 * 3) / 8).Canonicalize().ToString(), "v0 / 2 + 3");
  EXPECT_EQ(((v0 * 4 + 1) / 5).Canonicalize().ToString(), "(v0 * 4 + 1) / 5");
  EXPECT_EQ((-(v0 / 2) + (v0 * 4 + 1) / 8).Canonicalize().ToString(), "0");
  EXPECT_EQ((((v0 * 4) + (v1 * 2) + 1) / 8).Canonicalize().ToString(),
            "(v0 * 4 + v1 * 2) / 8");
  EXPECT_EQ((((v0 * 4) + (v1 * 2) + 2) / 8).Canonicalize().ToString(),
            "(v0 * 4 + v1 * 2 + 2) / 8");
  EXPECT_EQ((-(v0 / 2) + ((v0 * 4) - 5) / 8).Canonicalize().ToString(), "-1");
  // Same for negative divisor.
  EXPECT_EQ(((v0 * 4 - 3) / -8).Canonicalize().ToString(), "v0 / -2");
  EXPECT_EQ(((v0 * 4 - 4) / -8).Canonicalize().ToString(), "(v0 * 4 - 4) / -8");
  EXPECT_EQ(((v0 * 4 + 5) / -8).Canonicalize().ToString(), "v0 / -2 - 1");
}

TEST_F(SymbolicExprTest, Walk) {
  SymbolicExpr expr = (v0 + 42) * v1;
  std::vector<std::string> visited_exprs;
  expr.Walk([&](SymbolicExpr e) { visited_exprs.push_back(e.ToString()); });

  EXPECT_THAT(visited_exprs, ::testing::ElementsAre("v0", "42", "v0 + 42", "v1",
                                                    "(v0 + 42) * v1"));
}

TEST_F(SymbolicExprTest, IsMultipleOf) {
  EXPECT_TRUE(CreateSymbolicConstant(10, &ctx).IsMultipleOf(5));
  EXPECT_FALSE(CreateSymbolicConstant(11, &ctx).IsMultipleOf(5));
  EXPECT_TRUE((v0 * 5).IsMultipleOf(5));
  EXPECT_TRUE((5 * v0).IsMultipleOf(5));
  EXPECT_TRUE((v0 * 2 * 3).IsMultipleOf(6));
  EXPECT_FALSE((v0 * 2 + 1).IsMultipleOf(2));
  EXPECT_TRUE(((v0 * 2) + (v1 * 4)).IsMultipleOf(2));
  EXPECT_FALSE(v0.IsMultipleOf(2));
  EXPECT_TRUE((v0 % 10).IsMultipleOf(1));
  EXPECT_TRUE(((v0 * 6).min(v1 * 4)).IsMultipleOf(2));
  EXPECT_FALSE(((v0 * 6).min(v1 * 4)).IsMultipleOf(3));
  EXPECT_TRUE(((v0 * 6).max(v1 * 4)).IsMultipleOf(2));
  EXPECT_FALSE(((v0 * 6).max(v1 * 4)).IsMultipleOf(3));
  EXPECT_TRUE(((v0 * 10) / 5).IsMultipleOf(2));
  EXPECT_FALSE(((v0 * 10) / 2).IsMultipleOf(2));
  EXPECT_FALSE(((v0 * 10) / v1).IsMultipleOf(2));
  EXPECT_TRUE(((v0 * 10).ceilDiv(5)).IsMultipleOf(2));
  EXPECT_FALSE(((v0 * 10).ceilDiv(2)).IsMultipleOf(2));
}

TEST_F(SymbolicExprTest, TryGetAndIsConstantValue) {
  EXPECT_EQ(SymbolicExpr().TryGetConstantValue(), std::nullopt);
  EXPECT_FALSE(SymbolicExpr().IsConstantValue(0));

  EXPECT_EQ(c5.TryGetConstantValue(), 5);
  EXPECT_TRUE(c5.IsConstantValue(5));
  EXPECT_FALSE(c5.IsConstantValue(3));

  SymbolicExpr simplifies_to_const = (v0 - v0) + 5;
  EXPECT_EQ(simplifies_to_const.TryGetConstantValue(), 5);
  EXPECT_TRUE(simplifies_to_const.IsConstantValue(5));
  EXPECT_FALSE(simplifies_to_const.IsConstantValue(0));

  EXPECT_EQ(v0.TryGetConstantValue(), std::nullopt);
  EXPECT_FALSE(v0.IsConstantValue(0));
  EXPECT_EQ((v0 + 1).TryGetConstantValue(), std::nullopt);
  EXPECT_FALSE((v0 + 1).IsConstantValue(1));
}

TEST_F(SymbolicExprTest, CanonicalizeDeeplyNestedMinMaxIsLinear) {
  SymbolicExpr expr = CreateSymbolicConstant(100, &ctx);
  for (int i = 0; i < 30; ++i) {
    SymbolicExpr offset = CreateSymbolicVariable(i, &ctx);
    expr = (expr - offset).min(64).max(0);
  }
  EXPECT_EQ(expr.TryGetConstantValue(), std::nullopt);
  SymbolicExpr canonical = expr.Canonicalize();
  EXPECT_EQ(canonical.GetType(), SymbolicExprType::kMax);
  // With all offsets = 1: step 0 clamps 100 - 1 = 99 to 64, then 29 steps
  // subtract 1 each -> 64 - 29 = 35.
  EXPECT_EQ(canonical.Evaluate(std::vector<int64_t>(30, 1)), 35);
  // With all offsets = 3: drops below 0 and clamps to 0.
  EXPECT_EQ(canonical.Evaluate(std::vector<int64_t>(30, 3)), 0);
}

TEST_F(SymbolicExprTest, CanonicalizeDeeplyNestedSymbolicMinMaxIsLinear) {
  SymbolicExpr upper = v1;
  SymbolicExpr lower = CreateSymbolicVariable(2, &ctx);
  SymbolicExpr expr = CreateSymbolicConstant(100, &ctx);
  for (int i = 0; i < 30; ++i) {
    expr = (expr - v0).min(upper).max(lower);
  }
  SymbolicExpr canonical = expr.Canonicalize();
  EXPECT_EQ(canonical.GetType(), SymbolicExprType::kMax);
  EXPECT_EQ(canonical.Evaluate({1, 64, 0}), 35);
  EXPECT_EQ(canonical.Evaluate({3, 64, 0}), 0);
}

TEST_F(SymbolicExprTest, WalkVisitsUniqueNodesInPostorder) {
  SymbolicExpr shared = v0 + 1;
  SymbolicExpr expr = shared + shared;
  std::vector<std::string> visited_exprs;
  expr.Walk([&](SymbolicExpr e) { visited_exprs.push_back(e.ToString()); });

  EXPECT_THAT(visited_exprs,
              ElementsAre("v0", "1", "v0 + 1", "v0 + 1 + v0 + 1"));
}

TEST_F(SymbolicExprTest, SharedDagTraversalsAreLinear) {
  // Build a depth-50 shared DAG (2^50 paths if traversed as a tree).
  SymbolicExpr expr = v0 * 2;
  for (int i = 0; i < 50; ++i) {
    expr = expr.max(expr);
  }

  EXPECT_EQ(expr.Canonicalize(), v0 * 2);
  EXPECT_EQ(expr.Evaluate({3}), 6);
  EXPECT_EQ(expr.SafeEvaluate({3}), 6);
  EXPECT_TRUE(expr.IsFunctionOfVariable(0));
  EXPECT_FALSE(expr.IsFunctionOfVariable(1));

  llvm::DenseSet<VariableID> used_vars;
  expr.GetUsedVariables(used_vars);
  EXPECT_THAT(used_vars, UnorderedElementsAre(0));

  int visited_count = 0;
  expr.Walk([&](SymbolicExpr) { ++visited_count; });
  EXPECT_EQ(visited_count, 53);

  EXPECT_TRUE(expr.IsMultipleOf(2));
  EXPECT_FALSE(expr.IsMultipleOf(3));

  SymbolicExpr replaced = expr.ReplaceVariables({v1});
  EXPECT_EQ(replaced.Evaluate({0, 5}), 10);
  SymbolicExpr replaced_single = expr.Replace(v0, v1);
  EXPECT_EQ(replaced_single.Evaluate({0, 7}), 14);
  llvm::DenseMap<SymbolicExpr, SymbolicExpr> replacements{{v0, v1}};
  SymbolicExpr replaced_map = expr.Replace(replacements);
  EXPECT_EQ(replaced_map.Evaluate({0, 9}), 18);
  SymbolicExpr expr_copy = expr;
  EXPECT_FALSE(expr < expr_copy);
}

TEST_F(SymbolicExprTest, Hashing) {
  absl::flat_hash_set<SymbolicExpr> set;

  SymbolicExpr c42_1 = CreateSymbolicConstant(42, &ctx);
  SymbolicExpr c42_2 = CreateSymbolicConstant(42, &ctx);
  SymbolicExpr c3 = CreateSymbolicConstant(3, &ctx);

  set.insert(c42_1);
  set.insert(c42_2);
  set.insert(c3);
  EXPECT_EQ(set.size(), 2);

  SymbolicExpr v0_1 = CreateSymbolicVariable(0, &ctx);
  SymbolicExpr v0_2 = CreateSymbolicVariable(0, &ctx);
  SymbolicExpr v1 = CreateSymbolicVariable(1, &ctx);

  set.insert(v0_1);
  set.insert(v0_2);
  set.insert(v1);
  EXPECT_EQ(set.size(), 4);

  SymbolicExpr add1 = v0_1 + c42_1;
  SymbolicExpr add2 = v0_2 + c42_2;
  SymbolicExpr add3 = v1 + c3;

  set.insert(add1);
  set.insert(add2);
  set.insert(add3);
  EXPECT_EQ(set.size(), 6);
}

TEST_F(SymbolicExprTest, WalkVisitsSharedDagNodesOnceInPostorder) {
  SymbolicExpr shared = v0 + c2;
  SymbolicExpr expr = (shared * v1) + shared;
  std::vector<SymbolicExpr> visited_exprs;
  expr.Walk([&](SymbolicExpr e) { visited_exprs.push_back(e); });
  EXPECT_THAT(visited_exprs,
              ElementsAre(v0, c2, shared, v1, shared * v1, expr));
}

TEST_F(SymbolicExprTest, IsFunctionOfVariableReusesVisitedSet) {
  SymbolicExpr shared = v0 + c2;
  SymbolicExpr with_v1 = shared + v1;
  SymbolicExpr::VisitedSet visited;
  EXPECT_FALSE(shared.IsFunctionOfVariable(1, visited));
  EXPECT_TRUE((with_v1 * c2).IsFunctionOfVariable(1, visited));
  EXPECT_TRUE((with_v1 + c2).IsFunctionOfVariable(1, visited));
  EXPECT_FALSE((shared * c2).IsFunctionOfVariable(1, visited));
}

TEST_F(SymbolicExprTest, SharedDagTraversalsAreLinearInUniqueNodes) {
  // Depth-50 additive diamond has 2^50 unfolded leaves and 51 unique nodes.
  SymbolicExpr add_dag = v0;
  for (int i = 0; i < 50; ++i) {
    add_dag = add_dag + add_dag;
  }
  constexpr int64_t kScale = int64_t{1} << 50;
  EXPECT_EQ(add_dag.Evaluate({3}), 3 * kScale);
  EXPECT_EQ(add_dag.SafeEvaluate({3}), 3 * kScale);
  EXPECT_EQ(add_dag.Replace(v0, v1).Evaluate({0, 2}), 2 * kScale);
  EXPECT_EQ(add_dag.ReplaceDimsAndSymbols({v1}, {}, 2, 2).Evaluate({0, 2}),
            2 * kScale);
  EXPECT_TRUE(add_dag.IsFunctionOfVariable(0));
  EXPECT_FALSE(add_dag.IsFunctionOfVariable(1));
  SymbolicExpr add_dag_copy = add_dag;
  EXPECT_FALSE(add_dag < add_dag_copy);

  llvm::DenseSet<VariableID> used_vars;
  add_dag.GetUsedVariables(used_vars);
  EXPECT_EQ(used_vars.size(), 1);
  EXPECT_TRUE(used_vars.contains(0));

  int64_t visited = 0;
  add_dag.Walk([&](SymbolicExpr) { ++visited; });
  EXPECT_EQ(visited, 51);

  SymbolicMap map = SymbolicMap::Get(&ctx, 2, 0, {add_dag, add_dag + 1});
  EXPECT_EQ(map.Evaluate({3, 0}),
            (llvm::SmallVector<int64_t>{3 * kScale, 3 * kScale + 1}));
  EXPECT_EQ(map.Replace(v0, v1).Evaluate({0, 2}),
            (llvm::SmallVector<int64_t>{2 * kScale, 2 * kScale + 1}));
  EXPECT_TRUE(map.IsFunctionOfDim(0));
  EXPECT_FALSE(map.IsFunctionOfDim(1));
  EXPECT_TRUE(
      SymbolicMap::Get(&ctx, 2, 0, {add_dag, add_dag + v1}).IsFunctionOfDim(1));
  llvm::SmallBitVector unused_dims = GetUnusedDimensionsBitVector(map);
  EXPECT_FALSE(unused_dims[0]);
  EXPECT_TRUE(unused_dims[1]);

  // Depth-50 additive diamond over a multiple of 6 exercises memoized
  // `GetLargestKnownDivisor` without unfolding 2^50 paths.
  SymbolicExpr even_dag = v0 * 6;
  for (int i = 0; i < 50; ++i) {
    even_dag = even_dag + even_dag;
  }
  EXPECT_TRUE(even_dag.IsMultipleOf(6));
  EXPECT_FALSE(even_dag.IsMultipleOf(5));
}

TEST_F(SymbolicExprTest, CanonicalizeProductOfSymbolicSumsStaysFactored) {
  // Mirrors symbolic reshape expand-then-collapse tile sizes: product of R
  // three-term symbolic sums would expand into 3^R monomials if distributed.
  constexpr int kRank = 24;
  SymbolicExpr prod = CreateSymbolicConstant(1, &ctx);
  std::vector<int64_t> values(2 * kRank);
  int64_t expected = 1;
  for (int i = 0; i < kRank; ++i) {
    SymbolicExpr u = CreateSymbolicVariable(2 * i, &ctx);
    SymbolicExpr o = CreateSymbolicVariable(2 * i + 1, &ctx);
    prod = prod * (u - o + 1);
    values[2 * i] = i + 3;
    values[2 * i + 1] = i + 1;
    expected *= 3;
  }

  SymbolicExpr canonical = prod.Canonicalize();
  EXPECT_EQ(canonical, canonical.Canonicalize());
  EXPECT_EQ(canonical.Evaluate(values), expected);

  int64_t unique_nodes = 0;
  canonical.Walk([&](SymbolicExpr) { ++unique_nodes; });
  EXPECT_LT(unique_nodes, 10 * kRank);
}

TEST_F(SymbolicExprTest, SharedDagCanonicalizationIsLinearInUniqueNodes) {
  SymbolicExpr add_dag = v0;
  for (int i = 0; i < 50; ++i) {
    add_dag = add_dag + add_dag;
  }
  EXPECT_EQ(add_dag.Canonicalize(), v0 * (int64_t{1} << 50));

  // Depth-40 min/max chain exercises O(1) constant-diff canonicalization.
  SymbolicExpr mm = v0;
  for (int i = 1; i <= 40; ++i) {
    mm = (mm - 1).min(100 + i * 8).max(0);
  }
  SymbolicExpr mm_canon = mm.Canonicalize();
  EXPECT_EQ(mm_canon, mm_canon.Canonicalize());
  EXPECT_EQ(mm_canon.Evaluate({50}), 10);
}

TEST_F(SymbolicExprTest, HighRankMixedRadixCanonicalizationAndNegation) {
  constexpr int kRank = 48;
  SymbolicExpr sum = CreateSymbolicConstant(0, &ctx);
  SymbolicExpr neg_sum = CreateSymbolicConstant(0, &ctx);
  SymbolicExpr rem = v0;
  for (int i = 0; i < kRank; ++i) {
    int64_t stride = int64_t{1} << (kRank - 1 - i);
    sum = sum + (rem / stride) * stride;
    neg_sum = neg_sum + (rem / stride) * -stride;
    rem = rem % stride;
  }
  EXPECT_EQ(sum.Canonicalize(), v0);
  EXPECT_EQ((-sum).Canonicalize(), v0 * -1);
  // Keep `sum * -1` and `sum * -2` uncanonicalized inside an outer `kAdd` so
  // `CollectAdditiveDagTerms` propagates negative weights and
  // `CanonicalizeWeightedTerms` collapses negative-coefficient `div`/`mod`
  // pairs directly (unlike `-sum`, which canonicalizes `sum` first).
  EXPECT_EQ((sum * -1 + v1).Canonicalize(), (v0 * -1 + v1).Canonicalize());
  EXPECT_EQ((sum * -2 + v1).Canonicalize(), (v0 * -2 + v1).Canonicalize());
  EXPECT_EQ(neg_sum.Canonicalize(), v0 * -1);
}

}  // namespace
}  // namespace xla
