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

#include "xla/hlo/analysis/tiling/constraint_expression.h"

#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/types/span.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/indexing_test_utils.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_map_serialization.h"

namespace xla {
namespace {

using ::testing::ExplainMatchResult;
using ::testing::HasSubstr;
using ::testing::Not;

using Constraint = ConstraintExpression::Constraint;

MATCHER_P(MatchConstraintExpressionString, constraint_expression_string, "") {
  return ExplainMatchResult(
      true, ApproximateMatch(constraint_expression_string, arg.ToString()),
      result_listener);
}

class ConstraintExpressionTest : public IndexingTestBase {
 public:
  ConstraintExpression::Constraint GetConstraint(const std::string& string_expr,
                                                 int64_t lower, int64_t upper) {
    return {ParseSymbolicExpr(string_expr, &symbolic_expr_context_),
            Interval{lower, upper}};
  }
  ConstraintExpression Simplify(ConstraintExpression constraints) {
    constraints.Simplify();
    return constraints;
  }
};

TEST_F(ConstraintExpressionTest, CheckAlwaysSatisfied) {
  auto always_satisfied = ConstraintExpression::GetAlwaysSatisfied();
  EXPECT_TRUE(always_satisfied.is_satisfiable());
  EXPECT_TRUE(always_satisfied.IsAlwaysSatisfied());
  EXPECT_THAT(always_satisfied,
              MatchConstraintExpressionString("always satisfied"));
  EXPECT_TRUE(always_satisfied.IsSatisfiedBy({}));
  EXPECT_THAT(always_satisfied || GetConstraint("v0", 0, 0),
              MatchConstraintExpressionString("always satisfied"));
  EXPECT_THAT(always_satisfied && GetConstraint("v0", 0, 0),
              MatchConstraintExpressionString("v0 in [0, 0]"));
  EXPECT_THAT(always_satisfied || ConstraintExpression::GetUnsatisfiable(),
              MatchConstraintExpressionString("always satisfied"));
  EXPECT_THAT(ConstraintExpression::GetUnsatisfiable() || always_satisfied,
              MatchConstraintExpressionString("always satisfied"));
  EXPECT_THAT(Simplify(always_satisfied),
              MatchConstraintExpressionString("always satisfied"));
}

TEST_F(ConstraintExpressionTest, CheckUnsatisfiable) {
  auto unsatisfiable = ConstraintExpression::GetUnsatisfiable();
  EXPECT_FALSE(unsatisfiable.is_satisfiable());
  EXPECT_FALSE(unsatisfiable.IsAlwaysSatisfied());
  EXPECT_THAT(unsatisfiable, MatchConstraintExpressionString("unsatisfiable"));
  EXPECT_FALSE(unsatisfiable.IsSatisfiedBy({}));
  EXPECT_THAT(unsatisfiable || GetConstraint("v0", 0, 0),
              MatchConstraintExpressionString("v0 in [0, 0]"));
  EXPECT_THAT(unsatisfiable && GetConstraint("v0", 0, 0),
              MatchConstraintExpressionString("unsatisfiable"));
  EXPECT_THAT(unsatisfiable && ConstraintExpression::GetAlwaysSatisfied(),
              MatchConstraintExpressionString("unsatisfiable"));
  EXPECT_THAT(ConstraintExpression::GetAlwaysSatisfied() && unsatisfiable,
              MatchConstraintExpressionString("unsatisfiable"));
  EXPECT_THAT(Simplify(unsatisfiable),
              MatchConstraintExpressionString("unsatisfiable"));
}

TEST_F(ConstraintExpressionTest, PrettyPrintingTest) {
  ConstraintExpression constraints =
      GetConstraint("v2", 5, 6) ||
      (GetConstraint("v1", 3, 4) && GetConstraint("v0", 1, 2));
  EXPECT_THAT(constraints, MatchConstraintExpressionString(
                               "v0 in [1, 2] && v1 in [3, 4] || v2 in [5, 6]"));
}

TEST_F(ConstraintExpressionTest, PrintUnsatisfiedConstraints) {
  Constraint c0 = GetConstraint("v0 mod 6", 0, 0);
  Constraint c1 = GetConstraint("v1 mod 8", 0, 0);
  Constraint c2 = GetConstraint("v0 mod 13", 0, 0);
  ConstraintExpression constraints = (c0 && c1) || (c1 && c2);

  // (c0 && c1) is satisfied.
  std::vector<int64_t> lhs_satisfied({6, 8});
  ASSERT_TRUE(constraints.IsSatisfiedBy(lhs_satisfied));
  std::stringstream ss;
  constraints.PrintUnsatisfiedConstraints(lhs_satisfied, ss);

  EXPECT_THAT(ss.str(), HasSubstr("Unsatisfied conjunction: #1"));
  EXPECT_THAT(ss.str(), HasSubstr("v0 mod 13 in [0, 0]. Value: 6"));
  EXPECT_THAT(ss.str(), Not(HasSubstr("v1 mod 8 in [0, 0]")));
  EXPECT_THAT(ss.str(), Not(HasSubstr("v0 mod 6 in [0, 0]")));

  // (c1 && c2) is satisfied.
  std::vector<int64_t> rhs_satisfied({13, 8});
  ASSERT_TRUE(constraints.IsSatisfiedBy(rhs_satisfied));
  ss.str("");
  constraints.PrintUnsatisfiedConstraints(rhs_satisfied, ss);
  EXPECT_THAT(ss.str(), HasSubstr("Unsatisfied conjunction: #0"));
  EXPECT_THAT(ss.str(), HasSubstr("v0 mod 6 in [0, 0]. Value: 1"));
  EXPECT_THAT(ss.str(), Not(HasSubstr("v0 mod 13 in [0, 0]")));
  EXPECT_THAT(ss.str(), Not(HasSubstr("v1 mod 8 in [0, 0]")));
}

TEST_F(ConstraintExpressionTest,
       ConjunctionOfConstraintsOnTheSameExpressionAreIntersected) {
  ConstraintExpression constraints{GetConstraint("v0", 0, 5)};
  EXPECT_THAT(constraints, MatchConstraintExpressionString("v0 in [0, 5]"));

  // Constraints are intersected.
  constraints = constraints && GetConstraint("v0", 3, 6);
  EXPECT_THAT(constraints, MatchConstraintExpressionString("v0 in [3, 5]"));

  // Empty intersection results in unsatisfiability.
  constraints = constraints && GetConstraint("v0", 7, 8);
  EXPECT_THAT(constraints, MatchConstraintExpressionString("unsatisfiable"));
}

TEST_F(
    ConstraintExpressionTest,
    CanSuccessfullyPerformConjunctionOfConstraintExpressionWithConjointConstraints) {  // NOLINT(whitespace/line_length)
  ConstraintExpression constraints = GetConstraint("v0", 0, 5) &&
                                     GetConstraint("v1", 0, 5) &&
                                     GetConstraint("v2", 0, 5);
  // Constraints can be merged without trouble, and hence the constraint
  // expression is satisfiable.
  EXPECT_TRUE(constraints.is_satisfiable());
  EXPECT_THAT(constraints, MatchConstraintExpressionString(
                               "v0 in [0, 5] && v1 in [0, 5] && v2 in [0, 5]"));
}

TEST_F(
    ConstraintExpressionTest,
    CorrectlyEliminatesConjunctionFromDisjunctionWhenItBecomesUnsatisfiable) {
  ConstraintExpression constraints =
      GetConstraint("v0", 0, 5) || GetConstraint("v1", 0, 5);
  EXPECT_THAT(constraints,
              MatchConstraintExpressionString("v0 in [0, 5] || v1 in [0, 5]"));

  // `conjunction_1` && `conjunction_3` is an unsatisfiable constraint. Taking
  // the conjunction of the existing constraint expression with
  // `conjunction_3` should therefore evict the unsatisfiable intersection of
  // `conjunction_1` and `conjunction_3` from the disjoint expression.
  constraints = constraints && GetConstraint("v0", 6, 6);

  EXPECT_THAT(constraints,
              MatchConstraintExpressionString("v0 in [6, 6] && v1 in [0, 5]"));

  // But becomes unsatisfiable if we eliminate the last remaining constraint
  // by constructing another unsatisfiable conjunction.
  constraints = constraints && GetConstraint("v0", 7, 7);
  EXPECT_THAT(constraints, MatchConstraintExpressionString("unsatisfiable"));
}

TEST_F(
    ConstraintExpressionTest,
    CanSuccessfullyPerformDisjunctionOfConstraintExpressionWithConjointConstraints) {  // NOLINT(whitespace/line_length)
  ConstraintExpression constraints =
      GetConstraint("v0", 0, 5) && GetConstraint("v1", 0, 5);
  constraints = constraints || GetConstraint("v2", 0, 5);
  EXPECT_TRUE(constraints.is_satisfiable());
  EXPECT_THAT(constraints, MatchConstraintExpressionString(
                               "v0 in [0, 5] && v1 in [0, 5] || v2 in [0, 5]"));
}

TEST_F(
    ConstraintExpressionTest,
    CanSuccessfullyPerformConjunctionOfConstraintExpressionWithConstraintExpression) {  // NOLINT(whitespace/line_length)
  // Construct the first `ConstraintExpression` to be of the form
  //   a || b.
  ConstraintExpression constraints_1 =
      GetConstraint("v0", 0, 5) || GetConstraint("v1", 0, 5);

  // Construct the second `ConstraintExpression` to be of the form
  //   c || d || e.
  ConstraintExpression constraints_2 = GetConstraint("v2", 0, 5) ||
                                       GetConstraint("v3", 0, 5) ||
                                       GetConstraint("v4", 0, 5);

  // Taking the conjunction of the two `ConstraintExpression`s should result
  // in a `ConstraintExpression` of the form
  //   a && c || a && d || a && e || b && c || b && d || b && e.
  ConstraintExpression result_constraint_expression =
      constraints_1 && constraints_2;

  EXPECT_TRUE(result_constraint_expression.is_satisfiable());
  // There are now six conjunctions in the disjoint expression, as described
  // above.
  EXPECT_THAT(
      result_constraint_expression,
      MatchConstraintExpressionString(
          "v0 in [0, 5] && v2 in [0, 5] || v0 in [0, 5] && v3 in [0, 5] || "
          "v0 in [0, 5] && v4 in [0, 5] || v1 in [0, 5] && v2 in [0, 5] || "
          "v1 in [0, 5] && v3 in [0, 5] || v1 in [0, 5] && v4 in [0, 5]"));

  // Lastly, make sure that the conjunction of an empty `ConstraintExpression`
  // with a non-empty one results in passing the non-empty one through, on
  // both sides.
  ConstraintExpression always_satisfied =
      ConstraintExpression::GetAlwaysSatisfied();
  EXPECT_THAT(always_satisfied && constraints_2,
              MatchConstraintExpressionString(
                  "v2 in [0, 5] || v3 in [0, 5] || v4 in [0, 5]"));
  EXPECT_THAT(constraints_2 && always_satisfied,
              MatchConstraintExpressionString(
                  "v2 in [0, 5] || v3 in [0, 5] || v4 in [0, 5]"));
}

TEST_F(
    ConstraintExpressionTest,
    CanSuccessfullyPerformDisjunctionOfConstraintExpressionWithConstraintExpression) {  // NOLINT(whitespace/line_length)
  // Construct the first `ConstraintExpression` to be of the form
  //   a || b.
  ConstraintExpression constraints_1 =
      GetConstraint("v0", 0, 5) || GetConstraint("v1", 0, 5);

  // Construct the second `ConstraintExpression` to be of the form
  //   c || d || e.
  ConstraintExpression constraints_2 = GetConstraint("v2", 0, 5) ||
                                       GetConstraint("v3", 0, 5) ||
                                       GetConstraint("v4", 0, 5);

  // Taking the disjunction of the two `ConstraintExpression`s should result
  // in a `ConstraintExpression` of the form
  //   a || b || c || d || e.
  ConstraintExpression result_constraint_expression =
      constraints_1 || constraints_2;

  EXPECT_TRUE(result_constraint_expression.is_satisfiable());
  // There are now five conjunctions in the disjoint expression, as described
  // above.
  EXPECT_THAT(result_constraint_expression,
              MatchConstraintExpressionString(
                  "v0 in [0, 5] || v1 in [0, 5] || v2 in [0, 5] || "
                  "v3 in [0, 5] || v4 in [0, 5]"));
}

TEST_F(ConstraintExpressionTest,
       CanSimplifyAlwaysSatisfiedContraintExpression) {
  ConstraintExpression constraints = GetConstraint("v0", 0, 1) ||
                                     GetConstraint("25", 0, 100) ||
                                     GetConstraint("1", 1, 1);
  constraints.Simplify();
  EXPECT_THAT(constraints, MatchConstraintExpressionString("always satisfied"));
}

TEST_F(ConstraintExpressionTest, CanSimplifyUnsatisfiableContraintExpression) {
  ConstraintExpression constraints =
      GetConstraint("v0", 0, -1) || GetConstraint("1", 2, 3);
  constraints.Simplify();
  EXPECT_THAT(constraints, MatchConstraintExpressionString("unsatisfiable"));
}

TEST_F(ConstraintExpressionTest,
       CanSimplifyAwayAlwaysSatisfiedPartOfConjunction) {
  EXPECT_THAT(Simplify(GetConstraint("v0", 0, 1) && GetConstraint("1", 1, 1) &&
                       GetConstraint("v1", 0, 1) && GetConstraint("2", 2, 3)),
              MatchConstraintExpressionString("v0 in [0, 1] && v1 in [0, 1]"));
}

TEST_F(ConstraintExpressionTest,
       CanSimplifyAwayUnsatisfiablePartOfDisjunction) {
  EXPECT_THAT(Simplify(GetConstraint("v0", 0, 1) ||
                       (GetConstraint("v1", 0, 1) && GetConstraint("1", 0, 0) &&
                        GetConstraint("v2", 0, 1))),
              MatchConstraintExpressionString("v0 in [0, 1]"));
}

TEST_F(ConstraintExpressionTest, SimplifyRemovesRedundantConstraints) {
  Constraint c0 = GetConstraint("v0", 0, 0);
  Constraint c1 = GetConstraint("v1", 1, 1);
  // We could simplify those constraints even further to `v0 in [0, 0]` by
  // checking that one conjunction is a subset of the other, but we don't do
  // that yet.
  EXPECT_THAT(
      Simplify((c0 && c1) || (c1 && c0) || c0 || (c1 && c0) || (c0 && c1)),
      MatchConstraintExpressionString(
          "v0 in [0, 0] || v0 in [0, 0] && v1 in [1, 1]"));
}

TEST_F(ConstraintExpressionTest, NumClausesAndEqualityAfterSimplify) {
  EXPECT_EQ(ConstraintExpression::GetAlwaysSatisfied().num_clauses(), 0);
  EXPECT_EQ(ConstraintExpression::GetUnsatisfiable().num_clauses(), 0);
  EXPECT_EQ(ConstraintExpression::GetAlwaysSatisfied(),
            ConstraintExpression::GetAlwaysSatisfied());
  EXPECT_EQ(ConstraintExpression::GetUnsatisfiable(),
            ConstraintExpression::GetUnsatisfiable());
  EXPECT_NE(ConstraintExpression::GetAlwaysSatisfied(),
            ConstraintExpression::GetUnsatisfiable());

  Constraint c0 = GetConstraint("v0", 0, 1);
  Constraint c1 = GetConstraint("v1", 2, 3);
  Constraint c2 = GetConstraint("v2", 4, 5);

  ConstraintExpression single = Simplify(c0 && c1);
  EXPECT_EQ(single.num_clauses(), 1);

  ConstraintExpression lhs = Simplify((c0 && c1) || c2);
  ConstraintExpression rhs = Simplify(c2 || (c1 && c0));
  EXPECT_EQ(lhs.num_clauses(), 2);
  EXPECT_EQ(lhs, rhs);
  EXPECT_NE(lhs, single);
}

TEST_F(ConstraintExpressionTest, ConstraintSatisfactionIsEvaluatedCorrectly) {
  Constraint c0 = GetConstraint("v0 mod 6", 0, 0);
  Constraint c1 = GetConstraint("v1 mod 8", 0, 0);
  Constraint c2 = GetConstraint("v0 mod 13", 0, 0);
  ConstraintExpression constraints = (c0 && c1) || (c1 && c2);

  // Parameters {6, 8} satisfy these constraints.
  std::vector<int64_t> possible_tile_parameters({6, 8});
  EXPECT_TRUE(constraints.IsSatisfiedBy(possible_tile_parameters));

  // Parameters {13, 8} should also satisfy these constraints.
  std::vector<int64_t> other_possible_tile_parameters({13, 8});
  EXPECT_TRUE(constraints.IsSatisfiedBy(other_possible_tile_parameters));

  // However, tile sizes {6, 7} do not satisfy these constraints.
  std::vector<int64_t> impossible_tile_parameters({6, 7});
  EXPECT_FALSE(constraints.IsSatisfiedBy(impossible_tile_parameters));

  // Anything satisfies an always satisfied constraint expression.
  EXPECT_TRUE(ConstraintExpression::GetAlwaysSatisfied().IsSatisfiedBy(
      impossible_tile_parameters));

  // Nothing satisfies an unsatisfiable constraint expression.
  EXPECT_FALSE(ConstraintExpression::GetUnsatisfiable().IsSatisfiedBy(
      possible_tile_parameters));
}

TEST_F(ConstraintExpressionTest,
       ZeroDivisorInModuloEvaluatesToUnsatisfiedWithoutCrash) {
  ConstraintExpression constraints(
      GetConstraint("24 mod (v0 floordiv 4)", 0, 0));

  // For v0 = 2, (v0 floordiv 4) == 0; evaluating `24 mod 0` must return false
  // rather than crashing.
  EXPECT_FALSE(constraints.IsSatisfiedBy({2}));
  std::stringstream ss;
  constraints.PrintUnsatisfiedConstraints({2}, ss);
  EXPECT_THAT(ss.str(), HasSubstr("Value: undefined"));

  // For v0 = 8, (v0 floordiv 4) == 2, and 24 mod 2 == 0.
  EXPECT_TRUE(constraints.IsSatisfiedBy({8}));

  // For v0 = 20, (v0 floordiv 4) == 5, and 24 mod 5 == 4 != 0.
  EXPECT_FALSE(constraints.IsSatisfiedBy({20}));
}

TEST_F(ConstraintExpressionTest,
       ExtractNecessaryConstraintsForVarTrivialExpressions) {
  ConstraintExpression always_satisfied =
      ConstraintExpression::GetAlwaysSatisfied();
  EXPECT_TRUE(always_satisfied.ExtractNecessaryConstraintsForVar(0)
                  .IsAlwaysSatisfied());

  ConstraintExpression unsatisfiable = ConstraintExpression::GetUnsatisfiable();
  EXPECT_FALSE(
      unsatisfiable.ExtractNecessaryConstraintsForVar(0).is_satisfiable());
}

TEST_F(ConstraintExpressionTest, ExtractNecessaryConstraintsForVarRemapping) {
  ConstraintExpression constraints(GetConstraint("v2 mod 4", 0, 0));
  ConstraintExpression extracted =
      constraints.ExtractNecessaryConstraintsForVar(2);

  EXPECT_THAT(extracted, MatchConstraintExpressionString("v0 mod 4 in [0, 0]"));
  EXPECT_TRUE(extracted.IsSatisfiedBy({4}));
  EXPECT_TRUE(extracted.IsSatisfiedBy({12}));
  EXPECT_FALSE(extracted.IsSatisfiedBy({6}));
}

TEST_F(ConstraintExpressionTest,
       ExtractNecessaryConstraintsForVarDropsMultiVarConstraintsInConjunction) {
  ConstraintExpression constraints = GetConstraint("v0", 1, 8) &&
                                     GetConstraint("v0 + v1", 1, 16) &&
                                     GetConstraint("v1", 2, 4);
  ConstraintExpression extracted =
      constraints.ExtractNecessaryConstraintsForVar(0);

  EXPECT_THAT(extracted, MatchConstraintExpressionString("v0 in [1, 8]"));
  EXPECT_TRUE(extracted.IsSatisfiedBy({4}));
  EXPECT_FALSE(extracted.IsSatisfiedBy({10}));
}

TEST_F(ConstraintExpressionTest, ExtractNecessaryConstraintsForVarDisjunction) {
  // (A(v) && B(w)) || (C(v) && D(w)) -> A(v) || C(v).
  ConstraintExpression constraints =
      (GetConstraint("v1", 2, 4) && GetConstraint("v0", 1, 3)) ||
      (GetConstraint("v1", 8, 10) && GetConstraint("v0", 5, 7));
  ConstraintExpression extracted =
      constraints.ExtractNecessaryConstraintsForVar(1);

  EXPECT_THAT(extracted,
              MatchConstraintExpressionString("v0 in [2, 4] || v0 in [8, 10]"));
  EXPECT_TRUE(extracted.IsSatisfiedBy({3}));
  EXPECT_TRUE(extracted.IsSatisfiedBy({9}));
  EXPECT_FALSE(extracted.IsSatisfiedBy({6}));
}

TEST_F(ConstraintExpressionTest,
       ExtractNecessaryConstraintsForVarUnconstrainedBranchIsAlwaysSatisfied) {
  // (A(v) && B(w)) || C(w) projected to {v} must collapse to AlwaysSatisfied
  // because the second branch places no restriction on v.
  ConstraintExpression constraints =
      (GetConstraint("v0", 1, 4) && GetConstraint("v1", 1, 4)) ||
      GetConstraint("v1", 8, 16);
  ConstraintExpression extracted =
      constraints.ExtractNecessaryConstraintsForVar(0);

  EXPECT_TRUE(extracted.IsAlwaysSatisfied());
}

TEST_F(ConstraintExpressionTest,
       ExtractNecessaryConstraintsForVarKeepsConstantFalseBranch) {
  // (false && C(w)) || A(v) must keep the 0-variable constant-false constraint
  // so that the first branch does not become empty and collapse to true.
  ConstraintExpression constraints =
      (GetConstraint("1", 2, 3) && GetConstraint("v1", 1, 4)) ||
      GetConstraint("v0", 1, 4);
  ConstraintExpression extracted =
      constraints.ExtractNecessaryConstraintsForVar(0);

  EXPECT_THAT(extracted, MatchConstraintExpressionString("v0 in [1, 4]"));
  EXPECT_TRUE(extracted.IsSatisfiedBy({2}));
  EXPECT_FALSE(extracted.IsSatisfiedBy({8}));
}

TEST_F(ConstraintExpressionTest,
       ExtractNecessaryConstraintsForVarSkipsInfeasibleIntervalBranch) {
  ConstraintExpression with_feasible_branch =
      GetConstraint("v1", 2, 1) || GetConstraint("v0", 1, 4);
  EXPECT_THAT(with_feasible_branch.ExtractNecessaryConstraintsForVar(0),
              MatchConstraintExpressionString("v0 in [1, 4]"));

  ConstraintExpression only_infeasible(GetConstraint("v1", 2, 1));
  EXPECT_FALSE(
      only_infeasible.ExtractNecessaryConstraintsForVar(0).is_satisfiable());
}

TEST_F(ConstraintExpressionTest,
       ExtractNecessaryConstraintsForVarDisjointVarsIsAlwaysSatisfied) {
  ConstraintExpression constraints =
      GetConstraint("v1", 1, 4) && GetConstraint("v2", 1, 8);
  EXPECT_TRUE(
      constraints.ExtractNecessaryConstraintsForVar(0).IsAlwaysSatisfied());
}

using ConstraintExpressionDeathTest = ConstraintExpressionTest;

TEST_F(ConstraintExpressionDeathTest, DifferentSymbolicExprContextsCheckFail) {
  SymbolicExprContext other_context;
  Constraint c1 = GetConstraint("v0", 0, 4);
  Constraint c2{ParseSymbolicExpr("v1", &other_context), Interval{0, 4}};
  EXPECT_DEATH(static_cast<void>(c1 == c2), "same SymbolicExprContext");
  EXPECT_DEATH(Simplify(c1 && c2), "same SymbolicExprContext");
}

}  // namespace
}  // namespace xla
