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

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <optional>
#include <ostream>
#include <sstream>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/types/span.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_expr.h"

namespace xla {
namespace {

using ::llvm::SmallVector;
using Constraint = ConstraintExpression::Constraint;
using ConjointConstraints = llvm::SmallVector<Constraint, 2>;

// Tries to take the conjunction of `conjunction_1` and `conjunction_2`.
// Fails and returns `std::nullopt` if and only if the conjunction attempt
// results in an unsatisfiable constraint.
std::optional<ConjointConstraints> TryIntersectConjointConstraints(
    const ConjointConstraints& conjunction_1,
    const ConjointConstraints& conjunction_2) {
  if (conjunction_1.empty()) {
    return conjunction_2;
  }

  if (conjunction_2.empty()) {
    return conjunction_1;
  }

  ConjointConstraints result = conjunction_1;
  for (const auto& constraint : conjunction_2) {
    Constraint* result_it =
        llvm::find_if(result, [&](const Constraint& result_constraint) {
          return result_constraint.expr == constraint.expr;
        });
    const auto& [expr, interval] = constraint;
    if (result_it != result.end()) {
      auto& [result_expr, result_interval] = *result_it;
      result_interval = result_interval.Intersect(interval);
      if (!result_interval.IsFeasible()) {
        VLOG(1) << "Got two incompatible intervals for expression " << expr;
        return std::nullopt;
      }
    } else {
      result.push_back(Constraint{expr, interval});
    }
  }

  return result;
}

bool IsConstraintSatisfied(const Constraint& constraint,
                           std::optional<int64_t> value) {
  return value.has_value() && constraint.interval.Contains(*value);
}

bool IsConstraintSatisfied(const Constraint& constraint,
                           absl::Span<const int64_t> dim_values) {
  return IsConstraintSatisfied(constraint,
                               constraint.expr.SafeEvaluate(dim_values));
}

bool IsConjunctionSatisfied(const ConjointConstraints& conjunction,
                            absl::Span<const int64_t> dim_values) {
  return absl::c_all_of(conjunction, [&](const Constraint& constraint) {
    return IsConstraintSatisfied(constraint, dim_values);
  });
}

// Returns `expr` with `target_var` remapped to variable 0 if `expr` only
// references `target_var` (or no variables), and `std::nullopt` otherwise.
std::optional<SymbolicExpr> RemapSingleVarToZero(SymbolicExpr expr,
                                                 VariableID target_var) {
  bool has_target_var = false;
  bool has_other_var = false;
  expr.Walk([&](SymbolicExpr node) {
    if (node.GetType() == SymbolicExprType::kVariable) {
      if (node.GetValue() == target_var) {
        has_target_var = true;
      } else {
        has_other_var = true;
      }
    }
  });
  if (has_other_var) {
    return std::nullopt;
  }
  if (!has_target_var || target_var == 0) {
    return expr;
  }
  SymbolicExprContext* context = expr.GetSymbolicExprContext();
  return expr.Replace(CreateSymbolicVariable(target_var, context),
                      CreateSymbolicVariable(0, context));
}

}  // namespace

ConstraintExpression operator&&(const ConstraintExpression& first,
                                const ConstraintExpression& second) {
  // When either one of the expressions is unsatisfiable, their conjunction is
  // necessarily unsatisfiable.
  if (!first.is_satisfiable() || !second.is_satisfiable()) {
    return ConstraintExpression::GetUnsatisfiable();
  }

  // Both first and second are satisfiable. Handle here explicitly the case
  // where one (or both) of the maps are trivially satisfied.
  if (first.IsAlwaysSatisfied()) {
    return second;
  }

  if (second.IsAlwaysSatisfied()) {
    return first;
  }

  // `IsAlwaysSatisfied()` is true if and only if the map holds literally no
  // useful information and is equivalent to a default-constructed
  // `ConstraintExpression`---one that is neither unsatisfiable, nor contains
  // any constraints. Therefore, we can assume below that both of the provided
  // `ConstraintExpression`s are satisfiable and each contain at least one
  // constraint.
  //
  // By distributivity, we have that:
  //     (conj0 || conj1 || ...) && (conj2 || conj3 || ...)
  //   = (conj0 && conj2 || conj0 && conj3 || ... ||
  //      conj1 && conj2 || conj1 && conj3 ...)
  // which allows us to construct the result by essentially taking the cartesian
  // product of the disjoint conjunctions of `first` with those of `second`.
  decltype(std::declval<ConstraintExpression>()
               .disjoint_conjoint_constraints_) conjunctions;
  for (const ConjointConstraints& conjunction_1 :
       first.disjoint_conjoint_constraints_) {
    for (const ConjointConstraints& conjunction_2 :
         second.disjoint_conjoint_constraints_) {
      std::optional<ConjointConstraints> maybe_conjunction =
          TryIntersectConjointConstraints(conjunction_1, conjunction_2);
      // We only add the resulting conjunction to the result
      // `ConstraintExpression` if it is satisfiable, since it is otherwise
      // redundant: (conj || false) == conj.
      if (maybe_conjunction.has_value()) {
        conjunctions.push_back(*maybe_conjunction);
      }
    }
  }

  // If all the resulting conjunctions are unsatisfiable, the result itself is
  // unsatisfiable: (false || false) == false.
  // In our case, this manifests as an empty list of constraints in the result.
  ConstraintExpression result(/*is_satisfiable=*/!conjunctions.empty());
  result.disjoint_conjoint_constraints_ = std::move(conjunctions);
  return result;
}

ConstraintExpression operator||(const ConstraintExpression& first,
                                const ConstraintExpression& second) {
  // If either one of the expressions is always satisfied, their disjunction is
  // always satisfied.
  if (first.IsAlwaysSatisfied() || second.IsAlwaysSatisfied()) {
    return ConstraintExpression::GetAlwaysSatisfied();
  }

  // When either one of the expressions is unsatisfiable, we can simply return
  // the other one.
  if (!first.is_satisfiable()) {
    return second;
  }
  if (!second.is_satisfiable()) {
    return first;
  }

  ConstraintExpression result = first;
  absl::c_copy(second.disjoint_conjoint_constraints_,
               std::back_inserter(result.disjoint_conjoint_constraints_));
  return result;
}

bool ConstraintExpression::IsSatisfiedBy(
    absl::Span<const int64_t> dim_values) const {
  if (disjoint_conjoint_constraints_.empty()) {
    return is_satisfiable_;
  }

  return absl::c_any_of(
      disjoint_conjoint_constraints_, [&](const auto& conjunction) {
        return IsConjunctionSatisfied(conjunction, dim_values);
      });
}

ConstraintExpression ConstraintExpression::ExtractNecessaryConstraintsForVar(
    VariableID var_id) const {
  CHECK_GE(var_id, 0) << "Variable ID must be non-negative.";

  if (!is_satisfiable_) {
    return GetUnsatisfiable();
  }
  if (IsAlwaysSatisfied()) {
    return GetAlwaysSatisfied();
  }

  ConstraintExpression result(/*is_satisfiable=*/true);
  result.disjoint_conjoint_constraints_.reserve(
      disjoint_conjoint_constraints_.size());

  for (const ConjointConstraints& conjunction :
       disjoint_conjoint_constraints_) {
    if (absl::c_any_of(conjunction, [](const Constraint& constraint) {
          return !constraint.interval.IsFeasible();
        })) {
      continue;
    }
    ConjointConstraints extracted_conjunction;
    for (const Constraint& constraint : conjunction) {
      if (std::optional<SymbolicExpr> remapped =
              RemapSingleVarToZero(constraint.expr, var_id);
          remapped.has_value()) {
        extracted_conjunction.push_back(
            Constraint{*remapped, constraint.interval});
      }
    }
    // If all constraints in this conjunction were dropped, the projected
    // conjunction is trivially true, so the entire disjunction is always
    // satisfied (meaning that the variable is unconstrained).
    if (extracted_conjunction.empty()) {
      return GetAlwaysSatisfied();
    }
    result.disjoint_conjoint_constraints_.push_back(
        std::move(extracted_conjunction));
  }

  if (result.disjoint_conjoint_constraints_.empty()) {
    return GetUnsatisfiable();
  }

  result.Simplify();
  return result;
}

void ConstraintExpression::PrintUnsatisfiedConstraints(
    absl::Span<const int64_t> dim_values, std::ostream& out) const {
  for (const auto& [i, conjunction] :
       llvm::enumerate(disjoint_conjoint_constraints_)) {
    if (IsConjunctionSatisfied(conjunction, dim_values)) {
      continue;
    }
    out << "Unsatisfied conjunction: #" << i << "\n";
    for (const Constraint& constraint : conjunction) {
      std::optional<int64_t> value = constraint.expr.SafeEvaluate(dim_values);
      if (!IsConstraintSatisfied(constraint, value)) {
        out << " -- " << constraint.expr << " in "
            << constraint.interval.ToString() << ". Value: "
            << (value.has_value() ? std::to_string(*value) : "undefined")
            << "\n";
      }
    }
  }
}

std::string ConstraintExpression::ToString() const {
  std::stringstream ss;
  Print(ss);
  return ss.str();
}

void ConstraintExpression::Print(std::ostream& out) const {
  if (IsAlwaysSatisfied()) {
    out << "always satisfied\n";
    return;
  }
  if (!is_satisfiable()) {
    out << "unsatisfiable\n";
    return;
  }

  // Accumulate constraints in a vector in order to put them in lexicographic
  // order and to get deterministic output.
  std::vector<std::string> conjunction_strings;
  conjunction_strings.reserve(disjoint_conjoint_constraints_.size());
  for (const auto& conjunction : disjoint_conjoint_constraints_) {
    std::vector<std::string> constraint_strings;
    constraint_strings.reserve(conjunction.size());
    for (const auto& [expr, interval] : conjunction) {
      constraint_strings.push_back(
          absl::StrCat(expr.ToString(), " in ", interval.ToString()));
    }
    absl::c_sort(constraint_strings);
    conjunction_strings.push_back(absl::StrJoin(constraint_strings, " && "));
  }
  absl::c_sort(conjunction_strings);
  out << absl::StrJoin(conjunction_strings, " || ") << "\n";
}

namespace {

bool IsConstraintAlwaysSatisfied(SymbolicExpr expr, Interval interval) {
  if (expr.GetType() == SymbolicExprType::kConstant) {
    return interval.Contains(expr.GetValue());
  }
  return false;
}

bool IsConstraintUnsatisfiable(SymbolicExpr expr, Interval interval) {
  if (!interval.IsFeasible()) {
    return true;
  }
  if (expr.GetType() == SymbolicExprType::kConstant) {
    return !interval.Contains(expr.GetValue());
  }
  return false;
}

struct Unsatisfiable {};
struct AlwaysSatisfied {};

// A comparator to canonicalize the order of constraints, so we can easily
// check if two ConjointConstraints are equal. The order is arbitrary (doesn't
// depend on the structure of the constraints) and can change between runs,
// but is stable during a single execution. The printed version of the
// constraints relies on sorting strings, so string representation will be
// always the same.
bool ConstraintLess(const Constraint& a, const Constraint& b) {
  if (a.expr != b.expr) {
    // SymbolicExpr are deduplicated. Comparing pointers gives us a fast and
    // easy way to get stable ordering.
    CHECK_EQ(a.expr.GetSymbolicExprContext(), b.expr.GetSymbolicExprContext())
        << "SymbolicExpr should be from the same SymbolicExprContext.";
    return a.expr.GetImpl() < b.expr.GetImpl();
  }

  // Default comparison for intervals will return nullopt if intervals are
  // overlapping. Here we do strict ordering by comparing lower bounds first
  // and then upper bounds.
  return std::make_pair(a.interval.lower, a.interval.upper) <
         std::make_pair(b.interval.lower, b.interval.upper);
}

bool ConjointConstraintsLess(const ConjointConstraints& a,
                             const ConjointConstraints& b) {
  return absl::c_lexicographical_compare(a, b, ConstraintLess);
}

std::variant<Unsatisfiable, AlwaysSatisfied, ConjointConstraints>
SimplifyConjointConstraints(const ConjointConstraints& conjunction) {
  ConjointConstraints result;
  for (const auto& [expr, interval] : conjunction) {
    if (IsConstraintAlwaysSatisfied(expr, interval)) {
      continue;
    }
    if (IsConstraintUnsatisfiable(expr, interval)) {
      return Unsatisfiable{};
    }
    result.push_back(Constraint{expr, interval});
  }
  if (result.empty()) {
    return AlwaysSatisfied{};
  }

  // Canonicalize constraints order and remove duplicates.
  absl::c_sort(result, ConstraintLess);
  result.erase(std::unique(result.begin(), result.end()), result.end());

  return result;
}

}  // namespace

void ConstraintExpression::Simplify() {
  if (disjoint_conjoint_constraints_.empty()) {
    return;  // unsatisfiable or always satisfied.
  }

  // Find and remove redundant constraints, and canonicalize clause order so
  // structurally identical expressions compare equal.
  llvm::SmallVector<ConjointConstraints, 2> simplified_conjunctions;
  simplified_conjunctions.reserve(disjoint_conjoint_constraints_.size());
  for (const auto& conjunction : disjoint_conjoint_constraints_) {
    auto simplified_conjunction = SimplifyConjointConstraints(conjunction);
    if (std::holds_alternative<Unsatisfiable>(simplified_conjunction)) {
      continue;
    }
    if (std::holds_alternative<AlwaysSatisfied>(simplified_conjunction)) {
      return disjoint_conjoint_constraints_.clear();
    }
    simplified_conjunctions.push_back(
        std::move(std::get<ConjointConstraints>(simplified_conjunction)));
  }
  absl::c_sort(simplified_conjunctions, ConjointConstraintsLess);
  simplified_conjunctions.erase(std::unique(simplified_conjunctions.begin(),
                                            simplified_conjunctions.end()),
                                simplified_conjunctions.end());
  disjoint_conjoint_constraints_ = std::move(simplified_conjunctions);
  // If all the conjunctions are unsatisfiable, the result is unsatisfiable.
  is_satisfiable_ = !disjoint_conjoint_constraints_.empty();
}

}  // namespace xla
