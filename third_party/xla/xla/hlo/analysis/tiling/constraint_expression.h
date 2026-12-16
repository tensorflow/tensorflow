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

#ifndef XLA_HLO_ANALYSIS_TILING_CONSTRAINT_EXPRESSION_H_
#define XLA_HLO_ANALYSIS_TILING_CONSTRAINT_EXPRESSION_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <ostream>
#include <string>

#include "absl/log/check.h"
#include "absl/types/span.h"
#include "llvm/ADT/SmallVector.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_expr.h"

namespace xla {

// `ConstraintExpression` represents a "flat" constraint expression of the form
//   ((expr0 in interval0) && (expr1 in interval1)...) ||
//   ((expr{n} in interval{n}) &&...)...
//
// The underlying constraints are stored in a vector of vectors, such that each
// innermost vector represents the conjunction of some constraints, and the
// outermost vector represents the disjunction of all its elements
// (conjunctions). This representation is effective because `&&` (`And`) is
// distributive over `||` (`Or`), ensuring that we can always flatten any given
// `ConstraintExpression` in this way, and that we have reasonable combinators
// for `&&` and `||`.
//
// We store a boolean `is_satisfiable_` to indicate whether we expect that the
// constraints can be satisfied. When set to `false`, we expect the
// `ConstraintExpression` to be empty (bottom).
class ConstraintExpression {
 public:
  struct Constraint {
    SymbolicExpr expr;
    Interval interval;

    bool operator==(const Constraint& other) const {
      CHECK_EQ(expr.GetContext(), other.expr.GetContext())
          << "SymbolicExpr should be from the same MLIRContext.";
      return expr == other.expr && interval == other.interval;
    }
  };

 private:
  using ConjointConstraints = llvm::SmallVector<Constraint, 2>;
  explicit ConstraintExpression(bool is_satisfiable)
      : is_satisfiable_(is_satisfiable) {}

 public:
  // Constructs a `ConstraintExpression` from a single `Constraint`.
  explicit ConstraintExpression(const Constraint& constraint)
      : disjoint_conjoint_constraints_({{constraint}}) {}

  // Constructs a `ConstraintExpression` that is always satisfied.
  static ConstraintExpression GetAlwaysSatisfied() {
    return ConstraintExpression(true);
  }

  // Constructs a `ConstraintExpression` that is unsatisfiable.
  static ConstraintExpression GetUnsatisfiable() {
    return ConstraintExpression(false);
  }

  // Takes the conjunction of the constraints of `first` and `second`.
  friend ConstraintExpression operator&&(const ConstraintExpression& first,
                                         const ConstraintExpression& second);

  // Takes the disjunction of the constraints of `first` and `second`.
  friend ConstraintExpression operator||(const ConstraintExpression& first,
                                         const ConstraintExpression& second);

  // Whether the constraints can be satisfied.
  bool is_satisfiable() const { return is_satisfiable_; }

  // Returns `true` if the constraint expression is marked satisfiable and does
  // not contain any constraint.
  bool IsAlwaysSatisfied() const {
    return is_satisfiable_ && disjoint_conjoint_constraints_.empty();
  }

  // Returns the number of disjoint conjunction clauses in this expression.
  size_t num_clauses() const { return disjoint_conjoint_constraints_.size(); }

  // Returns `true` if `lhs` and `rhs` have the exact same satisfiability and
  // structural clause representation (order-sensitive). Call `Simplify()` on
  // both operands first to compare structurally identical expressions
  // regardless of clause order. Requires both expressions to use the same
  // `MLIRContext`.
  friend bool operator==(const ConstraintExpression& lhs,
                         const ConstraintExpression& rhs) = default;

  // Returns `true` if the constraint expression is satisfied by the provided
  // `dim_values`, and `false` otherwise. Constraints whose evaluation is
  // undefined (e.g., division/modulo by zero or overflow) are treated as
  // unsatisfied. The caller is responsible for ensuring that the number of
  // provided `dim_values` is sufficient to verify the constraints.
  bool IsSatisfiedBy(absl::Span<const int64_t> dim_values) const;

  // Returns a necessary condition that keeps only atomic constraints depending
  // at most on `var_id`, and drops constraints that reference any other
  // variable. Every valid assignment of the full expression still satisfies the
  // returned expression. A value rejected by the result cannot satisfy the full
  // expression, while a value accepted by the result can still fail once other
  // variables are considered.
  //
  // Remaps `var_id` to variable `0`, so callers can evaluate the result with
  // `IsSatisfiedBy({value})`.
  //
  // Examples:
  //   - (v1 in [2, 4] && v0 + v1 in [1, 8]), var_id = 1
  //     -> v0 in [2, 4]
  //   - (v1 in [2, 4] && v0 in [1, 3]) || (v1 in [8, 10] && v0 in [5, 7]),
  //     var_id = 1
  //     -> v0 in [2, 4] || v0 in [8, 10]
  //   - (v0 in [1, 4] && v1 in [1, 4]) || v1 in [8, 16], var_id = 0
  //     -> always satisfied (second branch does not restrict v0)
  ConstraintExpression ExtractNecessaryConstraintsForVar(
      VariableID var_id) const;

  // Prints unsatisfied constraints which are not satisfied by the provided
  // `dim_values`.
  void PrintUnsatisfiedConstraints(absl::Span<const int64_t> dim_values,
                                   std::ostream& out) const;

  std::string ToString(std::optional<int64_t> num_dims = std::nullopt) const;

  void Print(std::ostream& out,
             std::optional<int64_t> num_dims = std::nullopt) const;

  // Simplifies the constraint expression and sorts both constraints within each
  // conjunction and the disjunction clauses into a canonical order so that
  // structurally identical simplified expressions compare equal via
  // `operator==`.
  //
  // We remove conjunctions that are always satisfied, and we remove
  // disjunctions that are unsatisfiable. If we can deduce that the whole
  // expression is unsatisfiable or always satisfied, than we change the whole
  // expression to the canonical form.
  //
  // E.g., if we find that one of the conjunctions is always satisfied, we don't
  // just throw away that part---we throw away everything and make the
  // ConstraintExpression canonically always satisfied.
  void Simplify();

 private:
  // This allows GUnit to print the expression.
  template <typename Sink>
  friend void AbslStringify(Sink& sink, const ConstraintExpression& expr) {
    sink.Append(expr.ToString());
  }

  // When this is set to `false`, disjoint_conjoint_constraints_ must be empty.
  bool is_satisfiable_ = true;
  llvm::SmallVector<ConjointConstraints, 2> disjoint_conjoint_constraints_;
};

// Logical operators between `ConstraintExpression` and `Constraint`.
inline ConstraintExpression operator&&(
    const ConstraintExpression::Constraint& first,
    const ConstraintExpression& second) {
  return ConstraintExpression(first) && second;
}

inline ConstraintExpression operator&&(
    const ConstraintExpression& first,
    const ConstraintExpression::Constraint& second) {
  return first && ConstraintExpression(second);
}

inline ConstraintExpression operator&&(
    const ConstraintExpression::Constraint& first,
    const ConstraintExpression::Constraint& second) {
  return ConstraintExpression(first) && ConstraintExpression(second);
}

inline ConstraintExpression operator||(
    const ConstraintExpression::Constraint& first,
    const ConstraintExpression& second) {
  return ConstraintExpression(first) || second;
}

inline ConstraintExpression operator||(
    const ConstraintExpression& first,
    const ConstraintExpression::Constraint& second) {
  return first || ConstraintExpression(second);
}

inline ConstraintExpression operator||(
    const ConstraintExpression::Constraint& first,
    const ConstraintExpression::Constraint& second) {
  return ConstraintExpression(first) || ConstraintExpression(second);
}

}  // namespace xla

#endif  // XLA_HLO_ANALYSIS_TILING_CONSTRAINT_EXPRESSION_H_
