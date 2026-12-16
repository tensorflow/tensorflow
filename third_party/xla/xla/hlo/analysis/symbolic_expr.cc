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

#include "xla/hlo/analysis/symbolic_expr.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <utility>

#include "absl/algorithm/container.h"
#include "absl/base/const_init.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Support/StorageUniquer.h"
#include "mlir/Support/TypeID.h"
#include "xla/hlo/analysis/symbolic_map_serialization.h"

namespace xla {
namespace {

using ExprCache = llvm::SmallDenseMap<SymbolicExpr, SymbolicExpr, 16>;

uint64_t GetLargestKnownDivisor(SymbolicExpr expr);

int64_t EvaluateBinaryOp(SymbolicExprType type, int64_t lhs_value,
                         int64_t rhs_value) {
  switch (type) {
    case SymbolicExprType::kAdd:
      return lhs_value + rhs_value;
    case SymbolicExprType::kMul:
      return lhs_value * rhs_value;
    case SymbolicExprType::kFloorDiv:
      return llvm::divideFloorSigned(lhs_value, rhs_value);
    case SymbolicExprType::kCeilDiv:
      return llvm::divideCeilSigned(lhs_value, rhs_value);
    case SymbolicExprType::kMod: {
      CHECK_NE(rhs_value, 0);
      // C++'s '%' can be negative. A true modulo is always non-negative.
      int64_t rem = lhs_value % rhs_value;
      return rem < 0 ? rem + std::abs(rhs_value) : rem;
    }
    case SymbolicExprType::kMax:
      return std::max(lhs_value, rhs_value);
    case SymbolicExprType::kMin:
      return std::min(lhs_value, rhs_value);
    default:
      LOG(FATAL) << "Evaluate not implemented for this expression type.";
  }
}

std::optional<int64_t> SafeEvaluateBinaryOp(SymbolicExprType type, int64_t lhs,
                                            int64_t rhs) {
  int64_t result = 0;
  bool division_undefined =
      rhs == 0 || (lhs == std::numeric_limits<int64_t>::min() && rhs == -1);
  switch (type) {
    case SymbolicExprType::kAdd:
      return llvm::AddOverflow(lhs, rhs, result) ? std::nullopt
                                                 : std::make_optional(result);
    case SymbolicExprType::kMul:
      return llvm::MulOverflow(lhs, rhs, result) ? std::nullopt
                                                 : std::make_optional(result);
    case SymbolicExprType::kFloorDiv:
      return division_undefined
                 ? std::nullopt
                 : std::make_optional(llvm::divideFloorSigned(lhs, rhs));
    case SymbolicExprType::kCeilDiv:
      return division_undefined
                 ? std::nullopt
                 : std::make_optional(llvm::divideCeilSigned(lhs, rhs));
    case SymbolicExprType::kMod:
      return rhs <= 0 ? std::nullopt : std::make_optional(llvm::mod(lhs, rhs));
    case SymbolicExprType::kMax:
      return std::max(lhs, rhs);
    case SymbolicExprType::kMin:
      return std::min(lhs, rhs);
    default:
      LOG(FATAL) << "Unknown binary op: " << static_cast<int>(type);
  }
}

int64_t EvaluateImpl(SymbolicExpr expr,
                     absl::Span<const int64_t> variable_values,
                     SymbolicExpr::EvaluateCache& cache) {
  switch (expr.GetType()) {
    case SymbolicExprType::kConstant:
      return expr.GetValue();
    case SymbolicExprType::kVariable: {
      int64_t var_id = expr.GetValue();
      CHECK(var_id >= 0 && static_cast<size_t>(var_id) < variable_values.size())
          << "Evaluate has not provided a value for VariableID " << var_id
          << ".";
      return variable_values[var_id];
    }
    default:
      break;
  }
  if (auto it = cache.find(expr); it != cache.end()) {
    return it->second;
  }
  int64_t lhs_value = EvaluateImpl(expr.GetLHS(), variable_values, cache);
  int64_t rhs_value = EvaluateImpl(expr.GetRHS(), variable_values, cache);
  int64_t result = EvaluateBinaryOp(expr.GetType(), lhs_value, rhs_value);
  cache[expr] = result;
  return result;
}

std::optional<int64_t> SafeEvaluateImpl(
    SymbolicExpr expr, absl::Span<const int64_t> variable_values,
    llvm::SmallDenseMap<SymbolicExpr, std::optional<int64_t>, 16>& cache) {
  if (!expr) {
    return std::nullopt;
  }
  switch (expr.GetType()) {
    case SymbolicExprType::kConstant:
      return expr.GetValue();
    case SymbolicExprType::kVariable: {
      int64_t var_id = expr.GetValue();
      CHECK(var_id >= 0 && static_cast<size_t>(var_id) < variable_values.size())
          << "SafeEvaluate has not provided a value for VariableID " << var_id
          << " (variable_values.size() = " << variable_values.size() << ").";
      return variable_values[var_id];
    }
    default:
      break;
  }
  if (auto it = cache.find(expr); it != cache.end()) {
    return it->second;
  }
  std::optional<int64_t> lhs =
      SafeEvaluateImpl(expr.GetLHS(), variable_values, cache);
  std::optional<int64_t> rhs =
      SafeEvaluateImpl(expr.GetRHS(), variable_values, cache);
  std::optional<int64_t> result =
      (lhs.has_value() && rhs.has_value())
          ? SafeEvaluateBinaryOp(expr.GetType(), *lhs, *rhs)
          : std::nullopt;
  cache[expr] = result;
  return result;
}

template <typename LookupFn>
SymbolicExpr ReplaceImpl(SymbolicExpr current, const LookupFn& lookup,
                         ExprCache& cache) {
  if (std::optional<SymbolicExpr> direct = lookup(current)) {
    return *direct;
  }
  if (!current.IsBinaryOp()) {
    return current;
  }
  if (auto it = cache.find(current); it != cache.end()) {
    return it->second;
  }
  SymbolicExpr lhs = current.GetLHS();
  SymbolicExpr rhs = current.GetRHS();
  SymbolicExpr new_lhs = ReplaceImpl(lhs, lookup, cache);
  SymbolicExpr new_rhs = ReplaceImpl(rhs, lookup, cache);
  SymbolicExpr result =
      (new_lhs == lhs && new_rhs == rhs)
          ? current
          : CreateSymbolicBinaryOp(current.GetType(), new_lhs, new_rhs,
                                   current.GetContext());
  cache[current] = result;
  return result;
}

bool IsFunctionOfVariableImpl(SymbolicExpr expr, VariableID var_id,
                              SymbolicExpr::VisitedSet& visited) {
  if (!expr) {
    return false;
  }
  switch (expr.GetType()) {
    case SymbolicExprType::kConstant:
      return false;
    case SymbolicExprType::kVariable:
      return expr.GetValue() == var_id;
    default:
      break;
  }
  if (visited.contains(expr)) {
    return false;
  }
  if (IsFunctionOfVariableImpl(expr.GetLHS(), var_id, visited) ||
      IsFunctionOfVariableImpl(expr.GetRHS(), var_id, visited)) {
    return true;
  }
  visited.insert(expr);
  return false;
}

void GetUsedVariablesImpl(SymbolicExpr expr,
                          llvm::DenseSet<VariableID>& used_vars,
                          SymbolicExpr::VisitedSet& visited) {
  if (!expr) {
    return;
  }
  switch (expr.GetType()) {
    case SymbolicExprType::kConstant:
      return;
    case SymbolicExprType::kVariable:
      used_vars.insert(expr.GetValue());
      return;
    default:
      break;
  }
  if (!visited.insert(expr).second) {
    return;
  }
  GetUsedVariablesImpl(expr.GetLHS(), used_vars, visited);
  GetUsedVariablesImpl(expr.GetRHS(), used_vars, visited);
}

void WalkImpl(SymbolicExpr expr,
              const std::function<void(SymbolicExpr)>& callback,
              llvm::SmallDenseSet<SymbolicExpr, 32>& visited) {
  if (!expr || !visited.insert(expr).second) {
    return;
  }
  if (expr.IsBinaryOp()) {
    WalkImpl(expr.GetLHS(), callback, visited);
    WalkImpl(expr.GetRHS(), callback, visited);
  }
  callback(expr);
}

// Returns the absolute value of n as a uint64_t. This is safe for
// n = std::numeric_limits<int64_t>::min().
uint64_t SafeAbs(int64_t n) {
  return n < 0 ? -static_cast<uint64_t>(n) : static_cast<uint64_t>(n);
}

// Returns {BASE, COEFF}, where expr is equivalent to BASE * COEFF.
std::pair<SymbolicExpr, int64_t> GetBaseAndCoeff(SymbolicExpr expr) {
  if (expr.GetType() == SymbolicExprType::kMul) {
    SymbolicExpr lhs = expr.GetLHS();
    SymbolicExpr rhs = expr.GetRHS();

    if (rhs.GetType() == SymbolicExprType::kConstant) {
      auto [base, coeff] = GetBaseAndCoeff(lhs);
      return {base, coeff * rhs.GetValue()};
    }
  }
  return {expr, 1};
}

// Helper function to recursively extract terms from an Add expression.
void ExtractTerms(SymbolicExpr expr,
                  llvm::SmallVector<std::pair<SymbolicExpr, int64_t>>& terms) {
  if (expr.GetType() == SymbolicExprType::kAdd) {
    ExtractTerms(expr.GetLHS(), terms);
    ExtractTerms(expr.GetRHS(), terms);
  } else {
    auto [base, coeff] = GetBaseAndCoeff(expr);
    terms.push_back({base, coeff});
  }
}

// Helper to simplify multiplication when the RHS is a constant.
SymbolicExpr TrySimplifyMulByConstantRHS(SymbolicExpr lhs, SymbolicExpr rhs) {
  if (rhs.GetType() != SymbolicExprType::kConstant) {
    return SymbolicExpr();
  }
  int64_t rhs_val = rhs.GetValue();
  mlir::MLIRContext* ctx = lhs.GetContext();

  if (rhs_val == 0) {
    return rhs;  // x * 0 = 0
  }
  if (rhs_val == 1) {
    return lhs;  // x * 1 = x
  }

  // Associativity: (X * C1) * C2 => X * (C1 * C2)
  if (lhs.GetType() == SymbolicExprType::kMul &&
      lhs.GetRHS().GetType() == SymbolicExprType::kConstant) {
    return CreateSymbolicBinaryOp(
        SymbolicExprType::kMul, lhs.GetLHS(),
        CreateSymbolicConstant(lhs.GetRHS().GetValue() * rhs_val, ctx), ctx);
  }
  return SymbolicExpr();
}

class SymbolicExprCanonicalizer {
 public:
  SymbolicExpr Canonicalize(SymbolicExpr expr) {
    if (!expr || !expr.IsBinaryOp()) {
      return expr;
    }
    if (auto it = cache_.find(expr); it != cache_.end()) {
      return it->second;
    }

    SymbolicExprType type = expr.GetType();
    SymbolicExpr lhs = Canonicalize(expr.GetLHS());
    SymbolicExpr rhs = Canonicalize(expr.GetRHS());

    // If both sides are constants, we can evaluate the expression.
    if (lhs.GetType() == SymbolicExprType::kConstant &&
        rhs.GetType() == SymbolicExprType::kConstant) {
      SymbolicExpr result = CreateSymbolicConstant(
          EvaluateBinaryOp(type, lhs.GetValue(), rhs.GetValue()),
          expr.GetContext());
      cache_[expr] = result;
      return result;
    }

    // Assure constants are on the RHS for commutative operations.
    switch (type) {
      case SymbolicExprType::kAdd:
      case SymbolicExprType::kMul:
      case SymbolicExprType::kMin:
      case SymbolicExprType::kMax:
        if (rhs < lhs) {
          std::swap(lhs, rhs);
        }
        break;
      default:
        break;
    }

    SymbolicExpr result;
    switch (type) {
      case SymbolicExprType::kAdd:
        result = CanonicalizeAdd(lhs, rhs);
        break;
      case SymbolicExprType::kMul:
        result = CanonicalizeMul(lhs, rhs);
        break;
      case SymbolicExprType::kMin:
        result = CanonicalizeMin(lhs, rhs);
        break;
      case SymbolicExprType::kMax:
        result = CanonicalizeMax(lhs, rhs);
        break;
      case SymbolicExprType::kFloorDiv:
        result = CanonicalizeFloorDiv(lhs, rhs);
        break;
      case SymbolicExprType::kCeilDiv:
        result = CanonicalizeCeilDiv(lhs, rhs);
        break;
      case SymbolicExprType::kMod:
        result = CanonicalizeMod(lhs, rhs);
        break;
      default:
        LOG(FATAL) << "Canonicalize not implemented for this expression type.";
    }

    cache_[expr] = result;
    if (result != expr && result.IsBinaryOp()) {
      cache_[result] = result;
    }
    return result;
  }

 private:
  // Pass to construct exprs by combining:
  //   (X floordiv C) * C * Y + (X % C) * Y => X * Y
  bool ConstructExprsCombiningFloorDivAndMod(
      llvm::DenseMap<SymbolicExpr, int64_t>& term_map,
      llvm::SmallVector<SymbolicExpr>& exprs, mlir::MLIRContext* ctx) {
    bool changed = false;

    // We are looking for two terms in the sum that conceptually represent:
    // 1. A floor division: `(X floordiv C) * (C * Y)`
    // 2. A modulo:         `(X mod C) * Y`
    // If we find both, we can replace them with a single term: `X * Y`.
    for (auto& [base, value] : term_map) {
      if (value == 0 || base.GetType() != SymbolicExprType::kFloorDiv) {
        continue;
      }

      SymbolicExpr rhs = base.GetRHS();
      if (rhs.GetType() == SymbolicExprType::kConstant) {
        int64_t C = rhs.GetValue();
        int64_t Y_times_C = value;

        // Ensure C is positive (valid divisor for the identity used) and that
        // the coefficient is cleanly divisible by C (so we can extract the
        // factor Y). The identity (X // C) * C + (X % C) == X only holds
        // for the current Evaluate implementation when C > 0.
        if (C > 0 && Y_times_C % C == 0) {
          int64_t Y = Y_times_C / C;

          // Construct the expected modulo term `(X mod C)` to look for.
          SymbolicExpr mod_expr = Canonicalize(base.GetLHS() % rhs);

          auto it = term_map.find(mod_expr);
          if (it != term_map.end()) {
            if (it->second == Y) {
              SymbolicExpr X = base.GetLHS();

              // "Erase" both terms by zeroing their coefficients.
              value = 0;
              it->second = 0;

              // Emit the cleanly collapsed algebraic result `X * Y`.
              exprs.push_back(Canonicalize(X * Y));
              changed = true;
            }
          }
        }
      }
    }

    for (const auto& [term, coeff] : term_map) {
      if (coeff != 0) {
        exprs.push_back(Canonicalize(term * coeff));
      }
    }

    return changed;
  }

  SymbolicExpr CanonicalizeAdd(SymbolicExpr lhs, SymbolicExpr rhs) {
    mlir::MLIRContext* ctx = lhs.GetContext();

    // Flattening and term collection
    llvm::SmallVector<std::pair<SymbolicExpr, int64_t>> terms;
    ExtractTerms(lhs, terms);
    ExtractTerms(rhs, terms);

    absl::c_sort(
        terms, [](const auto& a, const auto& b) { return a.first < b.first; });

    llvm::DenseMap<SymbolicExpr, int64_t> term_map;
    int64_t const_val = 0;

    for (int i = 0; i < terms.size(); ++i) {
      SymbolicExpr current_base = terms[i].first;
      int64_t current_coeff = terms[i].second;

      while (i + 1 < terms.size() && terms[i + 1].first == current_base) {
        current_coeff += terms[i + 1].second;
        i++;
      }

      if (current_coeff == 0) {
        continue;
      }

      if (current_base.GetType() == SymbolicExprType::kConstant) {
        const_val += current_base.GetValue() * current_coeff;
      } else {
        term_map[current_base] += current_coeff;
      }
    }

    llvm::SmallVector<SymbolicExpr> exprs;

    bool changed = ConstructExprsCombiningFloorDivAndMod(term_map, exprs, ctx);

    // Add the combined constant term as an expression
    if (const_val != 0) {
      exprs.push_back(CreateSymbolicConstant(const_val, ctx));
    }
    if (exprs.empty()) {
      return CreateSymbolicConstant(0, ctx);
    }
    // Sort all terms, including the constant
    absl::c_sort(exprs);

    SymbolicExpr result = exprs[0];
    for (size_t i = 1; i < exprs.size(); ++i) {
      result =
          CreateSymbolicBinaryOp(SymbolicExprType::kAdd, result, exprs[i], ctx);
    }
    return changed ? Canonicalize(result) : result;
  }

  SymbolicExpr CanonicalizeMul(SymbolicExpr lhs, SymbolicExpr rhs) {
    mlir::MLIRContext* ctx = lhs.GetContext();

    if (rhs.GetType() == SymbolicExprType::kConstant) {
      // Try constant folding, neutral element simplification, and
      // associativity.
      SymbolicExpr simplified = TrySimplifyMulByConstantRHS(lhs, rhs);
      if (simplified) {
        if (simplified.GetType() == SymbolicExprType::kConstant ||
            simplified == lhs) {
          return simplified;
        }
        return Canonicalize(simplified);
      }
    }

    // Associativity: (X * C) * Y => (X * Y) * C
    if (lhs.GetType() == SymbolicExprType::kMul &&
        lhs.GetRHS().GetType() == SymbolicExprType::kConstant) {
      return Canonicalize(lhs.GetLHS() * rhs * lhs.GetRHS());
    }

    // Distribute Mul over Add: (A + B) * C => (A * C) + (B * C)
    if (lhs.GetType() == SymbolicExprType::kAdd) {
      return Canonicalize((lhs.GetLHS() * rhs) + (lhs.GetRHS() * rhs));
    }
    if (rhs.GetType() == SymbolicExprType::kAdd) {
      return Canonicalize((lhs * rhs.GetLHS()) + (lhs * rhs.GetRHS()));
    }

    return CreateSymbolicBinaryOp(SymbolicExprType::kMul, lhs, rhs, ctx);
  }

  std::optional<int64_t> SubtractAndGetConstDiff(SymbolicExpr lhs,
                                                 SymbolicExpr rhs) {
    if (lhs == rhs) {
      return 0;
    }
    // Both lhs and rhs are already canonical. If only one of them is a
    // constant, their difference cannot simplify to a constant.
    if ((lhs.GetType() == SymbolicExprType::kConstant) !=
        (rhs.GetType() == SymbolicExprType::kConstant)) {
      return std::nullopt;
    }
    // Avoid `lhs - rhs`, since `operator-()` invokes an uncached
    // Canonicalize().
    SymbolicExpr diff = Canonicalize(lhs + rhs * -1);
    if (diff.GetType() == SymbolicExprType::kConstant) {
      return diff.GetValue();
    }
    return std::nullopt;
  }

  SymbolicExpr CanonicalizeMin(SymbolicExpr lhs, SymbolicExpr rhs) {
    mlir::MLIRContext* ctx = lhs.GetContext();
    if (auto diff = SubtractAndGetConstDiff(lhs, rhs)) {  // min(X, X + k) = X
      return (diff.value() <= 0) ? lhs : rhs;
    }

    return CreateSymbolicBinaryOp(SymbolicExprType::kMin, lhs, rhs, ctx);
  }

  SymbolicExpr CanonicalizeMax(SymbolicExpr lhs, SymbolicExpr rhs) {
    mlir::MLIRContext* ctx = lhs.GetContext();
    if (auto diff =
            SubtractAndGetConstDiff(lhs, rhs)) {  // max(X, X + k) = X + k
      return (diff.value() >= 0) ? lhs : rhs;
    }

    return CreateSymbolicBinaryOp(SymbolicExprType::kMax, lhs, rhs, ctx);
  }

  // Helper function to simplify (A * C1) op C2 using GCD.
  SymbolicExpr TrySimplifyDivModByGCD(SymbolicExprType op_type,
                                      SymbolicExpr lhs, int64_t divisor) {
    if (lhs.GetType() != SymbolicExprType::kMul) {
      return SymbolicExpr();
    }
    SymbolicExpr mul_lhs = lhs.GetLHS();
    SymbolicExpr mul_rhs = lhs.GetRHS();

    // mul_lhs can't be a constant because lhs is already canonicalized
    // and constants are on the RHS.
    if (mul_rhs.GetType() != SymbolicExprType::kConstant) {
      return SymbolicExpr();
    }

    int64_t mul_rhs_val = mul_rhs.GetValue();
    int64_t gcd = std::gcd(std::abs(mul_rhs_val), std::abs(divisor));

    if (gcd <= 1) {  // common is never 0 because divisor is non-zero
      return SymbolicExpr();
    }

    SymbolicExpr new_lhs = mul_lhs * (mul_rhs_val / gcd);
    int64_t new_divisor = divisor / gcd;

    switch (op_type) {
      case SymbolicExprType::kFloorDiv: {
        return Canonicalize(new_lhs / new_divisor);
      }
      case SymbolicExprType::kCeilDiv: {
        return Canonicalize(new_lhs.ceilDiv(new_divisor));
      }
      case SymbolicExprType::kMod: {
        // (A * C1) mod C2 = ((A * (C1 / g)) mod (C2 / g)) * g
        return Canonicalize((new_lhs % new_divisor) * gcd);
      }
      default: {
        LOG(FATAL) << "Unsupported op_type in TrySimplifyDivModByGCD";
      }
    }
  }

  // Simplifies (A + B) mod C = B mod C if A is a multiple of C.
  SymbolicExpr SimplifyModAddOperand(SymbolicExpr a, SymbolicExpr b,
                                     int64_t div) {
    if (a.IsMultipleOf(div)) {
      return Canonicalize(b % div);
    }
    if (b.IsMultipleOf(div)) {
      return Canonicalize(a % div);
    }
    return SymbolicExpr();  // Cannot simplify
  }

  // Simplifies (A + B) floordiv C = (A / C) + (B floordiv C) if A is a multiple
  // of C.
  SymbolicExpr SimplifyFloorDivAddOperand(SymbolicExpr a, SymbolicExpr b,
                                          int64_t div) {
    int64_t a_coeff;
    SymbolicExpr remaining_expr;

    if (a.GetType() == SymbolicExprType::kMul &&
        a.GetRHS().GetType() == SymbolicExprType::kConstant) {
      a_coeff = a.GetRHS().GetValue();
      remaining_expr = a.GetLHS();
    } else if (a.GetType() == SymbolicExprType::kConstant) {
      a_coeff = a.GetValue();
      remaining_expr = CreateSymbolicConstant(1, a.GetContext());
    } else {
      return SymbolicExpr();  // Cannot simplify
    }

    if (a_coeff % div != 0) {
      return SymbolicExpr();  // Cannot simplify
    }
    return Canonicalize(remaining_expr * (a_coeff / div) + b / div);
  }

  SymbolicExpr CanonicalizeFloorDiv(SymbolicExpr lhs, SymbolicExpr rhs) {
    mlir::MLIRContext* ctx = lhs.GetContext();

    if (lhs.GetType() == SymbolicExprType::kConstant && lhs.GetValue() == 0) {
      return lhs;  // 0 floordiv X => 0
    }

    if (rhs.GetType() == SymbolicExprType::kConstant) {
      int64_t divisor = rhs.GetValue();
      CHECK_NE(divisor, 0) << "Division by zero";
      if (divisor == 1) {
        return lhs;
      }
      if (divisor == -1) {
        // Avoid `-lhs`, since `operator-()` invokes an uncached Canonicalize().
        return Canonicalize(lhs * -1);
      }

      SymbolicExpr gcd_simplified =
          TrySimplifyDivModByGCD(SymbolicExprType::kFloorDiv, lhs, divisor);
      if (gcd_simplified) {
        return gcd_simplified;
      }

      // `(X + c) / D`, for constant `c` can be rewritten as `X / D + c / D`
      // when adding the maximum possible remainder of `X / D` to `c` doesn't
      // push the result over the next multiple of D, i.e.
      // `|X % D| + |c % D| < |D|`.
      // The absolute value of remainder of |X % D| is bounded by |D -
      // GCD(X, D)|.
      // Therefore we check that |c % D| < GCD(X, D).
      if (lhs.GetType() == SymbolicExprType::kAdd &&
          (lhs.GetRHS().GetType() == SymbolicExprType::kConstant ||
           lhs.GetLHS().GetType() == SymbolicExprType::kConstant)) {
        int64_t const_val = 0;
        SymbolicExpr other = lhs;
        if (lhs.GetRHS().GetType() == SymbolicExprType::kConstant) {
          const_val = lhs.GetRHS().GetValue();
          other = lhs.GetLHS();
        } else {
          const_val = lhs.GetLHS().GetValue();
          other = lhs.GetRHS();
        }
        if (uint64_t const_d = GetLargestKnownDivisor(other); const_d > 1) {
          int64_t g = std::gcd(const_d, std::abs(divisor));
          int64_t c_div = llvm::divideFloorSigned(const_val, divisor);
          int64_t rem = const_val - c_div * divisor;
          if (std::abs(rem) < g) {
            return Canonicalize(other.floorDiv(divisor) +
                                CreateSymbolicConstant(c_div, ctx));
          }
        }
      }

      // Distributivity for (A + C1) floordiv C2 where C1 % C2 == 0
      if (lhs.GetType() == SymbolicExprType::kAdd) {
        SymbolicExpr add_lhs = lhs.GetLHS();
        SymbolicExpr add_rhs = lhs.GetRHS();

        if (auto simplified =
                SimplifyFloorDivAddOperand(add_lhs, add_rhs, divisor)) {
          return simplified;
        }
        if (auto simplified =
                SimplifyFloorDivAddOperand(add_rhs, add_lhs, divisor)) {
          return simplified;
        }
      }
    }

    return CreateSymbolicBinaryOp(SymbolicExprType::kFloorDiv, lhs, rhs, ctx);
  }

  SymbolicExpr CanonicalizeCeilDiv(SymbolicExpr lhs, SymbolicExpr rhs) {
    mlir::MLIRContext* ctx = lhs.GetContext();

    if (lhs.GetType() == SymbolicExprType::kConstant && lhs.GetValue() == 0) {
      return lhs;  // 0 ceildiv X => 0
    }

    if (rhs.GetType() == SymbolicExprType::kConstant) {
      int64_t divisor = rhs.GetValue();
      CHECK_NE(divisor, 0) << "Division by zero";
      if (divisor == 1) {
        return lhs;
      }
      if (divisor == -1) {
        // Avoid `-lhs`, since `operator-()` invokes an uncached Canonicalize().
        return Canonicalize(lhs * -1);
      }

      SymbolicExpr gcd_simplified =
          TrySimplifyDivModByGCD(SymbolicExprType::kCeilDiv, lhs, divisor);
      if (gcd_simplified) {
        return gcd_simplified;
      }

      if (divisor > 0) {
        return Canonicalize((lhs + (divisor - 1)).floorDiv(rhs));
      }
      // Avoid unary `-`, since `operator-()` invokes an uncached
      // Canonicalize().
      return Canonicalize(lhs.floorDiv(-divisor) * -1);
    }

    return CreateSymbolicBinaryOp(SymbolicExprType::kCeilDiv, lhs, rhs, ctx);
  }

  SymbolicExpr CanonicalizeMod(SymbolicExpr lhs, SymbolicExpr rhs) {
    mlir::MLIRContext* ctx = lhs.GetContext();

    if (lhs.GetType() == SymbolicExprType::kConstant && lhs.GetValue() == 0) {
      return lhs;  // 0 mod X => 0
    }

    if (lhs == rhs) {
      return CreateSymbolicConstant(0, ctx);  // X mod X => 0
    }

    if (rhs.GetType() == SymbolicExprType::kConstant) {
      int64_t divisor = rhs.GetValue();
      CHECK_NE(divisor, 0) << "Modulo by zero";

      if (divisor == 1 || divisor == -1) {
        return CreateSymbolicConstant(0, ctx);
      }

      if (lhs.IsMultipleOf(divisor)) {
        return CreateSymbolicConstant(0, ctx);
      }

      if (SymbolicExpr gcd_simplified =
              TrySimplifyDivModByGCD(SymbolicExprType::kMod, lhs, divisor)) {
        return gcd_simplified;
      }

      // Rewrite `(x % a) % b` to `x % b` if `a % b == 0`.
      if (lhs.GetType() == SymbolicExprType::kMod &&
          lhs.GetRHS().GetType() == SymbolicExprType::kConstant) {
        int64_t inner_divisor = lhs.GetRHS().GetValue();
        if (inner_divisor % divisor == 0) {
          return Canonicalize(lhs.GetLHS() % divisor);
        }
      }

      // Distributivity for (A + C1) mod C2 where C1 % C2 == 0
      if (lhs.GetType() == SymbolicExprType::kAdd) {
        if (auto simplified =
                SimplifyModAddOperand(lhs.GetLHS(), lhs.GetRHS(), divisor)) {
          return simplified;
        }
      }
    }

    return CreateSymbolicBinaryOp(SymbolicExprType::kMod, lhs, rhs, ctx);
  }

  ExprCache cache_;
};

uint64_t GetLargestKnownDivisorImpl(
    SymbolicExpr expr, llvm::SmallDenseMap<SymbolicExpr, uint64_t, 16>& cache) {
  switch (expr.GetType()) {
    case SymbolicExprType::kVariable:
      return 1;
    case SymbolicExprType::kConstant:
      return SafeAbs(expr.GetValue());
    default:
      break;
  }
  if (auto it = cache.find(expr); it != cache.end()) {
    return it->second;
  }

  uint64_t lhs_largest = GetLargestKnownDivisorImpl(expr.GetLHS(), cache);
  uint64_t rhs_largest = GetLargestKnownDivisorImpl(expr.GetRHS(), cache);
  uint64_t result = 1;
  switch (expr.GetType()) {
    case SymbolicExprType::kAdd:
    case SymbolicExprType::kMod:
    case SymbolicExprType::kMin:
    case SymbolicExprType::kMax:
      // This is not necessarily correct. For example, (x + 2*x) is clearly
      // multiple of 3. But this can be solved by canonicalizing the expression
      // first.
      result = std::gcd(lhs_largest, rhs_largest);
      break;
    case SymbolicExprType::kMul:
      result = lhs_largest * rhs_largest;
      break;
    case SymbolicExprType::kFloorDiv:
    case SymbolicExprType::kCeilDiv: {
      SymbolicExpr rhs = expr.GetRHS();
      if (rhs.GetType() == SymbolicExprType::kConstant) {
        int64_t divisor = rhs.GetValue();
        if (divisor != 0) {
          uint64_t abs_divisor = SafeAbs(divisor);
          if (lhs_largest % abs_divisor == 0) {
            result = lhs_largest / abs_divisor;
          }
        }
      }
      break;
    }
    default:
      LOG(FATAL) << "Unsupported op_type in GetLargestKnownDivisor: "
                 << GetBinaryOpString(expr.GetType());
  }
  cache[expr] = result;
  return result;
}

uint64_t GetLargestKnownDivisor(SymbolicExpr expr) {
  llvm::SmallDenseMap<SymbolicExpr, uint64_t, 16> cache;
  return GetLargestKnownDivisorImpl(expr, cache);
}

}  // namespace

class SymbolicExprStorage : public mlir::StorageUniquer::BaseStorage {
 public:
  using KeyTy =
      std::tuple<SymbolicExprType, int64_t, SymbolicExpr, SymbolicExpr>;

  static SymbolicExprStorage* construct(
      mlir::StorageUniquer::StorageAllocator& allocator, const KeyTy& key) {
    SymbolicExprStorage* storage = allocator.allocate<SymbolicExprStorage>();
    SymbolicExprType type = std::get<0>(key);
    if (type == SymbolicExprType::kConstant ||
        type == SymbolicExprType::kVariable) {
      return new (storage) SymbolicExprStorage(type, std::get<1>(key));
    }
    return new (storage)
        SymbolicExprStorage(type, std::get<2>(key), std::get<3>(key));
  }

  bool operator==(const KeyTy& key) const {
    SymbolicExprType key_type = std::get<0>(key);
    if (type_ != key_type) {
      return false;
    }

    // Based on the type, compare the relevant fields.
    if (key_type == SymbolicExprType::kConstant ||
        key_type == SymbolicExprType::kVariable) {
      return value_ == std::get<1>(key);
    }
    return lhs_ == std::get<2>(key) && rhs_ == std::get<3>(key);
  }

 protected:
  friend class SymbolicExpr;
  friend SymbolicExpr GetOrCreateSymbolicExpr(SymbolicExprType type,
                                              int64_t value, SymbolicExpr lhs,
                                              SymbolicExpr rhs,
                                              mlir::MLIRContext* mlir_context);

  SymbolicExprType type_;
  int64_t value_ = 0;
  SymbolicExpr lhs_;
  SymbolicExpr rhs_;
  mlir::MLIRContext* mlir_context_ = nullptr;

 private:
  SymbolicExprStorage(SymbolicExprType type, int64_t value)
      : type_(type), value_(value) {}
  SymbolicExprStorage(SymbolicExprType type, SymbolicExpr lhs, SymbolicExpr rhs)
      : type_(type), lhs_(lhs), rhs_(rhs) {}
};

mlir::MLIRContext* SymbolicExpr::GetContext() const {
  return impl_->mlir_context_;
}

SymbolicExprType SymbolicExpr::GetType() const { return impl_->type_; }

bool SymbolicExpr::IsBinaryOp() const {
  auto type = GetType();
  return type != SymbolicExprType::kConstant &&
         type != SymbolicExprType::kVariable;
}

SymbolicExpr SymbolicExpr::GetLHS() const { return impl_->lhs_; }

SymbolicExpr SymbolicExpr::GetRHS() const { return impl_->rhs_; }

int64_t SymbolicExpr::GetValue() const { return impl_->value_; }

bool SymbolicExpr::operator<(const SymbolicExpr& other) const {
  CHECK(*this && other);
  if (*this == other) {
    return false;
  }
  SymbolicExprType lhs_type = GetType();
  SymbolicExprType rhs_type = other.GetType();

  if (lhs_type != rhs_type) {
    return lhs_type < rhs_type;
  }

  switch (lhs_type) {
    case SymbolicExprType::kVariable:
    case SymbolicExprType::kConstant:
      return GetValue() < other.GetValue();
    case SymbolicExprType::kAdd:
    case SymbolicExprType::kMul:
    case SymbolicExprType::kFloorDiv:
    case SymbolicExprType::kCeilDiv:
    case SymbolicExprType::kMod:
    case SymbolicExprType::kMax:
    case SymbolicExprType::kMin:
      if (GetLHS() != other.GetLHS()) {
        return GetLHS() < other.GetLHS();
      }
      return GetRHS() < other.GetRHS();
    default:
      return GetImpl() < other.GetImpl();
  }
}

std::string SymbolicExpr::ToString(std::optional<int64_t> num_dims) const {
  std::string s;
  llvm::raw_string_ostream os(s);
  xla::Print(*this, os, num_dims);
  return os.str();
}

std::string SymbolicExpr::ToString(
    absl::Span<const std::string> var_names) const {
  std::string s;
  llvm::raw_string_ostream os(s);
  xla::Print(*this, os, var_names);
  return os.str();
}

std::string SymbolicExpr::ToString(
    absl::Span<const std::string> dim_names,
    absl::Span<const std::string> sym_names) const {
  llvm::SmallVector<std::string> var_names;
  var_names.reserve(dim_names.size() + sym_names.size());
  var_names.append(dim_names.begin(), dim_names.end());
  var_names.append(sym_names.begin(), sym_names.end());
  return ToString(var_names);
}

int64_t SymbolicExpr::Evaluate(
    absl::Span<const int64_t> variable_values) const {
  EvaluateCache cache;
  return Evaluate(variable_values, cache);
}

int64_t SymbolicExpr::Evaluate(absl::Span<const int64_t> variable_values,
                               EvaluateCache& cache) const {
  return EvaluateImpl(*this, variable_values, cache);
}

std::optional<int64_t> SymbolicExpr::SafeEvaluate(
    absl::Span<const int64_t> variable_values) const {
  llvm::SmallDenseMap<SymbolicExpr, std::optional<int64_t>, 16> cache;
  return SafeEvaluateImpl(*this, variable_values, cache);
}

SymbolicExpr SymbolicExpr::ReplaceVariables(
    absl::Span<const SymbolicExpr> substitutions) const {
  return ReplaceDimsAndSymbols(substitutions);
}

SymbolicExpr SymbolicExpr::ReplaceDimsAndSymbols(
    absl::Span<const SymbolicExpr> dim_replacements,
    absl::Span<const SymbolicExpr> sym_replacements,
    std::optional<int64_t> num_old_dims,
    std::optional<int64_t> num_new_dims) const {
  ReplaceCache cache;
  return ReplaceDimsAndSymbols(dim_replacements, sym_replacements, num_old_dims,
                               num_new_dims, cache);
}

SymbolicExpr SymbolicExpr::ReplaceDimsAndSymbols(
    absl::Span<const SymbolicExpr> dim_replacements,
    absl::Span<const SymbolicExpr> sym_replacements,
    std::optional<int64_t> num_old_dims, std::optional<int64_t> num_new_dims,
    ReplaceCache& cache) const {
  int64_t old_dims = num_old_dims.value_or(dim_replacements.size());
  int64_t new_dims = num_new_dims.value_or(old_dims);
  CHECK_LE(dim_replacements.size(), old_dims);
  if (dim_replacements.empty() && sym_replacements.empty() &&
      old_dims == new_dims) {
    return *this;
  }

  return ReplaceImpl(
      *this,
      [dim_replacements, sym_replacements, old_dims,
       new_dims](SymbolicExpr current) -> std::optional<SymbolicExpr> {
        if (current.GetType() != SymbolicExprType::kVariable) {
          return std::nullopt;
        }
        const VariableID var_id = current.GetValue();
        if (var_id < old_dims) {
          if (var_id >= 0 &&
              static_cast<size_t>(var_id) < dim_replacements.size() &&
              dim_replacements[var_id]) {
            return dim_replacements[var_id];
          }
          return std::nullopt;
        }
        const int64_t sym_id = var_id - old_dims;
        if (static_cast<size_t>(sym_id) < sym_replacements.size() &&
            sym_replacements[sym_id]) {
          return sym_replacements[sym_id];
        }
        if (sym_replacements.empty() && new_dims != old_dims) {
          return CreateSymbolicVariable(new_dims + sym_id,
                                        current.GetContext());
        }
        return std::nullopt;
      },
      cache);
}

SymbolicExpr SymbolicExpr::Replace(SymbolicExpr expr,
                                   SymbolicExpr replacement) const {
  ReplaceCache cache;
  return Replace(expr, replacement, cache);
}

SymbolicExpr SymbolicExpr::Replace(SymbolicExpr expr, SymbolicExpr replacement,
                                   ReplaceCache& cache) const {
  if (expr == replacement) {
    return *this;
  }
  return ReplaceImpl(
      *this,
      [expr, replacement](SymbolicExpr current) -> std::optional<SymbolicExpr> {
        if (current == expr) {
          return replacement;
        }
        return std::nullopt;
      },
      cache);
}

SymbolicExpr SymbolicExpr::Replace(
    const llvm::DenseMap<SymbolicExpr, SymbolicExpr>& replacements) const {
  ReplaceCache cache;
  return Replace(replacements, cache);
}

SymbolicExpr SymbolicExpr::Replace(
    const llvm::DenseMap<SymbolicExpr, SymbolicExpr>& replacements,
    ReplaceCache& cache) const {
  if (replacements.empty()) {
    return *this;
  }
  return ReplaceImpl(
      *this,
      [&replacements](SymbolicExpr current) -> std::optional<SymbolicExpr> {
        if (auto it = replacements.find(current); it != replacements.end()) {
          return it->second;
        }
        return std::nullopt;
      },
      cache);
}

bool SymbolicExpr::IsFunctionOfVariable(VariableID var_id) const {
  VisitedSet visited;
  return IsFunctionOfVariable(var_id, visited);
}

bool SymbolicExpr::IsFunctionOfVariable(VariableID var_id,
                                        VisitedSet& visited) const {
  return IsFunctionOfVariableImpl(*this, var_id, visited);
}

void SymbolicExpr::GetUsedVariables(
    llvm::DenseSet<VariableID>& used_vars) const {
  VisitedSet visited;
  GetUsedVariables(used_vars, visited);
}

void SymbolicExpr::GetUsedVariables(llvm::DenseSet<VariableID>& used_vars,
                                    VisitedSet& visited) const {
  GetUsedVariablesImpl(*this, used_vars, visited);
}

SymbolicExpr SymbolicExpr::Canonicalize() const {
  if (!*this || !IsBinaryOp()) {
    return *this;
  }
  return SymbolicExprCanonicalizer().Canonicalize(*this);
}

SymbolicExpr SymbolicExpr::operator+(int64_t v) const {
  return *this + CreateSymbolicConstant(v, GetContext());
}
SymbolicExpr SymbolicExpr::operator+(SymbolicExpr other) const {
  return CreateSymbolicBinaryOp(SymbolicExprType::kAdd, *this, other,
                                GetContext());
}

SymbolicExpr operator+(int64_t lhs, SymbolicExpr rhs) {
  return CreateSymbolicConstant(lhs, rhs.GetContext()) + rhs;
}

SymbolicExpr SymbolicExpr::operator-() const {
  return (*this * CreateSymbolicConstant(-1, GetContext())).Canonicalize();
}
SymbolicExpr SymbolicExpr::operator-(int64_t v) const { return *this + (-v); }
SymbolicExpr SymbolicExpr::operator-(SymbolicExpr other) const {
  return *this + (-other);
}

SymbolicExpr SymbolicExpr::operator*(int64_t v) const {
  return *this * CreateSymbolicConstant(v, GetContext());
}
SymbolicExpr SymbolicExpr::operator*(SymbolicExpr other) const {
  return CreateSymbolicBinaryOp(SymbolicExprType::kMul, *this, other,
                                GetContext());
}

SymbolicExpr operator*(int64_t lhs, SymbolicExpr rhs) {
  return CreateSymbolicConstant(lhs, rhs.GetContext()) * rhs;
}

SymbolicExpr SymbolicExpr::operator%(int64_t v) const {
  return this->operator%(CreateSymbolicConstant(v, GetContext()));
}
SymbolicExpr SymbolicExpr::operator%(SymbolicExpr other) const {
  if (other.GetType() == SymbolicExprType::kConstant &&
      std::abs(other.GetValue()) == 1) {
    return CreateSymbolicConstant(0, GetContext());
  }
  return CreateSymbolicBinaryOp(SymbolicExprType::kMod, *this, other,
                                GetContext());
}

SymbolicExpr SymbolicExpr::floorDiv(int64_t v) const {
  return this->floorDiv(CreateSymbolicConstant(v, GetContext()));
}
SymbolicExpr SymbolicExpr::floorDiv(SymbolicExpr other) const {
  if (other.GetType() == SymbolicExprType::kConstant && other.GetValue() == 1) {
    return *this;
  }
  return CreateSymbolicBinaryOp(SymbolicExprType::kFloorDiv, *this, other,
                                GetContext());
}

SymbolicExpr SymbolicExpr::ceilDiv(int64_t v) const {
  return this->ceilDiv(CreateSymbolicConstant(v, GetContext()));
}
SymbolicExpr SymbolicExpr::ceilDiv(SymbolicExpr other) const {
  if (other.GetType() == SymbolicExprType::kConstant && other.GetValue() == 1) {
    return *this;
  }
  return CreateSymbolicBinaryOp(SymbolicExprType::kCeilDiv, *this, other,
                                GetContext());
}

SymbolicExpr SymbolicExpr::min(int64_t v) const {
  return this->min(CreateSymbolicConstant(v, GetContext()));
}
SymbolicExpr SymbolicExpr::min(SymbolicExpr other) const {
  return CreateSymbolicBinaryOp(SymbolicExprType::kMin, *this, other,
                                GetContext());
}

SymbolicExpr SymbolicExpr::max(int64_t v) const {
  return this->max(CreateSymbolicConstant(v, GetContext()));
}
SymbolicExpr SymbolicExpr::max(SymbolicExpr other) const {
  return CreateSymbolicBinaryOp(SymbolicExprType::kMax, *this, other,
                                GetContext());
}

static absl::Mutex& getSymbolicExprStorageMutex() {
  static absl::Mutex m(absl::kConstInit);
  return m;
}

void RegisterSymbolicExprStorage(mlir::MLIRContext* mlir_context) {
  CHECK(mlir_context != nullptr);
  auto* uniquer = &mlir_context->getAffineUniquer();
  mlir::TypeID id = mlir::TypeID::get<SymbolicExprStorage>();
  absl::MutexLockMaybe lock(mlir_context->isMultithreadingEnabled()
                                ? &getSymbolicExprStorageMutex()
                                : nullptr);
  if (!uniquer->isParametricStorageInitialized(id)) {
    uniquer->registerParametricStorageType<SymbolicExprStorage>();
  }
}

SymbolicExpr GetOrCreateSymbolicExpr(SymbolicExprType type, int64_t value,
                                     SymbolicExpr lhs, SymbolicExpr rhs,
                                     mlir::MLIRContext* mlir_context) {
  auto* uniquer = &mlir_context->getAffineUniquer();
  auto initContext = [&](SymbolicExprStorage* storage) {
    storage->mlir_context_ = mlir_context;
  };
  return uniquer->get<SymbolicExprStorage>(initContext, type, value, lhs, rhs);
}

SymbolicExpr CreateSymbolicConstant(int64_t value,
                                    mlir::MLIRContext* mlir_context) {
  return GetOrCreateSymbolicExpr(SymbolicExprType::kConstant, value,
                                 SymbolicExpr(), SymbolicExpr(), mlir_context);
}

SymbolicExpr CreateSymbolicVariable(int64_t var_id,
                                    mlir::MLIRContext* mlir_context) {
  return GetOrCreateSymbolicExpr(SymbolicExprType::kVariable, var_id,
                                 SymbolicExpr(), SymbolicExpr(), mlir_context);
}

SymbolicExpr CreateSymbolicBinaryOp(SymbolicExprType type, SymbolicExpr lhs,
                                    SymbolicExpr rhs,
                                    mlir::MLIRContext* mlir_context) {
  CHECK(type != SymbolicExprType::kConstant &&
        type != SymbolicExprType::kVariable && lhs && rhs)
      << "We expect a binary operation and two symbolic expressions as "
         "children.";

  // Ensure constants are on the RHS for commutative operations.
  if (type == SymbolicExprType::kAdd || type == SymbolicExprType::kMul ||
      type == SymbolicExprType::kMin || type == SymbolicExprType::kMax) {
    if (lhs.GetType() == SymbolicExprType::kConstant) {
      std::swap(lhs, rhs);
    }
  }

  // x + 0 => x
  if (type == SymbolicExprType::kAdd &&
      rhs.GetType() == SymbolicExprType::kConstant && rhs.GetValue() == 0) {
    return lhs;
  }

  // Multiplication simplifications.
  if (type == SymbolicExprType::kMul &&
      rhs.GetType() == SymbolicExprType::kConstant) {
    if (SymbolicExpr simplified = TrySimplifyMulByConstantRHS(lhs, rhs)) {
      return simplified;
    }
  }

  // Basic constant folding.
  if (lhs.GetType() == SymbolicExprType::kConstant &&
      rhs.GetType() == SymbolicExprType::kConstant) {
    return CreateSymbolicConstant(
        EvaluateBinaryOp(type, lhs.GetValue(), rhs.GetValue()), mlir_context);
  }
  return GetOrCreateSymbolicExpr(type, 0, lhs, rhs, mlir_context);
}

llvm::SmallVector<SymbolicExpr> CreateSymbolicConstantExprs(
    llvm::ArrayRef<int64_t> constants, mlir::MLIRContext* context) {
  llvm::SmallVector<SymbolicExpr> exprs;
  exprs.reserve(constants.size());
  for (int64_t constant : constants) {
    exprs.push_back(CreateSymbolicConstant(constant, context));
  }
  return exprs;
}

bool SymbolicExpr::IsMultipleOf(int64_t factor) const {
  CHECK_NE(factor, 0);
  return GetLargestKnownDivisor(*this) % SafeAbs(factor) == 0;
}

std::optional<int64_t> SymbolicExpr::TryGetConstantValue() const {
  if (!*this) {
    return std::nullopt;
  }
  SymbolicExpr canonical = Canonicalize();
  if (canonical.GetType() == SymbolicExprType::kConstant) {
    return canonical.GetValue();
  }
  return std::nullopt;
}

bool SymbolicExpr::IsConstantValue(int64_t value) const {
  return TryGetConstantValue() == value;
}

void SymbolicExpr::Walk(
    const std::function<void(SymbolicExpr)>& callback) const {
  if (!*this) {
    return;
  }
  if (!IsBinaryOp()) {
    callback(*this);
    return;
  }
  llvm::SmallDenseSet<SymbolicExpr, 32> visited;
  WalkImpl(*this, callback, visited);
}

}  // namespace xla
