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

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <compare>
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
#include "xla/hlo/analysis/indexing/symbolic_map_serialization.h"

namespace xla {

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

  bool IsCanonical() const {
    return is_canonical_.load(std::memory_order_relaxed);
  }
  void MarkCanonical() const {
    is_canonical_.store(true, std::memory_order_relaxed);
  }

 protected:
  friend class SymbolicExpr;
  friend SymbolicExpr GetOrCreateSymbolicExpr(SymbolicExprType type,
                                              int64_t value, SymbolicExpr lhs,
                                              SymbolicExpr rhs,
                                              mlir::MLIRContext* mlir_context);

  SymbolicExprType type_;
  // Packed into alignment padding after `type_`; safe across concurrent readers
  // because canonicalization is deterministic and storage is immutable.
  mutable std::atomic<bool> is_canonical_{false};
  int64_t value_ = 0;
  SymbolicExpr lhs_;
  SymbolicExpr rhs_;
  mlir::MLIRContext* mlir_context_ = nullptr;

 private:
  SymbolicExprStorage(SymbolicExprType type, int64_t value)
      : type_(type), is_canonical_(true), value_(value) {}
  SymbolicExprStorage(SymbolicExprType type, SymbolicExpr lhs, SymbolicExpr rhs)
      : type_(type), is_canonical_(false), lhs_(lhs), rhs_(rhs) {}
};

namespace {

using CanonicalizeCache = SymbolicExpr::CanonicalizeCache;
using DivisorCache = llvm::SmallDenseMap<SymbolicExpr, uint64_t, 16>;

SymbolicExpr CanonicalizeImpl(SymbolicExpr expr, CanonicalizeCache& cache);
SymbolicExpr CanonicalizeFloorDiv(SymbolicExpr lhs, SymbolicExpr rhs,
                                  CanonicalizeCache& cache);
SymbolicExpr CanonicalizeCeilDiv(SymbolicExpr lhs, SymbolicExpr rhs,
                                 CanonicalizeCache& cache);
SymbolicExpr CanonicalizeMod(SymbolicExpr lhs, SymbolicExpr rhs,
                             CanonicalizeCache& cache);
uint64_t GetLargestKnownDivisorImpl(SymbolicExpr expr, DivisorCache& cache);
uint64_t GetLargestKnownDivisor(SymbolicExpr expr);

inline bool IsCanonical(SymbolicExpr expr) {
  return expr.GetImpl()->IsCanonical();
}

inline SymbolicExpr MarkCanonical(SymbolicExpr expr) {
  expr.GetImpl()->MarkCanonical();
  return expr;
}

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
                         SymbolicExpr::ReplaceCache& cache) {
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
  int64_t coeff = 1;
  while (expr.GetType() == SymbolicExprType::kMul &&
         expr.GetRHS().GetType() == SymbolicExprType::kConstant) {
    coeff *= expr.GetRHS().GetValue();
    expr = expr.GetLHS();
  }
  return {expr, coeff};
}

// Extracts summands from an already-canonical expression iteratively.
void ExtractCanonicalTerms(
    SymbolicExpr expr,
    llvm::SmallVectorImpl<std::pair<SymbolicExpr, int64_t>>& terms) {
  llvm::SmallVector<SymbolicExpr, 16> stack = {expr};
  while (!stack.empty()) {
    SymbolicExpr cur = stack.pop_back_val();
    if (cur.GetType() == SymbolicExprType::kAdd) {
      stack.push_back(cur.GetRHS());
      stack.push_back(cur.GetLHS());
    } else {
      terms.push_back(GetBaseAndCoeff(cur));
    }
  }
}

// Extracts flat summand expressions from a canonical sum in sorted order.
void ExtractCanonicalSummands(SymbolicExpr expr,
                              llvm::SmallVectorImpl<SymbolicExpr>& summands) {
  size_t start = summands.size();
  while (expr.GetType() == SymbolicExprType::kAdd) {
    summands.push_back(expr.GetRHS());
    expr = expr.GetLHS();
  }
  summands.push_back(expr);
  std::reverse(summands.begin() + start, summands.end());
}

// Scales a canonical non-constant, non-kAdd, non-(X * C) expression by `coeff`.
SymbolicExpr ScaleCanonicalAtom(SymbolicExpr base, int64_t coeff,
                                mlir::MLIRContext* ctx) {
  if (coeff == 0) {
    return CreateSymbolicConstant(0, ctx);
  }
  if (coeff == 1) {
    return base;
  }
  return MarkCanonical(CreateSymbolicBinaryOp(
      SymbolicExprType::kMul, base, CreateSymbolicConstant(coeff, ctx), ctx));
}

// Assembles a left-deep kAdd from already-sorted, distinct, non-zero canonical
// summands (with no remaining combinable div/mod pairs), marking each prefix
// canonical.
SymbolicExpr BuildSortedCanonicalSum(absl::Span<const SymbolicExpr> sorted,
                                     mlir::MLIRContext* ctx) {
  if (sorted.empty()) {
    return CreateSymbolicConstant(0, ctx);
  }
  SymbolicExpr result = sorted[0];
  for (size_t i = 1; i < sorted.size(); ++i) {
    result = MarkCanonical(
        CreateSymbolicBinaryOp(SymbolicExprType::kAdd, result, sorted[i], ctx));
  }
  return result;
}

SymbolicExpr SortAndBuildCanonicalSum(
    llvm::SmallVectorImpl<SymbolicExpr>& exprs, mlir::MLIRContext* ctx) {
  if (exprs.empty()) {
    return CreateSymbolicConstant(0, ctx);
  }
  absl::c_sort(exprs);
  return BuildSortedCanonicalSum(exprs, ctx);
}

// Collects unique non-kAdd leaves and their net integer weights from an
// additive DAG in O(V_add) time, folding shared kAdd and (kAdd * C) nodes
// without unfolding diamonds.
void CollectAdditiveDagTerms(
    SymbolicExpr root,
    llvm::SmallVectorImpl<std::pair<SymbolicExpr, int64_t>>& out_terms) {
  auto is_additive = [](SymbolicExpr e) {
    return e.GetType() == SymbolicExprType::kAdd ||
           (e.GetType() == SymbolicExprType::kMul &&
            e.GetRHS().GetType() == SymbolicExprType::kConstant &&
            e.GetLHS().GetType() == SymbolicExprType::kAdd);
  };

  llvm::SmallVector<std::pair<SymbolicExpr, bool>, 32> stack;
  llvm::DenseSet<SymbolicExpr> visited;
  llvm::SmallVector<SymbolicExpr, 32> postorder;
  stack.push_back({root, false});
  while (!stack.empty()) {
    auto [node, expanded] = stack.pop_back_val();
    if (expanded) {
      postorder.push_back(node);
      continue;
    }
    if (!visited.insert(node).second) {
      continue;
    }
    stack.push_back({node, true});
    if (node.GetType() == SymbolicExprType::kAdd) {
      if (is_additive(node.GetRHS())) {
        stack.push_back({node.GetRHS(), false});
      }
      if (is_additive(node.GetLHS())) {
        stack.push_back({node.GetLHS(), false});
      }
    } else {
      stack.push_back({node.GetLHS(), false});
    }
  }

  llvm::DenseMap<SymbolicExpr, int64_t> node_weights;
  node_weights[root] = 1;
  llvm::DenseMap<SymbolicExpr, int64_t> leaf_weights;
  llvm::SmallVector<SymbolicExpr, 32> leaf_order;

  auto propagate = [&](SymbolicExpr child, int64_t delta) {
    if (delta == 0) {
      return;
    }
    if (is_additive(child)) {
      node_weights[child] += delta;
      return;
    }
    auto [base, coeff] = GetBaseAndCoeff(child);
    auto [it, inserted] = leaf_weights.try_emplace(base, 0);
    if (inserted) {
      leaf_order.push_back(base);
    }
    it->second += delta * coeff;
  };

  for (auto it = postorder.rbegin(); it != postorder.rend(); ++it) {
    SymbolicExpr node = *it;
    int64_t w = node_weights.lookup(node);
    if (w == 0) {
      continue;
    }
    if (node.GetType() == SymbolicExprType::kAdd) {
      propagate(node.GetLHS(), w);
      propagate(node.GetRHS(), w);
    } else {
      propagate(node.GetLHS(), w * node.GetRHS().GetValue());
    }
  }

  out_terms.reserve(out_terms.size() + leaf_order.size());
  for (SymbolicExpr base : leaf_order) {
    int64_t w = leaf_weights.lookup(base);
    if (w != 0) {
      out_terms.push_back({base, w});
    }
  }
}

// Canonicalizes a list of (canonical_expr, coeff) terms into a canonical sum,
// collapsing all `(X floordiv C) * (C * Y) + (X mod C) * Y => X * Y` chains
// in place via a hash-indexed worklist in O(M log M) time.
SymbolicExpr CanonicalizeWeightedTerms(
    absl::Span<const std::pair<SymbolicExpr, int64_t>> weighted_terms,
    mlir::MLIRContext* ctx, CanonicalizeCache& cache) {
  llvm::DenseMap<SymbolicExpr, int64_t> term_map;
  llvm::SmallVector<SymbolicExpr, 16> base_order;
  int64_t const_val = 0;

  auto add_atom = [&](SymbolicExpr base, int64_t delta) {
    if (delta == 0) {
      return;
    }
    if (base.GetType() == SymbolicExprType::kConstant) {
      const_val += base.GetValue() * delta;
      return;
    }
    auto [it, inserted] = term_map.try_emplace(base, 0);
    if (inserted) {
      base_order.push_back(base);
    }
    it->second += delta;
  };

  llvm::SmallVector<std::pair<SymbolicExpr, int64_t>, 16> sub_terms;
  auto add_canonical_expr = [&](SymbolicExpr canonical_expr, int64_t weight) {
    if (weight == 0) {
      return;
    }
    sub_terms.clear();
    ExtractCanonicalTerms(canonical_expr, sub_terms);
    for (const auto& [sub_base, sub_coeff] : sub_terms) {
      add_atom(sub_base, sub_coeff * weight);
    }
  };

  for (const auto& [expr, weight] : weighted_terms) {
    add_canonical_expr(expr, weight);
  }

  // Collapse `(X floordiv C) * (C * Y) + (X mod C) * Y => X * Y` to fixpoint.
  llvm::DenseMap<SymbolicExpr, SymbolicExpr> div_to_mod;
  llvm::DenseMap<SymbolicExpr, llvm::SmallVector<SymbolicExpr, 1>> mod_to_divs;
  llvm::SmallVector<SymbolicExpr, 16> worklist;

  auto maybe_register_div = [&](SymbolicExpr base) {
    if (base.GetType() != SymbolicExprType::kFloorDiv ||
        base.GetRHS().GetType() != SymbolicExprType::kConstant) {
      return;
    }
    int64_t c = base.GetRHS().GetValue();
    if (c <= 0) {
      return;
    }
    auto [it, inserted] = div_to_mod.try_emplace(base);
    if (!inserted) {
      return;
    }
    // Note: `CanonicalizeMod` may grow caches, not `div_to_mod`.
    SymbolicExpr mod_expr =
        MarkCanonical(CanonicalizeMod(base.GetLHS(), base.GetRHS(), cache));
    if (mod_expr.GetType() == SymbolicExprType::kConstant) {
      return;
    }
    it->second = mod_expr;
    mod_to_divs[mod_expr].push_back(base);
    worklist.push_back(base);
  };

  for (SymbolicExpr base : base_order) {
    if (term_map.lookup(base) != 0) {
      maybe_register_div(base);
    }
  }

  for (size_t head = 0; head < worklist.size(); ++head) {
    SymbolicExpr div_base = worklist[head];
    auto div_it = term_map.find(div_base);
    if (div_it == term_map.end() || div_it->second == 0) {
      continue;
    }
    int64_t c = div_base.GetRHS().GetValue();
    if (div_it->second % c != 0) {
      continue;
    }
    int64_t y = div_it->second / c;
    SymbolicExpr mod_expr = div_to_mod.lookup(div_base);
    if (!mod_expr) {
      continue;
    }
    auto mod_it = term_map.find(mod_expr);
    if (mod_it == term_map.end() || mod_it->second != y) {
      continue;
    }

    // Consume both terms and insert the collapsed `X * Y` terms directly.
    div_it->second = 0;
    mod_it->second = 0;
    sub_terms.clear();
    ExtractCanonicalTerms(div_base.GetLHS(), sub_terms);
    for (const auto& [sub_base, sub_coeff] : sub_terms) {
      add_atom(sub_base, sub_coeff * y);
      if (sub_base.GetType() != SymbolicExprType::kConstant) {
        if (auto div_entry = div_to_mod.find(sub_base);
            div_entry != div_to_mod.end()) {
          if (div_entry->second) {
            worklist.push_back(sub_base);
          }
        } else {
          maybe_register_div(sub_base);
        }
        if (auto waiters = mod_to_divs.find(sub_base);
            waiters != mod_to_divs.end()) {
          worklist.append(waiters->second.begin(), waiters->second.end());
        }
      }
    }
  }

  llvm::SmallVector<SymbolicExpr, 16> exprs;
  exprs.reserve(base_order.size() + 1);
  for (SymbolicExpr base : base_order) {
    int64_t coeff = term_map.lookup(base);
    if (coeff != 0) {
      exprs.push_back(ScaleCanonicalAtom(base, coeff, ctx));
    }
  }
  if (const_val != 0) {
    exprs.push_back(CreateSymbolicConstant(const_val, ctx));
  }
  return SortAndBuildCanonicalSum(exprs, ctx);
}

SymbolicExpr CanonicalizeAddExpr(SymbolicExpr expr, CanonicalizeCache& cache) {
  mlir::MLIRContext* ctx = expr.GetContext();
  llvm::SmallVector<std::pair<SymbolicExpr, int64_t>, 16> raw_terms;
  CollectAdditiveDagTerms(expr, raw_terms);
  for (auto& [base, coeff] : raw_terms) {
    base = CanonicalizeImpl(base, cache);
  }
  return CanonicalizeWeightedTerms(raw_terms, ctx, cache);
}

SymbolicExpr CanonicalizeAdd(SymbolicExpr lhs, SymbolicExpr rhs,
                             CanonicalizeCache& cache) {
  std::pair<SymbolicExpr, int64_t> pair[2] = {{lhs, 1}, {rhs, 1}};
  return CanonicalizeWeightedTerms(pair, lhs.GetContext(), cache);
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

// Multiplies canonical `lhs` and `rhs`. Distribution over `kAdd` is restricted
// to constant multipliers (keeping linear combinations flat without expanding
// products of symbolic sums into exponentially many monomials).
SymbolicExpr CanonicalizeMul(SymbolicExpr lhs, SymbolicExpr rhs) {
  mlir::MLIRContext* ctx = lhs.GetContext();

  if (rhs.GetType() == SymbolicExprType::kConstant) {
    int64_t rhs_val = rhs.GetValue();
    if (rhs_val == 0) {
      return rhs;
    }
    if (rhs_val == 1) {
      return lhs;
    }
    if (lhs.GetType() == SymbolicExprType::kMul &&
        lhs.GetRHS().GetType() == SymbolicExprType::kConstant) {
      return ScaleCanonicalAtom(lhs.GetLHS(), lhs.GetRHS().GetValue() * rhs_val,
                                ctx);
    }
    if (lhs.GetType() == SymbolicExprType::kAdd) {
      // Scale all canonical terms of `lhs` in a single pass.
      llvm::SmallVector<std::pair<SymbolicExpr, int64_t>, 16> terms;
      ExtractCanonicalTerms(lhs, terms);
      llvm::SmallVector<SymbolicExpr, 16> scaled_exprs;
      scaled_exprs.reserve(terms.size());
      for (const auto& [base, coeff] : terms) {
        if (base.GetType() == SymbolicExprType::kConstant) {
          int64_t val = base.GetValue() * coeff * rhs_val;
          if (val != 0) {
            scaled_exprs.push_back(CreateSymbolicConstant(val, ctx));
          }
        } else {
          int64_t prod = coeff * rhs_val;
          if (prod != 0) {
            scaled_exprs.push_back(ScaleCanonicalAtom(base, prod, ctx));
          }
        }
      }
      return SortAndBuildCanonicalSum(scaled_exprs, ctx);
    }
    return ScaleCanonicalAtom(lhs, rhs_val, ctx);
  }

  // Neither operand is a constant: flatten associative kMul factors, sort
  // non-constant factors, and pull any combined constant to the right.
  llvm::SmallVector<SymbolicExpr, 8> factors;
  int64_t const_coeff = 1;
  auto collect_factors = [&](SymbolicExpr root) {
    llvm::SmallVector<SymbolicExpr, 8> stack = {root};
    while (!stack.empty()) {
      SymbolicExpr cur = stack.pop_back_val();
      if (cur.GetType() == SymbolicExprType::kMul) {
        stack.push_back(cur.GetRHS());
        stack.push_back(cur.GetLHS());
      } else if (cur.GetType() == SymbolicExprType::kConstant) {
        const_coeff *= cur.GetValue();
      } else {
        factors.push_back(cur);
      }
    }
  };
  collect_factors(lhs);
  collect_factors(rhs);
  if (const_coeff == 0) {
    return CreateSymbolicConstant(0, ctx);
  }
  absl::c_sort(factors);
  SymbolicExpr prod = factors[0];
  for (size_t i = 1; i < factors.size(); ++i) {
    prod = MarkCanonical(
        CreateSymbolicBinaryOp(SymbolicExprType::kMul, prod, factors[i], ctx));
  }
  if (const_coeff != 1) {
    prod = MarkCanonical(
        CreateSymbolicBinaryOp(SymbolicExprType::kMul, prod,
                               CreateSymbolicConstant(const_coeff, ctx), ctx));
  }
  return prod;
}

// Compares the constant offsets of canonical `lhs` and `rhs` in O(1) when they
// share the same non-constant base (and returns `std::nullopt` otherwise).
// Because every canonical sum places its unique non-zero constant on the
// outermost RHS, stripping that constant exposes the unique canonical
// non-constant part directly without constructing `lhs - rhs` or overflowing
// when `lhs_c` and `rhs_c` span more than `INT64_MAX`.
std::optional<std::strong_ordering> CompareConstOffsets(SymbolicExpr lhs,
                                                        SymbolicExpr rhs) {
  auto split_const = [](SymbolicExpr e) -> std::pair<SymbolicExpr, int64_t> {
    if (e.GetType() == SymbolicExprType::kConstant) {
      return {SymbolicExpr(), e.GetValue()};
    }
    if (e.GetType() == SymbolicExprType::kAdd &&
        e.GetRHS().GetType() == SymbolicExprType::kConstant) {
      return {e.GetLHS(), e.GetRHS().GetValue()};
    }
    return {e, 0};
  };
  auto [lhs_base, lhs_c] = split_const(lhs);
  auto [rhs_base, rhs_c] = split_const(rhs);
  if (lhs_base != rhs_base) {
    return std::nullopt;
  }
  return lhs_c <=> rhs_c;
}

SymbolicExpr CanonicalizeMin(SymbolicExpr lhs, SymbolicExpr rhs) {
  mlir::MLIRContext* ctx = lhs.GetContext();
  if (auto cmp = CompareConstOffsets(lhs, rhs)) {  // min(X, X + k) = X
    return (*cmp <= 0) ? lhs : rhs;
  }

  return MarkCanonical(
      CreateSymbolicBinaryOp(SymbolicExprType::kMin, lhs, rhs, ctx));
}

SymbolicExpr CanonicalizeMax(SymbolicExpr lhs, SymbolicExpr rhs) {
  mlir::MLIRContext* ctx = lhs.GetContext();
  if (auto cmp = CompareConstOffsets(lhs, rhs)) {  // max(X, X + k) = X + k
    return (*cmp >= 0) ? lhs : rhs;
  }

  return MarkCanonical(
      CreateSymbolicBinaryOp(SymbolicExprType::kMax, lhs, rhs, ctx));
}

// Helper function to simplify (A * C1) op C2 using GCD.
SymbolicExpr TrySimplifyDivModByGCD(SymbolicExprType op_type, SymbolicExpr lhs,
                                    int64_t divisor, CanonicalizeCache& cache) {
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

  mlir::MLIRContext* ctx = lhs.GetContext();
  SymbolicExpr new_lhs = ScaleCanonicalAtom(mul_lhs, mul_rhs_val / gcd, ctx);
  SymbolicExpr new_rhs = CreateSymbolicConstant(divisor / gcd, ctx);

  switch (op_type) {
    case SymbolicExprType::kFloorDiv:
      return CanonicalizeFloorDiv(new_lhs, new_rhs, cache);
    case SymbolicExprType::kCeilDiv:
      return CanonicalizeCeilDiv(new_lhs, new_rhs, cache);
    case SymbolicExprType::kMod: {
      // (A * C1) mod C2 = ((A * (C1 / g)) mod (C2 / g)) * g
      SymbolicExpr inner = CanonicalizeMod(new_lhs, new_rhs, cache);
      return CanonicalizeMul(inner, CreateSymbolicConstant(gcd, ctx));
    }
    default:
      LOG(FATAL) << "Unsupported op_type in TrySimplifyDivModByGCD";
  }
}

SymbolicExpr CanonicalizeFloorDiv(SymbolicExpr lhs, SymbolicExpr rhs,
                                  CanonicalizeCache& cache) {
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
      return CanonicalizeMul(lhs, CreateSymbolicConstant(-1, ctx));
    }
    if (lhs.GetType() == SymbolicExprType::kConstant) {
      return CreateSymbolicConstant(
          llvm::divideFloorSigned(lhs.GetValue(), divisor), ctx);
    }

    SymbolicExpr gcd_simplified = TrySimplifyDivModByGCD(
        SymbolicExprType::kFloorDiv, lhs, divisor, cache);
    if (gcd_simplified) {
      return gcd_simplified;
    }

    // `(X + c) / D`, for constant `c` can be rewritten as `X / D + c / D` when
    // adding the maximum possible remainder of `X / D` to `c` doesn't push the
    // result over the next multiple of D, i.e. `|X % D| + |c % D| < |D|`.
    // The absolute value of remainder of |X % D| is bounded by
    // |D - GCD(X, D)|, so we check |c % D| < GCD(X, D).
    if (lhs.GetType() == SymbolicExprType::kAdd &&
        lhs.GetRHS().GetType() == SymbolicExprType::kConstant) {
      int64_t const_val = lhs.GetRHS().GetValue();
      SymbolicExpr other = lhs.GetLHS();
      if (uint64_t const_d = GetLargestKnownDivisor(other); const_d > 1) {
        uint64_t g = std::gcd(const_d, SafeAbs(divisor));
        int64_t c_div = llvm::divideFloorSigned(const_val, divisor);
        uint64_t rem =
            static_cast<uint64_t>(const_val) -
            static_cast<uint64_t>(c_div) * static_cast<uint64_t>(divisor);
        if ((divisor > 0 ? rem : -rem) < g) {
          SymbolicExpr q = CanonicalizeFloorDiv(other, rhs, cache);
          return CanonicalizeAdd(q, CreateSymbolicConstant(c_div, ctx), cache);
        }
      }
    }

    // Extract all summands whose constant factor is divisible by `divisor` in
    // a single pass.
    if (lhs.GetType() == SymbolicExprType::kAdd) {
      llvm::SmallVector<SymbolicExpr, 16> summands;
      ExtractCanonicalSummands(lhs, summands);
      llvm::SmallVector<std::pair<SymbolicExpr, int64_t>, 16> quot_terms;
      llvm::SmallVector<SymbolicExpr, 16> rem_summands;
      for (SymbolicExpr term : summands) {
        if (term.GetType() == SymbolicExprType::kMul &&
            term.GetRHS().GetType() == SymbolicExprType::kConstant &&
            term.GetRHS().GetValue() % divisor == 0) {
          quot_terms.push_back(
              {term.GetLHS(), term.GetRHS().GetValue() / divisor});
        } else if (term.GetType() == SymbolicExprType::kConstant &&
                   term.GetValue() % divisor == 0) {
          quot_terms.push_back(
              {CreateSymbolicConstant(1, ctx), term.GetValue() / divisor});
        } else {
          rem_summands.push_back(term);
        }
      }
      if (!quot_terms.empty()) {
        if (!rem_summands.empty()) {
          SymbolicExpr rem = BuildSortedCanonicalSum(rem_summands, ctx);
          quot_terms.push_back({CanonicalizeFloorDiv(rem, rhs, cache), 1});
        }
        return CanonicalizeWeightedTerms(quot_terms, ctx, cache);
      }
    }
  }

  return MarkCanonical(
      CreateSymbolicBinaryOp(SymbolicExprType::kFloorDiv, lhs, rhs, ctx));
}

SymbolicExpr CanonicalizeCeilDiv(SymbolicExpr lhs, SymbolicExpr rhs,
                                 CanonicalizeCache& cache) {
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
      return CanonicalizeMul(lhs, CreateSymbolicConstant(-1, ctx));
    }
    if (lhs.GetType() == SymbolicExprType::kConstant) {
      return CreateSymbolicConstant(
          llvm::divideCeilSigned(lhs.GetValue(), divisor), ctx);
    }

    SymbolicExpr gcd_simplified =
        TrySimplifyDivModByGCD(SymbolicExprType::kCeilDiv, lhs, divisor, cache);
    if (gcd_simplified) {
      return gcd_simplified;
    }

    if (divisor > 0) {
      SymbolicExpr shifted =
          CanonicalizeAdd(lhs, CreateSymbolicConstant(divisor - 1, ctx), cache);
      return CanonicalizeFloorDiv(shifted, rhs, cache);
    }
    SymbolicExpr pos_div =
        CanonicalizeFloorDiv(lhs, CreateSymbolicConstant(-divisor, ctx), cache);
    return CanonicalizeMul(pos_div, CreateSymbolicConstant(-1, ctx));
  }

  return MarkCanonical(
      CreateSymbolicBinaryOp(SymbolicExprType::kCeilDiv, lhs, rhs, ctx));
}

SymbolicExpr CanonicalizeMod(SymbolicExpr lhs, SymbolicExpr rhs,
                             CanonicalizeCache& cache) {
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
    if (lhs.GetType() == SymbolicExprType::kConstant) {
      return CreateSymbolicConstant(
          EvaluateBinaryOp(SymbolicExprType::kMod, lhs.GetValue(), divisor),
          ctx);
    }

    // Unwrap nested `(x % a) % b` to `x % b` whenever `a % b == 0`.
    while (lhs.GetType() == SymbolicExprType::kMod &&
           lhs.GetRHS().GetType() == SymbolicExprType::kConstant &&
           lhs.GetRHS().GetValue() % divisor == 0) {
      lhs = lhs.GetLHS();
    }

    uint64_t abs_div = SafeAbs(divisor);
    DivisorCache divisor_cache;
    if (GetLargestKnownDivisorImpl(lhs, divisor_cache) % abs_div == 0) {
      return CreateSymbolicConstant(0, ctx);
    }

    if (SymbolicExpr gcd_simplified = TrySimplifyDivModByGCD(
            SymbolicExprType::kMod, lhs, divisor, cache)) {
      return gcd_simplified;
    }

    // Drop all summands that are multiples of `divisor` in a single pass.
    if (lhs.GetType() == SymbolicExprType::kAdd) {
      llvm::SmallVector<SymbolicExpr, 16> summands;
      ExtractCanonicalSummands(lhs, summands);
      llvm::SmallVector<SymbolicExpr, 16> kept;
      for (SymbolicExpr term : summands) {
        if (GetLargestKnownDivisorImpl(term, divisor_cache) % abs_div != 0) {
          kept.push_back(term);
        }
      }
      if (kept.size() != summands.size()) {
        if (kept.empty()) {
          return CreateSymbolicConstant(0, ctx);
        }
        SymbolicExpr rem = BuildSortedCanonicalSum(kept, ctx);
        return CanonicalizeMod(rem, rhs, cache);
      }
    }
  }

  return MarkCanonical(
      CreateSymbolicBinaryOp(SymbolicExprType::kMod, lhs, rhs, ctx));
}

SymbolicExpr CanonicalizeImpl(SymbolicExpr expr, CanonicalizeCache& cache) {
  if (!expr || IsCanonical(expr)) {
    return expr;
  }
  if (auto it = cache.find(expr); it != cache.end()) {
    return it->second;
  }

  SymbolicExprType type = expr.GetType();
  SymbolicExpr result;
  if (type == SymbolicExprType::kAdd) {
    result = MarkCanonical(CanonicalizeAddExpr(expr, cache));
    cache[expr] = result;
    return result;
  }

  SymbolicExpr lhs = CanonicalizeImpl(expr.GetLHS(), cache);
  SymbolicExpr rhs = CanonicalizeImpl(expr.GetRHS(), cache);

  if (lhs.GetType() == SymbolicExprType::kConstant &&
      rhs.GetType() == SymbolicExprType::kConstant) {
    result = CreateSymbolicConstant(
        EvaluateBinaryOp(type, lhs.GetValue(), rhs.GetValue()),
        expr.GetContext());
    cache[expr] = result;
    return result;
  }

  // Ensure constants are on the RHS for commutative operations.
  switch (type) {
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

  switch (type) {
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
      result = CanonicalizeFloorDiv(lhs, rhs, cache);
      break;
    case SymbolicExprType::kCeilDiv:
      result = CanonicalizeCeilDiv(lhs, rhs, cache);
      break;
    case SymbolicExprType::kMod:
      result = CanonicalizeMod(lhs, rhs, cache);
      break;
    default:
      LOG(FATAL) << "Canonicalize not implemented for this expression type.";
  }
  MarkCanonical(result);
  cache[expr] = result;
  return result;
}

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
  uint64_t result = 1;
  switch (expr.GetType()) {
    case SymbolicExprType::kAdd:
    case SymbolicExprType::kMod:
    case SymbolicExprType::kMin:
    case SymbolicExprType::kMax:
      // This is not necessarily correct. For example, (x + 2*x) is clearly
      // multiple of 3. But this can be solved by canonicalizing the expression
      // first.
      if (lhs_largest != 1) {
        result = std::gcd(lhs_largest,
                          GetLargestKnownDivisorImpl(expr.GetRHS(), cache));
      }
      break;
    case SymbolicExprType::kMul:
      result = lhs_largest * GetLargestKnownDivisorImpl(expr.GetRHS(), cache);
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
  if (!*this || IsCanonical(*this)) {
    return *this;
  }
  CanonicalizeCache cache;
  return CanonicalizeImpl(*this, cache);
}

SymbolicExpr SymbolicExpr::Canonicalize(CanonicalizeCache& cache) const {
  return CanonicalizeImpl(*this, cache);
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
