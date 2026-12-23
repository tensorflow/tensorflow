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

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <numeric>
#include <optional>
#include <ostream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Support/LLVM.h"
#include "xla/hlo/analysis/indexing/symbolic_expr.h"
#include "xla/hlo/analysis/indexing/symbolic_map.h"
#include "xla/hlo/analysis/interval.h"
#include "tsl/platform/logging.h"  // IWYU pragma: keep

namespace xla {
namespace {

using llvm::ArrayRef;
using llvm::SmallBitVector;
using llvm::SmallVector;
using mlir::MLIRContext;

SymbolicExpr GetLhs(SymbolicExpr e) { return e.GetLHS(); }

SymbolicExpr GetRhs(SymbolicExpr e) { return e.GetRHS(); }

// Rewrites summands in arbitrarily nested sums (e.g, ((a+b)+c)) by applying
// `fn` to each one. In the example, the result is fn(a)+fn(b)+fn(c).
template <typename Fn>
SymbolicExpr MapSummands(SymbolicExpr expr, const Fn& fn) {
  if (expr.GetType() == SymbolicExprType::kAdd) {
    auto lhs = MapSummands(expr.GetLHS(), fn);
    auto rhs = MapSummands(expr.GetRHS(), fn);
    if (lhs == expr.GetLHS() && rhs == expr.GetRHS()) {
      return expr;
    }
    return lhs + rhs;
  }
  return fn(expr);
}

// Calls `visit` for each summand in an arbitrarily nested sum.
template <typename Fn>
void VisitSummands(SymbolicExpr expr, const Fn& visit) {
  if (expr.GetType() == SymbolicExprType::kAdd) {
    VisitSummands(GetLhs(expr), visit);
    VisitSummands(GetRhs(expr), visit);
  } else {
    visit(expr);
  }
}

class SymbolicExprSimplifier {
 public:
  explicit SymbolicExprSimplifier(
      RangeEvaluator* range_evaluator,
      IndexingMap::SimplifyPointDimensions simplify_point_dimensions =
          IndexingMap::SimplifyPointDimensions::kReplace)
      : range_evaluator_(range_evaluator),
        zero_(CreateSymbolicConstant(0, range_evaluator_->GetMLIRContext())),
        simplify_point_dimensions_(simplify_point_dimensions) {}

  // Simplifies the map as much as possible.
  SymbolicMap Simplify(SymbolicMap symbolic_map);

  SymbolicExpr Simplify(SymbolicExpr expr);

  // Performs SymbolicExpr simplification for all constraints.
  // Returns true if simplification was performed.
  bool SimplifyConstraintExprs(IndexingMap& map);

  // Performs range simplification for all constraints.
  // Returns true if simplification was performed.
  bool SimplifyConstraintRanges(IndexingMap& map);

  // Invalidates domain-dependent caches after constraint or bound updates.
  void ClearCaches() {
    range_evaluator_->ClearCache();
    simplify_once_cache_.clear();
  }

 private:
  struct DivisorSplit {
    SymbolicExpr scaled_head;
    int64_t factor = 1;
    SymbolicExpr tail;
    Interval tail_range;
  };

  void ApplyConstraintUpdates(
      IndexingMap& map, absl::Span<const SymbolicExpr> to_remove,
      absl::Span<const std::pair<SymbolicExpr, Interval>> to_add);
  std::optional<int64_t> GetConstantRhs(SymbolicExpr expr,
                                        SymbolicExprType type);
  std::pair<SymbolicExpr, int64_t> ExtractMultiplier(SymbolicExpr expr) {
    if (auto mul = GetConstantRhs(expr, SymbolicExprType::kMul)) {
      return {GetLhs(expr), *mul};
    }
    return {expr, 1};
  }

  // Finds the largest factor `h > 1` dividing `divisor` such that all summands
  // of `sum` not divisible by `h` (`tail`) lie in `[0, h - 1]`, allowing the
  // entire non-divisible suffix to be peeled in a single step.
  std::optional<DivisorSplit> SplitSumForDivisor(SymbolicExpr sum,
                                                 int64_t divisor);

  // Simplifier for mod.
  // - Rewrites (a * 100 + ...) % 100 to (...) % 100
  // - Rewrites a % b to a if a is known to be less than b.
  SymbolicExpr RewriteMod(SymbolicExpr mod);

  // Simplifier for floordiv. Uses all the rules defined below.
  SymbolicExpr RewriteFloorDiv(SymbolicExpr div);

  // Rewrites `(c % ab) // a` to `(c // a) % b`. Returns nullptr on mismatch.
  SymbolicExpr SimplifyModDiv(SymbolicExpr dividend, int64_t divisor);

  // Rewrites `a // b // c` to `a // (b * c)` if `c` is positive. Returns
  // nullptr on mismatch.
  SymbolicExpr SimplifyDivDiv(SymbolicExpr dividend, int64_t divisor);

  // Rewrites `a // b` where a may be a sum.
  SymbolicExpr SimplifySumDiv(SymbolicExpr dividend, int64_t divisor);

  // Simplifier for mul.
  // - Distributes multiplications with constants over sums.
  SymbolicExpr RewriteMul(SymbolicExpr mul);

  // Simplifier for sums.
  SymbolicExpr RewriteSum(SymbolicExpr sum);

  // Attempts to simplify the expression, but doesn't attempt to simplify the
  // result further.
  SymbolicExpr SimplifyOnce(SymbolicExpr expr);

  // Simplifies the expression using MLIR's simplifier, except for mods.
  SymbolicExpr SimplifyWithMlir(SymbolicExpr expr, int num_dims,
                                int num_symbols);

  bool SimplifyConstraintRangeOnce(SymbolicExpr* expr, Interval* range);
  bool SimplifyConstraintRange(SymbolicExpr* expr, Interval* range);
  bool SimplifyAddConstraint(SymbolicExpr* add, Interval* range);

  // Splits a nested sum into a * gcd + b.
  std::tuple<SymbolicExpr /*a*/, int64_t /*gcd*/, SymbolicExpr /*b*/>
  SplitSumByGcd(SymbolicExpr sum);

  RangeEvaluator* range_evaluator_;
  SymbolicExpr zero_;
  IndexingMap::SimplifyPointDimensions simplify_point_dimensions_;
  // Auxiliary constraints generated while simplifying a constraint in place.
  SmallVector<std::pair<SymbolicExpr, Interval>, 2> pending_constraints_;
  SymbolicExpr::CanonicalizeCache canonicalize_cache_;
  llvm::SmallDenseMap<SymbolicExpr, SymbolicExpr, 16> simplify_once_cache_;
};

std::optional<SymbolicExprSimplifier::DivisorSplit>
SymbolicExprSimplifier::SplitSumForDivisor(SymbolicExpr sum, int64_t divisor) {
  if (divisor <= 1 || (sum.GetType() != SymbolicExprType::kAdd &&
                       sum.GetType() != SymbolicExprType::kMul)) {
    return std::nullopt;
  }

  struct SummandInfo {
    SymbolicExpr expr;
    SymbolicExpr base;
    int64_t mult;
    Interval range;
  };
  SmallVector<SummandInfo, 16> summands;
  SmallVector<int64_t, 16> candidate_factors;
  int64_t shared_factor_gcd = 0;

  VisitSummands(sum, [&](SymbolicExpr expr) {
    auto [base, mult] = ExtractMultiplier(expr);
    if (mult == 0) {
      return;
    }
    Interval range = range_evaluator_->ComputeExpressionRange(expr);
    summands.push_back({expr, base, mult, range});
    uint64_t abs_mult =
        mult < 0 ? -static_cast<uint64_t>(mult) : static_cast<uint64_t>(mult);
    if (abs_mult > 1) {
      int64_t g = static_cast<int64_t>(
          std::gcd(abs_mult, static_cast<uint64_t>(divisor)));
      if (g > 1) {
        candidate_factors.push_back(g);
        shared_factor_gcd = static_cast<int64_t>(
            std::gcd(static_cast<uint64_t>(shared_factor_gcd),
                     static_cast<uint64_t>(g)));
      }
    }
  });
  if (shared_factor_gcd > 1) {
    candidate_factors.push_back(shared_factor_gcd);
  }
  if (candidate_factors.empty()) {
    return std::nullopt;
  }

  // Test candidate factors from largest to smallest so a nested-stride sum
  // peels all trailing non-divisible axes on the first check.
  llvm::sort(candidate_factors, std::greater<int64_t>());
  candidate_factors.erase(llvm::unique(candidate_factors),
                          candidate_factors.end());

  for (int64_t h : candidate_factors) {
    Interval tail_range{0, 0};
    bool has_head = false;
    int tail_count = 0;
    for (const SummandInfo& s : summands) {
      if (s.mult % h == 0) {
        has_head = true;
      } else {
        tail_range = tail_range + s.range;
        ++tail_count;
      }
    }
    if (!has_head) {
      continue;
    }
    auto build_tail = [&]() {
      SymbolicExpr tail;
      for (const SummandInfo& s : summands) {
        if (s.mult % h != 0) {
          tail = tail ? (tail + s.expr) : s.expr;
        }
      }
      return tail ? tail : zero_;
    };
    std::optional<SymbolicExpr> built_tail;
    const bool in_range =
        tail_range.IsFeasible() && Interval{0, h - 1}.Contains(tail_range);
    // Summing individual summand ranges misses symbolic constraints on
    // multi-term tails (e.g. tightening `d1 + d2` into `[0, h - 1]` or
    // `[0, 0]`); refine via the canonical tail expression when constraints are
    // present.
    if (tail_count >= 2 && range_evaluator_->HasConstraints() &&
        (!in_range ||
         (tail_range != Interval{0, 0} && tail_range.Contains(0)))) {
      built_tail = build_tail().Canonicalize(canonicalize_cache_);
      tail_range = tail_range.Intersect(
          range_evaluator_->ComputeExpressionRange(*built_tail));
    }
    if (!tail_range.IsFeasible() || !Interval{0, h - 1}.Contains(tail_range)) {
      continue;
    }
    SymbolicExpr scaled_head;
    for (const SummandInfo& s : summands) {
      if (s.mult % h == 0) {
        SymbolicExpr term = s.base * (s.mult / h);
        scaled_head = scaled_head ? (scaled_head + term) : term;
      }
    }
    SymbolicExpr tail = built_tail.has_value() ? *built_tail : build_tail();
    return DivisorSplit{scaled_head, h, tail, tail_range};
  }
  return std::nullopt;
}

SymbolicExpr SymbolicExprSimplifier::RewriteMod(SymbolicExpr mod) {
  auto rhs = range_evaluator_->ComputeExpressionRange(mod.GetRHS());

  // The logic below assumes we have a constant RHS.
  if (!rhs.IsPoint()) {
    return mod;
  }
  int64_t m = rhs.lower;
  // Can only happen in cases where it doesn't matter, return 0.
  if (m == 0) {
    return zero_;
  }

  auto lhs_simplified = SimplifyOnce(mod.GetLHS());
  auto lhs = range_evaluator_->ComputeExpressionRange(lhs_simplified);

  // Offset to add to lhs so the lower bound is between 0 and m-1.
  int64_t offset = llvm::divideFloorSigned(lhs.lower, m) * -m;
  // If there's no chance of wraparound, we can replace the mod with an add.
  if (lhs.upper + offset < m) {
    return lhs_simplified + offset;
  }

  // Rewrite `(c * a) % ab` to `(c % b) * a`.
  //   (c * a) % ab
  // = c * a - (c * a) // ab * ab
  // = c * a - c // b * ab
  // = (c - c // b * b) * a
  // = (c % b) * a
  if (auto mul = GetConstantRhs(lhs_simplified, SymbolicExprType::kMul);
      mul && *mul > 0 && (m % *mul == 0)) {
    return (GetLhs(lhs_simplified) % (m / *mul)) * *mul;
  }

  int64_t extracted_constant = 0;
  auto new_lhs = MapSummands(lhs_simplified, [&](SymbolicExpr expr) {
    if (expr.GetType() == SymbolicExprType::kConstant) {
      extracted_constant += expr.GetValue();
      return zero_;
    }
    if (auto multiplier = GetConstantRhs(expr, SymbolicExprType::kMul);
        multiplier && (*multiplier % m == 0)) {
      return zero_;
    }
    return expr;
  });

  int64_t count = llvm::divideFloorSigned(extracted_constant, m);
  int64_t rem = extracted_constant - count * m;
  if (rem != 0) {
    new_lhs = new_lhs + rem;
  }

  // Peel the largest factor `h | m` whose non-divisible tail lies in [0, h-1]:
  // `(scaled_head * h + tail) % m == ((scaled_head % (m / h)) * h) + tail`.
  if (m > 1) {
    if (auto split = SplitSumForDivisor(new_lhs, m)) {
      SymbolicExpr head_mod =
          (split->scaled_head % (m / split->factor)) * split->factor;
      if (split->tail_range == Interval{0, 0}) {
        return head_mod;
      }
      return head_mod + split->tail;
    }
  }

  return new_lhs == mod.GetLHS() ? mod : (new_lhs % m);
}

SymbolicExpr SymbolicExprSimplifier::SimplifyModDiv(SymbolicExpr dividend,
                                                    int64_t divisor) {
  if (auto mod = GetConstantRhs(dividend, SymbolicExprType::kMod);
      mod && (*mod % divisor == 0)) {
    return GetLhs(dividend).floorDiv(divisor) % (*mod / divisor);
  }
  return nullptr;
}

SymbolicExpr SymbolicExprSimplifier::SimplifyDivDiv(SymbolicExpr dividend,
                                                    int64_t divisor) {
  // The inner divisor here can be negative.
  if (auto inner_divisor =
          GetConstantRhs(dividend, SymbolicExprType::kFloorDiv)) {
    return GetLhs(dividend).floorDiv(divisor * *inner_divisor);
  }
  return nullptr;
}

SymbolicExpr SymbolicExprSimplifier::SimplifySumDiv(SymbolicExpr dividend,
                                                    int64_t divisor) {
  SymbolicExpr extracted = zero_;
  auto new_dividend = MapSummands(dividend, [&](SymbolicExpr expr) {
    if (auto multiplier = GetConstantRhs(expr, SymbolicExprType::kMul)) {
      // We can extract summands whose factor is a multiple of the divisor.
      if (*multiplier % divisor == 0) {
        int64_t factor = *multiplier / divisor;
        extracted = extracted + GetLhs(expr) * factor;
        // Remove from dividend.
        return zero_;
      }
    }
    // Extract constant multiples of divisor from plain constant summands.
    if (expr.GetType() == SymbolicExprType::kConstant) {
      int64_t val = expr.GetValue();
      int64_t count = llvm::divideFloorSigned(val, divisor);
      if (count != 0) {
        int64_t remainder = val - count * divisor;
        extracted = extracted + CreateSymbolicConstant(
                                    count, range_evaluator_->GetMLIRContext());
        return CreateSymbolicConstant(remainder,
                                      range_evaluator_->GetMLIRContext());
      }
    }
    // Not a constant multiplier, keep in dividend.
    return expr;
  });

  // Consider `(x * 6 + y) / 9`: if `y` lies in `[0, 3)`, rewrite directly to
  // `(x * 2) / 3`. Picking the largest valid factor `h | divisor` peels an
  // entire non-divisible stride suffix in one step instead of one axis per
  // outer `Simplify` round.
  if (auto split = SplitSumForDivisor(new_dividend, divisor)) {
    new_dividend = split->scaled_head;
    divisor /= split->factor;
  } else {
    auto [multiplied, multiplier_gcd, not_multiplied] =
        SplitSumByGcd(new_dividend);
    int64_t multiplier_divisor_gcd = std::gcd(divisor, multiplier_gcd);
    if (multiplier_divisor_gcd != 1) {
      Interval no_multiplier_range = range_evaluator_->ComputeExpressionRange(
          range_evaluator_->HasConstraints()
              ? not_multiplied.Canonicalize(canonicalize_cache_)
              : not_multiplied);
      if (no_multiplier_range.IsPoint() && no_multiplier_range.lower != 0) {
        multiplier_divisor_gcd =
            std::gcd(no_multiplier_range.lower, multiplier_divisor_gcd);
        if (multiplier_divisor_gcd != 1) {
          new_dividend =
              multiplied * (multiplier_gcd / multiplier_divisor_gcd) +
              (no_multiplier_range.lower / multiplier_divisor_gcd);
          divisor /= multiplier_divisor_gcd;
        }
      }
    }
  }

  // If we have an inner divisor whose value is equal to the GCD of all the
  // divisors, we can remove a division:
  //   `(a0 / c0 + ...) / c1` -> `(a0 + (...) * c0) / c0c1`
  // This potentially increases the number of multiplications, but it's
  // generally a win. It also matches what the MLIR simplifier does better, so
  // we can get more simplifications. Note that this rewrite is not correct if
  // there's more than one inner division, since each inner dividend may be
  // rounded down, whereas the sum might not be. For example, in
  //   `(a0 / 3 + a1 / 3) / 6)`
  // If a0 is 16 and a1 is 2, the result is `(5 + 0) / 6 = 0`, whereas the
  // rewritten form `(a0 + a1) / 18` evaluates to 1. This can only happen when
  // there is more than one division.
  std::optional<int64_t> inner_divisor = std::nullopt;
  int num_inner_divisors = 0;
  VisitSummands(new_dividend, [&](SymbolicExpr summand) {
    if (auto divisor = GetConstantRhs(summand, SymbolicExprType::kFloorDiv)) {
      inner_divisor = divisor;
      ++num_inner_divisors;
    }
  });
  if (num_inner_divisors == 1) {
    new_dividend = MapSummands(new_dividend, [&](SymbolicExpr summand) {
      if (auto inner_divisor =
              GetConstantRhs(summand, SymbolicExprType::kFloorDiv)) {
        return GetLhs(summand);
      }
      return summand * *inner_divisor;
    });
    divisor *= *inner_divisor;
  }

  if (new_dividend != dividend) {
    return new_dividend.floorDiv(divisor) + extracted;
  }
  return nullptr;
}

SymbolicExpr SymbolicExprSimplifier::RewriteFloorDiv(SymbolicExpr div) {
  auto rhs_range = range_evaluator_->ComputeExpressionRange(div.GetRHS());
  auto lhs_simplified = SimplifyOnce(div.GetLHS());
  if (!rhs_range.IsPoint()) {
    return lhs_simplified.floorDiv(SimplifyOnce(div.GetRHS()));
  }

  int64_t d = rhs_range.lower;
  // The logic below assumes we have a constant positive RHS.
  if (d > 1) {
    // Rewrite `(c % ab) // a` to `(c // a) % b`.
    if (auto result = SimplifyModDiv(lhs_simplified, d)) {
      return result;
    }

    // Rewrite `((a // b) // c)` to `a // (b * c)`.
    if (auto result = SimplifyDivDiv(lhs_simplified, d)) {
      return result;
    }

    // Rewrite sums on the LHS.
    if (auto result = SimplifySumDiv(lhs_simplified, d)) {
      return result;
    }
  }
  return lhs_simplified != div.GetLHS() ? lhs_simplified.floorDiv(d) : div;
}

SymbolicExpr SymbolicExprSimplifier::RewriteMul(SymbolicExpr mul) {
  auto rhs_range = range_evaluator_->ComputeExpressionRange(mul.GetRHS());

  // The logic below assumes we have a constant RHS.
  if (!rhs_range.IsPoint()) {
    return mul;
  }

  int64_t multiplier = rhs_range.lower;
  auto lhs = SimplifyOnce(mul.GetLHS());
  if (lhs.GetType() == SymbolicExprType::kAdd) {
    return MapSummands(
        lhs, [&](SymbolicExpr summand) { return summand * multiplier; });
  }

  if (multiplier == 1) {
    return lhs;
  }
  if (lhs == mul.GetLHS()) {
    return mul;
  }
  return lhs * multiplier;
}

std::optional<int64_t> SymbolicExprSimplifier::GetConstantRhs(
    SymbolicExpr expr, SymbolicExprType type) {
  if (expr.GetType() != type) {
    return std::nullopt;
  }
  auto bound = range_evaluator_->ComputeExpressionRange(expr.GetRHS());
  if (!bound.IsPoint()) {
    return std::nullopt;
  }
  return bound.lower;
}

SymbolicExpr SymbolicExprSimplifier::RewriteSum(SymbolicExpr sum) {
  // TODO(jreiffers): Split this up more.
  // Rewrite `(x % c) * d + (x // c) * (c * d)` to `x * d`. We have to do it
  // in this rather convoluted way because we distribute multiplications.
  SmallVector<std::pair<SymbolicExpr, int64_t /*multiplier*/>> mods;
  SmallVector<std::pair<SymbolicExpr, int64_t /*multiplier*/>> divs;
  llvm::SmallDenseMap<SymbolicExpr, int64_t /* multiplier */> summands;
  VisitSummands(sum, [&](SymbolicExpr expr) {
    SymbolicExpr simplified = SimplifyOnce(expr);
    auto [lhs, multiplier] = ExtractMultiplier(simplified);
    if (lhs.GetType() == SymbolicExprType::kMod) {
      mods.push_back({lhs, multiplier});
    } else if (lhs.GetType() == SymbolicExprType::kFloorDiv) {
      divs.push_back({lhs, multiplier});
    } else {
      summands[lhs] += multiplier;
    }
  });

  if (mods.size() * divs.size() >= 100) {
    std::string s;
    llvm::raw_string_ostream ss(s);
    ss << sum;
    LOG(WARNING) << "Unexpectedly large number of mods and divs in " << s
                 << ". Please open an issue on GitHub at "
                 << "https://github.com/openxla/xla.";
  }

  if (!divs.empty()) {
    for (int mod_i = 0; mod_i < mods.size(); ++mod_i) {
      auto [mod, mod_mul] = mods[mod_i];
      auto mod_c = GetConstantRhs(mod, SymbolicExprType::kMod);
      if (!mod_c) {
        continue;
      }

      // In many cases, we could just compare the LHSes of the mod and the
      // div, but if x is a floorDiv itself, we need to check a bit more
      // carefully:
      //    ((x // c0) % c1) * d + (x // (c0 * c1)) * (c1 * d)
      // `x // (c0 * c1)` will be simplified, so we may not even have
      // `c0 * c1` in the expression, if `x` contains a multiplier.
      SymbolicExpr simplified_div = Simplify(GetLhs(mod).floorDiv(*mod_c));
      for (int div_i = 0; div_i < divs.size(); ++div_i) {
        auto [div, div_mul] = divs[div_i];
        if (simplified_div != div) {
          continue;
        }
        if ((div_mul % mod_mul) || (div_mul / mod_mul) != mod_c) {
          continue;
        }

        summands[GetLhs(mod)] += mod_mul;
        divs[div_i].first = nullptr;
        mods[mod_i].first = nullptr;
        break;
      }
    }

    // (x - (x floordiv div_c) * div_c) * b = (x mod a) * b.
    // We do this even if there is no x in the sum.
    for (int div_i = 0; div_i < divs.size(); ++div_i) {
      auto [div, div_mul] = divs[div_i];
      if (!div || div_mul > 0) {
        continue;
      }
      auto div_c = GetConstantRhs(div, SymbolicExprType::kFloorDiv);
      if (!div_c || *div_c < 0 || (div_mul % *div_c)) {
        continue;
      }

      int64_t b = div_mul / *div_c;
      auto x = GetLhs(div);
      VisitSummands(x, [&](SymbolicExpr summand) { summands[summand] += b; });
      mods.push_back({x % *div_c, -b});
      // Erase the div.
      divs[div_i].first = nullptr;
    }
  }

  for (auto [expr, mul] : mods) {
    if (expr) {
      summands[expr] += mul;
    }
  }
  for (auto [expr, mul] : divs) {
    if (expr) {
      summands[expr] += mul;
    }
  }

  SmallVector<SymbolicExpr, 4> expanded_summands;
  for (auto [expr, mul] : summands) {
    expanded_summands.push_back(expr * mul);
  }
  llvm::sort(expanded_summands,
             [](SymbolicExpr a, SymbolicExpr b) { return a < b; });
  SymbolicExpr result = zero_;
  for (auto expr : expanded_summands) {
    result = result + expr;
  }
  return result;
}

SymbolicExpr SymbolicExprSimplifier::SimplifyOnce(SymbolicExpr expr) {
  switch (expr.GetType()) {
    case SymbolicExprType::kConstant:
      return expr;
    case SymbolicExprType::kVariable:
      if (simplify_point_dimensions_ ==
          IndexingMap::SimplifyPointDimensions::kReplace) {
        Interval bounds = range_evaluator_->ComputeExpressionRange(expr);
        if (bounds.IsPoint()) {
          return CreateSymbolicConstant(bounds.lower,
                                        range_evaluator_->GetMLIRContext());
        }
      }
      return expr;
    default:
      break;
  }
  if (auto it = simplify_once_cache_.find(expr);
      it != simplify_once_cache_.end()) {
    return it->second;
  }

  SymbolicExpr result = expr;
  if (simplify_point_dimensions_ ==
      IndexingMap::SimplifyPointDimensions::kReplace) {
    Interval bounds = range_evaluator_->ComputeExpressionRange(expr);
    if (bounds.IsPoint()) {
      result = CreateSymbolicConstant(bounds.lower,
                                      range_evaluator_->GetMLIRContext());
      simplify_once_cache_[expr] = result;
      return result;
    }
  }

  switch (expr.GetType()) {
    case SymbolicExprType::kMin: {
      if (expr.GetLHS() == expr.GetRHS()) {
        result = expr.GetLHS();
        break;
      }
      auto lhs_range = range_evaluator_->ComputeExpressionRange(expr.GetLHS());
      auto rhs_range = range_evaluator_->ComputeExpressionRange(expr.GetRHS());
      if (lhs_range.upper <= rhs_range.lower) {
        result = expr.GetLHS();
      } else if (rhs_range.upper <= lhs_range.lower) {
        result = expr.GetRHS();
      }
      break;
    }
    case SymbolicExprType::kMax: {
      if (expr.GetLHS() == expr.GetRHS()) {
        result = expr.GetLHS();
        break;
      }
      auto lhs_range = range_evaluator_->ComputeExpressionRange(expr.GetLHS());
      auto rhs_range = range_evaluator_->ComputeExpressionRange(expr.GetRHS());
      if (lhs_range.lower >= rhs_range.upper) {
        result = expr.GetLHS();
      } else if (rhs_range.lower >= lhs_range.upper) {
        result = expr.GetRHS();
      }
      break;
    }
    case SymbolicExprType::kMul:
      result = RewriteMul(expr);
      break;
    case SymbolicExprType::kAdd:
      result = RewriteSum(expr);
      break;
    case SymbolicExprType::kMod:
      result = RewriteMod(expr);
      break;
    case SymbolicExprType::kFloorDiv:
      result = RewriteFloorDiv(expr);
      break;
    default:
      break;
  }
  simplify_once_cache_[expr] = result;
  return result;
}

SymbolicExpr SymbolicExprSimplifier::Simplify(SymbolicExpr expr) {
  while (true) {
    SymbolicExpr canonical = expr.Canonicalize(canonicalize_cache_);
    SymbolicExpr simplified = SimplifyOnce(canonical);
    if (simplified == canonical) {
      return canonical;
    }
    expr = simplified;
  }
}

SymbolicMap SymbolicExprSimplifier::Simplify(SymbolicMap symbolic_map) {
  SmallVector<SymbolicExpr, 4> results;
  results.reserve(symbolic_map.GetNumResults());
  for (SymbolicExpr expr : symbolic_map.GetResults()) {
    results.push_back(Simplify(expr));
  }
  return SymbolicMap::Get(symbolic_map.GetContext(), symbolic_map.GetNumDims(),
                          symbolic_map.GetNumSymbols(), std::move(results));
}

bool SymbolicExprSimplifier::SimplifyAddConstraint(SymbolicExpr* add,
                                                   Interval* range) {
  if (add->GetType() != SymbolicExprType::kAdd) {
    return false;
  }

  auto rhs_range = range_evaluator_->ComputeExpressionRange(GetRhs(*add));
  if (rhs_range.IsPoint()) {
    *add = GetLhs(*add);
    range->lower -= rhs_range.lower;
    range->upper -= rhs_range.lower;
    return true;
  }

  // Split the sum into `multiplied * multiplier_gcd + not_multiplied`.
  auto [multiplied, multiplier_gcd, not_multiplied] = SplitSumByGcd(*add);
  int64_t abs_gcd = std::abs(multiplier_gcd);
  if (abs_gcd <= 1) {
    // If we didn't split anything, there's nothing to do.
    return false;
  }

  Interval not_multiplied_range =
      range_evaluator_->ComputeExpressionRange(not_multiplied);
  Interval lower_diff =
      Interval{range->lower, range->lower} - not_multiplied_range;
  Interval upper_diff =
      Interval{range->upper, range->upper} - not_multiplied_range;
  // Case 1: `not_multiplied` does not cross a multiple of `|gcd|` at either
  // bound, so `multiplied * gcd` can be constrained directly to
  // `[lower_diff.upper, upper_diff.lower]`.
  if (llvm::divideCeilSigned(lower_diff.lower, abs_gcd) ==
          llvm::divideCeilSigned(lower_diff.upper, abs_gcd) &&
      upper_diff.FloorDiv(abs_gcd).IsPoint()) {
    *add = multiplied * multiplier_gcd;
    *range = Interval{lower_diff.upper, upper_diff.lower};
    return true;
  }

  Interval feasible_multiplied =
      Interval{lower_diff.lower, upper_diff.upper}.Intersect(
          range_evaluator_->ComputeExpressionRange(multiplied *
                                                   multiplier_gcd));
  // Case 2: `q_min` and `q_max` are the smallest and largest integer multiples
  // `q` of `|gcd|` in `feasible_multiplied`. When `q_min == q_max`, only
  // `mul_val = q_min * |gcd|` is feasible, so decompose into
  // `multiplied * gcd == mul_val` and a remainder constraint on
  // `not_multiplied`.
  int64_t q_min = llvm::divideCeilSigned(feasible_multiplied.lower, abs_gcd);
  int64_t q_max = llvm::divideFloorSigned(feasible_multiplied.upper, abs_gcd);
  if (!feasible_multiplied.IsFeasible() || q_min > q_max) {
    *range = Interval{0, -1};
    return true;
  }
  if (q_min == q_max) {
    int64_t mul_val = q_min * abs_gcd;
    SymbolicExpr rem_expr = not_multiplied;
    Interval rem_range{range->lower - mul_val, range->upper - mul_val};
    SimplifyConstraintRange(&rem_expr, &rem_range);
    pending_constraints_.push_back({rem_expr, rem_range});
    *add = multiplied * multiplier_gcd;
    *range = Interval{mul_val, mul_val};
    return true;
  }
  return false;
}

// Simplifies a constraint range, e.g. a constraint d0 + x in [lb, ub] will
// become d0 in [lb - x, ub - x]. Also supports *, floorDiv.
bool SymbolicExprSimplifier::SimplifyConstraintRangeOnce(SymbolicExpr* expr,
                                                         Interval* range) {
  switch (expr->GetType()) {
    case SymbolicExprType::kVariable:
      // do the trick with constant
    case SymbolicExprType::kConstant: {
      return false;
    }
    case SymbolicExprType::kAdd:
      return SimplifyAddConstraint(expr, range);
    default: {
      SymbolicExpr lhs = expr->GetLHS();
      CHECK(lhs);
      auto rhs_range = range_evaluator_->ComputeExpressionRange(expr->GetRHS());
      if (!rhs_range.IsPoint()) {
        return false;
      }
      int64_t rhs_cst = rhs_range.lower;
      switch (expr->GetType()) {
        case SymbolicExprType::kMul: {
          int64_t factor = rhs_cst;
          if (factor < 0) {
            factor *= -1;
            range->lower *= -1;
            range->upper *= -1;
            std::swap(range->lower, range->upper);
          }
          range->lower = llvm::divideCeilSigned(range->lower, factor);
          range->upper = llvm::divideFloorSigned(range->upper, factor);
          *expr = lhs;
          return true;
        }
        case SymbolicExprType::kFloorDiv: {
          int64_t divisor = rhs_cst;
          if (divisor < 0) {
            divisor *= -1;
            range->lower *= -1;
            range->upper *= -1;
            std::swap(range->lower, range->upper);
          }
          range->lower *= divisor;
          range->upper = (range->upper + 1) * divisor - 1;
          *expr = lhs;
          return true;
        }
        default: {
          return false;
        }
      }
    }
  }
}

// Repeatedly simplifies the range of the constraint.
bool SymbolicExprSimplifier::SimplifyConstraintRange(SymbolicExpr* expr,
                                                     Interval* range) {
  bool is_simplified = false;
  while (SimplifyConstraintRangeOnce(expr, range)) {
    is_simplified = true;
  }
  return is_simplified;
}

// Computes the symbols list replacement to go from
// [range_vars(second)|rt_vars(second)|range_vars(first)|rt_vars(first)]
// to
// [range_vars(second)|range_vars(first)|rt_vars(second)|rt_vars(first)].
// If an empty vector is returned, no replacement is needed.
SmallVector<SymbolicExpr, 4> GetComposedSymbolsPermutationToCorrectOrder(
    const IndexingMap& first, const IndexingMap& second, int64_t num_dims) {
  // No permutation is needed if the second map has no RTVars.
  if (second.GetRTVarsCount() == 0) {
    return {};
  }
  SmallVector<SymbolicExpr, 4> symbol_replacements;
  MLIRContext* context = first.GetMLIRContext();
  for (int id = 0; id < second.GetRangeVarsCount(); ++id) {
    symbol_replacements.push_back(CreateSymbolExpr(id, num_dims, context));
  }
  int64_t first_range_vars_count = first.GetRangeVarsCount();
  int64_t second_range_vars_count = second.GetRangeVarsCount();
  int64_t first_rt_vars_count = first.GetRTVarsCount();
  int64_t second_rt_vars_count = second.GetRTVarsCount();
  int64_t rt_vars_second_start =
      first_range_vars_count + second_range_vars_count;
  for (int64_t id = 0; id < second_rt_vars_count; ++id) {
    symbol_replacements.push_back(
        CreateSymbolExpr(rt_vars_second_start++, num_dims, context));
  }
  int64_t range_vars_first_start = second_range_vars_count;
  for (int64_t id = 0; id < first_range_vars_count; ++id) {
    symbol_replacements.push_back(
        CreateSymbolExpr(range_vars_first_start++, num_dims, context));
  }
  int64_t rt_vars_first_start =
      first_range_vars_count + second_range_vars_count + second_rt_vars_count;
  for (int64_t id = 0; id < first_rt_vars_count; ++id) {
    symbol_replacements.push_back(
        CreateSymbolExpr(rt_vars_first_start++, num_dims, context));
  }
  return symbol_replacements;
}

// Computes the symbols list mapping to go from
// [range_vars(map)|rt_vars(map)]
// to
// [range_vars(second)|range_vars(first)|rt_vars(second)|rt_vars(first)].
SmallVector<SymbolicExpr, 4> MapSymbolsToComposedSymbolsList(
    const IndexingMap& map, const IndexingMap& composed) {
  SmallVector<SymbolicExpr, 4> symbol_replacements;

  MLIRContext* context = map.GetMLIRContext();
  int64_t num_dims = map.GetSymbolicMap().GetNumDims();
  int64_t range_vars_start =
      composed.GetRangeVarsCount() - map.GetRangeVarsCount();
  for (int64_t id = 0; id < map.GetRangeVarsCount(); ++id) {
    symbol_replacements.push_back(
        CreateSymbolExpr(range_vars_start++, num_dims, context));
  }
  int64_t rt_vars_start = composed.GetSymbolCount() - map.GetRTVarsCount();
  for (int64_t id = 0; id < map.GetRTVarsCount(); ++id) {
    symbol_replacements.push_back(
        CreateSymbolExpr(rt_vars_start++, num_dims, context));
  }
  return symbol_replacements;
}

}  // namespace

// TODO(willfroom): Change the names to work items/groups.
static constexpr absl::string_view kVarKindDefault = "default";
static constexpr absl::string_view kVarKindThreadX = "th_x";
static constexpr absl::string_view kVarKindThreadY = "th_y";
static constexpr absl::string_view kVarKindThreadZ = "th_z";
static constexpr absl::string_view kVarKindBlockX = "bl_x";
static constexpr absl::string_view kVarKindBlockY = "bl_y";
static constexpr absl::string_view kVarKindBlockZ = "bl_z";
static constexpr absl::string_view kVarKindWarp = "warp";
static constexpr absl::string_view kVarKindWarpThread = "th_w";

absl::string_view ToVariableName(VariableKind var_kind) {
  switch (var_kind) {
    case VariableKind::kDefault:
      return kVarKindDefault;
    case VariableKind::kThreadX:
      return kVarKindThreadX;
    case VariableKind::kThreadY:
      return kVarKindThreadY;
    case VariableKind::kThreadZ:
      return kVarKindThreadZ;
    case VariableKind::kBlockX:
      return kVarKindBlockX;
    case VariableKind::kBlockY:
      return kVarKindBlockY;
    case VariableKind::kBlockZ:
      return kVarKindBlockZ;
    case VariableKind::kWarp:
      return kVarKindWarp;
    case VariableKind::kWarpThread:
      return kVarKindWarpThread;
  }
  llvm_unreachable("Unknown VariableType");
}

VariableKind ToVariableType(absl::string_view var_name) {
  if (var_name == kVarKindThreadX) {
    return VariableKind::kThreadX;
  }
  if (var_name == kVarKindThreadY) {
    return VariableKind::kThreadY;
  }
  if (var_name == kVarKindThreadZ) {
    return VariableKind::kThreadZ;
  }
  if (var_name == kVarKindBlockX) {
    return VariableKind::kBlockX;
  }
  if (var_name == kVarKindBlockY) {
    return VariableKind::kBlockY;
  }
  if (var_name == kVarKindBlockZ) {
    return VariableKind::kBlockZ;
  }
  if (var_name == kVarKindWarp) {
    return VariableKind::kWarp;
  }
  if (var_name == kVarKindWarpThread) {
    return VariableKind::kWarpThread;
  }
  return VariableKind::kDefault;
}

std::ostream& operator<<(std::ostream& out, VariableKind var_type) {
  out << ToVariableName(var_type);
  return out;
}

bool operator==(const IndexingMap::Variable& lhs,
                const IndexingMap::Variable& rhs) {
  return lhs.bounds == rhs.bounds;
}

std::vector<IndexingMap::Variable> DimVarsFromTensorSizes(
    absl::Span<const int64_t> tensor_sizes) {
  std::vector<IndexingMap::Variable> ranges;
  ranges.reserve(tensor_sizes.size());
  for (int64_t size : tensor_sizes) {
    ranges.emplace_back(0, size - 1);
  }
  return ranges;
}

std::vector<IndexingMap::Variable> DimVarsFromGPUGrid(
    absl::Span<const int64_t> grid_sizes) {
  CHECK_EQ(grid_sizes.size(), 6)
      << "Grid must be 6-dimensional (th_x, th_y, th_z, bl_x, bl_y, bl_z)";
  return {
      IndexingMap::Variable{0, grid_sizes[0] - 1, kVarKindThreadX},
      IndexingMap::Variable{0, grid_sizes[1] - 1, kVarKindThreadY},
      IndexingMap::Variable{0, grid_sizes[2] - 1, kVarKindThreadZ},
      IndexingMap::Variable{0, grid_sizes[3] - 1, kVarKindBlockX},
      IndexingMap::Variable{0, grid_sizes[4] - 1, kVarKindBlockY},
      IndexingMap::Variable{0, grid_sizes[5] - 1, kVarKindBlockZ},
  };
}

std::vector<IndexingMap::Variable> RangeVarsFromTensorSizes(
    absl::Span<const int64_t> tensor_sizes) {
  return DimVarsFromTensorSizes(tensor_sizes);
}

IndexingMap::IndexingMap(
    SymbolicMap symbolic_map, std::vector<IndexingMap::Variable> dimensions,
    std::vector<IndexingMap::Variable> range_vars,
    std::vector<IndexingMap::Variable> rt_vars,
    absl::Span<std::pair<SymbolicExpr, Interval> const> constraints)
    : symbolic_map_(symbolic_map),
      dim_vars_(std::move(dimensions)),
      range_vars_(std::move(range_vars)),
      rt_vars_(std::move(rt_vars)) {
  if (!VerifyVariableIntervals()) {
    ResetToKnownEmpty();
    return;
  }
  for (const auto& [expr, range] : constraints) {
    AddConstraint(expr, range);
  }
}

IndexingMap::IndexingMap(
    SymbolicMap symbolic_map, std::vector<IndexingMap::Variable> dimensions,
    std::vector<IndexingMap::Variable> range_vars,
    std::vector<IndexingMap::Variable> rt_vars,
    const llvm::MapVector<SymbolicExpr, Interval>& constraints)
    : IndexingMap(symbolic_map, std::move(dimensions), std::move(range_vars),
                  std::move(rt_vars), constraints.getArrayRef()) {}

IndexingMap IndexingMap::FromTensorSizes(
    SymbolicMap symbolic_map, absl::Span<const int64_t> dim_upper_bounds,
    absl::Span<const int64_t> symbol_upper_bounds) {
  return IndexingMap{symbolic_map, DimVarsFromTensorSizes(dim_upper_bounds),
                     RangeVarsFromTensorSizes(symbol_upper_bounds),
                     /*rt_vars=*/{}};
}

RangeEvaluator IndexingMap::GetRangeEvaluator() const {
  return RangeEvaluator(*this, GetMLIRContext());
}

llvm::SmallVector<Interval> IndexingMap::ComputeResultRanges() const {
  RangeEvaluator range_evaluator = GetRangeEvaluator();
  llvm::SmallVector<Interval> ranges;
  ranges.reserve(GetNumResults());
  for (SymbolicExpr expr : symbolic_map_.GetResults()) {
    ranges.push_back(range_evaluator.ComputeExpressionRange(expr));
  }
  return ranges;
}

const Interval& IndexingMap::GetDimensionBound(int64_t dim_id) const {
  return dim_vars_[dim_id].bounds;
}

Interval& IndexingMap::GetMutableDimensionBound(int64_t dim_id) {
  return dim_vars_[dim_id].bounds;
}

std::vector<Interval> IndexingMap::GetDimensionBounds() const {
  std::vector<Interval> bounds;
  bounds.reserve(symbolic_map_.GetNumDims());
  for (const auto& dim : dim_vars_) {
    bounds.push_back(dim.bounds);
  }
  return bounds;
}

const Interval& IndexingMap::GetSymbolBound(int64_t symbol_id) const {
  // Because symbolic map symbols are packed like [range_vars, rt_vars],
  // we have to pick the correct bounds.
  int64_t range_var_count = GetRangeVarsCount();
  return symbol_id < range_var_count
             ? range_vars_[symbol_id].bounds
             : rt_vars_[symbol_id - range_var_count].bounds;
}

Interval& IndexingMap::GetMutableSymbolBound(int64_t symbol_id) {
  // Because symbolic map symbols are packed like [range_vars, rt_vars],
  // we have to pick the correct bounds.
  int64_t range_var_count = GetRangeVarsCount();
  return symbol_id < range_var_count
             ? range_vars_[symbol_id].bounds
             : rt_vars_[symbol_id - range_var_count].bounds;
}

std::vector<Interval> IndexingMap::GetSymbolBounds() const {
  std::vector<Interval> bounds;
  bounds.reserve(symbolic_map_.GetNumSymbols());
  for (const auto& range_var : range_vars_) {
    bounds.push_back(range_var.bounds);
  }
  for (const auto& rt_var : rt_vars_) {
    bounds.push_back(rt_var.bounds);
  }
  return bounds;
}

void IndexingMap::AddConstraint(SymbolicExpr expr, Interval range) {
  // Do not add the constraint if the domain is already empty.
  if (IsKnownEmpty()) {
    return;
  }
  // If the range is empty, reset the indexing map to the canonical empty form.
  if (!range.IsFeasible()) {
    ResetToKnownEmpty();
    return;
  }
  int64_t num_dims = GetDimVarsCount();
  if (IsDimension(expr, num_dims)) {
    Interval& current_range = GetMutableDimensionBound(expr.GetValue());
    current_range = current_range.Intersect(range);
    if (!current_range.IsFeasible()) {
      ResetToKnownEmpty();
    }
    return;
  }
  if (IsSymbol(expr, num_dims)) {
    Interval& current_range =
        GetMutableSymbolBound(GetSymbolIndex(expr, num_dims));
    current_range = current_range.Intersect(range);
    if (!current_range.IsFeasible()) {
      ResetToKnownEmpty();
    }
    return;
  }
  if (expr.GetType() == SymbolicExprType::kConstant) {
    if (!range.Contains(expr.GetValue())) {
      ResetToKnownEmpty();
    }
    return;
  }
  auto [it, inserted] = constraints_.insert({expr, range});
  if (!inserted) {
    it->second = it->second.Intersect(range);
    if (!it->second.IsFeasible()) {
      ResetToKnownEmpty();
    }
  }
}

void IndexingMap::EraseConstraints(absl::Span<const SymbolicExpr> to_remove) {
  if (to_remove.empty()) {
    return;
  }
  llvm::SmallDenseSet<SymbolicExpr, 8> to_remove_set(to_remove.begin(),
                                                     to_remove.end());
  constraints_.remove_if(
      [&](const auto& entry) { return to_remove_set.contains(entry.first); });
}

bool IndexingMap::ConstraintsSatisfied(
    ArrayRef<SymbolicExpr> dim_const_exprs,
    ArrayRef<SymbolicExpr> symbol_const_exprs) const {
  CHECK(dim_const_exprs.size() == symbolic_map_.GetNumDims());
  CHECK(symbol_const_exprs.size() == symbolic_map_.GetNumSymbols());
  if (IsKnownEmpty()) {
    return false;
  }
  for (auto& [expr, range] : constraints_) {
    int64_t expr_value =
        expr.ReplaceDimsAndSymbols(dim_const_exprs, symbol_const_exprs)
            .GetValue();
    if (expr_value < range.lower || expr_value > range.upper) {
      return false;
    }
  }
  return true;
}

SmallVector<int64_t, 4> IndexingMap::Evaluate(
    ArrayRef<SymbolicExpr> dim_const_exprs,
    ArrayRef<SymbolicExpr> symbol_const_exprs) const {
  CHECK(dim_const_exprs.size() == GetDimensionCount());
  CHECK(symbol_const_exprs.size() == GetSymbolCount());
  SymbolicMap eval = symbolic_map_.ReplaceDimsAndSymbols(
      dim_const_exprs, symbol_const_exprs, GetDimensionCount(),
      symbol_const_exprs.size());
  return eval.GetConstantResults();
}

bool IndexingMap::IsSymbolConstrained(int64_t symbol_id) const {
  VariableID var_id = GetDimVarsCount() + symbol_id;
  SymbolicExpr::VisitedSet visited;
  for (const auto& [expr, _] : constraints_) {
    if (expr.IsFunctionOfVariable(var_id, visited)) {
      return true;
    }
  }
  return false;
}

void IndexingMap::RenameDimVar(int64_t id, absl::string_view new_name) {
  CHECK_LT(id, dim_vars_.size());
  dim_vars_[id].name = new_name;
}

RangeEvaluator::RangeEvaluator(const IndexingMap& indexing_map,
                               MLIRContext* mlir_context, bool use_constraints)
    : mlir_context_(mlir_context),
      indexing_map_(indexing_map),
      use_constraints_(use_constraints) {}

bool RangeEvaluator::HasConstraints() const {
  return use_constraints_ && !indexing_map_.GetSymbolicConstraints().empty();
}

bool RangeEvaluator::IsAlwaysPositiveOrZero(SymbolicExpr expr) {
  return ComputeExpressionRange(expr).lower >= 0;
}

Interval RangeEvaluator::ComputeExpressionRange(SymbolicExpr expr) {
  switch (expr.GetType()) {
    case SymbolicExprType::kConstant: {
      int64_t value = expr.GetValue();
      return Interval{value, value};
    }
    case SymbolicExprType::kVariable: {
      int64_t num_dims = indexing_map_.GetDimensionCount();
      if (IsDimension(expr, num_dims)) {
        int64_t dim_id = GetDimensionIndex(expr, num_dims);
        return indexing_map_.GetDimensionBound(dim_id);
      }
      int64_t symbol_id = GetSymbolIndex(expr, num_dims);
      return indexing_map_.GetSymbolBound(symbol_id);
    }
    default:
      break;
  }
  if (auto it = cache_.find(expr); it != cache_.end()) {
    return it->second;
  }
  CHECK(expr.IsBinaryOp());
  auto lhs = ComputeExpressionRange(expr.GetLHS());
  auto rhs = ComputeExpressionRange(expr.GetRHS());

  Interval result;
  switch (expr.GetType()) {
    case SymbolicExprType::kAdd:
      result = lhs + rhs;
      break;
    case SymbolicExprType::kMul:
      result = lhs * rhs;
      break;
    case SymbolicExprType::kMod: {
      CHECK(rhs.IsPoint()) << "RHS of mod must be a constant";
      int64_t m = rhs.lower;
      if (0 <= lhs.lower && lhs.upper < m) {
        result = lhs;
      } else {
        result = {0, m - 1};
      }
      break;
    }
    case SymbolicExprType::kFloorDiv: {
      CHECK(rhs.IsPoint()) << "RHS of floor_div must be a constant";
      int64_t d = rhs.lower;
      // TODO(jreiffers): Implement saturating semantics.
      int64_t a = llvm::divideFloorSigned(lhs.lower, d);
      int64_t b = llvm::divideFloorSigned(lhs.upper, d);
      result = {std::min(a, b), std::max(a, b)};
      break;
    }
    case SymbolicExprType::kMin:
      result = lhs.min(rhs);
      break;
    case SymbolicExprType::kMax:
      result = lhs.max(rhs);
      break;
    default:
      // We don't use ceildiv, so we don't support it.
      LOG(FATAL) << "Unsupported expression type: "
                 << static_cast<int>(expr.GetType());
  }

  if (use_constraints_) {
    const auto& constraints_map = indexing_map_.GetSymbolicConstraints();
    auto constraint = constraints_map.find(expr);
    if (constraint != constraints_map.end()) {
      result = result.Intersect(constraint->second);
    }
  }
  cache_[expr] = result;
  return result;
}

MLIRContext* IndexingMap::GetMLIRContext() const {
  return IsUndefined() ? nullptr : symbolic_map_.GetContext();
}

namespace {
bool EqualConstraints(const llvm::MapVector<SymbolicExpr, Interval>& lhs,
                      const llvm::MapVector<SymbolicExpr, Interval>& rhs) {
  if (lhs.size() != rhs.size()) {
    return false;
  }

  for (const auto& [key, value] : lhs) {
    auto it = rhs.find(key);
    if (it == rhs.end() || it->second != value) {
      return false;
    }
  }

  return true;
}
}  // namespace

bool operator==(const IndexingMap& lhs, const IndexingMap& rhs) {
  return lhs.GetSymbolicMap() == rhs.GetSymbolicMap() &&
         lhs.GetDimVars() == rhs.GetDimVars() &&
         lhs.GetRangeVars() == rhs.GetRangeVars() &&
         lhs.GetRTVars() == rhs.GetRTVars() &&
         EqualConstraints(lhs.GetSymbolicConstraints(),
                          rhs.GetSymbolicConstraints());
}

IndexingMap operator*(const IndexingMap& lhs, const IndexingMap& rhs) {
  return ComposeIndexingMaps(lhs, rhs);
}

bool IndexingMap::Verify(std::ostream& out) const {
  if (IsUndefined()) {
    return true;
  }
  if (symbolic_map_.GetNumDims() != dim_vars_.size()) {
    out << absl::StrCat(
        "number of dim vars (", dim_vars_.size(),
        ") must match the number of dimensions in the symbolic map (",
        symbolic_map_.GetNumDims(), ")");
    return false;
  }
  if (symbolic_map_.GetNumSymbols() != range_vars_.size() + rt_vars_.size()) {
    out << absl::StrCat(
        "number of range (", range_vars_.size(), ") + runtime (",
        rt_vars_.size(),
        ") variables must match the number of symbols in the symbolic map (",
        symbolic_map_.GetNumSymbols(), ")");
    return false;
  }
  return true;
}

// Simplification of IndexingMap has two main parts.
// At first we optimized constraints to make the domain as small and simple as
// possible. And only then we simplify the symbolic_map, because its
// simplification relies on lower/upper bounds of dimensions and symbols.

// Constraint simplification is performed in two stages repeated until
// convergence.
//   1. Simplify symbolic expressions in all constraints.
//   2. Simplify constraint ranges for all constraints.
// We don't optimize every constraint separately to avoid re-initialization of
// RangeEvaluator for every constraint. Note that we start with "expr"
// simplification, because the ranges of constraints were already optimized once
// when IndexingMap was constructed.
bool IndexingMap::Simplify(SimplifyPointDimensions simplify_point_dimensions) {
  if (IsUndefined() || IsKnownEmpty()) {
    return false;
  }

  // Simplify constraints to shrink the lower/upper bounds of dims and symbols.
  bool constraints_were_simplified = false;

  // Simplify symbolic_map using the optimized ranges.
  // Potentially, we can be smarter about recreating the range_evaluator.
  RangeEvaluator constraint_range_evaluator(*this, GetMLIRContext(),
                                            /*use_constraints=*/false);
  SymbolicExprSimplifier constraint_simplifier(&constraint_range_evaluator);
  while (true) {
    bool did_simplify = false;
    did_simplify |= constraint_simplifier.SimplifyConstraintExprs(*this);
    did_simplify |= constraint_simplifier.SimplifyConstraintRanges(*this);
    if (!did_simplify) {
      break;
    }
    constraints_were_simplified = true;
  }

  // Simplify dependent constraints.
  constraints_were_simplified |= MergeModConstraints();
  RangeEvaluator range_evaluator(*this, GetMLIRContext(),
                                 /*use_constraints=*/true);
  SymbolicMap simplified_symbolic_map =
      SymbolicExprSimplifier(&range_evaluator, simplify_point_dimensions)
          .Simplify(symbolic_map_);
  bool symbolic_map_was_simplified = simplified_symbolic_map != symbolic_map_;
  if (symbolic_map_was_simplified) {
    symbolic_map_ = simplified_symbolic_map;
  }
  return symbolic_map_was_simplified || constraints_were_simplified;
}

void SymbolicExprSimplifier::ApplyConstraintUpdates(
    IndexingMap& map, absl::Span<const SymbolicExpr> to_remove,
    absl::Span<const std::pair<SymbolicExpr, Interval>> to_add) {
  map.EraseConstraints(to_remove);
  // Constraint simplification runs with `use_constraints = false`, so only
  // variable-bound updates or emptying the map invalidate cached ranges.
  bool bounds_may_have_changed = false;
  for (const auto& [expr, range] : to_add) {
    if (expr.GetType() == SymbolicExprType::kVariable) {
      bounds_may_have_changed = true;
    }
    map.AddConstraint(expr, range);
  }
  if (bounds_may_have_changed || map.IsKnownEmpty()) {
    ClearCaches();
  }
}

bool SymbolicExprSimplifier::SimplifyConstraintExprs(IndexingMap& map) {
  // Simplify symbolic expression in the constraints_.
  SmallVector<SymbolicExpr, 8> to_remove;
  std::vector<std::pair<SymbolicExpr, Interval>> to_add;
  for (const auto& [expr, range] : map.GetSymbolicConstraints()) {
    SymbolicExpr simplified = Simplify(expr);

    // Skip constraints that are always satisfied.
    Interval evaluated_range =
        range_evaluator_->ComputeExpressionRange(simplified);
    if (!evaluated_range.Intersect(range).IsFeasible()) {
      map.ResetToKnownEmpty();
      ClearCaches();
      return true;
    }
    if (evaluated_range.upper <= range.upper &&
        evaluated_range.lower >= range.lower) {
      to_remove.push_back(expr);
      continue;
    }
    if (simplified == expr) {
      continue;
    }
    to_add.push_back({simplified, range});
    to_remove.push_back(expr);
  }
  ApplyConstraintUpdates(map, to_remove, to_add);
  return !to_add.empty();
}

bool SymbolicExprSimplifier::SimplifyConstraintRanges(IndexingMap& map) {
  SmallVector<SymbolicExpr, 8> to_remove;
  std::vector<std::pair<SymbolicExpr, Interval>> to_add;
  for (const auto& [expr, range] : map.GetSymbolicConstraints()) {
    SymbolicExpr simplified_expr = expr;
    Interval simplified_range = range;
    if (SimplifyConstraintRange(&simplified_expr, &simplified_range)) {
      to_add.push_back({simplified_expr, simplified_range});
      to_remove.push_back(expr);
    }
  }
  for (const auto& [expr, range] : pending_constraints_) {
    to_add.push_back({expr, range});
  }
  pending_constraints_.clear();
  ApplyConstraintUpdates(map, to_remove, to_add);
  return !to_add.empty();
}

std::tuple<SymbolicExpr, int64_t, SymbolicExpr>
SymbolicExprSimplifier::SplitSumByGcd(SymbolicExpr sum) {
  std::optional<int64_t> multiplier_gcd = std::nullopt;
  SymbolicExpr no_multiplier = zero_;
  VisitSummands(sum, [&](SymbolicExpr expr) {
    if (auto multiplier = GetConstantRhs(expr, SymbolicExprType::kMul)) {
      if (multiplier_gcd.has_value()) {
        multiplier_gcd = std::gcd(*multiplier_gcd, *multiplier);
      } else {
        multiplier_gcd = *multiplier;
      }
    }
  });

  // If nothing had a multiplier, or the GCD was 1, there's nothing to split.
  if (multiplier_gcd.value_or(1) == 1) {
    return {zero_, 1, sum};
  }

  auto scaled = MapSummands(sum, [&](SymbolicExpr expr) {
    if (auto multiplier = GetConstantRhs(expr, SymbolicExprType::kMul)) {
      // Rescale the multiplier.
      return GetLhs(expr) * (*multiplier / *multiplier_gcd);
    }
    // Extract the summand.
    no_multiplier = no_multiplier + expr;
    return zero_;
  });

  return {scaled, *multiplier_gcd, no_multiplier};
}

namespace {

bool IsFunctionOfUnusedVarsOnly(const UsedParameters& used_parameters,
                                const SmallBitVector& unused_dims_bit_vector,
                                const SmallBitVector& unused_symbols_bit_vector,
                                bool removing_dims, bool removing_symbols) {
  if (!used_parameters.dimension_ids.empty() && !removing_dims) {
    return false;
  }
  if (!used_parameters.symbol_ids.empty() && !removing_symbols) {
    return false;
  }

  for (int64_t dim_id : used_parameters.dimension_ids) {
    if (!unused_dims_bit_vector[dim_id]) {
      return false;
    }
  }
  for (int64_t symbol_id : used_parameters.symbol_ids) {
    if (!unused_symbols_bit_vector[symbol_id]) {
      return false;
    }
  }
  return true;
}

struct UnusedVariables {
  SmallBitVector unused_dims;
  SmallBitVector unused_symbols;
  SmallVector<SymbolicExpr> constraints_with_unused_vars_only;
};

// Detects unused dimensions and symbols in the inde
UnusedVariables DetectUnusedVariables(const IndexingMap& indexing_map,
                                      bool removing_dims,
                                      bool removing_symbols) {
  SymbolicMap symbolic_map = indexing_map.GetSymbolicMap();

  UnusedVariables unused_vars;
  // Find unused dimensions and symbols in the symbolic_map.
  unused_vars.unused_dims = GetUnusedDimensionsBitVector(symbolic_map);
  unused_vars.unused_symbols = GetUnusedSymbolsBitVector(symbolic_map);

  // Check if the symbols that are unused in `symbolic_map` are also unused in
  // expressions.
  SmallVector<std::pair<SymbolicExpr, UsedParameters>, 2>
      unused_constraints_candidates;
  for (const auto& [expr, range] : indexing_map.GetSymbolicConstraints()) {
    UsedParameters used_parameters =
        GetUsedParameters({expr}, indexing_map.GetDimensionCount());
    // If the expression uses only symbols that are unused in `symbolic_map`,
    // then we can remove it (because we will remove the symbols as well). Note
    // that the same is not true for dimensions, because of the existence of the
    // `RemoveUnusedSymbols` function.
    if (IsFunctionOfUnusedVarsOnly(used_parameters, unused_vars.unused_dims,
                                   unused_vars.unused_symbols, removing_dims,
                                   removing_symbols)) {
      unused_constraints_candidates.push_back({expr, used_parameters});
      continue;
    }
    // Otherwise, we need to mark all dims and symbols of these expr as "used".
    for (int64_t dim_id : used_parameters.dimension_ids) {
      unused_vars.unused_dims[dim_id] = false;
    }
    for (int64_t symbol_id : used_parameters.symbol_ids) {
      unused_vars.unused_symbols[symbol_id] = false;
    }
  }
  for (const auto& [expr, used_parameters] : unused_constraints_candidates) {
    if (IsFunctionOfUnusedVarsOnly(used_parameters, unused_vars.unused_dims,
                                   unused_vars.unused_symbols, removing_dims,
                                   removing_symbols)) {
      unused_vars.constraints_with_unused_vars_only.push_back(expr);
    }
  }
  return unused_vars;
}

SmallBitVector ConcatenateBitVectors(const SmallBitVector& lhs,
                                     const SmallBitVector& rhs) {
  SmallBitVector concat(lhs.size() + rhs.size(), false);
  int id = 0;
  for (int i = 0; i < lhs.size(); ++i, ++id) {
    concat[id] = lhs[i];
  }
  for (int i = 0; i < rhs.size(); ++i, ++id) {
    concat[id] = rhs[i];
  }
  return concat;
}

void CollectUsedParameters(SymbolicExpr expr, int64_t num_dims,
                           SmallVector<int64_t>& dimension_ids,
                           SmallVector<int64_t>& symbol_ids,
                           llvm::SmallDenseSet<SymbolicExpr, 16>& visited) {
  if (!expr) {
    return;
  }
  switch (expr.GetType()) {
    case SymbolicExprType::kConstant:
      return;
    case SymbolicExprType::kVariable: {
      VariableID var_id = expr.GetValue();
      if (var_id < num_dims) {
        dimension_ids.push_back(var_id);
      } else {
        symbol_ids.push_back(var_id - num_dims);
      }
      return;
    }
    default:
      if (!visited.insert(expr).second) {
        return;
      }
      CollectUsedParameters(expr.GetLHS(), num_dims, dimension_ids, symbol_ids,
                            visited);
      CollectUsedParameters(expr.GetRHS(), num_dims, dimension_ids, symbol_ids,
                            visited);
      return;
  }
}

}  // namespace

UsedParameters GetUsedParameters(absl::Span<const SymbolicExpr> exprs,
                                 int64_t num_dims) {
  SmallVector<int64_t> dimension_ids;
  SmallVector<int64_t> symbol_ids;
  llvm::SmallDenseSet<SymbolicExpr, 16> visited;
  for (const SymbolicExpr& expr : exprs) {
    CollectUsedParameters(expr, num_dims, dimension_ids, symbol_ids, visited);
  }
  llvm::sort(dimension_ids);
  dimension_ids.erase(llvm::unique(dimension_ids), dimension_ids.end());
  llvm::sort(symbol_ids);
  symbol_ids.erase(llvm::unique(symbol_ids), symbol_ids.end());
  return {std::move(dimension_ids), std::move(symbol_ids)};
}

bool IndexingMap::CompressVars(const llvm::SmallBitVector& unused_dims,
                               const llvm::SmallBitVector& unused_symbols) {
  MLIRContext* mlir_context = GetMLIRContext();

  bool num_dims_changed = unused_dims.count() > 0;
  bool num_symbols_changed = unused_symbols.count() > 0;
  if (!num_dims_changed && !num_symbols_changed) {
    return false;
  }

  unsigned num_dims_before = GetDimensionCount();
  unsigned num_symbols_before = GetSymbolCount();
  unsigned num_dims_after = num_dims_before - unused_dims.count();

  // Compress DimVars.
  SmallVector<SymbolicExpr> dim_replacements;
  if (num_dims_changed) {
    symbolic_map_ = CompressDims(symbolic_map_, unused_dims);
    std::vector<IndexingMap::Variable> compressed_dim_vars;
    dim_replacements = SmallVector<SymbolicExpr, 2>(
        num_dims_before, CreateSymbolicConstant(0, mlir_context));
    int64_t used_dims_count = 0;
    for (int i = 0; i < unused_dims.size(); ++i) {
      if (!unused_dims[i]) {
        compressed_dim_vars.push_back(dim_vars_[i]);
        dim_replacements[i] = CreateDimExpr(used_dims_count++, mlir_context);
      }
    }
    dim_vars_ = std::move(compressed_dim_vars);
  }

  // Compress RangeVars and RTVars.
  SmallVector<SymbolicExpr> symbol_replacements;
  if (num_symbols_changed) {
    symbolic_map_ = CompressSymbols(symbolic_map_, unused_symbols);
    symbol_replacements = SmallVector<SymbolicExpr, 2>(
        num_symbols_before, CreateSymbolicConstant(0, mlir_context));
    std::vector<IndexingMap::Variable> compressed_range_vars;
    std::vector<IndexingMap::Variable> compressed_rt_vars;
    int64_t used_symbols_count = 0;
    auto range_vars_count = range_vars_.size();
    for (int i = 0; i < unused_symbols.size(); ++i) {
      if (!unused_symbols[i]) {
        if (i < range_vars_count) {
          compressed_range_vars.push_back(range_vars_[i]);
        } else {
          compressed_rt_vars.push_back(rt_vars_[i - range_vars_count]);
        }
        symbol_replacements[i] = CreateSymbolExpr(used_symbols_count++,
                                                  num_dims_after, mlir_context);
      }
    }
    range_vars_ = std::move(compressed_range_vars);
    rt_vars_ = std::move(compressed_rt_vars);
  }

  // Update constraints in linear time.
  SmallVector<SymbolicExpr, 8> to_remove;
  std::vector<std::pair<SymbolicExpr, Interval>> to_add;
  SymbolicExpr::ReplaceCache replace_cache;
  for (const auto& [expr, range] : constraints_) {
    SymbolicExpr updated_expr = expr.ReplaceDimsAndSymbols(
        dim_replacements, symbol_replacements, num_dims_before, num_dims_after,
        replace_cache);
    if (updated_expr == expr) {
      continue;
    }
    to_add.push_back({updated_expr, range});
    to_remove.push_back(expr);
  }
  EraseConstraints(to_remove);
  for (const auto& [expr, range] : to_add) {
    AddConstraint(expr, range);
  }
  return true;
}

SmallBitVector IndexingMap::RemoveUnusedSymbols() {
  if (IsUndefined() || GetSymbolCount() == 0) {
    return {};
  }
  UnusedVariables unused_vars = DetectUnusedVariables(
      *this, /*removing_dims=*/false, /*removing_symbols=*/true);
  EraseConstraints(unused_vars.constraints_with_unused_vars_only);
  if (!CompressVars(/*unused_dims=*/{}, unused_vars.unused_symbols)) {
    return {};
  }
  return std::move(unused_vars).unused_symbols;
}

void IndexingMap::ResetToKnownEmpty() {
  auto zero = CreateSymbolicConstant(0, GetMLIRContext());
  symbolic_map_ = SymbolicMap::Get(
      GetMLIRContext(), symbolic_map_.GetNumDims(),
      symbolic_map_.GetNumSymbols(),
      llvm::SmallVector<SymbolicExpr>(symbolic_map_.GetNumResults(), zero));
  for (auto& dim_var : dim_vars_) {
    dim_var.bounds = Interval{0, -1};
  }
  for (auto& range_var : range_vars_) {
    range_var.bounds = Interval{0, -1};
  }
  constraints_.clear();
  is_known_empty_ = true;
}

bool IndexingMap::VerifyVariableIntervals() {
  // TODO: Check if the variable names are unique.
  return llvm::all_of(dim_vars_,
                      [](const IndexingMap::Variable& dim_var) {
                        return dim_var.bounds.IsFeasible();
                      }) &&
         llvm::all_of(range_vars_,
                      [](const IndexingMap::Variable& range_var) {
                        return range_var.bounds.IsFeasible();
                      }) &&
         llvm::all_of(rt_vars_, [](const IndexingMap::Variable& rt_var) {
           return rt_var.bounds.IsFeasible();
         });
}

SmallBitVector IndexingMap::RemoveUnusedVars() {
  if (IsUndefined()) {
    return {};
  }

  UnusedVariables unused_vars = DetectUnusedVariables(
      *this, /*removing_dims=*/true, /*removing_symbols=*/true);
  EraseConstraints(unused_vars.constraints_with_unused_vars_only);
  if (!CompressVars(unused_vars.unused_dims, unused_vars.unused_symbols)) {
    return {};
  }
  return ConcatenateBitVectors(unused_vars.unused_dims,
                               unused_vars.unused_symbols);
}

bool IndexingMap::MergeModConstraints() {
  RangeEvaluator range_evaluator(*this, GetMLIRContext(),
                                 /*use_constraints=*/false);
  bool did_simplify = false;

  // Group constraints by LHS.
  llvm::MapVector<SymbolicExpr, llvm::SmallVector<SymbolicExpr, 2>>
      grouped_constraints;
  for (const auto& [expr, _] : constraints_) {
    if (expr.GetType() != SymbolicExprType::kMod) {
      continue;
    }
    grouped_constraints[expr.GetLHS()].push_back(expr);
  }

  SmallVector<SymbolicExpr, 8> to_remove;
  SmallVector<std::pair<SymbolicExpr, Interval>, 2> to_add;
  // Merge constraints of type MOD.
  // (X mod 3 == 0) & (X mod 2 == 0) => (X mod 6 == 0)
  for (const auto& [lhs, binops] : grouped_constraints) {
    llvm::MapVector<int64_t, llvm::SmallVector<SymbolicExpr, 2>> mod_groups;
    for (const auto& binop : binops) {
      Interval mod_result = constraints_[binop];
      if (mod_result.IsPoint()) {
        mod_groups[mod_result.lower].push_back(binop);
      }
    }
    if (mod_groups.empty()) continue;

    // Update domain for dimensions and symbols only.
    Interval* interval_to_update = nullptr;
    if (IsDimension(lhs, GetDimensionCount())) {
      interval_to_update = &GetMutableDimensionBound(
          GetDimensionIndex(lhs, GetDimensionCount()));
    } else if (IsSymbol(lhs, GetDimensionCount())) {
      interval_to_update =
          &GetMutableSymbolBound(GetSymbolIndex(lhs, GetDimensionCount()));
    }
    for (const auto& [res, ops] : mod_groups) {
      // Calculate least common multiple for the divisors.
      int64_t div = 1;
      for (const auto& op : ops) {
        int64_t rhs_value =
            range_evaluator.ComputeExpressionRange(op.GetRHS()).lower;
        div = std::lcm(div, rhs_value);
      }
      // Replace multiple constraints with a merged one.
      if (ops.size() > 1) {
        to_remove.append(ops.begin(), ops.end());
        to_add.push_back({lhs % div, Interval{res, res}});
        did_simplify = true;
      }
      // Update dimension and symbol bounds.
      // TODO(b/347240603): If there are 2 constraints for the same dimension,
      // but we cannot merge them, then the final interval of the dimension may
      // depend on the order of iteration of mod_groups, and it may change
      // multiple times if we call MergeModConstraints() repeatedly, until
      // reaching a "sharp limit".
      if (interval_to_update != nullptr) {
        Interval old = *interval_to_update;
        const int64_t lo =
            old.lower + llvm::mod(res - llvm::mod(old.lower, div), div);
        const int64_t hi =
            old.upper - llvm::mod(llvm::mod(old.upper, div) - res, div);
        if (lo > hi) {
          ResetToKnownEmpty();
          return true;
        }
        *interval_to_update = Interval{lo, hi};
        if (*interval_to_update != old) {
          range_evaluator.ClearCache();
          did_simplify = true;
        }
      }
    }
  }
  EraseConstraints(to_remove);
  for (const auto& [expr, interval] : to_add) {
    constraints_[expr] = interval;
  }

  return did_simplify;
}

IndexingMap ComposeIndexingMaps(const IndexingMap& first,
                                const IndexingMap& second) {
  if (second.IsUndefined() || first.IsUndefined()) {
    return IndexingMap::GetUndefined();
  }
  MLIRContext* mlir_context = first.GetMLIRContext();
  SymbolicMap producer_symbolic_map = second.GetSymbolicMap();
  SymbolicMap composed_map =
      producer_symbolic_map.Compose(first.GetSymbolicMap());
  int64_t composed_dims = composed_map.GetNumDims();
  // The symbols in the composed map, i.e. combined
  // producer_map.compose(consumer_map) are packed as
  // [range_vars(second)|rt_vars(second)|range_vars(first)|rt_vars(first)].
  std::vector<IndexingMap::Variable> combined_range_vars;
  combined_range_vars.reserve(second.GetRangeVarsCount() +
                              first.GetRangeVarsCount());
  for (const IndexingMap::Variable& range_var :
       llvm::concat<const IndexingMap::Variable>(second.GetRangeVars(),
                                                 first.GetRangeVars())) {
    combined_range_vars.push_back(range_var);
  }
  std::vector<IndexingMap::Variable> combined_rt_vars;
  combined_rt_vars.reserve(second.GetRTVarsCount() + first.GetRTVarsCount());
  for (const IndexingMap::Variable& rt_var :
       llvm::concat<const IndexingMap::Variable>(second.GetRTVars(),
                                                 first.GetRTVars())) {
    combined_rt_vars.push_back(rt_var);
  }
  // The symbols in the composed map have to be permuted to keep the invariant
  // that range_vars go before rt_vars in the composed symbolic map symbols
  // list.
  SmallVector<SymbolicExpr, 4> symbol_replacements =
      GetComposedSymbolsPermutationToCorrectOrder(first, second, composed_dims);
  if (!symbol_replacements.empty()) {
    composed_map = composed_map.ReplaceDimsAndSymbols(
        /*dim_replacements=*/{}, symbol_replacements, composed_dims,
        composed_map.GetNumSymbols());
  }
  IndexingMap composed_indexing_map(composed_map, first.GetDimVars(),
                                    std::move(combined_range_vars),
                                    std::move(combined_rt_vars));

  // Add constraints that are already present in the producer_map. We have to
  // compute consumer_map(producer_constraints). To keep all symbols and
  // dimension IDs the same as in the `composed_indexing_map.symbolic_map`, we
  // create an SymbolicMap
  // (dims of producer_symbolic_map)[symbols_of_producer_symbolic_map] =
  //   (constraint_1, ..., constraint_N) and then compose.
  if (!second.GetSymbolicConstraints().empty()) {
    llvm::SmallVector<SymbolicExpr> constraints;
    llvm::SmallVector<Interval> constraints_ranges;
    constraints.reserve(second.GetSymbolicConstraints().size());
    constraints_ranges.reserve(second.GetSymbolicConstraints().size());
    for (const auto& [expr, range] : second.GetSymbolicConstraints()) {
      constraints.push_back(expr);
      constraints_ranges.push_back(range);
    }
    auto constraints_map =
        SymbolicMap::Get(mlir_context, producer_symbolic_map.GetNumDims(),
                         producer_symbolic_map.GetNumSymbols(), constraints);
    auto remapped_constraints =
        constraints_map.Compose(first.GetSymbolicMap())
            .ReplaceDimsAndSymbols(/*dim_replacements=*/{}, symbol_replacements,
                                   composed_indexing_map.GetDimensionCount(),
                                   composed_indexing_map.GetSymbolCount());
    for (const auto& [expr, range] :
         llvm::zip(remapped_constraints.GetResults(), constraints_ranges)) {
      composed_indexing_map.AddConstraint(expr, range);
    }
  }
  // Remap symbol ids and add constraints that are already present in the
  // consumer_map.
  SmallVector<SymbolicExpr, 4> first_map_symbols_to_composed_symbols =
      MapSymbolsToComposedSymbolsList(first, composed_indexing_map);
  SymbolicExpr::ReplaceCache replace_cache;
  for (const auto& [expr, range] : first.GetSymbolicConstraints()) {
    composed_indexing_map.AddConstraint(
        expr.ReplaceDimsAndSymbols({}, first_map_symbols_to_composed_symbols,
                                   composed_dims, composed_dims, replace_cache),
        range);
  }
  // Add constraints for consumer's codomain w.r.t. producer's domain.
  for (int64_t index = 0; index < first.GetSymbolicMap().GetNumResults();
       ++index) {
    auto expr = first.GetSymbolicMap().GetResult(index);
    Interval producer_dim_range = second.GetDimensionBound(index);
    composed_indexing_map.AddConstraint(
        expr.ReplaceDimsAndSymbols({}, first_map_symbols_to_composed_symbols,
                                   composed_dims, composed_dims, replace_cache),
        producer_dim_range);
  }
  return composed_indexing_map;
}

bool IndexingMap::RescaleSymbols() {
  MergeModConstraints();

  llvm::SmallDenseSet<SymbolicExpr, 8> to_delete;
  llvm::DenseMap<SymbolicExpr, SymbolicExpr> to_replace;

  for (const auto& [expr, range] : constraints_) {
    if (range.lower != range.upper) {
      continue;
    }
    auto shift_value = range.lower;

    if (expr.GetType() != SymbolicExprType::kMod) {
      continue;
    }
    auto mod_expr = expr;

    auto constant_expr = mod_expr.GetRHS();
    if (constant_expr.GetType() != SymbolicExprType::kConstant) {
      continue;
    }

    // We don't rescale mod expressions with non-positive divisors.
    if (constant_expr.GetValue() <= 0) {
      continue;
    }
    auto scaling_factor = constant_expr.GetValue();

    // TODO(majnemer): Clarify whether RTVars should be rescaled (updating any
    // bound runtime operand) or rename `RescaleSymbols` to `RescaleRangeVars`.
    if (!IsSymbol(mod_expr.GetLHS(), GetDimensionCount()) ||
        !IsRangeVarSymbol(mod_expr.GetLHS())) {
      continue;
    }
    SymbolicExpr symbol_expr = mod_expr.GetLHS();

    // In case there are two mod constraints which were not merged, we only
    // support rescaling by one.
    // TODO(b/347240603): The result shouldn't depend on the hashmap's iteration
    // order.
    if (to_replace.contains(symbol_expr)) {
      continue;
    }

    to_replace[symbol_expr] = constant_expr * symbol_expr + shift_value;
    to_delete.insert(expr);

    auto& symbol_range =
        range_vars_[GetSymbolIndex(symbol_expr, GetDimensionCount())].bounds;
    symbol_range.lower = (symbol_range.lower - shift_value) / scaling_factor;
    symbol_range.upper = (symbol_range.upper - shift_value) / scaling_factor;
  }

  if (to_delete.empty()) {
    return false;
  }

  symbolic_map_ = symbolic_map_.Replace(to_replace);

  llvm::MapVector<SymbolicExpr, Interval> new_constraints;
  SymbolicExpr::ReplaceCache replace_cache;
  for (const auto& [expr, range] : constraints_) {
    if (!to_delete.contains(expr)) {
      new_constraints[expr.Replace(to_replace, replace_cache)] = range;
    }
  }
  constraints_ = std::move(new_constraints);

  return true;
}

bool IndexingMap::IsRangeVarSymbol(SymbolicExpr symbol) const {
  unsigned int position = GetSymbolIndex(symbol, GetDimensionCount());
  CHECK_LT(position, GetSymbolCount());
  return position < range_vars_.size();
}

bool IndexingMap::IsRTVarSymbol(SymbolicExpr symbol) const {
  unsigned int position = GetSymbolIndex(symbol, GetDimensionCount());
  CHECK_LT(position, GetSymbolCount());
  return position >= range_vars_.size();
}

IndexingMap IndexingMap::ConvertSymbolsToDimensions() const {
  int num_symbols = GetSymbolCount();
  if (IsUndefined() || IsKnownEmpty() || num_symbols == 0) {
    return *this;
  }
  int num_dims = GetDimensionCount();

  MLIRContext* mlir_context = GetMLIRContext();
  int64_t num_vars = num_dims + num_symbols;

  std::vector<IndexingMap::Variable> new_dim_vars;
  new_dim_vars.reserve(num_vars);

  // // Populate the existing dims.
  llvm::append_range(new_dim_vars, GetDimVars());

  // Capture the existing symbols as dims.
  SmallVector<SymbolicExpr> syms_replacements;
  int64_t symbol_id = num_dims;
  for (const IndexingMap::Variable& var :
       llvm::concat<const IndexingMap::Variable>(range_vars_, rt_vars_)) {
    syms_replacements.push_back(CreateDimExpr(symbol_id++, mlir_context));
    new_dim_vars.push_back(IndexingMap::Variable{var.bounds});
  }

  // Update constraints.
  SmallVector<std::pair<SymbolicExpr, Interval>, 4> new_constraints;
  for (const auto& [expr, range] : constraints_) {
    new_constraints.push_back(std::make_pair(
        expr.ReplaceDimsAndSymbols({}, syms_replacements, num_dims), range));
  }

  SymbolicMap canonical_map =
      symbolic_map_.ReplaceDimsAndSymbols({}, syms_replacements, num_vars, 0);
  IndexingMap new_indexing_map(canonical_map, new_dim_vars, /*range_vars=*/{},
                               /*rt_vars=*/{}, new_constraints);
  return new_indexing_map;
}

IndexingMap ConvertRangeVariablesToDimensions(
    const IndexingMap& map, ArrayRef<int64_t> range_var_indices) {
  CHECK(std::is_sorted(range_var_indices.begin(), range_var_indices.end()));
  auto* mlir_context = map.GetMLIRContext();
  SymbolicMap symbolic_map = map.GetSymbolicMap();
  int64_t num_dims = symbolic_map.GetNumDims();
  int64_t num_symbols = symbolic_map.GetNumSymbols();
  int64_t num_result_dims = num_dims + range_var_indices.size();
  int64_t num_result_symbols = num_symbols - range_var_indices.size();
  // Update the symbolic map and the variables.
  std::vector<IndexingMap::Variable> dims = map.GetDimVars();
  std::vector<IndexingMap::Variable> range_vars;
  SmallVector<SymbolicExpr> symbol_replacements;
  symbol_replacements.reserve(num_symbols);
  int64_t updated_count = 0;
  int64_t range_var_indices_count = range_var_indices.size();
  for (int i = 0; i < map.GetRangeVarsCount(); ++i) {
    auto range_var = map.GetRangeVar(i);
    if (updated_count < range_var_indices_count &&
        i == range_var_indices[updated_count]) {
      symbol_replacements.push_back(
          CreateDimExpr(num_dims + updated_count, mlir_context));
      dims.push_back(range_var);
      updated_count++;
    } else {
      symbol_replacements.push_back(
          CreateSymbolExpr(i - updated_count, num_result_dims, mlir_context));
      range_vars.push_back(range_var);
    }
  }
  CHECK_EQ(updated_count, range_var_indices_count)
      << "Not all replacements were used";
  for (int i = 0; i < map.GetRTVarsCount(); ++i) {
    symbol_replacements.push_back(
        CreateSymbolExpr(map.GetRangeVarsCount() - range_var_indices_count + i,
                         num_result_dims, mlir_context));
  }
  CHECK_EQ(symbol_replacements.size(), symbolic_map.GetNumSymbols())
      << "All symbols must be updated";

  SymbolicMap converted_symbolic_map = symbolic_map.ReplaceDimsAndSymbols(
      /*dim_replacements=*/{}, symbol_replacements,
      /*num_result_dims=*/num_result_dims,
      /*num_result_symbols=*/num_result_symbols);

  // Update the constraints.
  std::vector<std::pair<SymbolicExpr, Interval>> constraints;
  constraints.reserve(map.GetConstraintsCount());
  for (auto constraint : map.GetSymbolicConstraints()) {
    constraints.push_back({constraint.first.ReplaceDimsAndSymbols(
                               {}, symbol_replacements, num_dims),
                           constraint.second});
  }
  return IndexingMap{converted_symbolic_map, std::move(dims),
                     std::move(range_vars), map.GetRTVars(), constraints};
}

}  // namespace xla
