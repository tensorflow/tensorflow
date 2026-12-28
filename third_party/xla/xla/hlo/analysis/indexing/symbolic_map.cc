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

#include "xla/hlo/analysis/indexing/symbolic_map.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include "absl/base/nullability.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/types/span.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/hlo/analysis/indexing/symbolic_expr.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/indexing/symbolic_map_serialization.h"

namespace xla {
namespace {

// Dimensions occupy `[0, kSymbolOffset)` and symbols occupy `[kSymbolOffset,
// ...)`, so symbol IDs do not depend on the number of dimensions.
constexpr VariableID kSymbolOffset = VariableID{1} << 30;

SymbolicExprContext* absl_nullable ResolveContext(
    mlir::MLIRContext* absl_nullable ctx) {
  return ctx != nullptr ? GetSymbolicExprContext(ctx) : nullptr;
}

llvm::SmallVector<SymbolicExpr> CreateVariableRange(SymbolicExprContext* ctx,
                                                    int64_t n,
                                                    int64_t offset = 0) {
  llvm::SmallVector<SymbolicExpr> replacements;
  replacements.reserve(n);
  for (int64_t i = 0; i < n; ++i) {
    replacements.push_back(CreateSymbolicVariable(offset + i, ctx));
  }
  return replacements;
}

llvm::DenseSet<VariableID> GetUsedVariablesFromExpressions(
    absl::Span<const SymbolicExpr> expressions) {
  llvm::DenseSet<VariableID> used_vars;
  SymbolicExpr::VisitedSet visited;
  for (const auto& expr : expressions) {
    expr.GetUsedVariables(used_vars, visited);
  }
  return used_vars;
}

}  // namespace

VariableID GetSymbolVariableId(int64_t symbol_id) {
  CHECK_GE(symbol_id, 0);
  return kSymbolOffset + symbol_id;
}

bool IsValidDimId(int64_t dim_id) {
  return dim_id >= 0 && dim_id < kSymbolOffset;
}

SymbolicExpr CreateDimExpr(unsigned dim_id, SymbolicExprContext* context) {
  CHECK(IsValidDimId(dim_id));
  return CreateSymbolicVariable(dim_id, context);
}

SymbolicExpr CreateDimExpr(unsigned dim_id, mlir::MLIRContext* context) {
  return CreateDimExpr(dim_id, GetSymbolicExprContext(context));
}

bool IsDimension(SymbolicExpr expr, int64_t num_dims) {
  return expr.GetType() == SymbolicExprType::kVariable &&
         expr.GetValue() >= 0 && expr.GetValue() < kSymbolOffset;
}

bool IsSymbol(SymbolicExpr expr, int64_t num_dims) {
  return expr.GetType() == SymbolicExprType::kVariable &&
         expr.GetValue() >= kSymbolOffset;
}

int64_t GetSymbolIndex(SymbolicExpr expr, int64_t num_dims) {
  CHECK(IsSymbol(expr, num_dims));
  return expr.GetValue() - kSymbolOffset;
}

SymbolicExpr ReplaceDimsAndSymbols(
    SymbolicExpr expr, absl::Span<const SymbolicExpr> dim_replacements,
    absl::Span<const SymbolicExpr> sym_replacements) {
  SymbolicExpr::ReplaceCache cache;
  return ReplaceDimsAndSymbols(expr, dim_replacements, sym_replacements, cache);
}

SymbolicExpr ReplaceDimsAndSymbols(
    SymbolicExpr expr, absl::Span<const SymbolicExpr> dim_replacements,
    absl::Span<const SymbolicExpr> sym_replacements,
    SymbolicExpr::ReplaceCache& cache) {
  return internal::ReplaceVariableRanges(
      expr, {{0, dim_replacements}, {kSymbolOffset, sym_replacements}}, cache);
}

int64_t EvaluateSymbolicExpr(SymbolicExpr expr,
                             absl::Span<const int64_t> dim_values,
                             absl::Span<const int64_t> sym_values) {
  SymbolicExpr::EvaluateCache cache;
  return EvaluateSymbolicExpr(expr, dim_values, sym_values, cache);
}

int64_t EvaluateSymbolicExpr(SymbolicExpr expr,
                             absl::Span<const int64_t> dim_values,
                             absl::Span<const int64_t> sym_values,
                             SymbolicExpr::EvaluateCache& cache) {
  return internal::EvaluateVariableRanges(
      expr, {{0, dim_values}, {kSymbolOffset, sym_values}}, cache);
}

std::optional<int64_t> SafeEvaluateSymbolicExpr(
    SymbolicExpr expr, absl::Span<const int64_t> dim_values,
    absl::Span<const int64_t> sym_values) {
  return internal::SafeEvaluateVariableRanges(
      expr, {{0, dim_values}, {kSymbolOffset, sym_values}});
}

SymbolicMap::SymbolicMap(SymbolicExprContext* absl_nullable ctx,
                         int64_t num_dimensions, int64_t num_symbols,
                         llvm::SmallVector<SymbolicExpr> exprs)
    : ctx_(ctx),
      num_dimensions_(num_dimensions),
      num_symbols_(num_symbols),
      exprs_(std::move(exprs)) {
  CHECK_LE(num_dimensions_, kSymbolOffset);
}

/*static*/ SymbolicMap SymbolicMap::Get(SymbolicExprContext* ctx,
                                        int64_t num_dimensions,
                                        int64_t num_symbols,
                                        llvm::SmallVector<SymbolicExpr> exprs) {
  return SymbolicMap(ctx, num_dimensions, num_symbols, std::move(exprs));
}

/*static*/ SymbolicMap SymbolicMap::Get(mlir::MLIRContext* ctx,
                                        int64_t num_dimensions,
                                        int64_t num_symbols,
                                        llvm::SmallVector<SymbolicExpr> exprs) {
  return SymbolicMap(ResolveContext(ctx), num_dimensions, num_symbols,
                     std::move(exprs));
}

/*static*/ SymbolicMap SymbolicMap::GetMultiDimIdentityMap(
    int64_t num_dimensions, SymbolicExprContext* ctx) {
  return SymbolicMap(ctx, num_dimensions, /*num_symbols=*/0,
                     CreateVariableRange(ctx, num_dimensions));
}

/*static*/ SymbolicMap SymbolicMap::GetMultiDimIdentityMap(
    int64_t num_dimensions, mlir::MLIRContext* ctx) {
  return GetMultiDimIdentityMap(num_dimensions, ResolveContext(ctx));
}

std::string SymbolicMap::ToString() const {
  std::string s;
  llvm::raw_string_ostream os(s);
  xla::Print(*this, os);
  return os.str();
}

bool SymbolicMap::IsIdentity() const {
  if (num_dimensions_ != GetNumResults()) {
    return false;
  }
  for (int i = 0; i < num_dimensions_; ++i) {
    const auto& expr = exprs_[i];
    if (expr.GetType() != SymbolicExprType::kVariable || expr.GetValue() != i) {
      return false;
    }
  }
  return true;
}

bool SymbolicMap::IsConstant() const {
  for (const auto& expr : exprs_) {
    if (expr.GetType() != SymbolicExprType::kConstant) {
      return false;
    }
  }
  return true;
}

bool SymbolicMap::IsFunctionOfDim(int64_t dim_id) const {
  SymbolicExpr::VisitedSet visited;
  for (const auto& expr : exprs_) {
    if (expr.IsFunctionOfVariable(dim_id, visited)) {
      return true;
    }
  }
  return false;
}

bool SymbolicMap::IsFunctionOfSymbol(int64_t symbol_id) const {
  SymbolicExpr::VisitedSet visited;
  for (const auto& expr : exprs_) {
    if (expr.IsFunctionOfVariable(GetSymbolVariableId(symbol_id), visited)) {
      return true;
    }
  }
  return false;
}

llvm::SmallVector<int64_t> SymbolicMap::GetConstantResults() const {
  CHECK(IsConstant()) << "Cannot get constant results from a non-constant map";
  llvm::SmallVector<int64_t> constants;
  constants.reserve(exprs_.size());
  for (const auto& expr : exprs_) {
    constants.push_back(expr.GetValue());
  }
  return constants;
}

llvm::SmallVector<int64_t> SymbolicMap::Evaluate(
    absl::Span<int64_t const> dim_values,
    absl::Span<int64_t const> symbol_values) const {
  CHECK_EQ(GetNumDims(), dim_values.size());
  CHECK_EQ(GetNumSymbols(), symbol_values.size());

  llvm::SmallVector<int64_t> results;
  results.reserve(GetNumResults());
  SymbolicExpr::EvaluateCache cache;
  for (SymbolicExpr expr : exprs_) {
    results.push_back(
        EvaluateSymbolicExpr(expr, dim_values, symbol_values, cache));
  }
  return results;
}

SymbolicMap SymbolicMap::ReplaceDimsAndSymbols(
    absl::Span<const SymbolicExpr> dim_replacements,
    absl::Span<const SymbolicExpr> sym_replacements, int64_t num_result_dims,
    int64_t num_result_symbols) const {
  CHECK(dim_replacements.empty() || dim_replacements.size() == num_dimensions_);
  CHECK(sym_replacements.empty() || sym_replacements.size() == num_symbols_);
  if (dim_replacements.empty() && sym_replacements.empty()) {
    if (num_result_dims == num_dimensions_ &&
        num_result_symbols == num_symbols_) {
      return *this;
    }
    return SymbolicMap(ctx_, num_result_dims, num_result_symbols, exprs_);
  }

  llvm::SmallVector<SymbolicExpr> new_exprs;
  new_exprs.reserve(exprs_.size());
  SymbolicExpr::ReplaceCache cache;
  for (const auto& expr : exprs_) {
    new_exprs.push_back(xla::ReplaceDimsAndSymbols(expr, dim_replacements,
                                                   sym_replacements, cache));
  }
  return SymbolicMap(ctx_, num_result_dims, num_result_symbols,
                     std::move(new_exprs));
}

SymbolicMap SymbolicMap::Compose(const SymbolicMap& other) const {
  CHECK_EQ(GetNumDims(), other.GetNumResults())
      << "Number of dimensions of this map must match number of results of "
         "other map";
  int64_t new_dims = other.GetNumDims();
  int64_t new_syms = GetNumSymbols() + other.GetNumSymbols();

  // First we reindex other map symbols.
  llvm::SmallVector<SymbolicExpr> other_sym_replacements =
      CreateVariableRange(ctx_, other.GetNumSymbols(),
                          /*offset=*/GetSymbolVariableId(GetNumSymbols()));
  SymbolicMap updated_other = other.ReplaceDimsAndSymbols(
      {}, other_sym_replacements, new_dims, new_syms);

  // Then we compose the maps.
  return ReplaceDimsAndSymbols(updated_other.GetResults(), {}, new_dims,
                               new_syms);
}

SymbolicMap SymbolicMap::GetSubMap(
    absl::Span<const size_t> result_indices) const {
  llvm::SmallVector<SymbolicExpr> sub_exprs;
  sub_exprs.reserve(result_indices.size());
  for (unsigned int index : result_indices) {
    CHECK_LT(index, exprs_.size()) << "Result index out of bounds";
    sub_exprs.push_back(exprs_[index]);
  }
  return SymbolicMap(ctx_, num_dimensions_, num_symbols_, std::move(sub_exprs));
}

SymbolicMap SymbolicMap::GetSliceMap(size_t start, size_t length) const {
  CHECK_LE(start, exprs_.size()) << "Slice start out of bounds";
  CHECK_LE(length, exprs_.size() - start) << "Slice length out of bounds";
  llvm::SmallVector<SymbolicExpr> sub_exprs(exprs_.begin() + start,
                                            exprs_.begin() + start + length);
  return SymbolicMap(ctx_, num_dimensions_, num_symbols_, std::move(sub_exprs));
}

SymbolicMap SymbolicMap::Replace(SymbolicExpr expr,
                                 SymbolicExpr replacement) const {
  if (expr == replacement) {
    return *this;
  }
  SymbolicExpr::ReplaceCache cache;
  llvm::SmallVector<SymbolicExpr> new_exprs;
  new_exprs.reserve(exprs_.size());
  bool changed = false;
  for (const auto& e : exprs_) {
    SymbolicExpr new_expr = e.Replace(expr, replacement, cache);
    changed |= new_expr != e;
    new_exprs.push_back(std::move(new_expr));
  }

  if (!changed) {
    return *this;
  }
  return SymbolicMap(ctx_, num_dimensions_, num_symbols_, std::move(new_exprs));
}

SymbolicMap SymbolicMap::Replace(
    const llvm::DenseMap<SymbolicExpr, SymbolicExpr>& map) const {
  if (map.empty()) {
    return *this;
  }
  SymbolicExpr::ReplaceCache cache;
  llvm::SmallVector<SymbolicExpr> new_exprs;
  new_exprs.reserve(exprs_.size());
  for (const auto& expr : exprs_) {
    new_exprs.push_back(expr.Replace(map, cache));
  }
  return SymbolicMap(ctx_, GetNumDims(), GetNumSymbols(), std::move(new_exprs));
}

SymbolicMap SymbolicMap::SetNumDimensions(int num_new_dims) const {
  auto unused_dims = GetUnusedDimensionsBitVector(*this);
  for (int i = num_new_dims; i < GetNumDims(); ++i) {
    CHECK(unused_dims[i]) << "Cannot decrease num_dims to " << num_new_dims
                          << " if dimension " << i << " is used.";
  }

  return SymbolicMap(ctx_, num_new_dims, GetNumSymbols(), exprs_);
}

llvm::SmallBitVector GetUnusedDimensionsBitVector(const SymbolicMap& map) {
  llvm::SmallBitVector unused_dims(map.GetNumDims(), true);
  if (map.IsEmpty() || map.GetNumDims() == 0) {
    return unused_dims;
  }

  llvm::DenseSet<VariableID> used_vars =
      GetUsedVariablesFromExpressions(map.GetResults());
  for (int i = 0; i < map.GetNumDims(); ++i) {
    if (used_vars.contains(i)) {
      unused_dims[i] = false;
    }
  }
  return unused_dims;
}

llvm::SmallBitVector GetUnusedSymbolsBitVector(const SymbolicMap& map) {
  llvm::SmallBitVector unused_symbols(map.GetNumSymbols(), true);
  if (map.IsEmpty() || map.GetNumSymbols() == 0) {
    return unused_symbols;
  }

  llvm::DenseSet<VariableID> used_vars =
      GetUsedVariablesFromExpressions(map.GetResults());
  for (int i = 0; i < map.GetNumSymbols(); ++i) {
    if (used_vars.contains(GetSymbolVariableId(i))) {
      unused_symbols[i] = false;
    }
  }
  return unused_symbols;
}

SymbolicMap CompressDims(const SymbolicMap& map,
                         const llvm::SmallBitVector& unused_dims) {
  CHECK_EQ(map.GetNumDims(), unused_dims.size());

  if (unused_dims.none()) {
    return map;
  }

  // Assert that all dimensions marked as unused are actually unused.
  llvm::SmallBitVector actual_unused_dims = GetUnusedDimensionsBitVector(map);
  for (int i = 0; i < map.GetNumDims(); ++i) {
    if (unused_dims[i]) {
      CHECK(actual_unused_dims[i])
          << "Attempting to compress a used dimension: " << i;
    }
  }

  int64_t new_num_dims = map.GetNumDims() - unused_dims.count();
  llvm::SmallVector<SymbolicExpr> dim_replacements(map.GetNumDims());

  int64_t current_new_dim_idx = 0;
  for (int i = 0; i < map.GetNumDims(); ++i) {
    if (!unused_dims[i]) {
      dim_replacements[i] = CreateSymbolicVariable(
          current_new_dim_idx++, map.GetSymbolicExprContext());
    }
  }

  return map.ReplaceDimsAndSymbols(dim_replacements, {}, new_num_dims,
                                   map.GetNumSymbols());
}

SymbolicMap CompressSymbols(const SymbolicMap& map,
                            const llvm::SmallBitVector& unused_symbols) {
  CHECK_EQ(map.GetNumSymbols(), unused_symbols.size());

  if (unused_symbols.none()) {
    return map;
  }

  // Assert that all symbols marked as unused are actually unused.
  llvm::SmallBitVector actual_unused_symbols = GetUnusedSymbolsBitVector(map);
  for (int i = 0; i < map.GetNumSymbols(); ++i) {
    if (unused_symbols[i]) {
      CHECK(actual_unused_symbols[i])
          << "Attempting to compress a used symbol: " << i;
    }
  }

  int64_t num_dims = map.GetNumDims();
  int64_t new_num_symbols = map.GetNumSymbols() - unused_symbols.count();

  llvm::SmallVector<SymbolicExpr> sym_replacements(map.GetNumSymbols());
  int64_t current_new_sym_idx = 0;
  for (int i = 0; i < map.GetNumSymbols(); ++i) {
    if (!unused_symbols[i]) {
      sym_replacements[i] =
          CreateSymbolExpr(current_new_sym_idx++, map.GetSymbolicExprContext());
    }
  }
  CHECK_EQ(current_new_sym_idx, new_num_symbols);

  return map.ReplaceDimsAndSymbols({}, sym_replacements, num_dims,
                                   new_num_symbols);
}

}  // namespace xla
