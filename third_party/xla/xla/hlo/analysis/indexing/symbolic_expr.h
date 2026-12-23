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

#ifndef XLA_HLO_ANALYSIS_INDEXING_SYMBOLIC_EXPR_H_
#define XLA_HLO_ANALYSIS_INDEXING_SYMBOLIC_EXPR_H_

#include <cstdint>
#include <functional>
#include <optional>
#include <ostream>
#include <string>

#include "absl/types/span.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseMapInfo.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Support/LLVM.h"

namespace xla {

class SymbolicExprStorage;

typedef int64_t VariableID;

enum class SymbolicExprType {
  kAdd,
  kMul,
  kMod,
  kFloorDiv,
  kCeilDiv,
  kMax,
  kMin,
  kVariable,
  kConstant,  // Constant should be the last type for the comparator.
  // TODO: b/459357586 - Add kIn operator.
  // kIn,  // 'var in [a, b]' .
};

class SymbolicExpr {
 public:
  using ImplType = SymbolicExprStorage;
  using EvaluateCache = llvm::SmallDenseMap<SymbolicExpr, int64_t, 16>;
  using CanonicalizeCache = llvm::SmallDenseMap<SymbolicExpr, SymbolicExpr, 16>;
  using ReplaceCache = llvm::SmallDenseMap<SymbolicExpr, SymbolicExpr, 16>;
  using VisitedSet = llvm::SmallDenseSet<SymbolicExpr, 16>;

  // NOLINTNEXTLINE(google-explicit-constructor)
  /* implicit */ SymbolicExpr(const ImplType* impl = nullptr) : impl_(impl) {}

  explicit operator bool() const { return impl_ != nullptr; }
  bool operator!() const { return impl_ == nullptr; }
  friend bool operator==(SymbolicExpr, SymbolicExpr) = default;
  bool operator<(const SymbolicExpr& other) const;

  mlir::MLIRContext* GetContext() const;
  SymbolicExprType GetType() const;
  bool IsBinaryOp() const;
  SymbolicExpr GetLHS() const;
  SymbolicExpr GetRHS() const;
  int64_t GetValue() const;
  // If num_dims is provided, then the first num_dims variables are dimensions,
  // and the rest are symbols. If variable names are provided, then they are
  // used instead of numbers.
  std::string ToString(std::optional<int64_t> num_dims = std::nullopt) const;
  std::string ToString(absl::Span<const std::string> var_names) const;
  std::string ToString(absl::Span<const std::string> dim_names,
                       absl::Span<const std::string> sym_names) const;
  int64_t Evaluate(absl::Span<const int64_t> variable_values) const;
  int64_t Evaluate(absl::Span<const int64_t> variable_values,
                   EvaluateCache& cache) const;

  // Safely evaluates this expression, returning `std::nullopt` if the
  // expression is null or the result is undefined (e.g., division by zero or
  // overflow). Like `Evaluate`, `CHECK`-fails if any referenced variable ID is
  // out of range of `variable_values`.
  std::optional<int64_t> SafeEvaluate(
      absl::Span<const int64_t> variable_values) const;

  SymbolicExpr ReplaceVariables(
      absl::Span<const SymbolicExpr> substitutions) const;
  // Replaces dimensions and symbols, shifting symbols if `sym_replacements` is
  // empty and the number of dimensions changes. Dimensions are the first
  // `num_old_dims` variables and symbols are the rest.
  //
  // TODO: b/459357586 - This method is needed for IndexingMap, but dimensions
  // and symbols are SymbolicMap specific. We should remove it once we have a
  // better way to integrate SymbolicExpr with IndexingMap.
  SymbolicExpr ReplaceDimsAndSymbols(
      absl::Span<const SymbolicExpr> dim_replacements,
      absl::Span<const SymbolicExpr> sym_replacements = {},
      std::optional<int64_t> num_old_dims = std::nullopt,
      std::optional<int64_t> num_new_dims = std::nullopt) const;
  SymbolicExpr ReplaceDimsAndSymbols(
      absl::Span<const SymbolicExpr> dim_replacements,
      absl::Span<const SymbolicExpr> sym_replacements,
      std::optional<int64_t> num_old_dims, std::optional<int64_t> num_new_dims,
      ReplaceCache& cache) const;

  SymbolicExpr Canonicalize() const;
  SymbolicExpr Canonicalize(CanonicalizeCache& cache) const;

  /// Sparse replace method. Replace `expr` by `replacement` and return the
  /// modified expression tree.
  SymbolicExpr Replace(SymbolicExpr expr, SymbolicExpr replacement) const;
  SymbolicExpr Replace(SymbolicExpr expr, SymbolicExpr replacement,
                       ReplaceCache& cache) const;

  /// Sparse replace method. If `*this` appears in `map` replaces it by
  /// `map[*this]` and return the modified expression tree. Otherwise traverse
  /// `*this` and apply replace with `map` on its subexpressions.
  SymbolicExpr Replace(
      const llvm::DenseMap<SymbolicExpr, SymbolicExpr>& replacements) const;
  SymbolicExpr Replace(
      const llvm::DenseMap<SymbolicExpr, SymbolicExpr>& replacements,
      ReplaceCache& cache) const;

  void GetUsedVariables(llvm::DenseSet<VariableID>& used_vars) const;
  void GetUsedVariables(llvm::DenseSet<VariableID>& used_vars,
                        VisitedSet& visited) const;

  // Returns true if this expression depends on the given variable.
  bool IsFunctionOfVariable(VariableID var_id) const;
  // `visited` caches subexpressions known not to depend on `var_id` and must
  // only be shared across queries for the same `var_id`.
  bool IsFunctionOfVariable(VariableID var_id, VisitedSet& visited) const;

  // Traverses the expression DAG and calls the callback for each unique
  // subexpression in postorder.
  void Walk(const std::function<void(SymbolicExpr)>& callback) const;

  // Return true if the expression is a multiple of `factor`.
  bool IsMultipleOf(int64_t factor) const;

  // Returns the constant value of this expression if it simplifies to one
  // (after canonicalization), or `std::nullopt` otherwise.
  std::optional<int64_t> TryGetConstantValue() const;

  // Returns true if this expression simplifies to the given constant `value`
  // (after canonicalization).
  bool IsConstantValue(int64_t value) const;

  SymbolicExpr operator+(int64_t v) const;
  SymbolicExpr operator+(SymbolicExpr other) const;
  SymbolicExpr operator-() const;
  SymbolicExpr operator-(int64_t v) const;
  SymbolicExpr operator-(SymbolicExpr other) const;
  SymbolicExpr operator*(int64_t v) const;
  SymbolicExpr operator*(SymbolicExpr other) const;
  SymbolicExpr operator/(int64_t v) const { return this->floorDiv(v); }
  SymbolicExpr operator/(SymbolicExpr other) const {
    return this->floorDiv(other);
  }
  SymbolicExpr operator%(int64_t v) const;
  SymbolicExpr operator%(SymbolicExpr other) const;
  SymbolicExpr floorDiv(int64_t v) const;
  SymbolicExpr floorDiv(SymbolicExpr other) const;
  SymbolicExpr ceilDiv(int64_t v) const;
  SymbolicExpr ceilDiv(SymbolicExpr other) const;
  SymbolicExpr min(int64_t v) const;
  SymbolicExpr min(SymbolicExpr other) const;
  SymbolicExpr max(int64_t v) const;
  SymbolicExpr max(SymbolicExpr other) const;

  const ImplType* GetImpl() const { return impl_; }

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const SymbolicExpr expr) {
    sink.Append(expr.ToString());
  }

  friend llvm::raw_ostream& operator<<(llvm::raw_ostream& os,
                                       const SymbolicExpr expr) {
    os << expr.ToString();
    return os;
  }

  friend std::ostream& operator<<(std::ostream& os, const SymbolicExpr expr) {
    os << expr.ToString();
    return os;
  }

 private:
  const ImplType* impl_ = nullptr;
};

SymbolicExpr operator+(int64_t lhs, SymbolicExpr rhs);
SymbolicExpr operator*(int64_t lhs, SymbolicExpr rhs);

inline ::llvm::hash_code hash_value(SymbolicExpr expr) {
  return ::llvm::hash_value(expr.GetImpl());
}

template <typename H>
H AbslHashValue(H h, const SymbolicExpr& expr) {
  return H::combine(std::move(h), hash_value(expr));
}

// This method should be called once per mlir::MLIRContext to register the
// SymbolicExprStorage type with the mlir::MLIRContext's uniquer. It should be
// called before any SymbolicExprs are created.
//
// Note: When mlir_context->isMultithreadingEnabled() is false,
// SymbolicExprStorage uniquing is lock-free and NOT thread-safe. Callers must
// ensure that an MLIRContext with multithreading disabled is not accessed
// concurrently across multiple threads (e.g., by borrowing a per-thread
// MLIRContext from an ObjectPool).
void RegisterSymbolicExprStorage(mlir::MLIRContext* mlir_context);

// Helpers to create SymbolicExprs.
SymbolicExpr CreateSymbolicConstant(int64_t value,
                                    mlir::MLIRContext* mlir_context);
SymbolicExpr CreateSymbolicVariable(int64_t var_id,
                                    mlir::MLIRContext* mlir_context);
SymbolicExpr CreateSymbolicBinaryOp(SymbolicExprType type, SymbolicExpr lhs,
                                    SymbolicExpr rhs,
                                    mlir::MLIRContext* mlir_context);
llvm::SmallVector<SymbolicExpr> CreateSymbolicConstantExprs(
    llvm::ArrayRef<int64_t> constants, mlir::MLIRContext* mlir_context);

}  // namespace xla

namespace llvm {

// SymbolicExpr hash just like pointers
template <>
struct DenseMapInfo<xla::SymbolicExpr> {
  static unsigned getHashValue(xla::SymbolicExpr val) {
    return hash_value(val);
  }
  static bool isEqual(xla::SymbolicExpr LHS, xla::SymbolicExpr RHS) {
    return LHS == RHS;
  }
};

}  // namespace llvm

#endif  // XLA_HLO_ANALYSIS_INDEXING_SYMBOLIC_EXPR_H_
