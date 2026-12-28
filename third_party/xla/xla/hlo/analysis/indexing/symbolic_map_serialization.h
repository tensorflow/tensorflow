/* Copyright 2026 The OpenXLA Authors.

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

#ifndef XLA_HLO_ANALYSIS_INDEXING_SYMBOLIC_MAP_SERIALIZATION_H_
#define XLA_HLO_ANALYSIS_INDEXING_SYMBOLIC_MAP_SERIALIZATION_H_

#include <cstdint>
#include <optional>
#include <string>

#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/hlo/analysis/indexing/symbolic_expr.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/indexing/symbolic_map.h"

namespace xla {

// Returns string representation of binary functions like `max`, `min`,
// `floordiv`, etc.
std::string GetBinaryOpString(SymbolicExprType type);

// Prints a symbolic expression. When `num_dims` is set, prints variables as
// `d*`/`s*`; otherwise prints `v*`.
void Print(SymbolicExpr expr, llvm::raw_ostream& os,
           std::optional<int64_t> num_dims = std::nullopt);
void Print(SymbolicExpr expr, llvm::raw_ostream& os,
           absl::Span<const std::string> var_names);
void Print(SymbolicExpr expr, llvm::raw_ostream& os,
           absl::Span<const std::string> dim_names,
           absl::Span<const std::string> sym_names);

// Formats a symbolic expression with dimension (`d*`) and symbol (`s*`)
// variable names, or with `dim_names`/`sym_names` when provided.
std::string DimSymbolToString(SymbolicExpr expr);
std::string ToString(SymbolicExpr expr, absl::Span<const std::string> dim_names,
                     absl::Span<const std::string> sym_names);

// Prints symbolic map to stream.
void Print(const SymbolicMap& map, llvm::raw_ostream& os);

// Parses symbolic map from string. The `mlir::MLIRContext*` overloads below
// require `RegisterSymbolicExprStorage` to have been called on the context.
SymbolicMap ParseSymbolicMap(absl::string_view serialized_symbolic_map,
                             SymbolicExprContext* context);
SymbolicMap ParseSymbolicMap(absl::string_view serialized_symbolic_map,
                             mlir::MLIRContext* mlir_context);

// Parses a symbolic map from `map_str`. Advances `map_str` past the
// parsed map. Returns the parsed map or null if parsing failed.
SymbolicMap ParseSymbolicMapAndAdvance(absl::string_view* map_str,
                                       SymbolicExprContext* context);
SymbolicMap ParseSymbolicMapAndAdvance(absl::string_view* map_str,
                                       mlir::MLIRContext* mlir_context);

// Parses a symbolic expression from `expr_str`. `num_dims` is ignored.
SymbolicExpr ParseSymbolicExpr(absl::string_view expr_str,
                               SymbolicExprContext* context,
                               std::optional<int64_t> num_dims = std::nullopt);
SymbolicExpr ParseSymbolicExpr(absl::string_view expr_str,
                               mlir::MLIRContext* mlir_context,
                               std::optional<int64_t> num_dims = std::nullopt);
// Parses a list of symbolic expressions from a list of string representations.
// `dim_var_names` and `symbol_var_names` are used to resolve variable names to
// symbolic expressions. Returns true if parsing was successful.
bool ParseSymbolicExprs(llvm::ArrayRef<std::string> dim_var_names,
                        llvm::ArrayRef<std::string> symbol_var_names,
                        llvm::ArrayRef<std::string> expr_strs,
                        SymbolicExprContext* context,
                        llvm::SmallVectorImpl<SymbolicExpr>& symbolic_exprs);
bool ParseSymbolicExprs(llvm::ArrayRef<std::string> dim_var_names,
                        llvm::ArrayRef<std::string> symbol_var_names,
                        llvm::ArrayRef<std::string> expr_strs,
                        mlir::MLIRContext* mlir_context,
                        llvm::SmallVectorImpl<SymbolicExpr>& symbolic_exprs);

// Parses a symbolic expression from `expr_str`. Advances `expr_str` past the
// parsed expression. Returns the parsed expression or null if parsing failed.
SymbolicExpr ParseSymbolicExprAndAdvance(
    absl::string_view* expr_str, SymbolicExprContext* context,
    std::optional<int64_t> num_dims = std::nullopt);
SymbolicExpr ParseSymbolicExprAndAdvance(
    absl::string_view* expr_str, mlir::MLIRContext* mlir_context,
    std::optional<int64_t> num_dims = std::nullopt);
// Uses `variable_map` to resolve variable names to symbolic expressions. If a
// variable name is found in the map, the corresponding SymbolicExpr is used.
SymbolicExpr ParseSymbolicExpr(
    absl::string_view expr_str, SymbolicExprContext* context,
    const llvm::DenseMap<llvm::StringRef, SymbolicExpr>& variable_map);
SymbolicExpr ParseSymbolicExpr(
    absl::string_view expr_str, mlir::MLIRContext* mlir_context,
    const llvm::DenseMap<llvm::StringRef, SymbolicExpr>& variable_map);
SymbolicExpr ParseSymbolicExprAndAdvance(
    absl::string_view* expr_str, SymbolicExprContext* context,
    const llvm::DenseMap<llvm::StringRef, SymbolicExpr>& variable_map);
SymbolicExpr ParseSymbolicExprAndAdvance(
    absl::string_view* expr_str, mlir::MLIRContext* mlir_context,
    const llvm::DenseMap<llvm::StringRef, SymbolicExpr>& variable_map);

}  // namespace xla

#endif  // XLA_HLO_ANALYSIS_INDEXING_SYMBOLIC_MAP_SERIALIZATION_H_
