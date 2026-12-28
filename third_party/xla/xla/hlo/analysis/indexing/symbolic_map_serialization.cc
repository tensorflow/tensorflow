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

#include "xla/hlo/analysis/indexing/symbolic_map_serialization.h"

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <optional>
#include <string>

#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/strip.h"
#include "absl/types/span.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/hlo/analysis/indexing/symbolic_expr.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/indexing/symbolic_map.h"

namespace xla {
namespace {

bool IsIdentifierCharacter(char c) {
  return absl::ascii_isalnum(c) || c == '_';
}

int GetPrecedence(SymbolicExprType type) {
  switch (type) {
    case SymbolicExprType::kAdd:
      return 1;
    case SymbolicExprType::kMul:
    case SymbolicExprType::kFloorDiv:
    case SymbolicExprType::kCeilDiv:
    case SymbolicExprType::kMod:
      return 2;
    default:
      return 3;
  }
}

// Helper to determine if an expression conceptually starts with a negative
// term. Used to elegantly format `a + (-b)` as `a - b`.
bool IsNegativeTerm(SymbolicExpr expr) {
  while (expr.GetType() == SymbolicExprType::kAdd) {
    expr = expr.GetLHS();
  }
  if (expr.GetType() == SymbolicExprType::kConstant) {
    return expr.GetValue() < 0;
  }
  if (expr.GetType() == SymbolicExprType::kMul) {
    return (expr.GetLHS().GetType() == SymbolicExprType::kConstant &&
            expr.GetLHS().GetValue() < 0) ||
           (expr.GetRHS().GetType() == SymbolicExprType::kConstant &&
            expr.GetRHS().GetValue() < 0);
  }
  return false;
}

void PrintImpl(SymbolicExpr expr, llvm::raw_ostream& os,
               std::optional<int64_t> num_dims,
               absl::Span<const std::string> dim_names,
               absl::Span<const std::string> sym_names,
               std::optional<SymbolicExprType> parent_type = std::nullopt,
               bool is_rhs = false, bool is_rhs_of_minus = false) {
  switch (expr.GetType()) {
    case SymbolicExprType::kConstant:
      os << expr.GetValue();
      return;
    case SymbolicExprType::kVariable: {
      int64_t var_id = expr.GetValue();
      if (IsDimension(expr, 0)) {
        if (static_cast<size_t>(var_id) < dim_names.size()) {
          os << dim_names[var_id];
        } else {
          os << (num_dims.has_value() ? "d" : "v") << var_id;
        }
        return;
      }
      if (IsSymbol(expr, 0)) {
        int64_t sym_idx = GetSymbolIndex(expr, 0);
        if (static_cast<size_t>(sym_idx) < sym_names.size()) {
          os << sym_names[sym_idx];
        } else if (num_dims.has_value()) {
          os << "s" << sym_idx;
        } else {
          os << "v" << var_id;
        }
        return;
      }
      os << "v" << var_id;
      return;
    }
    case SymbolicExprType::kAdd:
    case SymbolicExprType::kMul:
    case SymbolicExprType::kFloorDiv:
    case SymbolicExprType::kCeilDiv:
    case SymbolicExprType::kMod: {
      if (expr.GetType() == SymbolicExprType::kMul) {
        auto is_minus_one = [](SymbolicExpr e) {
          return e.GetType() == SymbolicExprType::kConstant &&
                 e.GetValue() == -1;
        };
        if (is_minus_one(expr.GetLHS()) || is_minus_one(expr.GetRHS())) {
          os << "-";
          SymbolicExpr other =
              is_minus_one(expr.GetLHS()) ? expr.GetRHS() : expr.GetLHS();
          PrintImpl(other, os, num_dims, dim_names, sym_names,
                    SymbolicExprType::kMul,
                    /*is_rhs=*/false, /*is_rhs_of_minus=*/false);
          return;
        }
      }
      auto bin_op_str = GetBinaryOpString(expr.GetType());
      int prec = GetPrecedence(expr.GetType());
      int parent_prec = parent_type ? GetPrecedence(*parent_type) : 0;
      // Lower precedence always needs parens (e.g., `(a + b) * c`).
      bool needs_parens = prec < parent_prec;
      if (prec == parent_prec) {
        if (*parent_type != expr.GetType()) {
          // Different operators of the same precedence always need parens
          // (e.g., `(a % b) * c`).
          needs_parens = true;
        } else if (expr.GetType() == SymbolicExprType::kAdd) {
          // Parens needed on RHS of minus (e.g., `a - (b + c)`).
          needs_parens = is_rhs_of_minus;
        } else if (expr.GetType() != SymbolicExprType::kMul) {
          // Except for mul, parens are needed on RHS (e.g., `a / (b / c)`).
          needs_parens = is_rhs;
        }
      }
      if (needs_parens) {
        os << "(";
      }
      PrintImpl(expr.GetLHS(), os, num_dims, dim_names, sym_names,
                expr.GetType(),
                /*is_rhs=*/false, /*is_rhs_of_minus=*/false);
      if (expr.GetType() == SymbolicExprType::kAdd &&
          IsNegativeTerm(expr.GetRHS())) {
        os << " - ";
        PrintImpl(-expr.GetRHS(), os, num_dims, dim_names, sym_names,
                  expr.GetType(),
                  /*is_rhs=*/true, /*is_rhs_of_minus=*/true);
      } else {
        os << " " << bin_op_str << " ";
        PrintImpl(expr.GetRHS(), os, num_dims, dim_names, sym_names,
                  expr.GetType(),
                  /*is_rhs=*/true, /*is_rhs_of_minus=*/false);
      }
      if (needs_parens) {
        os << ")";
      }
      return;
    }
    case SymbolicExprType::kMax:
    case SymbolicExprType::kMin: {
      auto bin_op_str = GetBinaryOpString(expr.GetType());
      os << bin_op_str << "(";
      PrintImpl(expr.GetLHS(), os, num_dims, dim_names, sym_names,
                std::nullopt);
      os << ", ";
      PrintImpl(expr.GetRHS(), os, num_dims, dim_names, sym_names,
                std::nullopt);
      os << ")";
      return;
    }
    default:
      LOG(FATAL) << "unknown type on symbolic expressions";
  }
}

// Helper class to manage the state of the SymbolicExpr parser.
class SymbolicExprParserImpl {
 public:
  SymbolicExprParserImpl(absl::string_view str, SymbolicExprContext* context)
      : remaining_str_(str), context_(context) {}

  SymbolicExprParserImpl(
      absl::string_view str, SymbolicExprContext* context,
      const llvm::DenseMap<llvm::StringRef, SymbolicExpr>* variable_map)
      : remaining_str_(str), context_(context), variable_map_(variable_map) {}

  SymbolicExpr Parse() {
    SymbolicExpr expr = ParseExpression();
    SkipWhitespace();
    if (expr && !remaining_str_.empty()) {
      return ReportError("Did not parse entire string");
    }
    return expr;
  }

  SymbolicExpr ParsePartial() { return ParseExpression(); }

  absl::string_view GetRemainingStr() const { return remaining_str_; }

 private:
  // TODO: b/459357586 - Consider returning StatusOr instead of failing
  // gracefully by returning an empty SymbolicExpr.
  SymbolicExpr ReportError(absl::string_view msg) {
    LOG(ERROR) << msg << " at: \"" << remaining_str_ << "\"";
    return SymbolicExpr();
  }

  std::optional<int64_t> ParseNumber() {
    size_t num_len = 0;
    if (!remaining_str_.empty() &&
        (absl::ascii_isdigit(remaining_str_[0]) || remaining_str_[0] == '-')) {
      num_len = 1;
    }
    while (num_len < remaining_str_.size() &&
           absl::ascii_isdigit(remaining_str_[num_len])) {
      num_len++;
    }
    if (num_len == 0) {
      return std::nullopt;
    }
    int64_t number;
    if (!absl::SimpleAtoi(remaining_str_.substr(0, num_len), &number)) {
      return std::nullopt;
    }
    remaining_str_.remove_prefix(num_len);
    return number;
  }

  // Handles lowest precedence operators: +
  SymbolicExpr ParseExpression() {
    SymbolicExpr lhs = ParseTerm();
    if (!lhs) {
      return lhs;
    }
    while (true) {
      SkipWhitespace();
      if (absl::ConsumePrefix(&remaining_str_, "+")) {
        SymbolicExpr rhs = ParseTerm();
        if (!rhs) {
          return SymbolicExpr();
        }
        lhs =
            CreateSymbolicBinaryOp(SymbolicExprType::kAdd, lhs, rhs, context_);
      } else if (absl::ConsumePrefix(&remaining_str_, "-")) {
        SymbolicExpr rhs = ParseTerm();
        if (!rhs) {
          return SymbolicExpr();
        }
        lhs = lhs - rhs;
      } else {
        break;
      }
    }
    return lhs;
  }

  // Handles higher precedence operators: *, floordiv, ceildiv
  SymbolicExpr ParseTerm() {
    SymbolicExpr lhs = ParseFactor();
    if (!lhs) {
      return lhs;
    }
    while (true) {
      SkipWhitespace();
      if (absl::ConsumePrefix(&remaining_str_, "*")) {
        SymbolicExpr rhs = ParseFactor();
        if (!rhs) {
          return SymbolicExpr();
        }
        lhs =
            CreateSymbolicBinaryOp(SymbolicExprType::kMul, lhs, rhs, context_);
      } else if (absl::StartsWith(remaining_str_, "/") ||
                 absl::StartsWith(remaining_str_, "floordiv") ||
                 absl::StartsWith(remaining_str_, "floorDiv")) {
        absl::string_view prefix =
            absl::StartsWith(remaining_str_, "/")          ? "/"
            : absl::StartsWith(remaining_str_, "floordiv") ? "floordiv"
                                                           : "floorDiv";
        remaining_str_.remove_prefix(prefix.size());
        SymbolicExpr rhs = ParseFactor();
        if (!rhs) {
          return SymbolicExpr();
        }
        lhs = CreateSymbolicBinaryOp(SymbolicExprType::kFloorDiv, lhs, rhs,
                                     context_);
      } else if (absl::ConsumePrefix(&remaining_str_, "ceildiv") ||
                 absl::ConsumePrefix(&remaining_str_, "ceilDiv")) {
        SymbolicExpr rhs = ParseFactor();
        if (!rhs) {
          return SymbolicExpr();
        }
        lhs = CreateSymbolicBinaryOp(SymbolicExprType::kCeilDiv, lhs, rhs,
                                     context_);
      } else if (absl::ConsumePrefix(&remaining_str_, "mod")) {
        SymbolicExpr rhs = ParseFactor();
        if (!rhs) {
          return SymbolicExpr();
        }
        lhs =
            CreateSymbolicBinaryOp(SymbolicExprType::kMod, lhs, rhs, context_);
      } else {
        break;
      }
    }
    return lhs;
  }

  // Attempts to parse a binary function call (e.g., "name(lhs, rhs)")
  // Returns the parsed expression, or nullptr if `func_name` does not match.
  SymbolicExpr ParseBinaryFunction(SymbolicExprType type) {
    std::string func_name = GetBinaryOpString(type);
    if (!absl::ConsumePrefix(&remaining_str_, absl::StrCat(func_name, "("))) {
      return {};
    }
    SymbolicExpr lhs = ParseExpression();
    if (!lhs) {
      return SymbolicExpr();
    }
    SkipWhitespace();
    if (!absl::ConsumePrefix(&remaining_str_, ",")) {
      return ReportError("Missing ',' in " + func_name + "()");
    }
    SymbolicExpr rhs = ParseExpression();
    if (!rhs) {
      return SymbolicExpr();
    }
    SkipWhitespace();
    if (!absl::ConsumePrefix(&remaining_str_, ")")) {
      return ReportError("Missing ')' in " + func_name + "()");
    }
    return CreateSymbolicBinaryOp(type, lhs, rhs, context_);
  }

  SymbolicExpr MaybeParseVariableFromMap() {
    auto it = absl::c_find_if_not(remaining_str_, IsIdentifierCharacter);
    size_t var_len = std::distance(remaining_str_.begin(), it);
    if (var_len > 0) {
      auto var_it =
          variable_map_->find(llvm::StringRef(remaining_str_.data(), var_len));
      if (var_it != variable_map_->end()) {
        remaining_str_.remove_prefix(var_len);
        return var_it->second;
      }
    }
    return SymbolicExpr();
  }

  SymbolicExpr MaybeParseDimAndSymbolVariables() {
    if (absl::ConsumePrefix(&remaining_str_, "v")) {
      std::optional<int64_t> var_id = ParseNumber();
      if (!var_id.has_value()) {
        return ReportError("Cannot parse variable id");
      }
      return CreateSymbolicVariable(var_id.value(), context_);
    }
    if (absl::ConsumePrefix(&remaining_str_, "d")) {
      std::optional<int64_t> dim_id = ParseNumber();
      if (!dim_id.has_value() || !IsValidDimId(*dim_id)) {
        return ReportError("Cannot parse variable id");
      }
      return CreateDimExpr(static_cast<unsigned>(*dim_id), context_);
    }
    if (absl::ConsumePrefix(&remaining_str_, "s")) {
      std::optional<int64_t> sym_id = ParseNumber();
      if (!sym_id.has_value() || *sym_id < 0 ||
          *sym_id > std::numeric_limits<unsigned>::max()) {
        return ReportError("Cannot parse symbol id after 's'");
      }
      return CreateSymbolExpr(*sym_id, context_);
    }
    return SymbolicExpr();
  }

  // Handles highest precedence items: numbers, variables, and functions.
  SymbolicExpr ParseFactor() {
    SkipWhitespace();
    if (remaining_str_.empty()) {
      return ReportError("Unexpected end of expression");
    }
    // Unary minus
    if (absl::ConsumePrefix(&remaining_str_, "-")) {
      SymbolicExpr expr = ParseFactor();
      if (!expr) {
        return SymbolicExpr();
      }
      return -expr;
    }

    // Case 1:Function call like max( ... ) or min( ... )
    if (absl::StartsWith(remaining_str_, "max(")) {
      return ParseBinaryFunction(SymbolicExprType::kMax);
    }
    if (absl::StartsWith(remaining_str_, "min(")) {
      return ParseBinaryFunction(SymbolicExprType::kMin);
    }
    // Case 2: Parenthesized subexpression
    if (absl::ConsumePrefix(&remaining_str_, "(")) {
      SymbolicExpr expr = ParseExpression();
      if (!expr) {
        return SymbolicExpr();
      }
      SkipWhitespace();
      if (!absl::ConsumePrefix(&remaining_str_, ")")) {
        return ReportError("Missing parenthesis");
      }
      return expr;
    }

    // Case 3: Variables from map. When `variable_map_` is provided, only
    // variables declared in the map are accepted.
    if (variable_map_ != nullptr) {
      if (SymbolicExpr expr = MaybeParseVariableFromMap()) {
        return expr;
      }
    } else if (char c = remaining_str_[0]; c == 'v' || c == 'd' || c == 's') {
      // Case 4: Variable (e.g., "v123", "d0", "s0").
      return MaybeParseDimAndSymbolVariables();
    }

    // Case 5: Number
    std::optional<int64_t> val = ParseNumber();
    if (val.has_value()) {
      return CreateSymbolicConstant(val.value(), context_);
    }
    return ReportError("Failed to parse expression");
  }

  void SkipWhitespace() {
    remaining_str_ = absl::StripLeadingAsciiWhitespace(remaining_str_);
  }

  absl::string_view remaining_str_;
  SymbolicExprContext* context_;
  const llvm::DenseMap<llvm::StringRef, SymbolicExpr>* variable_map_ = nullptr;
};

// Helper class to manage the state of the SymbolicMap parser.
class SymbolicMapParserImpl {
 public:
  SymbolicMapParserImpl(absl::string_view str, SymbolicExprContext* context)
      : remaining_str_(str), context_(context) {}

  SymbolicMap Parse() {
    SymbolicMap map = ParsePartial();
    if (!map) {
      return map;
    }
    SkipWhitespace();
    if (!remaining_str_.empty()) {
      return ReportError(
          "Unexpected characters at the end of SymbolicMap string");
    }
    return map;
  }

  SymbolicMap ParsePartial() {
    std::optional<int64_t> num_dims_opt =
        ParseArgList("(", ")", /*is_dim=*/true);
    if (!num_dims_opt.has_value()) {
      return ReportError(
          "Failed to parse dimension list in SymbolicMap string");
    }
    num_dims_ = num_dims_opt.value();

    std::optional<int64_t> num_symbols_opt = 0;
    SkipWhitespace();
    if (absl::StartsWith(remaining_str_, "[")) {
      num_symbols_opt = ParseArgList("[", "]", /*is_dim=*/false);
      if (!num_symbols_opt.has_value()) {
        return ReportError("Failed to parse symbol list in SymbolicMap string");
      }
    }
    num_symbols_ = num_symbols_opt.value();

    SkipWhitespace();
    if (!absl::ConsumePrefix(&remaining_str_, "->")) {
      return ReportError("Failed to parse SymbolicMap string: missing `->`");
    }

    auto exprs = ParseExprList();
    if (!exprs.has_value()) {
      return ReportError(
          "Failed to parse expression list in SymbolicMap string");
    }
    return SymbolicMap::Get(context_, num_dims_, num_symbols_, exprs.value());
  }

  absl::string_view GetRemainingStr() const { return remaining_str_; }

 private:
  // Logs the error message and returns an empty SymbolicMap similarly to the
  // ParseSymbolicExpr function.
  SymbolicMap ReportError(absl::string_view msg) {
    LOG(ERROR) << msg << " at: \"" << remaining_str_ << "\"";
    return SymbolicMap();
  }

  // Parses an identifier and removes it from remaining_str_. Returns nullopt if
  // parsing fails.
  std::optional<absl::string_view> ParseIdentifier() {
    auto it = absl::c_find_if_not(remaining_str_, IsIdentifierCharacter);
    size_t len = std::distance(remaining_str_.begin(), it);
    if (len == 0) {
      return std::nullopt;
    }
    absl::string_view name = remaining_str_.substr(0, len);
    remaining_str_.remove_prefix(len);
    return name;
  }

  // Parses a list of identifiers and removes it from remaining_str_. Returns a
  // count of the number of identifiers parsed. If is_dim is true, the
  // identifiers are interpreted as dimension indices, otherwise they are
  // interpreted as symbol indices.
  std::optional<int64_t> ParseArgList(absl::string_view open,
                                      absl::string_view close, bool is_dim) {
    SkipWhitespace();
    if (!absl::ConsumePrefix(&remaining_str_, open)) {
      return std::nullopt;
    }
    SkipWhitespace();
    if (absl::ConsumePrefix(&remaining_str_, close)) {
      return 0;
    }

    int64_t count = 0;
    while (true) {
      std::optional<absl::string_view> name = ParseIdentifier();
      if (!name.has_value()) {
        return std::nullopt;
      }

      // Update the variable map with the parsed identifier.
      if (is_dim) {
        variable_map_[llvm::StringRef(*name)] = CreateDimExpr(count, context_);
      } else {
        variable_map_[llvm::StringRef(*name)] =
            CreateSymbolExpr(count, context_);
      }
      count++;

      SkipWhitespace();
      if (absl::ConsumePrefix(&remaining_str_, close)) {
        return count;
      }
      if (!absl::ConsumePrefix(&remaining_str_, ",")) {
        return std::nullopt;
      }
      SkipWhitespace();
    }
  }

  std::optional<llvm::SmallVector<SymbolicExpr>> ParseExprList() {
    SkipWhitespace();
    if (!absl::ConsumePrefix(&remaining_str_, "(")) {
      return std::nullopt;
    }

    llvm::SmallVector<SymbolicExpr> exprs;
    SkipWhitespace();
    if (absl::ConsumePrefix(&remaining_str_, ")")) {
      return exprs;
    }

    while (true) {
      SymbolicExpr expr =
          ParseSymbolicExprAndAdvance(&remaining_str_, context_, variable_map_);
      if (!expr) {
        return std::nullopt;
      }
      exprs.push_back(expr);
      SkipWhitespace();
      if (absl::ConsumePrefix(&remaining_str_, ")")) {
        return exprs;
      }
      if (!absl::ConsumePrefix(&remaining_str_, ",")) {
        return std::nullopt;
      }
      SkipWhitespace();
    }
  }

  void SkipWhitespace() {
    remaining_str_ = absl::StripLeadingAsciiWhitespace(remaining_str_);
  }

  absl::string_view remaining_str_;
  SymbolicExprContext* context_;
  int64_t num_dims_ = 0;
  int64_t num_symbols_ = 0;
  llvm::DenseMap<llvm::StringRef, SymbolicExpr> variable_map_;
};

}  // namespace

std::string GetBinaryOpString(SymbolicExprType type) {
  switch (type) {
    case SymbolicExprType::kAdd:
      return "+";
    case SymbolicExprType::kMul:
      return "*";
    case SymbolicExprType::kFloorDiv:
      return "/";
    case SymbolicExprType::kCeilDiv:
      return "ceildiv";
    case SymbolicExprType::kMod:
      return "mod";
    case SymbolicExprType::kMax:
      return "max";
    case SymbolicExprType::kMin:
      return "min";
    default:
      LOG(FATAL) << "unknown binary operation on symbolic expressions";
  }
}

void Print(SymbolicExpr expr, llvm::raw_ostream& os,
           std::optional<int64_t> num_dims) {
  PrintImpl(expr, os, num_dims, {}, {});
}

void Print(SymbolicExpr expr, llvm::raw_ostream& os,
           absl::Span<const std::string> var_names) {
  PrintImpl(expr, os, std::nullopt, var_names, {});
}

void Print(SymbolicExpr expr, llvm::raw_ostream& os,
           absl::Span<const std::string> dim_names,
           absl::Span<const std::string> sym_names) {
  PrintImpl(expr, os, /*num_dims=*/0, dim_names, sym_names);
}

std::string DimSymbolToString(SymbolicExpr expr) {
  std::string s;
  llvm::raw_string_ostream os(s);
  Print(expr, os, /*num_dims=*/0);
  return s;
}

std::string ToString(SymbolicExpr expr, absl::Span<const std::string> dim_names,
                     absl::Span<const std::string> sym_names) {
  std::string s;
  llvm::raw_string_ostream os(s);
  Print(expr, os, dim_names, sym_names);
  return s;
}

void Print(const SymbolicMap& map, llvm::raw_ostream& os) {
  os << "(";
  for (int i = 0; i < map.GetNumDims(); ++i) {
    os << (i > 0 ? ", " : "") << "d" << i;
  }
  os << ")";
  if (map.GetNumSymbols() > 0) {
    os << "[";
    for (int i = 0; i < map.GetNumSymbols(); ++i) {
      os << (i > 0 ? ", " : "") << "s" << i;
    }
    os << "]";
  }
  os << " -> (";
  for (int i = 0; i < map.GetResults().size(); ++i) {
    if (i > 0) {
      os << ", ";
    }
    Print(map.GetResult(i), os, map.GetNumDims());
  }
  os << ")";
}

SymbolicMap ParseSymbolicMap(absl::string_view serialized_symbolic_map,
                             SymbolicExprContext* context) {
  return SymbolicMapParserImpl(serialized_symbolic_map, context).Parse();
}

SymbolicMap ParseSymbolicMap(absl::string_view serialized_symbolic_map,
                             mlir::MLIRContext* mlir_context) {
  return ParseSymbolicMap(serialized_symbolic_map,
                          GetSymbolicExprContext(mlir_context));
}

SymbolicMap ParseSymbolicMapAndAdvance(absl::string_view* map_str,
                                       SymbolicExprContext* context) {
  SymbolicMapParserImpl parser(*map_str, context);
  SymbolicMap map = parser.ParsePartial();
  if (map) {
    *map_str = parser.GetRemainingStr();
  }
  return map;
}

SymbolicMap ParseSymbolicMapAndAdvance(absl::string_view* map_str,
                                       mlir::MLIRContext* mlir_context) {
  return ParseSymbolicMapAndAdvance(map_str,
                                    GetSymbolicExprContext(mlir_context));
}

SymbolicExpr ParseSymbolicExpr(absl::string_view expr_str,
                               SymbolicExprContext* context,
                               std::optional<int64_t> num_dims) {
  return ParseSymbolicExprAndAdvance(&expr_str, context, num_dims);
}

SymbolicExpr ParseSymbolicExpr(absl::string_view expr_str,
                               mlir::MLIRContext* mlir_context,
                               std::optional<int64_t> num_dims) {
  return ParseSymbolicExpr(expr_str, GetSymbolicExprContext(mlir_context),
                           num_dims);
}

SymbolicExpr ParseSymbolicExpr(
    absl::string_view expr_str, SymbolicExprContext* context,
    const llvm::DenseMap<llvm::StringRef, SymbolicExpr>& variable_map) {
  return ParseSymbolicExprAndAdvance(&expr_str, context, variable_map);
}

SymbolicExpr ParseSymbolicExpr(
    absl::string_view expr_str, mlir::MLIRContext* mlir_context,
    const llvm::DenseMap<llvm::StringRef, SymbolicExpr>& variable_map) {
  return ParseSymbolicExpr(expr_str, GetSymbolicExprContext(mlir_context),
                           variable_map);
}

bool ParseSymbolicExprs(llvm::ArrayRef<std::string> dim_var_names,
                        llvm::ArrayRef<std::string> symbol_var_names,
                        llvm::ArrayRef<std::string> expr_strs,
                        SymbolicExprContext* context,
                        llvm::SmallVectorImpl<SymbolicExpr>& symbolic_exprs) {
  llvm::DenseMap<llvm::StringRef, SymbolicExpr> variable_map;
  for (int i = 0; i < dim_var_names.size(); ++i) {
    variable_map[llvm::StringRef(dim_var_names[i])] = CreateDimExpr(i, context);
  }
  for (int i = 0; i < symbol_var_names.size(); ++i) {
    variable_map[llvm::StringRef(symbol_var_names[i])] =
        CreateSymbolExpr(i, context);
  }

  symbolic_exprs.reserve(expr_strs.size());
  for (const auto& expr_str : expr_strs) {
    SymbolicExpr expr = ParseSymbolicExpr(expr_str, context, variable_map);
    if (!expr) {
      llvm::errs() << "Failed to parse symbolic expression: " << expr_str
                   << "\n";
      return false;
    }
    symbolic_exprs.push_back(expr);
  }
  return true;
}

bool ParseSymbolicExprs(llvm::ArrayRef<std::string> dim_var_names,
                        llvm::ArrayRef<std::string> symbol_var_names,
                        llvm::ArrayRef<std::string> expr_strs,
                        mlir::MLIRContext* mlir_context,
                        llvm::SmallVectorImpl<SymbolicExpr>& symbolic_exprs) {
  return ParseSymbolicExprs(dim_var_names, symbol_var_names, expr_strs,
                            GetSymbolicExprContext(mlir_context),
                            symbolic_exprs);
}

SymbolicExpr ParseSymbolicExprAndAdvance(absl::string_view* expr_str,
                                         SymbolicExprContext* context,
                                         std::optional<int64_t> num_dims) {
  SymbolicExprParserImpl parser(*expr_str, context);
  SymbolicExpr expr = parser.ParsePartial();
  if (expr) {
    *expr_str = parser.GetRemainingStr();
  }
  return expr;
}

SymbolicExpr ParseSymbolicExprAndAdvance(absl::string_view* expr_str,
                                         mlir::MLIRContext* mlir_context,
                                         std::optional<int64_t> num_dims) {
  return ParseSymbolicExprAndAdvance(
      expr_str, GetSymbolicExprContext(mlir_context), num_dims);
}

SymbolicExpr ParseSymbolicExprAndAdvance(
    absl::string_view* expr_str, SymbolicExprContext* context,
    const llvm::DenseMap<llvm::StringRef, SymbolicExpr>& variable_map) {
  SymbolicExprParserImpl parser(*expr_str, context, &variable_map);
  SymbolicExpr expr = parser.ParsePartial();
  if (expr) {
    *expr_str = parser.GetRemainingStr();
  }
  return expr;
}

SymbolicExpr ParseSymbolicExprAndAdvance(
    absl::string_view* expr_str, mlir::MLIRContext* mlir_context,
    const llvm::DenseMap<llvm::StringRef, SymbolicExpr>& variable_map) {
  return ParseSymbolicExprAndAdvance(
      expr_str, GetSymbolicExprContext(mlir_context), variable_map);
}

}  // namespace xla
