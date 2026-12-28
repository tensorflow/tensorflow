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

#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/log_severity.h"
#include "absl/log/scoped_mock_log.h"
#include "absl/strings/ascii.h"
#include "absl/strings/string_view.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/hlo/analysis/indexing/indexing_test_utils.h"
#include "xla/hlo/analysis/indexing/symbolic_expr.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/indexing/symbolic_map.h"

namespace xla {
namespace {

using ::testing::_;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

struct SymbolicMapSerializationTest : public ::testing::Test {
  SymbolicMapSerializationTest() {
    v0 = CreateSymbolicVariable(0, &ctx);
    v1 = CreateSymbolicVariable(1, &ctx);
    v2 = CreateSymbolicVariable(2, &ctx);
    v3 = CreateSymbolicVariable(3, &ctx);
    v4 = CreateSymbolicVariable(4, &ctx);
  }

  SymbolicExprContext ctx;
  SymbolicExpr v0;
  SymbolicExpr v1;
  SymbolicExpr v2;
  SymbolicExpr v3;
  SymbolicExpr v4;
};

TEST_F(SymbolicMapSerializationTest, PrintSymbolicExprDimsAndSymbols) {
  SymbolicExpr d0 = CreateDimExpr(0, &ctx);
  SymbolicExpr d1 = CreateDimExpr(1, &ctx);
  SymbolicExpr s0 = CreateSymbolExpr(0, &ctx);
  SymbolicExpr s1 = CreateSymbolExpr(1, &ctx);

  EXPECT_THAT((v0 * 2 + v1).ToString(), MatchIndexingString("v0 * 2 + v1"));
  EXPECT_THAT((v0 + v1).ToString({"foo"}), MatchIndexingString("foo + v1"));
  EXPECT_THAT(DimSymbolToString(s0 * 2 + s1),
              MatchIndexingString("s0 * 2 + s1"));
  EXPECT_THAT(DimSymbolToString(d0 * 2 + s0),
              MatchIndexingString("d0 * 2 + s0"));
  EXPECT_THAT(DimSymbolToString(d0 * 2 + d1),
              MatchIndexingString("d0 * 2 + d1"));
  EXPECT_THAT(ToString(d0 + s0, {"foo"}, {"bar"}),
              MatchIndexingString("foo + bar"));
  EXPECT_THAT(ToString(d1 + s1, {"foo"}, {"bar"}),
              MatchIndexingString("d1 + s1"));
  EXPECT_THAT(ToString(s0, {"foo"}, {}), MatchIndexingString("s0"));
  EXPECT_THAT(ToString(d0, {}, {"bar"}), MatchIndexingString("d0"));
  EXPECT_THAT(DimSymbolToString(CreateSymbolicVariable(-1, &ctx)),
              MatchIndexingString("v-1"));
}

TEST_F(SymbolicMapSerializationTest, PrintSymbolicExprOperatorPrecedence) {
  // Multiplication and modulo have higher precedence than addition.
  EXPECT_THAT((v0 + (v1 * 2)).ToString(), MatchIndexingString("v0 + v1 * 2"));
  EXPECT_THAT(((v0 % 2) * 4).ToString(), MatchIndexingString("(v0 mod 2) * 4"));

  // Pretty print negative terms.
  EXPECT_THAT((v0 + (-1)).ToString(), MatchIndexingString("v0 - 1"));
  EXPECT_THAT((v0 + (-2 * v1)).ToString(), MatchIndexingString("v0 - v1 * 2"));

  // No parentheses should be added for addition/subtraction.
  EXPECT_THAT(((v0 + v1) - v2).ToString(), MatchIndexingString("v0 + v1 - v2"));
}

TEST_F(SymbolicMapSerializationTest, ParseSymbolicExprAndPrint) {
  const std::string kStringContainingAllOperators =
      "((((v0 + 42) * max(min(v1, 2), 0)) / 2) ceildiv 2) mod 5";
  SymbolicExpr parsed_expr =
      ParseSymbolicExpr(kStringContainingAllOperators, &ctx);
  ASSERT_NE(parsed_expr, nullptr);
  EXPECT_THAT(parsed_expr.ToString(),
              MatchIndexingString(kStringContainingAllOperators));
}

TEST_F(SymbolicMapSerializationTest, ParseSymbolicExprUnaryMinus) {
  SymbolicExpr parsed_expr = ParseSymbolicExpr("-v0", &ctx);
  EXPECT_THAT(parsed_expr.ToString(), MatchIndexingString("-v0"));

  SymbolicExpr parsed_expr_complex = ParseSymbolicExpr("-(v0 + 1)", &ctx);
  EXPECT_THAT(parsed_expr_complex.ToString(), MatchIndexingString("-v0 - 1"));
}

TEST_F(SymbolicMapSerializationTest, ParseSymbolicExprAndPrint_Invalid) {
  absl::ScopedMockLog log(absl::MockLogDefault::kDisallowUnexpected);
  log.StartCapturingLogs();

  EXPECT_CALL(log, Log(absl::LogSeverity::kError, testing::_,
                       "Unexpected end of expression at: \"\""));
  EXPECT_EQ(ParseSymbolicExpr("1 + ", &ctx), SymbolicExpr());

  EXPECT_CALL(log, Log(absl::LogSeverity::kError, testing::_,
                       "Failed to parse expression at: \")\""));
  EXPECT_EQ(ParseSymbolicExpr("max(1, )", &ctx), SymbolicExpr());

  EXPECT_CALL(log, Log(absl::LogSeverity::kError, testing::_,
                       "Missing parenthesis at: \"\""));
  EXPECT_EQ(ParseSymbolicExpr("(1 + 2", &ctx), SymbolicExpr());

  EXPECT_CALL(log, Log(absl::LogSeverity::kError, testing::_,
                       "Failed to parse expression at: \"foo(3, 4)\""));
  EXPECT_EQ(ParseSymbolicExpr("foo(3, 4)", &ctx), SymbolicExpr());

  EXPECT_CALL(log, Log(absl::LogSeverity::kError, testing::_,
                       HasSubstr("Cannot parse symbol id after 's'")));
  EXPECT_EQ(ParseSymbolicExpr("s4294967296", &ctx), SymbolicExpr());
}

TEST_F(SymbolicMapSerializationTest, ParseSymbolicExprAndAdvance_Invalid) {
  absl::ScopedMockLog log(absl::MockLogDefault::kDisallowUnexpected);
  log.StartCapturingLogs();

  // Invalid: Incomplete expression
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, _,
                       "Unexpected end of expression at: \"\""));
  absl::string_view expr_str = "1 + ";
  EXPECT_EQ(ParseSymbolicExprAndAdvance(&expr_str, &ctx), SymbolicExpr());
  // The expression string is not consumed because parsing failed.
  EXPECT_EQ(expr_str, "1 + ");
}

TEST_F(SymbolicMapSerializationTest, ParseSymbolicExprWithVariableMap) {
  llvm::DenseMap<llvm::StringRef, SymbolicExpr> variable_map;
  variable_map["foo"] = v0;
  // Purposely use a variable name that starts with a 'd' to test that the
  // dim/symbol parsing is not triggered when the variable map is provided.
  variable_map["dim_bar"] = v1;

  EXPECT_EQ(ParseSymbolicExpr("foo + dim_bar * 2", &ctx, variable_map),
            v0 + v1 * 2);

  absl::string_view expr_str = "foo + dim_bar * 2";
  SymbolicExpr expr =
      ParseSymbolicExprAndAdvance(&expr_str, &ctx, variable_map);
  EXPECT_EQ(expr, v0 + v1 * 2);
  EXPECT_TRUE(expr_str.empty());

  absl::ScopedMockLog log(absl::MockLogDefault::kDisallowUnexpected);
  log.StartCapturingLogs();
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, testing::_,
                       "Failed to parse expression at: \"baz\""));
  expr_str = "baz";
  EXPECT_EQ(ParseSymbolicExprAndAdvance(&expr_str, &ctx, variable_map),
            SymbolicExpr());

  EXPECT_CALL(log, Log(absl::LogSeverity::kError, testing::_,
                       "Failed to parse expression at: \"s0\""));
  EXPECT_EQ(ParseSymbolicExpr("s0", &ctx, variable_map), SymbolicExpr());
}

TEST_F(SymbolicMapSerializationTest, ParseSymbolicExprDimsAndSymbols) {
  SymbolicExpr s0 = CreateSymbolExpr(0, &ctx);
  EXPECT_EQ(ParseSymbolicExpr("d0", &ctx), CreateDimExpr(0, &ctx));
  EXPECT_EQ(ParseSymbolicExpr("s0", &ctx, /*num_dims=*/2), s0);
  EXPECT_EQ(ParseSymbolicExpr("s0", &ctx, /*num_dims=*/0), s0);
  EXPECT_EQ(ParseSymbolicExpr("s0", &ctx), s0);
}

TEST_F(SymbolicMapSerializationTest, ParseSymbolicMap) {
  SymbolicMap id = ParseSymbolicMap("(d0) -> (d0)", &ctx);
  EXPECT_EQ(id.GetNumDims(), 1);
  EXPECT_EQ(id.GetNumSymbols(), 0);
  EXPECT_THAT(id.GetResults(), ElementsAre(v0));

  SymbolicMap empty = ParseSymbolicMap("() -> ()", &ctx);
  EXPECT_EQ(empty.GetNumDims(), 0);
  EXPECT_EQ(empty.GetNumSymbols(), 0);
  EXPECT_TRUE(empty.IsEmpty());

  SymbolicExpr s0 = CreateSymbolExpr(0, &ctx);
  SymbolicExpr s1 = CreateSymbolExpr(1, &ctx);
  SymbolicExpr s2 = CreateSymbolExpr(2, &ctx);

  SymbolicMap no_dims = ParseSymbolicMap("()[s0] -> (s0)", &ctx);
  EXPECT_EQ(no_dims.GetNumDims(), 0);
  EXPECT_EQ(no_dims.GetNumSymbols(), 1);
  EXPECT_THAT(no_dims.GetResults(), ElementsAre(s0));

  SymbolicMap no_symbols = ParseSymbolicMap("(d0) -> (d0)", &ctx);
  EXPECT_EQ(no_symbols.GetNumDims(), 1);
  EXPECT_EQ(no_symbols.GetNumSymbols(), 0);
  EXPECT_THAT(no_symbols.GetResults(), ElementsAre(v0));

  SymbolicMap no_results = ParseSymbolicMap("(d0)[s0] -> ()", &ctx);
  EXPECT_EQ(no_results.GetNumDims(), 1);
  EXPECT_EQ(no_results.GetNumSymbols(), 1);
  EXPECT_TRUE(no_results.IsEmpty());

  SymbolicMap map_with_constants =
      ParseSymbolicMap("(d0)[s0] -> (d0 * 2 + s0 - 5)", &ctx);
  EXPECT_EQ(map_with_constants.GetNumDims(), 1);
  EXPECT_EQ(map_with_constants.GetNumSymbols(), 1);
  EXPECT_THAT(map_with_constants.GetResults(), ElementsAre(v0 * 2 + s0 - 5));

  // Expressions with different naming convention.
  SymbolicMap map_with_different_naming = ParseSymbolicMap(
      "(d0, d1)[range, rt0, rt1] -> (d1, d0, range + rt0, rt1)", &ctx);
  EXPECT_EQ(map_with_different_naming.GetNumDims(), 2);
  EXPECT_EQ(map_with_different_naming.GetNumSymbols(), 3);
  EXPECT_THAT(map_with_different_naming.GetResults(),
              ElementsAre(v1, v0, s0 + s1, s2));
}

TEST_F(SymbolicMapSerializationTest, ParseSymbolicMap_Invalid) {
  absl::ScopedMockLog log(absl::MockLogDefault::kDisallowUnexpected);
  log.StartCapturingLogs();

  EXPECT_CALL(log,
              Log(absl::LogSeverity::kError, _, HasSubstr("missing `->`")));
  EXPECT_EQ(ParseSymbolicMap("(d0) (d0)", &ctx), SymbolicMap());

  // Invalid: Unbalanced parentheses
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, _,
                       HasSubstr("Failed to parse dimension list")));
  EXPECT_EQ(ParseSymbolicMap("(d0 -> (d0)", &ctx), SymbolicMap());

  // Invalid: Unbalanced brackets
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, _,
                       HasSubstr("Failed to parse symbol list")));
  EXPECT_EQ(ParseSymbolicMap("(d0)[s0 -> (d0)", &ctx), SymbolicMap());

  // Invalid: Missing parentheses around expression list.
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, _,
                       HasSubstr("Failed to parse expression list")));
  EXPECT_EQ(ParseSymbolicMap("(d0) -> d0", &ctx), SymbolicMap());
  ::testing::Mock::VerifyAndClearExpectations(&log);
}

TEST_F(SymbolicMapSerializationTest, ParseSymbolicMapAndAdvance_ConsumesAll) {
  absl::string_view map_str = "(d0) -> (d0)";
  SymbolicMap map = ParseSymbolicMapAndAdvance(&map_str, &ctx);
  EXPECT_EQ(map.ToString(), "(d0) -> (d0)");
  EXPECT_EQ(map_str, "");
}

TEST_F(SymbolicMapSerializationTest, ParseSymbolicMapAndAdvance_WithSuffix) {
  absl::string_view map_str = "(d0) -> (d0) domain: d0 in [0, 1]";
  SymbolicMap map = ParseSymbolicMapAndAdvance(&map_str, &ctx);
  EXPECT_EQ(map.ToString(), "(d0) -> (d0)");
  EXPECT_EQ(absl::StripLeadingAsciiWhitespace(map_str), "domain: d0 in [0, 1]");
}

TEST_F(SymbolicMapSerializationTest, ParseSymbolicMapAndAdvance_Invalid) {
  absl::ScopedMockLog log(absl::MockLogDefault::kDisallowUnexpected);
  log.StartCapturingLogs();

  // Invalid: Empty string
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, _,
                       HasSubstr("Failed to parse dimension list")));
  absl::string_view map_str = "";
  EXPECT_EQ(ParseSymbolicMapAndAdvance(&map_str, &ctx), SymbolicMap());

  // Invalid: Malformed map string
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, _,
                       HasSubstr("Failed to parse expression list")));
  map_str = "(d0) -> d0";
  EXPECT_EQ(ParseSymbolicMapAndAdvance(&map_str, &ctx), SymbolicMap());
  // The map string is not consumed because parsing failed.
  EXPECT_EQ(map_str, "(d0) -> d0");
}

TEST(SymbolicMapSerializationMlirBridgeTest, MlirContextOverloads) {
  mlir::MLIRContext mlir_ctx;
  RegisterSymbolicExprStorage(&mlir_ctx);
  SymbolicExprContext* sym_ctx = GetSymbolicExprContext(&mlir_ctx);

  SymbolicMap parsed_map = ParseSymbolicMap("(d0)[s0] -> (d0 + s0)", &mlir_ctx);
  EXPECT_EQ(parsed_map, ParseSymbolicMap("(d0)[s0] -> (d0 + s0)", sym_ctx));
  EXPECT_EQ(parsed_map.GetContext(), &mlir_ctx);

  absl::string_view map_str = "(d0) -> (d0 * 2) rest";
  EXPECT_EQ(ParseSymbolicMapAndAdvance(&map_str, &mlir_ctx),
            ParseSymbolicMap("(d0) -> (d0 * 2)", sym_ctx));
  EXPECT_EQ(map_str, " rest");

  EXPECT_EQ(ParseSymbolicExpr("v0 + 1", &mlir_ctx),
            ParseSymbolicExpr("v0 + 1", sym_ctx));
  absl::string_view expr_str = "v0 + 1,";
  EXPECT_EQ(ParseSymbolicExprAndAdvance(&expr_str, &mlir_ctx),
            ParseSymbolicExpr("v0 + 1", sym_ctx));
  EXPECT_EQ(expr_str, ",");

  llvm::DenseMap<llvm::StringRef, SymbolicExpr> vars = {
      {"x", CreateDimExpr(0, sym_ctx)}};
  EXPECT_EQ(ParseSymbolicExpr("x * 3", &mlir_ctx, vars),
            ParseSymbolicExpr("x * 3", sym_ctx, vars));
  absl::string_view var_expr_str = "x * 3)";
  EXPECT_EQ(ParseSymbolicExprAndAdvance(&var_expr_str, &mlir_ctx, vars),
            ParseSymbolicExpr("x * 3", sym_ctx, vars));
  EXPECT_EQ(var_expr_str, ")");

  llvm::SmallVector<SymbolicExpr> exprs;
  ASSERT_TRUE(ParseSymbolicExprs({"a"}, {"b"}, {"a + b"}, &mlir_ctx, exprs));
  EXPECT_THAT(exprs, ElementsAre(CreateDimExpr(0, sym_ctx) +
                                 CreateSymbolExpr(0, sym_ctx)));
}

}  // namespace
}  // namespace xla
