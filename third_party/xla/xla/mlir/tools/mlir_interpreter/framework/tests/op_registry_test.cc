/* Copyright 2026 The OpenXLA Authors. All Rights Reserved.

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

#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_matchers.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"
#include "xla/mlir/tools/mlir_interpreter/framework/interpreter.h"
#include "xla/mlir/tools/mlir_interpreter/framework/interpreter_value.h"
#include "xla/mlir/tools/mlir_interpreter/framework/registration.h"

namespace mlir {
namespace interpreter {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::Optional;

SmallVector<InterpreterValue> ReturnOp(MutableArrayRef<InterpreterValue> args,
                                       mlir::Operation*, InterpreterState&) {
  return {args.begin(), args.end()};
}

InterpreterValue AddOp(const InterpreterValue& lhs,
                       const InterpreterValue& rhs) {
  return InterpreterValue{static_cast<int32_t>(lhs.AsInt() + rhs.AsInt())};
}

InterpreterValue NegOp(const InterpreterValue& value) {
  return InterpreterValue{static_cast<int32_t>(-value.AsInt())};
}

InterpreterValue DoubleOp(const InterpreterValue& value) {
  return InterpreterValue{static_cast<int32_t>(value.AsInt() * 2)};
}

InterpreterValue SumAllOp(MutableArrayRef<InterpreterValue> args) {
  int32_t sum = 0;
  for (const InterpreterValue& arg : args) {
    sum += static_cast<int32_t>(arg.AsInt());
  }
  return InterpreterValue{sum};
}

InterpreterValue ConstantInt(InterpreterState&, arith::ConstantOp op) {
  return InterpreterValue{
      static_cast<int32_t>(mlir::cast<IntegerAttr>(op.getValue()).getInt())};
}

std::optional<SmallVector<InterpreterValue>> InvokeRegistered(
    const OpRegistry& registry, llvm::StringRef name,
    SmallVector<InterpreterValue> args) {
  MLIRContext context(MLIRContext::Threading::DISABLED);
  OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>("", &context);
  SymbolTable symbols(*module);
  InterpreterState state(symbols, InterpreterOptions{});
  InterpreterFunction fn = registry.GetFunction(name);
  if (!fn) {
    return std::nullopt;
  }
  return fn(args, /*op=*/nullptr, state);
}

TEST(OpRegistryTest, MissingAndDanglingAliasReturnNullptr) {
  OpRegistry registry;
  EXPECT_TRUE(registry.empty());
  EXPECT_EQ(registry.GetFunction("test.missing"), nullptr);

  registry.RegisterAlias("test.dangling", "test.target");
  EXPECT_FALSE(registry.empty());
  EXPECT_EQ(registry.GetFunction("test.dangling"), nullptr);

  OpRegistry direct_only;
  EXPECT_TRUE(direct_only.empty());
  direct_only.Register("test.op", NegOp);
  EXPECT_FALSE(direct_only.empty());
}

TEST(OpRegistryTest, OwnsStringKeysAndResolvesAliasesDynamically) {
  OpRegistry registry;
  {
    std::string alias_name = "test.alias";
    std::string target_name = "test.target";
    registry.RegisterAlias(alias_name, target_name);
    registry.Register(target_name, NegOp);
    alias_name.assign(alias_name.size(), 'x');
    target_name.assign(target_name.size(), 'y');
  }

  EXPECT_THAT(
      InvokeRegistered(registry, "test.target", {InterpreterValue{int32_t{7}}}),
      Optional(ElementsAre(Eq(InterpreterValue{int32_t{-7}}))));
  EXPECT_THAT(
      InvokeRegistered(registry, "test.alias", {InterpreterValue{int32_t{7}}}),
      Optional(ElementsAre(Eq(InterpreterValue{int32_t{-7}}))));
  EXPECT_EQ(detail::GetFunction("test.target"), nullptr);
  EXPECT_EQ(detail::GetFunction("test.alias"), nullptr);
}

TEST(OpRegistryTest, SupportsVariadicRegistration) {
  OpRegistry registry;
  registry.Register("test.sum_all", SumAllOp);
  EXPECT_THAT(InvokeRegistered(
                  registry, "test.sum_all",
                  {InterpreterValue{int32_t{2}}, InterpreterValue{int32_t{3}},
                   InterpreterValue{int32_t{5}}}),
              Optional(ElementsAre(Eq(InterpreterValue{int32_t{10}}))));
}

TEST(OpRegistryTest, ReregisteringOpOrAliasReplacesTarget) {
  OpRegistry registry;
  registry.Register("test.op", NegOp);
  registry.Register("test.other", NegOp);
  registry.RegisterAlias("test.alias", "test.op");

  registry.Register("test.op", DoubleOp);
  EXPECT_THAT(
      InvokeRegistered(registry, "test.op", {InterpreterValue{int32_t{5}}}),
      Optional(ElementsAre(Eq(InterpreterValue{int32_t{10}}))));
  EXPECT_THAT(
      InvokeRegistered(registry, "test.alias", {InterpreterValue{int32_t{5}}}),
      Optional(ElementsAre(Eq(InterpreterValue{int32_t{10}}))));

  registry.RegisterAlias("test.alias", "test.other");
  EXPECT_THAT(
      InvokeRegistered(registry, "test.alias", {InterpreterValue{int32_t{5}}}),
      Optional(ElementsAre(Eq(InterpreterValue{int32_t{-5}}))));
}

TEST(OpRegistryTest, DirectRegistrationOverridesEarlierAlias) {
  OpRegistry registry;
  registry.Register("test.op", DoubleOp);
  registry.RegisterAlias("test.alias", "test.op");

  registry.Register("test.alias", NegOp);
  EXPECT_THAT(
      InvokeRegistered(registry, "test.alias", {InterpreterValue{int32_t{5}}}),
      Optional(ElementsAre(Eq(InterpreterValue{int32_t{-5}}))));
}

TEST(OpRegistryTest, AliasDoesNotOverrideEarlierDirectRegistration) {
  OpRegistry registry;
  registry.Register("test.op", DoubleOp);
  registry.Register("test.alias", NegOp);

  registry.RegisterAlias("test.op", "test.alias");
  EXPECT_THAT(
      InvokeRegistered(registry, "test.op", {InterpreterValue{int32_t{5}}}),
      Optional(ElementsAre(Eq(InterpreterValue{int32_t{10}}))));
}

TEST(OpRegistryTest, ResolvesChainedAliasesAndHandlesCycles) {
  OpRegistry registry;
  registry.Register("test.root", NegOp);
  registry.RegisterAlias("test.hop1", "test.root");
  registry.RegisterAlias("test.hop2", "test.hop1");
  EXPECT_THAT(
      InvokeRegistered(registry, "test.hop2", {InterpreterValue{int32_t{4}}}),
      Optional(ElementsAre(Eq(InterpreterValue{int32_t{-4}}))));

  // A direct handler on an intermediate hop stops alias resolution there.
  registry.Register("test.hop1", DoubleOp);
  EXPECT_THAT(
      InvokeRegistered(registry, "test.hop2", {InterpreterValue{int32_t{4}}}),
      Optional(ElementsAre(Eq(InterpreterValue{int32_t{8}}))));

  registry.RegisterAlias("test.self", "test.self");
  EXPECT_EQ(registry.GetFunction("test.self"), nullptr);

  registry.RegisterAlias("test.cycle_a", "test.cycle_b");
  registry.RegisterAlias("test.cycle_b", "test.cycle_a");
  registry.RegisterAlias("test.cycle_entry", "test.cycle_a");
  EXPECT_EQ(registry.GetFunction("test.cycle_a"), nullptr);
  EXPECT_EQ(registry.GetFunction("test.cycle_entry"), nullptr);
}

TEST(OpRegistryTest, RunsWithOpLookupWithoutTouchingGlobalRegistry) {
  OpRegistry registry;
  registry.Register("func.return", ReturnOp);
  registry.Register("arith.addf", AddOp);
  registry.RegisterAlias("arith.addi", "arith.addf");
  registry.Register(ConstantInt);

  MLIRContext context(MLIRContext::Threading::DISABLED);
  context.loadDialect<arith::ArithDialect, func::FuncDialect>();
  constexpr llvm::StringRef kMlir = R"mlir(
    func.func @main(%arg0: i32) -> i32 {
      %c = arith.constant 5 : i32
      %sum = arith.addi %arg0, %c : i32
      func.return %sum : i32
    }
  )mlir";
  OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(kMlir, &context);
  ASSERT_TRUE(module);

  SymbolTable symbols(*module);
  auto entry = module->lookupSymbol<func::FuncOp>("main");
  ASSERT_TRUE(entry);

  InterpreterOptions options;
  options.op_lookup = [&registry](llvm::StringRef name) {
    return registry.GetFunction(name);
  };

  EXPECT_THAT(RunInterpreter(symbols, entry, {InterpreterValue{int32_t{7}}},
                             std::move(options)),
              IsOkAndHolds(ElementsAre(Eq(InterpreterValue{int32_t{12}}))));
  EXPECT_EQ(detail::GetFunction("arith.addi"), nullptr);
}

}  // namespace
}  // namespace interpreter
}  // namespace mlir
