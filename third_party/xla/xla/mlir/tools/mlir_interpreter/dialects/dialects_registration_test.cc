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
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_matchers.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Parser/Parser.h"
#include "xla/mlir/tools/mlir_interpreter/dialects/arith.h"
#include "xla/mlir/tools/mlir_interpreter/dialects/math.h"
#include "xla/mlir/tools/mlir_interpreter/dialects/scf.h"
#include "xla/mlir/tools/mlir_interpreter/dialects/util.h"
#include "xla/mlir/tools/mlir_interpreter/dialects/vector.h"
#include "xla/mlir/tools/mlir_interpreter/framework/interpreter.h"
#include "xla/mlir/tools/mlir_interpreter/framework/interpreter_value.h"
#include "xla/mlir/tools/mlir_interpreter/framework/registration.h"

namespace mlir {
namespace interpreter {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::ElementsAre;
using ::testing::Eq;

TEST(DialectsRegistrationTest, RegistersOnlySelectedDialectIntoLocalRegistry) {
  OpRegistry arith_registry;
  RegisterArithOps(arith_registry);
  EXPECT_NE(arith_registry.GetFunction("arith.constant"), nullptr);
  EXPECT_NE(arith_registry.GetFunction("arith.addi"), nullptr);
  EXPECT_EQ(arith_registry.GetFunction("math.absi"), nullptr);
  EXPECT_EQ(arith_registry.GetFunction("scf.for"), nullptr);
  EXPECT_EQ(arith_registry.GetFunction("vector.broadcast"), nullptr);

  OpRegistry math_registry;
  RegisterMathOps(math_registry);
  EXPECT_NE(math_registry.GetFunction("math.absi"), nullptr);
  EXPECT_NE(math_registry.GetFunction("math.ctlz"), nullptr);
  EXPECT_EQ(math_registry.GetFunction("arith.addi"), nullptr);

  OpRegistry scf_registry;
  RegisterScfOps(scf_registry);
  EXPECT_NE(scf_registry.GetFunction("scf.for"), nullptr);
  EXPECT_NE(scf_registry.GetFunction("scf.yield"), nullptr);
  EXPECT_EQ(scf_registry.GetFunction("arith.addi"), nullptr);

  OpRegistry vector_registry;
  RegisterVectorOps(vector_registry);
  EXPECT_NE(vector_registry.GetFunction("vector.broadcast"), nullptr);
  EXPECT_NE(vector_registry.GetFunction("vector.shuffle"), nullptr);
  EXPECT_EQ(vector_registry.GetFunction("arith.addi"), nullptr);

  // Linking per-dialect targets alone must not populate the global registry.
  EXPECT_TRUE(detail::GlobalOpRegistry().empty());
}

TEST(DialectsRegistrationTest,
     ExecutesArithAndScfWithoutUmbrellaDialectsTarget) {
  OpRegistry registry;
  registry.Register("func.return", NoOpTerminator);
  RegisterArithOps(registry);
  RegisterScfOps(registry);

  MLIRContext context(MLIRContext::Threading::DISABLED);
  context
      .loadDialect<arith::ArithDialect, func::FuncDialect, scf::SCFDialect>();
  constexpr llvm::StringRef kMlir = R"mlir(
    func.func @main() -> i32 {
      %c0 = arith.constant 0 : index
      %c4 = arith.constant 4 : index
      %c1 = arith.constant 1 : index
      %init = arith.constant 0 : i32
      %step = arith.constant 3 : i32
      %sum = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %init) -> (i32) {
        %next = arith.addi %acc, %step : i32
        scf.yield %next : i32
      }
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

  EXPECT_THAT(RunInterpreter(symbols, entry, {}, std::move(options)),
              IsOkAndHolds(ElementsAre(Eq(InterpreterValue{int32_t{12}}))));
}

TEST(DialectsRegistrationTest, VectorVScaleRespectsIndexBitWidth) {
  OpRegistry registry;
  registry.Register("func.return", NoOpTerminator);
  RegisterVectorOps(registry);

  MLIRContext context(MLIRContext::Threading::DISABLED);
  context.loadDialect<func::FuncDialect, vector::VectorDialect>();
  constexpr llvm::StringRef kMlir = R"mlir(
    func.func @main() -> index {
      %v = vector.vscale
      func.return %v : index
    }
  )mlir";
  OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(kMlir, &context);
  ASSERT_TRUE(module);

  SymbolTable symbols(*module);
  auto entry = module->lookupSymbol<func::FuncOp>("main");
  ASSERT_TRUE(entry);

  auto make_options = [&registry](IndexBitWidth width) {
    InterpreterOptions options;
    options.index_bitwidth = width;
    options.op_lookup = [&registry](llvm::StringRef name) {
      return registry.GetFunction(name);
    };
    return options;
  };

  EXPECT_THAT(
      RunInterpreter(symbols, entry, {}, make_options(IndexBitWidth::k32)),
      IsOkAndHolds(ElementsAre(Eq(InterpreterValue{int32_t{1}}))));
  EXPECT_THAT(
      RunInterpreter(symbols, entry, {}, make_options(IndexBitWidth::k64)),
      IsOkAndHolds(ElementsAre(Eq(InterpreterValue{int64_t{1}}))));
}

}  // namespace
}  // namespace interpreter
}  // namespace mlir
