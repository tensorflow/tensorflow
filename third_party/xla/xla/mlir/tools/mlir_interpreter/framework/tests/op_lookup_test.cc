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

#include <cstdint>
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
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
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::HasSubstr;

constexpr llvm::StringRef kAddMlir = R"mlir(
  func.func @main(%arg0: i32, %arg1: i32) -> i32 {
    %sum = arith.addi %arg0, %arg1 : i32
    func.return %sum : i32
  }
)mlir";

constexpr llvm::StringRef kAddSubMlir = R"mlir(
  func.func @main(%arg0: i32, %arg1: i32) -> i32 {
    %sum = arith.addi %arg0, %arg1 : i32
    %diff = arith.subi %sum, %arg1 : i32
    func.return %diff : i32
  }
)mlir";

SmallVector<InterpreterValue> ReturnOp(MutableArrayRef<InterpreterValue> args,
                                       mlir::Operation*, InterpreterState&) {
  return {args.begin(), args.end()};
}

class BeforeOpSpy : public InterpreterListener {
 public:
  void BeforeOp(ArrayRef<InterpreterValue>, mlir::Operation*) override {
    called = true;
  }
  bool called = false;
};

class OpLookupTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    detail::RegisterInterpreterOp("func.return", ReturnOp);
    detail::RegisterInterpreterOp(
        "arith.addi",
        +[](const InterpreterValue& lhs, const InterpreterValue& rhs) {
          return InterpreterValue{
              static_cast<int32_t>(lhs.AsInt() + rhs.AsInt())};
        });
  }

  OpLookupTest() : context_(MLIRContext::Threading::DISABLED) {
    context_.loadDialect<arith::ArithDialect, func::FuncDialect>();
  }

  absl::StatusOr<SmallVector<InterpreterValue>> Run(
      llvm::StringRef mlir_source, int32_t lhs, int32_t rhs,
      InterpreterOptions options = {}) {
    OwningOpRef<ModuleOp> module =
        parseSourceString<ModuleOp>(mlir_source, &context_);
    if (!module) {
      return absl::InternalError("failed to parse test MLIR");
    }
    auto entry = module->lookupSymbol<func::FuncOp>("main");
    if (!entry) {
      return absl::InternalError("missing @main");
    }
    SymbolTable symbols(*module);
    return RunInterpreter(symbols, entry,
                          {InterpreterValue{lhs}, InterpreterValue{rhs}},
                          std::move(options));
  }

  MLIRContext context_;
};

TEST_F(OpLookupTest, CustomOpLookupOverridesGlobalAndDispatchesUnregisteredOp) {
  InterpreterOptions options;
  options.op_lookup = [](llvm::StringRef name) -> InterpreterFunction {
    if (name == "arith.addi") {
      return [](MutableArrayRef<InterpreterValue> operands, mlir::Operation*,
                InterpreterState&) -> SmallVector<InterpreterValue> {
        return {InterpreterValue{static_cast<int32_t>(
            (operands[0].AsInt() + operands[1].AsInt()) * 10)}};
      };
    }
    if (name == "arith.subi") {
      return [](MutableArrayRef<InterpreterValue> operands, mlir::Operation*,
                InterpreterState&) -> SmallVector<InterpreterValue> {
        return {InterpreterValue{
            static_cast<int32_t>(operands[0].AsInt() - operands[1].AsInt())}};
      };
    }
    if (name == "func.return") {
      return ReturnOp;
    }
    return nullptr;
  };

  // ((3 + 2) * 10) - 2 = 48 (global arith.addi would yield 3).
  EXPECT_THAT(Run(kAddSubMlir, 3, 2, std::move(options)),
              IsOkAndHolds(ElementsAre(Eq(InterpreterValue{int32_t{48}}))));

  // Global registry is untouched: arith.addi still adds, arith.subi still
  // fails.
  EXPECT_THAT(Run(kAddMlir, 3, 2),
              IsOkAndHolds(ElementsAre(Eq(InterpreterValue{int32_t{5}}))));
  std::string recorded_error;
  InterpreterOptions default_options;
  default_options.error_handler = [&](llvm::StringRef failure) {
    recorded_error = failure.str();
  };
  EXPECT_THAT(Run(kAddSubMlir, 3, 2, std::move(default_options)),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("unsupported op: arith.subi")));
  EXPECT_THAT(recorded_error, HasSubstr("unsupported op: arith.subi"));
}

TEST_F(OpLookupTest, ReturningNullptrFailsWithoutGlobalFallbackOrBeforeOp) {
  BeforeOpSpy listener;
  std::string recorded_error;
  InterpreterOptions options;
  options.listener = &listener;
  options.error_handler = [&](llvm::StringRef failure) {
    recorded_error = failure.str();
  };
  options.op_lookup = [](llvm::StringRef) -> InterpreterFunction {
    return nullptr;
  };

  EXPECT_THAT(Run(kAddMlir, 1, 2, std::move(options)),
              StatusIs(absl::StatusCode::kUnimplemented,
                       AllOf(HasSubstr("unsupported op: arith.addi\n"),
                             HasSubstr("arith.addi %arg0, %arg1 : i32"))));
  EXPECT_THAT(recorded_error,
              AllOf(HasSubstr("unsupported op: arith.addi\n"),
                    HasSubstr("arith.addi %arg0, %arg1 : i32")));
  EXPECT_FALSE(listener.called);
}

TEST_F(OpLookupTest, NullOpLookupPreservesDefaultGlobalRegistryBehavior) {
  EXPECT_THAT(Run(kAddMlir, 3, 4),
              IsOkAndHolds(ElementsAre(Eq(InterpreterValue{int32_t{7}}))));

  std::string recorded_error;
  InterpreterOptions options;
  options.error_handler = [&](llvm::StringRef failure) {
    recorded_error = failure.str();
  };
  EXPECT_THAT(Run(kAddSubMlir, 3, 4, std::move(options)),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("unsupported op: arith.subi")));
  EXPECT_THAT(recorded_error, HasSubstr("unsupported op: arith.subi"));
}

TEST_F(OpLookupTest, TypedHandlerTypeConversionFailureReturnsInternalError) {
  OpRegistry registry;
  registry.Register(
      +[](InterpreterState&, arith::AddIOp, OpaqueHandle,
          OpaqueHandle) -> InterpreterValue { return InterpreterValue{0}; });

  InterpreterOptions options;
  options.error_handler = [](llvm::StringRef) {};
  options.op_lookup = [&registry](llvm::StringRef name) {
    return registry.GetFunction(name);
  };

  EXPECT_THAT(Run(kAddMlir, 1, 2, std::move(options)),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Unable to convert argument")));
}

TEST_F(OpLookupTest, TypedHandlerOpCastFailureReturnsInternalError) {
  OpRegistry registry;
  registry.Register(
      +[](InterpreterState&, arith::SubIOp, int32_t,
          int32_t) -> InterpreterValue { return InterpreterValue{0}; });
  registry.RegisterAlias("arith.addi", "arith.subi");

  InterpreterOptions options;
  options.error_handler = [](llvm::StringRef) {};
  options.op_lookup = [&registry](llvm::StringRef name) {
    return registry.GetFunction(name);
  };

  EXPECT_THAT(Run(kAddMlir, 1, 2, std::move(options)),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("failed to cast op 'arith.addi'")));
}

TEST_F(OpLookupTest, TypedHandlerOperandCountMismatchReturnsInternalError) {
  OpRegistry registry;
  registry.Register(
      +[](InterpreterState&, arith::AddIOp, int32_t) -> InterpreterValue {
        return InterpreterValue{0};
      });

  InterpreterOptions options;
  options.error_handler = [](llvm::StringRef) {};
  options.op_lookup = [&registry](llvm::StringRef name) {
    return registry.GetFunction(name);
  };

  EXPECT_THAT(Run(kAddMlir, 1, 2, std::move(options)),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Op handler did not use all arguments")));
}

TEST_F(OpLookupTest,
       TypedHandlerVariadicOperandCountMismatchReturnsInternalError) {
  constexpr llvm::StringRef kVoidReturnMlir = R"mlir(
    func.func @main(%arg0: i32, %arg1: i32) {
      func.return
    }
  )mlir";
  OpRegistry registry;
  registry.Register(+[](InterpreterState&, func::ReturnOp, int32_t) {});

  InterpreterOptions options;
  options.error_handler = [](llvm::StringRef) {};
  options.op_lookup = [&registry](llvm::StringRef name) {
    return registry.GetFunction(name);
  };

  EXPECT_THAT(
      Run(kVoidReturnMlir, 1, 2, std::move(options)),
      StatusIs(absl::StatusCode::kInternal,
               HasSubstr("Expected a single argument for the operand")));
}

}  // namespace
}  // namespace interpreter
}  // namespace mlir
