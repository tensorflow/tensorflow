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
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Casting.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"
#include "xla/mlir/tools/mlir_interpreter/framework/interpreter.h"
#include "xla/mlir/tools/mlir_interpreter/framework/interpreter_value.h"

namespace mlir {
namespace interpreter {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::HasSubstr;
using ::testing::IsEmpty;

constexpr llvm::StringRef kAddMlir = R"mlir(
  func.func @main(%arg0: i32, %arg1: i32) -> i32 {
    %sum = arith.addi %arg0, %arg1 : i32
    func.return %sum : i32
  }
)mlir";

constexpr llvm::StringRef kNestedCallMlir = R"mlir(
  func.func @callee(%x: i32) -> i32 {
    %bad = arith.subi %x, %x : i32
    func.return %bad : i32
  }
  func.func @main(%arg0: i32, %arg1: i32) -> i32 {
    %res = func.call @callee(%arg0) : (i32) -> i32
    func.return %res : i32
  }
)mlir";

InterpreterFunction LookupBasicOps(llvm::StringRef name) {
  if (name == "func.return") {
    return [](MutableArrayRef<InterpreterValue> args, mlir::Operation*,
              InterpreterState&) -> SmallVector<InterpreterValue> {
      return {args.begin(), args.end()};
    };
  }
  if (name == "arith.addi") {
    return [](MutableArrayRef<InterpreterValue> args, mlir::Operation*,
              InterpreterState&) -> SmallVector<InterpreterValue> {
      return {InterpreterValue{
          static_cast<int32_t>(args[0].AsInt() + args[1].AsInt())}};
    };
  }
  if (name == "func.call") {
    return [](MutableArrayRef<InterpreterValue> args, mlir::Operation* op,
              InterpreterState& state) -> SmallVector<InterpreterValue> {
      auto call = llvm::cast<func::CallOp>(op);
      auto callee = state.GetSymbols().lookup<func::FuncOp>(call.getCallee());
      return Interpret(state, callee.getBody(), args);
    };
  }
  return nullptr;
}

class RecordingListener : public InterpreterListener {
 public:
  void EnterRegion(ArrayRef<InterpreterValue>, Region& region) override {
    events_.push_back(
        "enter:" +
        llvm::cast<func::FuncOp>(region.getParentOp()).getSymName().str());
    if (fail_on_enter_state_ != nullptr) {
      fail_on_enter_state_->AddFailure("enter region failed");
    }
  }

  void LeaveRegion(ArrayRef<InterpreterValue> results) override {
    events_.push_back("leave");
    leave_results_.emplace_back(results.begin(), results.end());
  }

  void BeforeOp(ArrayRef<InterpreterValue>, mlir::Operation* op) override {
    events_.push_back("op:" + op->getName().getStringRef().str());
  }

  void set_fail_on_enter_state(InterpreterState* state) {
    fail_on_enter_state_ = state;
  }

  const std::vector<std::string>& events() const { return events_; }
  const std::vector<SmallVector<InterpreterValue>>& leave_results() const {
    return leave_results_;
  }

 private:
  InterpreterState* fail_on_enter_state_ = nullptr;
  std::vector<std::string> events_;
  std::vector<SmallVector<InterpreterValue>> leave_results_;
};

class RegionListenerTest : public ::testing::Test {
 protected:
  RegionListenerTest() : context_(MLIRContext::Threading::DISABLED) {
    context_.loadDialect<arith::ArithDialect, func::FuncDialect>();
  }

  static InterpreterOptions MakeOptions(RecordingListener& listener) {
    InterpreterOptions options;
    options.op_lookup = LookupBasicOps;
    options.listener = &listener;
    options.error_handler = [](llvm::StringRef) {};
    return options;
  }

  absl::StatusOr<SmallVector<InterpreterValue>> Run(
      llvm::StringRef mlir_source, InterpreterOptions options) {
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
    return RunInterpreter(
        symbols, entry,
        {InterpreterValue{int32_t{3}}, InterpreterValue{int32_t{4}}},
        std::move(options));
  }

  MLIRContext context_;
};

TEST_F(RegionListenerTest, NormalExitPassesTerminatorResultsToLeaveRegion) {
  RecordingListener listener;
  EXPECT_THAT(Run(kAddMlir, MakeOptions(listener)),
              IsOkAndHolds(ElementsAre(Eq(InterpreterValue{int32_t{7}}))));
  EXPECT_THAT(listener.events(), ElementsAre("enter:main", "op:arith.addi",
                                             "op:func.return", "leave"));
  EXPECT_THAT(listener.leave_results(),
              ElementsAre(ElementsAre(Eq(InterpreterValue{int32_t{7}}))));
}

TEST_F(RegionListenerTest, NestedOpFailureStillPairsLeaveRegionInLifoOrder) {
  RecordingListener listener;
  EXPECT_THAT(Run(kNestedCallMlir, MakeOptions(listener)),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("unsupported op: arith.subi")));
  // arith.subi is unsupported inside @callee.
  EXPECT_THAT(listener.events(), ElementsAre("enter:main", "op:func.call",
                                             "enter:callee", "leave", "leave"));
  EXPECT_THAT(listener.leave_results(), ElementsAre(IsEmpty(), IsEmpty()));
}

TEST_F(RegionListenerTest, MaxStepsExhaustionStillCallsLeaveRegion) {
  RecordingListener listener;
  InterpreterOptions options = MakeOptions(listener);
  options.max_steps = 1;
  EXPECT_THAT(Run(kAddMlir, std::move(options)),
              StatusIs(absl::StatusCode::kResourceExhausted,
                       HasSubstr("maximum number of steps exceeded")));
  EXPECT_THAT(listener.events(),
              ElementsAre("enter:main", "op:arith.addi", "leave"));
  EXPECT_THAT(listener.leave_results(), ElementsAre(IsEmpty()));
}

TEST_F(RegionListenerTest,
       MaxStepsExhaustionBeforeUnsupportedOpInNestedRegionUnwindsBoth) {
  RecordingListener listener;
  InterpreterOptions options = MakeOptions(listener);
  options.max_steps = 1;
  EXPECT_THAT(Run(kNestedCallMlir, std::move(options)),
              StatusIs(absl::StatusCode::kResourceExhausted,
                       HasSubstr("maximum number of steps exceeded")));
  EXPECT_THAT(listener.events(), ElementsAre("enter:main", "op:func.call",
                                             "enter:callee", "leave", "leave"));
  EXPECT_THAT(listener.leave_results(), ElementsAre(IsEmpty(), IsEmpty()));
}

TEST_F(RegionListenerTest, MaxStepsExactBudgetSucceeds) {
  // kAddMlir contains exactly 2 ops (arith.addi and func.return).
  RecordingListener listener;
  InterpreterOptions options = MakeOptions(listener);
  options.max_steps = 2;
  EXPECT_THAT(Run(kAddMlir, std::move(options)),
              IsOkAndHolds(ElementsAre(Eq(InterpreterValue{int32_t{7}}))));
  EXPECT_THAT(listener.events(), ElementsAre("enter:main", "op:arith.addi",
                                             "op:func.return", "leave"));
}

class NonPositiveMaxStepsTest : public RegionListenerTest,
                                public testing::WithParamInterface<int64_t> {};

TEST_P(NonPositiveMaxStepsTest, ExecutesZeroOpsAndCallsLeaveRegion) {
  RecordingListener listener;
  InterpreterOptions options = MakeOptions(listener);
  options.max_steps = GetParam();
  EXPECT_THAT(Run(kAddMlir, std::move(options)),
              StatusIs(absl::StatusCode::kResourceExhausted,
                       HasSubstr("maximum number of steps exceeded")));
  EXPECT_THAT(listener.events(), ElementsAre("enter:main", "leave"));
  EXPECT_THAT(listener.leave_results(), ElementsAre(IsEmpty()));
}

INSTANTIATE_TEST_SUITE_P(ZeroAndNegative, NonPositiveMaxStepsTest,
                         testing::Values(0, -1),
                         [](const testing::TestParamInfo<int64_t>& info) {
                           return info.param == 0 ? "Zero" : "Negative";
                         });

TEST_F(RegionListenerTest, AddFailurePreservesFirstStatusAndInvokesHandler) {
  std::vector<std::string> messages;
  InterpreterOptions options;
  options.error_handler = [&](llvm::StringRef message) {
    messages.push_back(message.str());
  };
  options.op_lookup = [](llvm::StringRef) -> InterpreterFunction {
    return [](MutableArrayRef<InterpreterValue>, mlir::Operation*,
              InterpreterState& state) -> SmallVector<InterpreterValue> {
      state.AddFailure(absl::OutOfRangeError("first failure"));
      state.AddFailure(absl::InternalError("second failure"));
      state.AddFailure("third untyped failure");
      return {};
    };
  };

  EXPECT_THAT(Run(kAddMlir, std::move(options)),
              StatusIs(absl::StatusCode::kOutOfRange, "first failure"));
  EXPECT_THAT(messages, ElementsAre("first failure", "second failure",
                                    "third untyped failure"));
}

TEST_F(RegionListenerTest, FailureInEnterRegionSkipsOpsAndCallsLeaveRegion) {
  OwningOpRef<ModuleOp> module =
      parseSourceString<ModuleOp>(kAddMlir, &context_);
  ASSERT_TRUE(module);
  auto entry = module->lookupSymbol<func::FuncOp>("main");
  SymbolTable symbols(*module);

  RecordingListener listener;
  InterpreterState state(symbols, MakeOptions(listener));
  listener.set_fail_on_enter_state(&state);

  SmallVector<InterpreterValue> results =
      Interpret(state, entry.getBody(),
                {InterpreterValue{int32_t{3}}, InterpreterValue{int32_t{4}}});
  EXPECT_TRUE(state.HasFailure());
  EXPECT_THAT(state.GetFailure(),
              StatusIs(absl::StatusCode::kUnknown, "enter region failed"));
  EXPECT_THAT(results, IsEmpty());
  EXPECT_THAT(listener.events(), ElementsAre("enter:main", "leave"));
  EXPECT_THAT(listener.leave_results(), ElementsAre(IsEmpty()));
}

}  // namespace
}  // namespace interpreter
}  // namespace mlir
