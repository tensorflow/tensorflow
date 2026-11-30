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

#include <gtest/gtest.h>
#include "mlir/Dialect/Arith/IR/ArithDialect.h"
#include "mlir/Dialect/Func/IR/FuncDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/DebugStringHelper.h"
#include "xla/mlir/tools/mlir_bisect/bisect_lib.h"
#include "xla/mlir/tools/mlir_interpreter/framework/interpreter_value.h"
#include "xla/mlir/tools/mlir_replay/public/execution_trace.pb.h"
#include "xla/mlir/tools/mlir_replay/public/execution_trace_utils.h"

namespace mlir {
namespace bisect {
namespace {

TEST(GeneralRewritesTest, SkipsOpaqueHandleUnknownTracedValues) {
  DialectRegistry registry;
  registry.insert<arith::ArithDialect, func::FuncDialect>();
  MLIRContext ctx(registry);
  OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(R"mlir(
    func.func @main(%arg0: i32) -> i32 {
      %0 = arith.addi %arg0, %arg0 : i32
      return %0 : i32
    }
  )mlir",
                                                             &ctx);
  ASSERT_TRUE(module);

  SymbolTable symbols(*module);
  auto fn = symbols.lookup<func::FuncOp>("main");
  mlir::Operation* target_op = &fn.getBody().front().front();

  interpreter::ExecutionTrace trace;
  trace.set_ir(mlir::debugString(*module));
  interpreter::InstructionTrace* inst_trace =
      trace.mutable_trace()->add_instructions();
  interpreter::TracedValue unknown = interpreter::ValueToTracedValue(
      interpreter::InterpreterValue{interpreter::OpaqueHandle{42}});
  *inst_trace->add_args() = unknown;
  *inst_trace->add_args() = unknown;
  *inst_trace->add_results() = unknown;

  BisectState state;
  state.SetTrace(trace);

  const auto& strategies = detail::GetStrategies();
  auto op_it = strategies.find("ReplaceOpWithConstant");
  ASSERT_NE(op_it, strategies.end());
  detail::CandidateVector op_candidates = op_it->second(state, target_op);
  ASSERT_FALSE(op_candidates.empty());
  for (const auto& candidate : op_candidates) {
    EXPECT_FALSE(candidate());
  }

  auto operand_it = strategies.find("ReplaceOperandWithConstant");
  ASSERT_NE(operand_it, strategies.end());
  detail::CandidateVector operand_candidates =
      operand_it->second(state, target_op);
  ASSERT_FALSE(operand_candidates.empty());
  for (const auto& candidate : operand_candidates) {
    EXPECT_FALSE(candidate());
  }
}

}  // namespace
}  // namespace bisect
}  // namespace mlir
