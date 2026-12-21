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
#include <limits>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"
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

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::HasSubstr;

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

absl::StatusOr<SmallVector<InterpreterValue>> RunArithAndScfMain(
    llvm::StringRef mlir_source,
    IndexBitWidth index_bitwidth = IndexBitWidth::k64,
    llvm::ArrayRef<InterpreterValue> args = {},
    InterpreterListener* listener = nullptr) {
  OpRegistry registry;
  registry.Register("func.return", NoOpTerminator);
  RegisterArithOps(registry);
  RegisterScfOps(registry);

  MLIRContext context(MLIRContext::Threading::DISABLED);
  context
      .loadDialect<arith::ArithDialect, func::FuncDialect, scf::SCFDialect>();
  OwningOpRef<ModuleOp> module =
      parseSourceString<ModuleOp>(mlir_source, &context);
  if (!module) {
    return absl::InternalError("failed to parse test MLIR");
  }
  auto entry = module->lookupSymbol<func::FuncOp>("main");
  if (!entry) {
    return absl::InternalError("missing @main");
  }

  SymbolTable symbols(*module);
  InterpreterOptions options;
  options.index_bitwidth = index_bitwidth;
  options.listener = listener;
  options.op_lookup = [&registry](llvm::StringRef name) {
    return registry.GetFunction(name);
  };
  return RunInterpreter(symbols, entry, args, std::move(options));
}

TEST(DialectsRegistrationTest,
     ExecutesArithAndScfWithoutUmbrellaDialectsTarget) {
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
  EXPECT_THAT(RunArithAndScfMain(kMlir),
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

TEST(DialectsRegistrationTest, ExecutesIndexOpsWith32BitIndexWidth) {
  constexpr llvm::StringRef kMlir = R"mlir(
    func.func @main() -> index {
      %c0 = arith.constant 0 : index
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %init = arith.constant 2147483647 : index
      %sum = scf.for %i = %c0 to %c2 step %c1 iter_args(%acc = %init) -> (index) {
        %next = arith.addi %acc, %i : index
        scf.yield %next : index
      }
      func.return %sum : index
    }
  )mlir";
  // 2147483647 + 0 + 1 wraps to INT32_MIN (-2147483648) under 32-bit index.
  EXPECT_THAT(RunArithAndScfMain(kMlir, IndexBitWidth::k32),
              IsOkAndHolds(ElementsAre(
                  Eq(InterpreterValue{std::numeric_limits<int32_t>::min()}))));
}

TEST(DialectsRegistrationTest, ScfForallRejectsNarrowedNonPositiveStep) {
  constexpr llvm::StringRef kMlir = R"mlir(
    func.func @main() {
      // Static step 4294967295 narrows to -1 under 32-bit index.
      scf.forall (%i) = (0) to (2) step (4294967295) {
      }
      func.return
    }
  )mlir";
  EXPECT_THAT(RunArithAndScfMain(kMlir, IndexBitWidth::k32),
              StatusIs(absl::StatusCode::kUnknown, HasSubstr("invalid step")));
}

class ForallIvRecorder : public InterpreterListener {
 public:
  void EnterRegion(llvm::ArrayRef<InterpreterValue> args,
                   Region& region) override {
    if (isa<scf::ForallOp>(region.getParentOp())) {
      ivs_.push_back(args[0].AsInt());
    }
  }

  const std::vector<int64_t>& ivs() const { return ivs_; }

 private:
  std::vector<int64_t> ivs_;
};

TEST(DialectsRegistrationTest,
     ScfForallHandlesLarge64BitBoundsWithoutOverflow) {
  constexpr llvm::StringRef kMlir = R"mlir(
    func.func @main(%lb: index, %ub: index, %step: index) {
      scf.forall (%i) = (%lb) to (%ub) step (%step) {
      }
      func.return
    }
  )mlir";
  constexpr int64_t kMin = std::numeric_limits<int64_t>::min();
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();

  // lb = 0, ub = INT64_MAX, step = INT64_MAX: 1 trip at IV 0.
  ForallIvRecorder single_trip;
  EXPECT_THAT(
      RunArithAndScfMain(kMlir, IndexBitWidth::k64,
                         {InterpreterValue{int64_t{0}}, InterpreterValue{kMax},
                          InterpreterValue{kMax}},
                         &single_trip),
      IsOk());
  EXPECT_THAT(single_trip.ivs(), ElementsAre(0));

  // lb = INT64_MIN, ub = INT64_MAX, step = INT64_MAX: 3 trips without UB in
  // either trip-count computation or `i * step + lb`.
  ForallIvRecorder three_trips;
  EXPECT_THAT(
      RunArithAndScfMain(kMlir, IndexBitWidth::k64,
                         {InterpreterValue{kMin}, InterpreterValue{kMax},
                          InterpreterValue{kMax}},
                         &three_trips),
      IsOk());
  EXPECT_THAT(three_trips.ivs(), ElementsAre(kMin, -1, kMax - 1));

  // lb = INT64_MIN, ub = 0, step = 1: trip count 2^63 overflows int64_t.
  EXPECT_THAT(
      RunArithAndScfMain(kMlir, IndexBitWidth::k64,
                         {InterpreterValue{kMin}, InterpreterValue{int64_t{0}},
                          InterpreterValue{int64_t{1}}}),
      StatusIs(absl::StatusCode::kUnknown, HasSubstr("overflows")));
}

}  // namespace
}  // namespace interpreter
}  // namespace mlir
