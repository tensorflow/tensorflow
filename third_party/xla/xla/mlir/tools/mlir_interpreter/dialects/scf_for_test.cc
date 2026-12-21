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
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"
#include "xla/mlir/tools/mlir_interpreter/dialects/arith.h"
#include "xla/mlir/tools/mlir_interpreter/dialects/scf.h"
#include "xla/mlir/tools/mlir_interpreter/dialects/util.h"
#include "xla/mlir/tools/mlir_interpreter/framework/interpreter.h"
#include "xla/mlir/tools/mlir_interpreter/framework/interpreter_value.h"
#include "xla/mlir/tools/mlir_interpreter/framework/registration.h"

namespace mlir {
namespace interpreter {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::HasSubstr;

class LoopBodyEnterCounter : public InterpreterListener {
 public:
  void EnterRegion(llvm::ArrayRef<InterpreterValue>, Region& region) override {
    if (isa<scf::ForOp>(region.getParentOp())) {
      ++loop_body_entries_;
    }
  }

  int64_t loop_body_entries() const { return loop_body_entries_; }

 private:
  int64_t loop_body_entries_ = 0;
};

class ScfForTest : public testing::Test {
 protected:
  ScfForTest() : context_(MLIRContext::Threading::DISABLED) {
    context_
        .loadDialect<arith::ArithDialect, func::FuncDialect, scf::SCFDialect>();
    registry_.Register("func.return", NoOpTerminator);
    RegisterArithOps(registry_);
    RegisterScfOps(registry_);
  }

  absl::StatusOr<llvm::SmallVector<InterpreterValue>> Run(
      llvm::StringRef mlir_source, llvm::ArrayRef<InterpreterValue> args = {},
      IndexBitWidth index_bitwidth = IndexBitWidth::k64,
      InterpreterListener* listener = nullptr) {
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
    InterpreterOptions options;
    options.index_bitwidth = index_bitwidth;
    options.listener = listener;
    options.error_handler = [](llvm::StringRef) {};
    options.op_lookup = [this](llvm::StringRef name) {
      return registry_.GetFunction(name);
    };
    return RunInterpreter(symbols, entry, args, std::move(options));
  }

  MLIRContext context_;
  OpRegistry registry_;
};

std::string EmptyForMlir(absl::string_view type, bool is_unsigned = false) {
  return absl::Substitute(
      R"mlir(
        func.func @main(%lb: $0, %ub: $0, %step: $0) {
          scf.for $1%i = %lb to %ub step %step : $0 {}
          func.return
        }
      )mlir",
      type, is_unsigned ? "unsigned " : "");
}

TEST_F(ScfForTest, RejectsNonPositiveStepEvenOnZeroTrips) {
  const std::string signed_mlir = EmptyForMlir("i32");
  const std::string unsigned_mlir = EmptyForMlir("i32", /*is_unsigned=*/true);

  // Zero step with lb < ub and lb >= ub.
  EXPECT_THAT(Run(signed_mlir,
                  {InterpreterValue{int32_t{0}}, InterpreterValue{int32_t{4}},
                   InterpreterValue{int32_t{0}}}),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("strictly positive")));
  EXPECT_THAT(Run(signed_mlir,
                  {InterpreterValue{int32_t{4}}, InterpreterValue{int32_t{0}},
                   InterpreterValue{int32_t{0}}}),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("strictly positive")));

  // Negative signed step with lb < ub and lb >= ub.
  EXPECT_THAT(Run(signed_mlir,
                  {InterpreterValue{int32_t{0}}, InterpreterValue{int32_t{4}},
                   InterpreterValue{int32_t{-1}}}),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("strictly positive")));
  EXPECT_THAT(Run(signed_mlir,
                  {InterpreterValue{int32_t{4}}, InterpreterValue{int32_t{4}},
                   InterpreterValue{int32_t{-1}}}),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("strictly positive")));

  // Zero unsigned step with lb >= ub.
  EXPECT_THAT(Run(unsigned_mlir,
                  {InterpreterValue{int32_t{4}}, InterpreterValue{int32_t{2}},
                   InterpreterValue{int32_t{0}}}),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("strictly positive")));
}

TEST_F(ScfForTest, RejectsSignedI1Loop) {
  // Signed 1-bit values are {-1, 0}, so no signed i1 step is strictly positive.
  const std::string mlir = EmptyForMlir("i1");

  EXPECT_THAT(Run(mlir, {InterpreterValue{false}, InterpreterValue{true},
                         InterpreterValue{true}}),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("strictly positive")));
  EXPECT_THAT(Run(mlir, {InterpreterValue{true}, InterpreterValue{false},
                         InterpreterValue{false}}),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("strictly positive")));
}

struct OverflowCase {
  std::string name;
  absl::string_view type;
  bool is_unsigned;
  InterpreterValue lb;
  InterpreterValue ub;
  InterpreterValue step;
  IndexBitWidth index_bitwidth = IndexBitWidth::k64;
};

class ScfForOverflowTest : public ScfForTest,
                           public testing::WithParamInterface<OverflowCase> {};

TEST_P(ScfForOverflowTest, FailsUpfrontWithoutExecutingBody) {
  const OverflowCase& c = GetParam();
  LoopBodyEnterCounter counter;
  EXPECT_THAT(
      Run(EmptyForMlir(c.type, c.is_unsigned), {c.lb, c.ub, c.step},
          c.index_bitwidth, &counter),
      StatusIs(absl::StatusCode::kFailedPrecondition, HasSubstr("overflows")));
  EXPECT_EQ(counter.loop_body_entries(), 0);
}

INSTANTIATE_TEST_SUITE_P(
    ScfForOverflowTests, ScfForOverflowTest,
    testing::Values(
        // -128 + 128 * 2 = 128 > 127 overflows signed i8.
        OverflowCase{
            .name = "SignedI8FullRange",
            .type = "i8",
            .is_unsigned = false,
            .lb = InterpreterValue{int8_t{-128}},
            .ub = InterpreterValue{int8_t{127}},
            .step = InterpreterValue{int8_t{2}},
        },
        // 124 + 4 = 128 > 127 overflows signed i8 even with ub < max_val.
        OverflowCase{
            .name = "SignedI8UbBelowMax",
            .type = "i8",
            .is_unsigned = false,
            .lb = InterpreterValue{int8_t{124}},
            .ub = InterpreterValue{int8_t{126}},
            .step = InterpreterValue{int8_t{4}},
        },
        // Unsigned 254 + 2 = 256 overflows u8.
        OverflowCase{
            .name = "UnsignedI8",
            .type = "i8",
            .is_unsigned = true,
            .lb = InterpreterValue{static_cast<int8_t>(254)},
            .ub = InterpreterValue{static_cast<int8_t>(255)},
            .step = InterpreterValue{int8_t{2}},
        },
        // Unsigned 126 + 65 * 2 = 256 overflows u8; crosses the sign bit so
        // signed lb < ub is false while unsigned lb < ub is true.
        OverflowCase{
            .name = "UnsignedI8CrossingSignBit",
            .type = "i8",
            .is_unsigned = true,
            .lb = InterpreterValue{int8_t{126}},
            .ub = InterpreterValue{static_cast<int8_t>(255)},
            .step = InterpreterValue{int8_t{2}},
        },
        // Unsigned 60 + 200 = 260 overflows u8 with a sign-bit-set step.
        OverflowCase{
            .name = "UnsignedI8SignBitStep",
            .type = "i8",
            .is_unsigned = true,
            .lb = InterpreterValue{int8_t{60}},
            .ub = InterpreterValue{int8_t{100}},
            .step = InterpreterValue{static_cast<int8_t>(200)},
        },
        // Signed (INT64_MAX - 1) + 2 overflows i64.
        OverflowCase{
            .name = "SignedI64",
            .type = "i64",
            .is_unsigned = false,
            .lb = InterpreterValue{std::numeric_limits<int64_t>::max() - 1},
            .ub = InterpreterValue{std::numeric_limits<int64_t>::max()},
            .step = InterpreterValue{int64_t{2}},
        },
        // Unsigned (UINT64_MAX - 1) + 2 overflows u64.
        OverflowCase{
            .name = "UnsignedI64",
            .type = "i64",
            .is_unsigned = true,
            .lb = InterpreterValue{
                static_cast<int64_t>(std::numeric_limits<uint64_t>::max() - 1)},
            .ub = InterpreterValue{
                static_cast<int64_t>(std::numeric_limits<uint64_t>::max())},
            .step = InterpreterValue{int64_t{2}},
        },
        // 32-bit index (INT32_MAX - 1) + 2 overflows 32-bit signed index.
        OverflowCase{
            .name = "Index32Bit",
            .type = "index",
            .is_unsigned = false,
            .lb = InterpreterValue{std::numeric_limits<int32_t>::max() - 1},
            .ub = InterpreterValue{std::numeric_limits<int32_t>::max()},
            .step = InterpreterValue{int32_t{2}},
            .index_bitwidth = IndexBitWidth::k32,
        },
        // 64-bit index (INT64_MAX - 1) + 2 overflows 64-bit signed index.
        OverflowCase{
            .name = "Index64Bit",
            .type = "index",
            .is_unsigned = false,
            .lb = InterpreterValue{std::numeric_limits<int64_t>::max() - 1},
            .ub = InterpreterValue{std::numeric_limits<int64_t>::max()},
            .step = InterpreterValue{int64_t{2}},
            .index_bitwidth = IndexBitWidth::k64,
        }),
    [](const testing::TestParamInfo<OverflowCase>& info) {
      return info.param.name;
    });

TEST_F(ScfForTest, RejectsUnsupportedInductionVariableWidths) {
  EXPECT_THAT(Run(EmptyForMlir("i4"),
                  {InterpreterValue{}, InterpreterValue{}, InterpreterValue{}}),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("unsupported scf.for induction variable")));
  EXPECT_THAT(Run(EmptyForMlir("i128"),
                  {InterpreterValue{}, InterpreterValue{}, InterpreterValue{}}),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("unsupported scf.for induction variable")));
}

TEST_F(ScfForTest, Steps32BitIndexSignedAndUnsignedAtBoundaries) {
  constexpr llvm::StringRef kSignedIndexMlir = R"mlir(
    func.func @main(%lb: index, %ub: index, %step: index) -> (index, i64) {
      %c0_idx = arith.constant 0 : index
      %c1_idx = arith.constant 1 : index
      %c0_i64 = arith.constant 0 : i64
      %count, %sum = scf.for %i = %lb to %ub step %step
          iter_args(%n = %c0_idx, %acc = %c0_i64) -> (index, i64) {
        %next_n = arith.addi %n, %c1_idx : index
        %i64 = arith.index_cast %i : index to i64
        %next_acc = arith.addi %acc, %i64 : i64
        scf.yield %next_n, %next_acc : index, i64
      }
      func.return %count, %sum : index, i64
    }
  )mlir";
  constexpr llvm::StringRef kUnsignedIndexMlir = R"mlir(
    func.func @main(%lb: index, %ub: index, %step: index) -> (index, i64) {
      %c0_idx = arith.constant 0 : index
      %c1_idx = arith.constant 1 : index
      %c0_i64 = arith.constant 0 : i64
      %count, %sum = scf.for unsigned %i = %lb to %ub step %step
          iter_args(%n = %c0_idx, %acc = %c0_i64) -> (index, i64) {
        %next_n = arith.addi %n, %c1_idx : index
        %i32 = arith.index_cast %i : index to i32
        %i64 = arith.extui %i32 : i32 to i64
        %next_acc = arith.addi %acc, %i64 : i64
        scf.yield %next_n, %next_acc : index, i64
      }
      func.return %count, %sum : index, i64
    }
  )mlir";

  // Signed 32-bit index [INT32_MAX - 2, INT32_MAX): 2147483645 + 2147483646.
  constexpr int32_t kMax = std::numeric_limits<int32_t>::max();
  EXPECT_THAT(
      Run(kSignedIndexMlir,
          {InterpreterValue{kMax - 2}, InterpreterValue{kMax},
           InterpreterValue{int32_t{1}}},
          IndexBitWidth::k32),
      IsOkAndHolds(ElementsAre(Eq(InterpreterValue{int32_t{2}}),
                               Eq(InterpreterValue{int64_t{4294967291}}))));

  // Unsigned 32-bit index crossing INT32_MAX: [0x7ffffffe, 0x80000002) ->
  // 2147483646 + 2147483647 + 2147483648 + 2147483649 = 8589934590.
  constexpr int32_t kLbUnsigned = static_cast<int32_t>(0x7ffffffeU);
  constexpr int32_t kUbUnsigned = static_cast<int32_t>(0x80000002U);
  EXPECT_THAT(
      Run(kUnsignedIndexMlir,
          {InterpreterValue{kLbUnsigned}, InterpreterValue{kUbUnsigned},
           InterpreterValue{int32_t{1}}},
          IndexBitWidth::k32),
      IsOkAndHolds(ElementsAre(Eq(InterpreterValue{int32_t{4}}),
                               Eq(InterpreterValue{int64_t{8589934590}}))));
}

TEST_F(ScfForTest, StepsI8SignedAndUnsignedAtOverflowBoundaries) {
  constexpr llvm::StringRef kSignedI8Mlir = R"mlir(
    func.func @main(%lb: i8, %ub: i8, %step: i8) -> (i32, i32) {
      %c0 = arith.constant 0 : i32
      %c1 = arith.constant 1 : i32
      %count, %sum = scf.for %i = %lb to %ub step %step
          iter_args(%n = %c0, %acc = %c0) -> (i32, i32) : i8 {
        %next_n = arith.addi %n, %c1 : i32
        %i_i32 = arith.extsi %i : i8 to i32
        %next_acc = arith.addi %acc, %i_i32 : i32
        scf.yield %next_n, %next_acc : i32, i32
      }
      func.return %count, %sum : i32, i32
    }
  )mlir";
  constexpr llvm::StringRef kUnsignedI8Mlir = R"mlir(
    func.func @main(%lb: i8, %ub: i8, %step: i8) -> (i32, i32) {
      %c0 = arith.constant 0 : i32
      %c1 = arith.constant 1 : i32
      %count, %sum = scf.for unsigned %i = %lb to %ub step %step
          iter_args(%n = %c0, %acc = %c0) -> (i32, i32) : i8 {
        %next_n = arith.addi %n, %c1 : i32
        %i_i32 = arith.extui %i : i8 to i32
        %next_acc = arith.addi %acc, %i_i32 : i32
        scf.yield %next_n, %next_acc : i32, i32
      }
      func.return %count, %sum : i32, i32
    }
  )mlir";

  // Exit value 125 + 2 = 127 equals signed i8 max without overflowing.
  EXPECT_THAT(Run(kSignedI8Mlir,
                  {InterpreterValue{int8_t{125}}, InterpreterValue{int8_t{127}},
                   InterpreterValue{int8_t{2}}}),
              IsOkAndHolds(ElementsAre(Eq(InterpreterValue{int32_t{1}}),
                                       Eq(InterpreterValue{int32_t{125}}))));

  // Wide signed range [-128, 127) step 3: 85 iterations, exit 127, sum -170.
  EXPECT_THAT(Run(kSignedI8Mlir,
                  {InterpreterValue{int8_t{-128}},
                   InterpreterValue{int8_t{127}}, InterpreterValue{int8_t{3}}}),
              IsOkAndHolds(ElementsAre(Eq(InterpreterValue{int32_t{85}}),
                                       Eq(InterpreterValue{int32_t{-170}}))));

  // Unsigned [251, 255) step 2: IVs 251, 253 (exit 255 == u8 max), sum 504.
  EXPECT_THAT(Run(kUnsignedI8Mlir, {InterpreterValue{static_cast<int8_t>(251)},
                                    InterpreterValue{static_cast<int8_t>(255)},
                                    InterpreterValue{int8_t{2}}}),
              IsOkAndHolds(ElementsAre(Eq(InterpreterValue{int32_t{2}}),
                                       Eq(InterpreterValue{int32_t{504}}))));

  // Unsigned [10, 50) step 200 (sign-bit set, int8_t{-56}): exit 210 <= 255.
  EXPECT_THAT(Run(kUnsignedI8Mlir,
                  {InterpreterValue{int8_t{10}}, InterpreterValue{int8_t{50}},
                   InterpreterValue{static_cast<int8_t>(200)}}),
              IsOkAndHolds(ElementsAre(Eq(InterpreterValue{int32_t{1}}),
                                       Eq(InterpreterValue{int32_t{10}}))));

  // Unsigned [255, 1) step 1 is zero-trip (signed -1 < 1, unsigned 255 >= 1).
  EXPECT_THAT(Run(kUnsignedI8Mlir,
                  {InterpreterValue{static_cast<int8_t>(255)},
                   InterpreterValue{int8_t{1}}, InterpreterValue{int8_t{1}}}),
              IsOkAndHolds(ElementsAre(Eq(InterpreterValue{int32_t{0}}),
                                       Eq(InterpreterValue{int32_t{0}}))));
}

TEST_F(ScfForTest, StepsSignedI64AtOverflowBoundary) {
  constexpr llvm::StringRef kSignedI64Mlir = R"mlir(
    func.func @main(%lb: i64, %ub: i64, %step: i64, %base: i64) -> (i64, i64) {
      %c0 = arith.constant 0 : i64
      %c1 = arith.constant 1 : i64
      %count, %sum = scf.for %i = %lb to %ub step %step
          iter_args(%n = %c0, %acc = %c0) -> (i64, i64) : i64 {
        %next_n = arith.addi %n, %c1 : i64
        %offset = arith.subi %i, %base : i64
        %next_acc = arith.addi %acc, %offset : i64
        scf.yield %next_n, %next_acc : i64, i64
      }
      func.return %count, %sum : i64, i64
    }
  )mlir";

  // Signed [INT64_MAX - 4, INT64_MAX) step 2: IVs are max-4 and max-2 (exit
  // equals INT64_MAX without overflowing). Relative to max-10, offsets sum to
  // 6 + 8 = 14.
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
  EXPECT_THAT(Run(kSignedI64Mlir,
                  {InterpreterValue{kMax - 4}, InterpreterValue{kMax},
                   InterpreterValue{int64_t{2}}, InterpreterValue{kMax - 10}}),
              IsOkAndHolds(ElementsAre(Eq(InterpreterValue{int64_t{2}}),
                                       Eq(InterpreterValue{int64_t{14}}))));
}

TEST_F(ScfForTest, BodyFailurePropagatesStatusAndStopsEarly) {
  constexpr llvm::StringRef kFailMidLoopMlir = R"mlir(
    func.func private @unregistered()
    func.func @main() {
      %c0 = arith.constant 0 : i32
      %c3 = arith.constant 3 : i32
      %c1000 = arith.constant 1000 : i32
      %c1 = arith.constant 1 : i32
      scf.for %i = %c0 to %c1000 step %c1 : i32 {
        %fail = arith.cmpi eq, %i, %c3 : i32
        scf.if %fail {
          func.call @unregistered() : () -> ()
        }
      }
      func.return
    }
  )mlir";

  LoopBodyEnterCounter counter;
  EXPECT_THAT(Run(kFailMidLoopMlir, {}, IndexBitWidth::k64, &counter),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("unsupported op: func.call")));
  // Executes iterations 0, 1, 2, 3 and stops immediately on failure.
  EXPECT_EQ(counter.loop_body_entries(), 4);
}

}  // namespace
}  // namespace interpreter
}  // namespace mlir
