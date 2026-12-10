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
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "mlir/Parser/Parser.h"
#include "xla/codegen/emitters/ir/xla_dialect.h"
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/codegen/xtile/codegen/emitter_helpers.h"
#include "xla/codegen/xtile/ir/xtile_dialect.h"
#include "xla/codegen/xtile/ir/xtile_ops.h"
#include "xla/hlo/analysis/indexing_map.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla::xtile {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAreArray;
using ::testing::HasSubstr;

enum InputValue { kAbsent, kIndex, kEpoch };

Shape Dim0OuterShape(absl::Span<const int64_t> dims) {
  return ShapeUtil::MakeShape(F32, dims);
}
Shape Dim0InnerShape(absl::Span<const int64_t> dims) {
  return ShapeUtil::MakeShapeWithDenseLayout(F32, dims, {0, 1, 2});
}
Shape PackedS4Shape(absl::Span<const int64_t> dims) {
  Shape s = ShapeUtil::MakeShape(S4, dims);
  s.mutable_layout()->set_element_size_in_bits(4);
  return s;
}

// Example: Dim0OuterTwoCopies on f32[3,5,7] checks {2, 1} -> offset 70.
//  - Builds one EntryFuncOp with index_ and epoch_ SSA values.
//  - InputValue picks nullopt/null (kAbsent), index_, or epoch_.
class PeerScratchOffsetTestBase : public ::testing::Test {
 protected:
  void SetUp() override {
    ctx_.loadDialect<mlir::arith::ArithDialect, xla::XlaDialect,
                     xtile::XTileDialect>();
    RegisterSymbolicExprStorage(&ctx_);
    mod_ = mlir::parseSourceString<mlir::ModuleOp>(
        "xtile.entry_func @f(%sig: memref<2xi64>, %r: index, %pid: index) "
        "attributes {has_rank, has_signal_buffer} { xtile.return }",
        &ctx_);
    ASSERT_TRUE(mod_);
    auto fn = *mod_->getOps<xtile::EntryFuncOp>().begin();
    b_.emplace(fn.getLoc(), &fn.front(), fn.front().begin());
    index_ = fn.getRank();
    mlir::Value c2 = mlir::arith::ConstantIndexOp::create(*b_, 2);
    epoch_ = mlir::arith::AddIOp::create(
        *b_, fn.getArgument(fn.getNumArguments() - 1), c2);
  }

  mlir::Value Get(InputValue in) const {
    return in == kIndex ? index_ : (in == kEpoch ? epoch_ : mlir::Value{});
  }

  std::vector<mlir::Value> GetAll(absl::Span<const InputValue> inputs) const {
    std::vector<mlir::Value> out;
    for (InputValue in : inputs) {
      out.push_back(Get(in));
    }
    return out;
  }

  absl::StatusOr<mlir::Value> Compute(const Shape& shape, InputValue index,
                                      InputValue epoch) {
    std::optional<mlir::Value> epoch_opt =
        epoch == kAbsent ? std::nullopt : std::optional(Get(epoch));
    return ComputePeerScratchOffset(*b_, {shape, Get(index), epoch_opt, 256});
  }

  int64_t Eval(mlir::Value offset, llvm::ArrayRef<int64_t> values) {
    llvm::SmallVector<SymbolicExpr> dims;
    for (int64_t v : values) {
      dims.push_back(CreateSymbolicConstant(v, &ctx_));
    }
    return offset.getDefiningOp<xla::ApplyIndexingOp>()
        .getIndexingMap()
        .Evaluate(dims, {})[0];
  }

 private:
  mlir::MLIRContext ctx_;
  mlir::OwningOpRef<mlir::ModuleOp> mod_;
  std::optional<mlir::ImplicitLocOpBuilder> b_;
  mlir::Value index_, epoch_;
};

struct OffsetCase {
  std::string name;
  Shape shape;
  InputValue index, epoch;
  std::vector<InputValue> operands;
  std::vector<std::pair<std::vector<int64_t>, int64_t>> points;
};

struct ErrorCase {
  std::string name;
  Shape shape;
  InputValue index, epoch;
  std::string error;
};

class PeerScratchOffsetTest : public PeerScratchOffsetTestBase,
                              public ::testing::WithParamInterface<OffsetCase> {
};
class PeerScratchOffsetErrorTest
    : public PeerScratchOffsetTestBase,
      public ::testing::WithParamInterface<ErrorCase> {};

TEST_P(PeerScratchOffsetTest, ComputesPeerScratchOffset) {
  const OffsetCase& c = GetParam();
  ASSERT_OK_AND_ASSIGN(mlir::Value offset, Compute(c.shape, c.index, c.epoch));
  if (c.operands.empty()) {
    EXPECT_FALSE(offset);
    return;
  }
  auto apply = offset.getDefiningOp<xla::ApplyIndexingOp>();
  ASSERT_TRUE(apply);
  EXPECT_THAT(llvm::to_vector(apply.getOperands()),
              ElementsAreArray(GetAll(c.operands)));
  for (const auto& [inputs, want] : c.points) {
    EXPECT_EQ(Eval(offset, inputs), want);
  }
}

TEST_P(PeerScratchOffsetErrorTest, RejectsInvalidInput) {
  const ErrorCase& c = GetParam();
  EXPECT_THAT(Compute(c.shape, c.index, c.epoch),
              StatusIs(absl::StatusCode::kInternal, HasSubstr(c.error)));
}

// 3*5*7 = 105 floats (35/block); 420B rounded to 256B = 128 floats/copy.
INSTANTIATE_TEST_SUITE_P(PeerScratchOffset, PeerScratchOffsetTest,
                         ::testing::Values(OffsetCase{"Dim0OuterTwoCopies",
                                                      Dim0OuterShape({3, 5, 7}),
                                                      kIndex,
                                                      kEpoch,
                                                      {kIndex, kEpoch},
                                                      {{{2, 1}, 70},
                                                       {{2, 2}, 198},
                                                       {{0, 3}, 0},
                                                       {{1, 2}, 163}}},
                                           OffsetCase{"Dim0InnerTwoCopies",
                                                      Dim0InnerShape({3, 5, 7}),
                                                      kAbsent,
                                                      kEpoch,
                                                      {kEpoch},
                                                      {{{2}, 128}}},
                                           OffsetCase{"Dim0OuterOneCopy",
                                                      Dim0OuterShape({3, 5, 7}),
                                                      kIndex,
                                                      kAbsent,
                                                      {kIndex},
                                                      {{{2}, 70}}},
                                           OffsetCase{"Dim0InnerOneCopyIsNull",
                                                      Dim0InnerShape({3, 5, 7}),
                                                      kAbsent,
                                                      kAbsent,
                                                      {},
                                                      {}},
                                           OffsetCase{"OneGpuOneCopyIsNull",
                                                      Dim0OuterShape({1, 5, 7}),
                                                      kIndex,
                                                      kAbsent,
                                                      {},
                                                      {}}),
                         [](const auto& info) { return info.param.name; });

INSTANTIATE_TEST_SUITE_P(
    PeerScratchOffsetErrors, PeerScratchOffsetErrorTest,
    ::testing::Values(ErrorCase{"PackedS4", PackedS4Shape({2, 8}), kIndex,
                                kAbsent, "Sub-byte"},
                      ErrorCase{"Dim0OuterNoIndex", Dim0OuterShape({3, 5, 7}),
                                kAbsent, kAbsent, "block_index"}),
    [](const auto& info) { return info.param.name; });

}  // namespace
}  // namespace xla::xtile
