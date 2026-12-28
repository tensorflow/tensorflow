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

#include <complex>
#include <cstdint>
#include <memory>  // IWYU pragma: keep
#include <numeric>
#include <optional>
#include <utility>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/IR/ArithAttributes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"  // IWYU pragma: keep
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/WalkResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/codegen/xtile/codegen/emitter_helpers.h"
#include "xla/codegen/xtile/ir/transforms/passes.h"  // IWYU pragma: keep
#include "xla/codegen/xtile/ir/xtile_ops.h"
#include "xla/hlo/analysis/interval.h"

namespace xla::xtile {

#define GEN_PASS_DEF_LOWERCONCATENATEPASS
#include "xla/codegen/xtile/ir/transforms/passes.h.inc"

namespace {

using ::mlir::ImplicitLocOpBuilder;
using ::mlir::PatternRewriter;
using ::mlir::Region;
using ::mlir::Value;

bool HasNestedConcatenate(ConcatenateOp concatenate) {
  return llvm::any_of(concatenate.getBranches(), [](Region& branch) {
    return branch
        .walk([](ConcatenateOp) { return mlir::WalkResult::interrupt(); })
        .wasInterrupted();
  });
}

// Moves the operations of `branch` to the insertion point of `b` and returns
// the value that the branch yields.
Value InlineBranch(PatternRewriter& rewriter, ImplicitLocOpBuilder& b,
                   Region& branch) {
  mlir::Block& source = branch.front();
  auto yield = mlir::cast<YieldOp>(source.getTerminator());
  Value yielded = yield.getResults().front();
  rewriter.eraseOp(yield);
  rewriter.inlineBlockBefore(&source, b.getInsertionBlock(),
                             b.getInsertionPoint());
  return yielded;
}

// Replaces `concatenate` with nested `scf.if` ops, one per operand boundary,
// that evaluate the branch of the operand that contains the tile offset.
// `scf.index_switch` is not an option because Triton does not support it.
mlir::LogicalResult LowerToNestedIfs(ConcatenateOp concatenate,
                                     PatternRewriter& rewriter) {
  if (HasNestedConcatenate(concatenate)) {
    return rewriter.notifyMatchFailure(concatenate,
                                       "contains a nested xtile.concatenate");
  }
  ImplicitLocOpBuilder b(concatenate.getLoc(), rewriter);
  Value offset = concatenate.getOffset();
  mlir::RankedTensorType result_type = concatenate.getResult().getType();
  llvm::ArrayRef<int64_t> operand_sizes = concatenate.getOperandSizes();
  const int64_t num_branches = operand_sizes.size();
  const int64_t concat_size =
      std::accumulate(operand_sizes.begin(), operand_sizes.end(), int64_t{0});

  // The last branch needs no guard when the offset is known to stay within the
  // concatenation.
  std::optional<Interval> offset_range = GetRange(offset);
  const bool can_exceed_upper_bound = !offset_range.has_value() ||
                                      !offset_range->IsFeasible() ||
                                      offset_range->upper >= concat_size;

  // The lowered value of `concatenate`. Every `scf.if` but the outermost one is
  // nested in the else block of the previous one and yields to it.
  Value result;
  auto yield_or_set_result = [&](Value value) {
    if (result) {
      mlir::scf::YieldOp::create(b, value);
    } else {
      result = value;
    }
  };

  int64_t limit = 0;
  for (auto [i, branch] : llvm::enumerate(concatenate.getBranches())) {
    const bool is_last = static_cast<int64_t>(i) == num_branches - 1;
    if (is_last && !can_exceed_upper_bound) {
      yield_or_set_result(InlineBranch(rewriter, b, branch));
      break;
    }
    limit += operand_sizes[i];
    Value cond =
        mlir::arith::CmpIOp::create(b, mlir::arith::CmpIPredicate::slt, offset,
                                    CreateConst(b, b.getIndexType(), limit));
    auto if_op = mlir::scf::IfOp::create(b, mlir::TypeRange(result_type), cond,
                                         /*withElseRegion=*/true);
    yield_or_set_result(if_op.getResult(0));

    b.setInsertionPointToStart(if_op.thenBlock());
    mlir::scf::YieldOp::create(b, InlineBranch(rewriter, b, branch));
    b.setInsertionPointToStart(if_op.elseBlock());
  }
  if (can_exceed_upper_bound) {
    mlir::Type element_type = result_type.getElementType();
    mlir::scf::YieldOp::create(
        b, mlir::isa<mlir::ComplexType>(element_type)
               ? CreateConst(b, element_type, std::complex<double>(0.0, 0.0),
                             result_type.getShape())
               : CreateConst(b, element_type, 0, result_type.getShape()));
  }

  rewriter.replaceOp(concatenate, result);
  return mlir::success();
}

struct LowerConcatenatePass
    : public impl::LowerConcatenatePassBase<LowerConcatenatePass> {
  void runOnOperation() override {
    mlir::RewritePatternSet patterns(&getContext());
    patterns.add(LowerToNestedIfs);
    if (mlir::failed(
            mlir::applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

}  // namespace

}  // namespace xla::xtile
