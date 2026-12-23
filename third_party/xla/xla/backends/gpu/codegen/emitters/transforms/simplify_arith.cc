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

#include "xla/codegen/emitters/transforms/simplify_arith.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"  // IWYU pragma: keep
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"  // IWYU pragma: keep
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"  // IWYU pragma: keep
#include "mlir/Support/LogicalResult.h"
#include "xla/backends/gpu/codegen/emitters/transforms/passes.h"  // IWYU pragma: keep

namespace xla::gpu {

#define GEN_PASS_DEF_SIMPLIFYARITHPASS
#include "xla/backends/gpu/codegen/emitters/transforms/passes.h.inc"

namespace {

// Rewrites trunc-ext-shuffle to shuffle-trunc-ext. This pattern works together
// with RewriteTruncBitExt in the same greedy rewrite loop to optimize pred
// reductions.
struct RewriteTruncExtShuffle
    : public mlir::OpRewritePattern<mlir::gpu::ShuffleOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      mlir::gpu::ShuffleOp op, mlir::PatternRewriter& rewriter) const override {
    auto ext = op.getOperand(0).getDefiningOp<mlir::arith::ExtUIOp>();
    if (!ext) {
      return rewriter.notifyMatchFailure(op, "no ext");
    }
    auto trunc = ext.getOperand().getDefiningOp<mlir::arith::TruncIOp>();
    if (!trunc || trunc.getOperand().getType() != ext.getType()) {
      return rewriter.notifyMatchFailure(op, "no trunc or type mismatch");
    }
    rewriter.setInsertionPointAfter(op);
    auto new_trunc = mlir::arith::TruncIOp::create(
        rewriter, op.getLoc(), trunc.getType(), op.getResult(0));
    auto new_ext = mlir::arith::ExtUIOp::create(
        rewriter, op.getLoc(), ext.getType(), new_trunc.getResult());
    rewriter.modifyOpInPlace(op,
                             [&]() { op->setOperand(0, trunc.getOperand()); });
    rewriter.replaceAllUsesExcept(op.getResult(0), new_ext, new_trunc);
    return mlir::success();
  }
};

class SimplifyArithPass
    : public impl::SimplifyArithPassBase<SimplifyArithPass> {
 public:
  using SimplifyArithPassBase::SimplifyArithPassBase;

  void runOnOperation() override {
    mlir::MLIRContext* context = &getContext();
    if (mlir::failed(emitters::SimplifyArith(
            getOperation(),
            emitters::SimplifyArithOptions{
                .explicit_nan_propagation = explicit_nan_propagation_,
            },
            [context](mlir::RewritePatternSet& patterns) {
              patterns.add<RewriteTruncExtShuffle>(context);
            }))) {
      signalPassFailure();
    }
  }
};

}  // namespace

}  // namespace xla::gpu
