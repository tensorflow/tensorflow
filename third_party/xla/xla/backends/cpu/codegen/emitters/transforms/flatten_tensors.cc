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
#include "mlir/Dialect/Arith/IR/Arith.h"  // IWYU pragma: keep
#include "mlir/Dialect/Func/IR/FuncOps.h"  // IWYU pragma: keep
#include "mlir/Dialect/Tensor/IR/Tensor.h"  // IWYU pragma: keep
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"  // IWYU pragma: keep
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "xla/backends/cpu/codegen/emitters/ir/xla_cpu_ops.h"
#include "xla/codegen/emitters/ir/xla_dialect.h"  // IWYU pragma: keep
#include "xla/codegen/emitters/transforms/flatten_tensors_common.h"

namespace xla::cpu {

#define GEN_PASS_DEF_FLATTENTENSORSPASS
#include "xla/backends/cpu/codegen/emitters/transforms/passes.h.inc"

namespace {

struct RewriteCpuLoad : mlir::OpRewritePattern<LoadOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      LoadOp op, mlir::PatternRewriter& rewriter) const override {
    auto tensor_type =
        mlir::dyn_cast<mlir::RankedTensorType>(op.getResult().getType());
    if (!tensor_type) {
      return rewriter.notifyMatchFailure(op, "result is not a ranked tensor");
    }
    if (!tensor_type.hasStaticShape()) {
      return rewriter.notifyMatchFailure(
          op, "cannot flatten dynamically shaped tensor");
    }
    if (tensor_type.getRank() < 2) {
      return rewriter.notifyMatchFailure(op, "the tensor is already flat");
    }
    mlir::RankedTensorType flat_type = emitters::GetFlattenedType(tensor_type);
    mlir::Location loc = op.getLoc();
    mlir::Value new_op = LoadOp::create(rewriter, loc, flat_type,
                                        op.getCallFrame(), op.getIndex());
    auto cast_to_orig_type = mlir::UnrealizedConversionCastOp::create(
        rewriter, loc, tensor_type, new_op);
    rewriter.replaceOp(op, cast_to_orig_type.getResult(0));
    return mlir::success();
  }
};

class FlattenTensorsPass
    : public impl::FlattenTensorsPassBase<FlattenTensorsPass> {
 public:
  void runOnOperation() override {
    mlir::MLIRContext* context = &getContext();
    if (mlir::failed(emitters::FlattenTensors(
            getOperation(), [context](mlir::RewritePatternSet& patterns) {
              patterns.add<RewriteCpuLoad>(context);
            }))) {
      signalPassFailure();
    }
  }
};

}  // namespace

}  // namespace xla::cpu
