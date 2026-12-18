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
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"  // IWYU pragma: keep
#include "mlir/Dialect/Func/IR/FuncOps.h"  // IWYU pragma: keep
#include "mlir/Dialect/Tensor/IR/Tensor.h"  // IWYU pragma: keep
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"  // IWYU pragma: keep
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "xla/backends/gpu/codegen/emitters/ir/xla_gpu_ops.h"
#include "xla/codegen/emitters/ir/xla_dialect.h"  // IWYU pragma: keep
#include "xla/codegen/emitters/transforms/flatten_tensors_common.h"

namespace xla::gpu {

#define GEN_PASS_DEF_FLATTENTENSORSPASS
#include "xla/backends/gpu/codegen/emitters/transforms/passes.h.inc"

namespace {

struct RewriteAllocateShared : mlir::OpRewritePattern<AllocateSharedOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      AllocateSharedOp op, mlir::PatternRewriter& rewriter) const override {
    mlir::RankedTensorType tensor_type = op.getResult().getType();
    if (tensor_type.getRank() < 2) {
      return rewriter.notifyMatchFailure(op, "the tensor is already flat");
    }
    mlir::RankedTensorType flat_type = emitters::GetFlattenedType(tensor_type);
    mlir::Location loc = op.getLoc();
    mlir::Value new_op = AllocateSharedOp::create(rewriter, loc, flat_type);
    auto cast_to_orig_type = mlir::UnrealizedConversionCastOp::create(
        rewriter, loc, tensor_type, new_op);
    rewriter.replaceOp(op, cast_to_orig_type.getResult(0));
    return mlir::success();
  }
};

struct RewriteSyncThreads : mlir::OpRewritePattern<SyncThreadsOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      SyncThreadsOp op, mlir::PatternRewriter& rewriter) const override {
    auto should_flatten = [](mlir::RankedTensorType tensor_type) {
      return tensor_type.hasStaticShape() && tensor_type.getRank() >= 2;
    };
    if (llvm::none_of(op.getResultTypes(), [&](mlir::Type type) {
          return should_flatten(mlir::cast<mlir::RankedTensorType>(type));
        })) {
      return rewriter.notifyMatchFailure(op, "nothing to flatten");
    }

    mlir::Location loc = op.getLoc();
    mlir::SmallVector<mlir::Value> new_operands;
    new_operands.reserve(op.getNumOperands());
    llvm::SmallBitVector results_to_update(op.getNumResults(), false);
    for (mlir::OpOperand& operand : op->getOpOperands()) {
      auto tensor_type =
          mlir::cast<mlir::RankedTensorType>(operand.get().getType());
      if (!should_flatten(tensor_type)) {
        new_operands.push_back(operand.get());
        continue;
      }
      results_to_update.set(operand.getOperandNumber());
      new_operands.push_back(mlir::UnrealizedConversionCastOp::create(
                                 rewriter, loc,
                                 emitters::GetFlattenedType(tensor_type),
                                 operand.get())
                                 .getResult(0));
    }
    auto new_op =
        SyncThreadsOp::create(rewriter, loc, mlir::TypeRange(new_operands),
                              new_operands, op.getScope());
    mlir::SmallVector<mlir::Value> new_results;
    new_results.reserve(op.getNumResults());
    for (auto [index, result] : llvm::enumerate(new_op.getResults())) {
      if (!results_to_update.test(index)) {
        new_results.push_back(result);
        continue;
      }
      auto cast_to_orig_type = mlir::UnrealizedConversionCastOp::create(
          rewriter, loc, op.getResult(index).getType(), result);
      new_results.push_back(cast_to_orig_type.getResult(0));
    }
    rewriter.replaceOp(op, new_results);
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
              patterns.add<RewriteAllocateShared, RewriteSyncThreads>(context);
            }))) {
      signalPassFailure();
    }
  }
};

}  // namespace

}  // namespace xla::gpu
