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

#include <optional>
#include <utility>

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/Dialect/Arith/IR/Arith.h"  // IWYU pragma: keep
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Pass/Pass.h"  // IWYU pragma: keep
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "xla/codegen/xtile/codegen/emitter_helpers.h"
#include "xla/codegen/xtile/ir/transforms/passes.h"  // IWYU pragma: keep
#include "xla/codegen/xtile/ir/xtile_dialect.h"  // IWYU pragma: keep
#include "xla/codegen/xtile/ir/xtile_ops.h"

namespace xla::xtile {

#define GEN_PASS_DEF_LEGALIZEI1STORAGEPASS
#include "xla/codegen/xtile/ir/transforms/passes.h.inc"

namespace {

mlir::LogicalResult RewriteEntryFuncSignature(EntryFuncOp op,
                                              mlir::PatternRewriter& rewriter) {
  auto input_types = op.getFunctionType().getInputs();
  if (llvm::none_of(input_types, IsI1MemRef)) {
    return rewriter.notifyMatchFailure(op, "no i1 memref arguments");
  }

  mlir::Location loc = op.getLoc();
  mlir::Block* entry_block = &op.getBody().front();
  llvm::SmallVector<mlir::Type> new_operand_types(input_types);

  rewriter.setInsertionPointToStart(entry_block);
  for (auto&& [index, operand_type] : llvm::enumerate(new_operand_types)) {
    if (!IsI1MemRef(operand_type)) {
      continue;
    }
    auto memref_type = mlir::cast<mlir::MemRefType>(operand_type);
    mlir::BlockArgument func_argument = op.getArgument(index);
    if (!func_argument.use_empty()) {
      auto cast_to_i1 = mlir::UnrealizedConversionCastOp::create(
          rewriter, loc, memref_type, func_argument);
      rewriter.replaceAllUsesExcept(func_argument, cast_to_i1.getResult(0),
                                    cast_to_i1);
    }
    operand_type =
        mlir::MemRefType::Builder(memref_type)
            .setElementType(MemoryStorageType(memref_type.getElementType()));
  }

  rewriter.modifyOpInPlace(op, [&] {
    for (auto [arg, arg_type] :
         llvm::zip(entry_block->getArguments(), new_operand_types)) {
      arg.setType(arg_type);
    }
    op.setType(rewriter.getFunctionType(new_operand_types,
                                        op.getFunctionType().getResults()));
  });
  return mlir::success();
}

mlir::LogicalResult RewriteSelectBufferOp(SelectBufferOp op,
                                          mlir::PatternRewriter& rewriter) {
  mlir::MemRefType result_type = op.getType();
  if (!IsI1MemRef(result_type)) {
    return rewriter.notifyMatchFailure(op, "not an i1 select_buffer");
  }
  if (op.use_empty()) {
    rewriter.eraseOp(op);
    return mlir::success();
  }

  mlir::Location loc = op.getLoc();
  mlir::MemRefType i8_memref_type =
      mlir::MemRefType::Builder(result_type)
          .setElementType(MemoryStorageType(result_type.getElementType()));
  auto selected_i8 =
      SelectBufferOp::create(rewriter, loc, i8_memref_type, op.getSource(),
                             op.getReplicaId(), op.getOffset());
  rewriter.replaceOpWithNewOp<mlir::UnrealizedConversionCastOp>(
      op, result_type, selected_i8.getResult());
  return mlir::success();
}

mlir::LogicalResult RewriteReinterpretCastOp(mlir::memref::ReinterpretCastOp op,
                                             mlir::PatternRewriter& rewriter) {
  mlir::MemRefType result_type = op.getType();
  if (!IsI1MemRef(result_type)) {
    return rewriter.notifyMatchFailure(op, "not an i1 reinterpret_cast");
  }
  if (op.use_empty()) {
    rewriter.eraseOp(op);
    return mlir::success();
  }
  auto cast_op =
      op.getSource().getDefiningOp<mlir::UnrealizedConversionCastOp>();
  auto src_type = cast_op && cast_op.getInputs().size() == 1
                      ? mlir::dyn_cast<mlir::MemRefType>(
                            cast_op.getInputs().front().getType())
                      : mlir::MemRefType();
  if (!src_type || !src_type.getElementType().isInteger(8)) {
    return rewriter.notifyMatchFailure(op,
                                       "source is not an i8 -> i1 memref cast");
  }
  mlir::MemRefType i8_result_type =
      mlir::MemRefType::Builder(result_type)
          .setElementType(MemoryStorageType(result_type.getElementType()));
  auto shifted_i8 = mlir::memref::ReinterpretCastOp::create(
      rewriter, op.getLoc(), i8_result_type, cast_op.getInputs().front(),
      op.getMixedOffsets().front(), op.getMixedSizes(), op.getMixedStrides());
  rewriter.replaceOpWithNewOp<mlir::UnrealizedConversionCastOp>(
      op, result_type, shifted_i8.getResult());
  return mlir::success();
}

mlir::LogicalResult RewriteExtractTileOp(ExtractTileOp op,
                                         mlir::PatternRewriter& rewriter) {
  mlir::RankedTensorType result_type = op.getType();
  if (!result_type.getElementType().isInteger(1)) {
    return rewriter.notifyMatchFailure(op, "not an i1 tile extract");
  }
  auto cast_op =
      op.getSource().getDefiningOp<mlir::UnrealizedConversionCastOp>();
  if (!cast_op || cast_op.getInputs().size() != 1) {
    return rewriter.notifyMatchFailure(op,
                                       "source is not an i8 -> i1 memref cast");
  }

  mlir::Location loc = op.getLoc();
  mlir::Value i8_source = cast_op.getInputs().front();
  mlir::RankedTensorType i8_tensor_type =
      result_type.clone(MemoryStorageType(result_type.getElementType()));
  auto loaded_i8 = ExtractTileOp::create(
      rewriter, loc, i8_tensor_type, i8_source, op.getOffsets(),
      op.getFullTileShapeAttr(), op.getStridesAttr());
  rewriter.replaceOp(op, UnpackFromMemoryStorage(rewriter, loc, loaded_i8,
                                                 result_type.getElementType()));
  return mlir::success();
}

mlir::LogicalResult RewriteGatherOp(GatherOp op,
                                    mlir::PatternRewriter& rewriter) {
  mlir::RankedTensorType result_type = op.getType();
  if (!result_type.getElementType().isInteger(1)) {
    return rewriter.notifyMatchFailure(op, "not an i1 gather");
  }
  auto cast_op =
      op.getSource().getDefiningOp<mlir::UnrealizedConversionCastOp>();
  if (!cast_op || cast_op.getInputs().size() != 1) {
    return rewriter.notifyMatchFailure(op,
                                       "source is not an i8 -> i1 memref cast");
  }

  mlir::Location loc = op.getLoc();
  mlir::Value i8_source = cast_op.getInputs().front();
  mlir::RankedTensorType i8_tensor_type =
      result_type.clone(MemoryStorageType(result_type.getElementType()));
  auto loaded_i8 = GatherOp::create(
      rewriter, loc, i8_tensor_type, i8_source, op.getOffsets(),
      op.getStridesAttr(), op.getBatchBoundsAttr(), op.getIndexBatchDimsAttr(),
      op.getWindowDimsAttr(), op.getWindowStepsAttr());
  rewriter.replaceOp(op, UnpackFromMemoryStorage(rewriter, loc, loaded_i8,
                                                 result_type.getElementType()));
  return mlir::success();
}

mlir::LogicalResult RewriteInsertTileOp(InsertTileOp op,
                                        mlir::PatternRewriter& rewriter) {
  mlir::RankedTensorType source_type = op.getSource().getType();
  if (!source_type.getElementType().isInteger(1)) {
    return rewriter.notifyMatchFailure(op, "not an i1 tile insert");
  }
  auto cast_op =
      op.getDestination().getDefiningOp<mlir::UnrealizedConversionCastOp>();
  if (!cast_op || cast_op.getInputs().size() != 1) {
    return rewriter.notifyMatchFailure(
        op, "destination is not an i8 -> i1 memref cast");
  }

  mlir::Location loc = op.getLoc();
  mlir::Value i8_dest = cast_op.getInputs().front();
  mlir::Value ext_i8 = PackToMemoryStorage(rewriter, loc, op.getSource());
  rewriter.replaceOpWithNewOp<InsertTileOp>(
      op, ext_i8, i8_dest, op.getOffsets(), op.getFullTileShapeAttr(),
      op.getStridesAttr(), op.getUpperBounds());
  return mlir::success();
}

bool IsI1Tensor(mlir::Value value) {
  return mlir::cast<mlir::RankedTensorType>(value.getType())
      .getElementType()
      .isInteger(1);
}

mlir::LogicalResult RewriteScatterOp(ScatterOp op,
                                     mlir::PatternRewriter& rewriter) {
  if (!llvm::any_of(op.getSources(), IsI1Tensor)) {
    return rewriter.notifyMatchFailure(op, "not an i1 scatter");
  }
  if (!op.getCombiner().empty()) {
    return rewriter.notifyMatchFailure(
        op, "i1 scatter with combiner is not supported");
  }
  llvm::SmallVector<mlir::UnrealizedConversionCastOp> casts(
      op.getDestinations().size());
  for (auto [i, src, dst] :
       llvm::enumerate(op.getSources(), op.getDestinations())) {
    if (!IsI1Tensor(src)) {
      continue;
    }
    auto cast_op = dst.getDefiningOp<mlir::UnrealizedConversionCastOp>();
    if (!cast_op || cast_op.getInputs().size() != 1) {
      return rewriter.notifyMatchFailure(
          op, "destination is not an i8 -> i1 memref cast");
    }
    casts[i] = cast_op;
  }
  mlir::Location loc = op.getLoc();
  llvm::SmallVector<mlir::Value> new_sources;
  llvm::SmallVector<mlir::Value> new_destinations;
  new_sources.reserve(op.getSources().size());
  new_destinations.reserve(op.getDestinations().size());
  for (auto [i, src, dst] :
       llvm::enumerate(op.getSources(), op.getDestinations())) {
    if (!casts[i]) {
      new_sources.push_back(src);
      new_destinations.push_back(dst);
      continue;
    }
    new_sources.push_back(
        PackToMemoryStorage(rewriter, loc, mlir::cast<TensorValue>(src)));
    new_destinations.push_back(casts[i].getInputs().front());
  }
  rewriter.replaceOpWithNewOp<ScatterOp>(op, new_sources, new_destinations,
                                         op.getOffsets(), op.getMask(),
                                         op.getUniqueAttr());
  return mlir::success();
}

std::optional<llvm::StringRef> UnlegalizedI1Reason(mlir::Operation* op) {
  if (!HasUnlegalizedI1Storage(op)) {
    return std::nullopt;
  }
  if (mlir::isa<EntryFuncOp>(op)) {
    return "failed to legalize i1 memref argument";
  }
  if (mlir::isa<SelectBufferOp>(op)) {
    return "failed to legalize i1 select_buffer";
  }
  if (mlir::isa<mlir::memref::ReinterpretCastOp>(op)) {
    return "failed to legalize i1 reinterpret_cast";
  }
  if (mlir::isa<ExtractTileOp>(op)) {
    return "failed to legalize i1 tile extract";
  }
  if (mlir::isa<GatherOp>(op)) {
    return "failed to legalize i1 gather";
  }
  if (mlir::isa<ScatterOp>(op)) {
    return "failed to legalize i1 scatter";
  }
  return "failed to legalize i1 tile insert";
}

struct LegalizeI1StoragePass
    : public impl::LegalizeI1StoragePassBase<LegalizeI1StoragePass> {
  void runOnOperation() override {
    if (!getOperation()
             .walk([](mlir::Operation* op) {
               return HasUnlegalizedI1Storage(op)
                          ? mlir::WalkResult::interrupt()
                          : mlir::WalkResult::advance();
             })
             .wasInterrupted()) {
      return;
    }
    mlir::MLIRContext* context = &getContext();
    mlir::RewritePatternSet patterns(context);
    patterns.add(RewriteEntryFuncSignature);
    patterns.add(RewriteSelectBufferOp);
    patterns.add(RewriteReinterpretCastOp);
    patterns.add(RewriteExtractTileOp);
    patterns.add(RewriteGatherOp);
    patterns.add(RewriteInsertTileOp);
    patterns.add(RewriteScatterOp);
    if (mlir::failed(
            mlir::applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      signalPassFailure();
      return;
    }

    if (getOperation()
            .walk([](mlir::Operation* op) {
              if (std::optional<llvm::StringRef> reason =
                      UnlegalizedI1Reason(op)) {
                op->emitOpError(*reason);
                return mlir::WalkResult::interrupt();
              }
              return mlir::WalkResult::advance();
            })
            .wasInterrupted() ||
        getOperation()
            .walk([](mlir::UnrealizedConversionCastOp cast) {
              if (llvm::any_of(cast.getOperandTypes(), IsI1MemRef) ||
                  llvm::any_of(cast.getResultTypes(), IsI1MemRef)) {
                cast.emitOpError("unhandled i1 memref user");
                return mlir::WalkResult::interrupt();
              }
              return mlir::WalkResult::advance();
            })
            .wasInterrupted()) {
      signalPassFailure();
    }
  }
};

}  // namespace

}  // namespace xla::xtile
