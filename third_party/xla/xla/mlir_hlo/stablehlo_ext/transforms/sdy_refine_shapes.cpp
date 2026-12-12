/* Copyright 2023 The StableHLO Authors.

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

#include "stablehlo_ext/transforms/sdy_refine_shapes.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Support/LLVM.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/utils.h"
#include "stablehlo/transforms/StablehloRefineShapes.h"

namespace mlir {
namespace stablehlo_ext {

namespace {

// Refines block argument types in place via `stablehlo::refineValues` and
// re-enqueues inner users whose operand types changed so the enclosing greedy
// rewrite driver converges in a single pass without nested
// `applyPatternsGreedily` invocations.
bool refineRegionBlockArguments(PatternRewriter& rewriter, Operation* regionOp,
                                ArrayRef<BlockArgument> blockArguments,
                                TypeRange targetTypes) {
  SmallVector<Type> oldTypes = llvm::to_vector(TypeRange(blockArguments));
  rewriter.startOpModification(regionOp);
  if (failed(stablehlo::refineValues(rewriter, regionOp, blockArguments,
                                     targetTypes))) {
    rewriter.cancelOpModification(regionOp);
    return false;
  }
  rewriter.finalizeOpModification(regionOp);

  llvm::SmallSetVector<Operation*, 8> usersToNotify;
  for (auto [arg, oldType] : llvm::zip(blockArguments, oldTypes)) {
    if (arg.getType() == oldType) continue;
    for (Operation* user : arg.getUsers()) {
      usersToNotify.insert(user);
    }
  }
  for (Operation* user : usersToNotify) {
    rewriter.modifyOpInPlace(user, [] {});
  }
  return true;
}

// Computes local block argument types for `manualComputation` from its global
// operand types, preserving non-tensor types (such as `!stablehlo.token`).
// Returns failure if any global tensor dimension is not divisible by its manual
// sharding (so `getLocalTensorType` returns null).
FailureOr<SmallVector<Type>> getLocalBlockArgTypes(
    sdy::ManualComputationOp manualComputation, sdy::MeshAttr mesh) {
  ArrayRef<sdy::AxisRefAttr> manualAxes = manualComputation.getManualAxes();
  SmallVector<Type> localBlockArgTypes;
  localBlockArgTypes.reserve(manualComputation.getNumOperands());
  for (auto [globalType, inSharding] :
       llvm::zip_equal(manualComputation->getOperandTypes(),
                       manualComputation.getInShardings().getShardings())) {
    if (auto rankedType = dyn_cast<RankedTensorType>(globalType)) {
      Type localType = sdy::eraseFreeAxes(inSharding, manualAxes)
                           .getLocalTensorType(rankedType, mesh);
      if (!localType) return failure();
      localBlockArgTypes.push_back(localType);
    } else {
      localBlockArgTypes.push_back(globalType);
    }
  }
  return localBlockArgTypes;
}

// Computes global result types for `manualComputation` from its `sdy.return`
// terminator operand types, preserving non-tensor types.
SmallVector<Type> getGlobalResultTypes(
    sdy::ManualComputationOp manualComputation, sdy::MeshAttr mesh) {
  ArrayRef<sdy::AxisRefAttr> manualAxes = manualComputation.getManualAxes();
  SmallVector<Type> globalResultTypes;
  globalResultTypes.reserve(manualComputation.getNumResults());
  for (auto [localType, sharding] :
       llvm::zip_equal(sdy::getBodyTerminatorOpOperandTypes(manualComputation),
                       manualComputation.getOutShardings().getShardings())) {
    if (auto rankedType = dyn_cast<RankedTensorType>(localType)) {
      globalResultTypes.push_back(sdy::eraseFreeAxes(sharding, manualAxes)
                                      .getGlobalTensorType(rankedType, mesh));
    } else {
      globalResultTypes.push_back(localType);
    }
  }
  return globalResultTypes;
}

struct RefineManualComputationOpPattern
    : public OpRewritePattern<sdy::ManualComputationOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(sdy::ManualComputationOp op,
                                PatternRewriter& rewriter) const override {
    sdy::MeshAttr mesh =
        sdy::getCommonMesh(op.getInShardings().getShardings(),
                           op.getOutShardings().getShardings(), op);
    FailureOr<SmallVector<Type>> localBlockArgTypes =
        getLocalBlockArgTypes(op, mesh);
    if (failed(localBlockArgTypes)) {
      return rewriter.notifyMatchFailure(op, "non-divisible local tensor type");
    }

    bool changed = refineRegionBlockArguments(
        rewriter, op, op.getBody().getArguments(), *localBlockArgTypes);

    SmallVector<Type> globalResultTypes = getGlobalResultTypes(op, mesh);
    if (succeeded(
            stablehlo::refineReturnTypes(rewriter, op, globalResultTypes))) {
      changed = true;
    }
    return success(changed);
  }
};

struct RefineNamedComputationOpPattern
    : public OpRewritePattern<sdy::NamedComputationOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(sdy::NamedComputationOp op,
                                PatternRewriter& rewriter) const override {
    bool changed = refineRegionBlockArguments(
        rewriter, op, op.getBody().getArguments(), op.getOperandTypes());

    SmallVector<Type> resultTypes(sdy::getBodyTerminatorOpOperandTypes(op));
    if (succeeded(stablehlo::refineReturnTypes(rewriter, op, resultTypes))) {
      changed = true;
    }
    return success(changed);
  }
};

// Propagates refined operand types of `sdy.return` back to the enclosing
// `sdy.manual_computation` or `sdy.named_computation` results.
struct UpdateSdyRegionTypePattern : public OpRewritePattern<sdy::ReturnOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(sdy::ReturnOp op,
                                PatternRewriter& rewriter) const override {
    Operation* parentOp = op->getParentOp();
    if (auto manualComp = dyn_cast<sdy::ManualComputationOp>(parentOp)) {
      sdy::MeshAttr mesh = sdy::getCommonMesh(
          manualComp.getInShardings().getShardings(),
          manualComp.getOutShardings().getShardings(), manualComp);
      return stablehlo::refineReturnTypes(
          rewriter, manualComp, getGlobalResultTypes(manualComp, mesh));
    }
    if (auto namedComp = dyn_cast<sdy::NamedComputationOp>(parentOp)) {
      return stablehlo::refineReturnTypes(
          rewriter, namedComp, llvm::to_vector(op.getOperandTypes()));
    }
    return rewriter.notifyMatchFailure(
        op,
        "parent op is neither sdy.manual_computation nor "
        "sdy.named_computation");
  }
};

struct RefineInferTypeOpInterfacePattern
    : public OpInterfaceRewritePattern<InferTypeOpInterface> {
  explicit RefineInferTypeOpInterfacePattern(MLIRContext* context)
      : OpInterfaceRewritePattern(context, /*benefit=*/0) {}
  LogicalResult matchAndRewrite(InferTypeOpInterface op,
                                PatternRewriter& rewriter) const override {
    // Unlike in TensorFlow's type inference pass, here we work only with
    // allowlisted ops to focus our support on well-defined semantics of
    // StableHLO programs.
    if (!isa<sdy::SdyDialect>(op->getDialect()))
      return rewriter.notifyMatchFailure(op, "unsupported dialect");

    // For the ops that implement InferTypeOpInterface, we reinfer their return
    // types and see what happens.
    // Operands of these ops might have been refined elsewhere (e.g. someone
    // might have updated argument types of a function) or earlier during this
    // pass, and this might enable refinement opportunities downstream.
    SmallVector<Type> inferredReturnTypes;
    if (failed(op.inferReturnTypes(getContext(), /*location=*/{},
                                   op->getOperands(), op->getAttrDictionary(),
                                   op->getPropertiesStorage(), op->getRegions(),
                                   inferredReturnTypes)))
      return rewriter.notifyMatchFailure(op, "inferReturnTypes failed");
    return stablehlo::refineReturnTypes(rewriter, op, inferredReturnTypes);
  }
};

}  // namespace

/// Patterns for refining shapes of Shardy ops.
void populateSdyShapeRefinementPatterns(MLIRContext* context,
                                        RewritePatternSet* patterns) {
  patterns
      ->add<RefineManualComputationOpPattern, RefineNamedComputationOpPattern,
            UpdateSdyRegionTypePattern, RefineInferTypeOpInterfacePattern>(
          context);
}

}  // namespace stablehlo_ext
}  // namespace mlir
