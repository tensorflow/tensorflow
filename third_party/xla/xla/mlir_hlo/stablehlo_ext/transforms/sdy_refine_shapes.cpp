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

#include <cstdint>
#include <optional>
#include <utility>

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/TypeSwitch.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "shardy/dialect/sdy/ir/constants.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/utils.h"
#include "stablehlo/dialect/StablehloOps.h"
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

// Returns true if `type` is a small static rank <= 2 signless integer tensor.
bool isIntegerShapeType(Type type) {
  constexpr int64_t kMaxShapeElements = 64;
  auto tensorType = dyn_cast<RankedTensorType>(type);
  if (!tensorType || !tensorType.hasStaticShape() || tensorType.getRank() > 2 ||
      !tensorType.getElementType().isSignlessInteger()) {
    return false;
  }
  std::optional<int64_t> numElements =
      ShapedType::tryGetNumElements(tensorType.getShape());
  return numElements.has_value() && *numElements <= kMaxShapeElements;
}

// Returns true if `sharding` is null (unsharded) or is a multi-device, fully
// replicated sharding without unreduced axes.
bool isSafeReplicatedSharding(sdy::TensorShardingAttr sharding, Operation* op) {
  if (!sharding) return true;
  return sdy::isFullyReplicatedWithoutUnreducedAxes(sharding) &&
         !sdy::isSingleDeviceSharding(sharding, op);
}

// If `regionOp` is a `sdy.manual_computation`, `sdy.named_computation`, or an
// op recognized by `extraResolver` whose operand `idx` safely forwards a
// replicated shape constant to a block argument, returns that block argument;
// otherwise returns null.
BlockArgument getSafeRegionBlockArg(
    Operation* regionOp, unsigned idx,
    const RegionBlockArgResolver& extraResolver) {
  if (!regionOp || regionOp->hasAttr(sdy::kBlockArgPropagationEdgesAttr)) {
    return nullptr;
  }
  if (auto mc = dyn_cast<sdy::ManualComputationOp>(regionOp)) {
    if (idx < mc.getNumOperands() &&
        isSafeReplicatedSharding(mc.getInShardings().getShardings()[idx], mc)) {
      BlockArgument arg = mc.getBody().getArgument(idx);
      return mc.getOperand(idx).getType() == arg.getType() ? arg : nullptr;
    }
  } else if (auto nc = dyn_cast<sdy::NamedComputationOp>(regionOp)) {
    std::optional<sdy::TensorShardingPerValueAttr> inShardings =
        nc.getInShardings();
    if (idx < nc.getNumOperands() &&
        (!inShardings.has_value() ||
         isSafeReplicatedSharding(inShardings->getShardings()[idx], nc))) {
      BlockArgument arg = nc.getBody().getArgument(idx);
      return nc.getOperand(idx).getType() == arg.getType() ? arg : nullptr;
    }
  } else if (extraResolver && idx < regionOp->getNumOperands() &&
             regionOp->getNumRegions() == 1) {
    if (BlockArgument arg = extraResolver(regionOp, idx);
        arg && arg.getOwner()->getParentOp() == regionOp &&
        arg.getOwner()->isEntryBlock() && arg.getArgNumber() == idx &&
        regionOp->getOperand(idx).getType() == arg.getType()) {
      return arg;
    }
  }
  return nullptr;
}

bool isShapeCarrier(Value value, const RegionBlockArgResolver& extraResolver) {
  if (value.getDefiningOp<sdy::ShardingConstraintOp>()) return true;
  if (auto blockArg = dyn_cast<BlockArgument>(value)) {
    Operation* parentOp = blockArg.getOwner()->getParentOp();
    if (isa_and_nonnull<sdy::ManualComputationOp, sdy::NamedComputationOp>(
            parentOp)) {
      return true;
    }
    if (extraResolver) {
      return getSafeRegionBlockArg(parentOp, blockArg.getArgNumber(),
                                   extraResolver) == blockArg;
    }
  }
  return false;
}

struct ResolvedShapeConstant {
  stablehlo::ConstantOp constOp;
  bool crossedRegion = false;
};

// Resolves `value` backward through safely replicated `sdy.sharding_constraint`
// ops and SDY/extensible region block arguments to a small replicated integer
// constant.
ResolvedShapeConstant resolveShapeConstant(
    Value value, const RegionBlockArgResolver& extraResolver) {
  if (!isIntegerShapeType(value.getType())) return {};
  bool crossedRegion = false;
  while (true) {
    if (auto sc = value.getDefiningOp<sdy::ShardingConstraintOp>()) {
      if (sc->hasAttr(sdy::kPropagationEdgesAttr) ||
          !isSafeReplicatedSharding(sc.getSharding(), sc)) {
        return {};
      }
      value = sc.getInput();
      continue;
    }
    if (auto blockArg = dyn_cast<BlockArgument>(value)) {
      Operation* parentOp = blockArg.getOwner()->getParentOp();
      unsigned idx = blockArg.getArgNumber();
      if (getSafeRegionBlockArg(parentOp, idx, extraResolver) != blockArg) {
        return {};
      }
      value = parentOp->getOperand(idx);
      crossedRegion = true;
      continue;
    }
    break;
  }

  auto constOp = value.getDefiningOp<stablehlo::ConstantOp>();
  if (!constOp || !isa<DenseIntElementsAttr>(constOp.getValue()) ||
      !isSafeReplicatedSharding(sdy::getSharding(constOp.getResult()),
                                constOp)) {
    return {};
  }
  return {constOp, crossedRegion};
}

// Returns true if `use` is a shape operand matched by `hlo::matchInts`,
// `StablehloCheckShapeAssertions`, or `stablehlo_ext` shape refinement.
bool isDirectDynamicShapeOperand(OpOperand& use) {
  return llvm::TypeSwitch<Operation*, bool>(use.getOwner())
      .Case([&](stablehlo::DynamicBroadcastInDimOp op) {
        return &use == &op.getOutputDimensionsMutable();
      })
      .Case([&](stablehlo::DynamicConvOp op) {
        return &use == &op.getPaddingMutable();
      })
      .Case<stablehlo::DynamicReshapeOp, stablehlo::DynamicIotaOp>(
          [&](auto op) { return &use == &op.getOutputShapeMutable(); })
      .Case([&](stablehlo::DynamicPadOp op) {
        return &use == &op.getEdgePaddingLowMutable() ||
               &use == &op.getEdgePaddingHighMutable() ||
               &use == &op.getInteriorPaddingMutable();
      })
      .Case([&](stablehlo::RealDynamicSliceOp op) {
        return &use == &op.getStartIndicesMutable() ||
               &use == &op.getLimitIndicesMutable() ||
               &use == &op.getStridesMutable();
      })
      .Case([&](stablehlo::DynamicGatherOp op) {
        return &use == &op.getSliceSizesMutable();
      })
      .Case([&](stablehlo::RngOp op) { return &use == &op.getShapeMutable(); })
      .Case([&](stablehlo::CustomCallOp op) {
        StringRef target = op.getCallTargetName();
        unsigned idx = use.getOperandNumber();
        if (target == "shape_assertion") return true;
        if (target == "stablehlo.dynamic_reduce_window") {
          return op.getNumOperands() >= 5 && idx >= op.getNumOperands() - 5;
        }
        if (target == "stablehlo.dynamic_rng_bit_generator" ||
            target == "stablehlo.dynamic_top_k") {
          return idx == 1;
        }
        if (target == "stablehlo.dynamic_approx_top_k" &&
            op.getNumResults() > 0 && idx == 2 * op.getNumResults()) {
          return true;
        }
        if (auto indices = op->getAttrOfType<DenseIntElementsAttr>(
                "indices_of_shape_operands");
            indices && indices.getType().getRank() == 1 &&
            indices.getType().getElementType().isSignlessInteger(64)) {
          if (indices.isSplat()) {
            return indices.getNumElements() > 0 &&
                   indices.getSplatValue<int64_t>() ==
                       static_cast<int64_t>(idx);
          }
          return llvm::is_contained(indices.getValues<int64_t>(),
                                    static_cast<int64_t>(idx));
        }
        return false;
      })
      .Default(false);
}

// Returns true if `op` is a pure integer shape-calculation op kind with a
// rank <= 2 signless integer tensor result (static or dynamic, used for
// downstream traversal before intermediate types are refined).
bool isShapeCalculationOpKind(Operation* op) {
  if (op->getNumResults() != 1) return false;
  auto tensorType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!tensorType || tensorType.getRank() > 2 ||
      !tensorType.getElementType().isSignlessInteger()) {
    return false;
  }
  return isa<stablehlo::AddOp, stablehlo::AndOp, stablehlo::BroadcastInDimOp,
             stablehlo::CompareOp, stablehlo::ConcatenateOp,
             stablehlo::ConvertOp, stablehlo::DivOp, stablehlo::MaxOp,
             stablehlo::MinOp, stablehlo::MulOp, stablehlo::OrOp,
             stablehlo::RemOp, stablehlo::ReshapeOp, stablehlo::SelectOp,
             stablehlo::SignOp, stablehlo::SliceOp, stablehlo::SubtractOp>(op);
}

// Returns true if `op` is a statically-typed small integer shape-calculation op
// folded by `populateStablehloShapeFolderPatterns` in `StablehloRefineShapes`.
bool isShapeCalculationOp(Operation* op) {
  return isShapeCalculationOpKind(op) &&
         isIntegerShapeType(op->getResult(0).getType());
}

// Validates that shape-calculation `op` satisfies
// `StablehloAggressiveFolder`'s constant-folding preconditions and appends its
// shape-carrier operands to `replacements` in a single pass.
bool collectFoldableShapeReplacements(
    Operation* op, const RegionBlockArgResolver& extraResolver,
    SmallVectorImpl<std::pair<unsigned, ResolvedShapeConstant>>& replacements) {
  if (!isSafeReplicatedSharding(sdy::getSharding(op->getResult(0)), op)) {
    return false;
  }
  if (auto compareOp = dyn_cast<stablehlo::CompareOp>(op)) {
    if (auto compareType = compareOp.getCompareType();
        compareType.has_value() &&
        *compareType != stablehlo::ComparisonType::NOTYPE &&
        *compareType != stablehlo::ComparisonType::SIGNED &&
        *compareType != stablehlo::ComparisonType::UNSIGNED) {
      return false;
    }
  }
  for (auto [idx, operand] : llvm::enumerate(op->getOperands())) {
    ResolvedShapeConstant resolved =
        resolveShapeConstant(operand, extraResolver);
    if (!resolved.constOp) return false;
    if (isa<stablehlo::BroadcastInDimOp>(op) &&
        !isa<SplatElementsAttr>(resolved.constOp.getValue())) {
      return false;
    }
    if (idx == 1 && isa<stablehlo::DivOp, stablehlo::RemOp>(op)) {
      auto rhsValues = cast<DenseIntElementsAttr>(resolved.constOp.getValue());
      if (llvm::any_of(rhsValues.getValues<APInt>(),
                       [](const APInt& v) { return v.isZero(); })) {
        return false;
      }
    }
    if (isShapeCarrier(operand, extraResolver)) {
      replacements.emplace_back(idx, resolved);
    }
  }
  return !replacements.empty();
}

// Returns true if `rootOp` is a regionless non-terminator pure op whose
// transitive consumers are all also regionless non-terminator pure ops, so
// MLIR's greedy driver will DCE the entire subgraph in the same iteration.
bool isDeadPureSubgraph(Operation* rootOp) {
  constexpr unsigned kMaxDeadOps = 64;
  SmallVector<Operation*, 4> worklist{rootOp};
  llvm::SmallDenseSet<Operation*, 8> visited;
  visited.insert(rootOp);
  while (!worklist.empty()) {
    Operation* op = worklist.pop_back_val();
    if (op->hasTrait<OpTrait::IsTerminator>() || op->getNumRegions() > 0 ||
        op->getNumResults() == 0 || !mlir::isMemoryEffectFree(op)) {
      return false;
    }
    for (Operation* user : op->getUsers()) {
      if (!visited.insert(user).second) continue;
      if (visited.size() > kMaxDeadOps) return false;
      worklist.push_back(user);
    }
  }
  return true;
}

// Bounded forward walk checking that `root` has at least one use and every
// live forward path terminates at a direct dynamic shape operand.
bool onlyFeedsShapeSinks(Value root,
                         const RegionBlockArgResolver& extraResolver) {
  if (root.use_empty()) return false;
  constexpr unsigned kMaxVisitedValues = 64;
  SmallVector<Value, 8> worklist{root};
  llvm::SmallDenseSet<Value, 16> visited;
  visited.insert(root);

  bool sawShapeSink = false;
  while (!worklist.empty()) {
    Value current = worklist.pop_back_val();
    if (current.use_empty()) {
      if (isa<BlockArgument>(current)) continue;
      return false;
    }
    for (OpOperand& use : current.getUses()) {
      Operation* owner = use.getOwner();
      if (isDeadPureSubgraph(owner)) continue;
      if (owner->hasAttr(sdy::kPropagationEdgesAttr)) return false;
      if (isDirectDynamicShapeOperand(use)) {
        sawShapeSink = true;
        continue;
      }
      if (auto gds = dyn_cast<stablehlo::GetDimensionSizeOp>(owner)) {
        if (auto type = dyn_cast<RankedTensorType>(current.getType());
            type && !type.isDynamicDim(gds.getDimension())) {
          continue;
        }
      }

      Value nextValue;
      if (auto sc = dyn_cast<sdy::ShardingConstraintOp>(owner)) {
        if (isSafeReplicatedSharding(sc.getSharding(), sc)) {
          nextValue = sc.getResult();
        }
      } else if (auto sds = dyn_cast<stablehlo::SetDimensionSizeOp>(owner)) {
        if (&use == &sds.getOperandMutable() &&
            sds.getOperand().getType() == sds.getType() &&
            sdy::getSharding(sds.getResult()) ==
                sdy::getSharding(sds.getOperand())) {
          nextValue = sds.getResult();
        }
      } else if (isShapeCalculationOpKind(owner) &&
                 isSafeReplicatedSharding(sdy::getSharding(owner->getResult(0)),
                                          owner)) {
        nextValue = owner->getResult(0);
      } else if (BlockArgument arg = getSafeRegionBlockArg(
                     owner, use.getOperandNumber(), extraResolver)) {
        nextValue = arg;
      }

      if (!nextValue) return false;
      if (!visited.insert(nextValue).second) continue;
      if (visited.size() > kMaxVisitedValues) return false;
      worklist.push_back(nextValue);
    }
  }
  return sawShapeSink;
}

// Consumer-side materialization of replicated integer shape constants across
// `sdy.sharding_constraint` wrappers and `IsolatedFromAbove` SDY region
// boundaries (`sdy.manual_computation`, `sdy.named_computation`).
// Runs at higher benefit than `StablehloRefineShapes` /
// `StablehloAggressiveFolder` patterns so shape consumers fold in the first
// top-down pass without modifying data/collective uses or region operand arity.
struct MaterializeShapeConstantsPattern : public RewritePattern {
  explicit MaterializeShapeConstantsPattern(
      MLIRContext* context,
      RegionBlockArgResolver extraRegionBlockArgResolver = nullptr)
      : RewritePattern(MatchAnyOpTypeTag(), /*benefit=*/2, context),
        extraRegionBlockArgResolver_(std::move(extraRegionBlockArgResolver)) {}

  LogicalResult matchAndRewrite(Operation* op,
                                PatternRewriter& rewriter) const override {
    if (op->hasAttr(sdy::kPropagationEdgesAttr) ||
        llvm::none_of(op->getOperands(), [&](Value v) {
          return isShapeCarrier(v, extraRegionBlockArgResolver_);
        })) {
      return failure();
    }

    SmallVector<std::pair<unsigned, ResolvedShapeConstant>, 4> replacements;
    if (isShapeCalculationOp(op)) {
      if (!collectFoldableShapeReplacements(op, extraRegionBlockArgResolver_,
                                            replacements) ||
          !onlyFeedsShapeSinks(op->getResult(0),
                               extraRegionBlockArgResolver_)) {
        replacements.clear();
      }
    } else {
      for (OpOperand& use : op->getOpOperands()) {
        if (!isDirectDynamicShapeOperand(use) ||
            !isShapeCarrier(use.get(), extraRegionBlockArgResolver_)) {
          continue;
        }
        if (auto resolved =
                resolveShapeConstant(use.get(), extraRegionBlockArgResolver_);
            resolved.constOp) {
          replacements.emplace_back(use.getOperandNumber(), resolved);
        }
      }
    }

    if (replacements.empty()) {
      return rewriter.notifyMatchFailure(op,
                                         "no shape constants to materialize");
    }

    // Materialize unsharded local constants for operands resolved across an
    // SDY region boundary (cached per source constant within this op).
    llvm::SmallDenseMap<Operation*, Value, 4> localConsts;
    SmallVector<std::pair<unsigned, Value>, 4> newOperands;
    newOperands.reserve(replacements.size());
    rewriter.setInsertionPoint(op);
    for (auto [idx, resolved] : replacements) {
      Value replacement = resolved.constOp.getResult();
      if (resolved.crossedRegion) {
        Value& cached = localConsts[resolved.constOp];
        if (!cached) {
          cached =
              stablehlo::ConstantOp::create(rewriter, resolved.constOp.getLoc(),
                                            resolved.constOp.getValue())
                  .getResult();
        }
        replacement = cached;
      }
      newOperands.emplace_back(idx, replacement);
    }

    llvm::SmallSetVector<sdy::ShardingConstraintOp, 4> maybeDeadConstraints;
    rewriter.modifyOpInPlace(op, [&] {
      for (auto [idx, replacement] : newOperands) {
        if (auto sc = op->getOperand(idx)
                          .getDefiningOp<sdy::ShardingConstraintOp>()) {
          maybeDeadConstraints.insert(sc);
        }
        op->setOperand(idx, replacement);
      }
    });

    // `sdy.sharding_constraint` is not `Pure`, so erase unwrapped chains only
    // when dead (tracking erased ops for nested chains on multi-operand ops).
    llvm::SmallDenseSet<Operation*, 4> erased;
    for (sdy::ShardingConstraintOp sc : maybeDeadConstraints) {
      while (sc && !erased.contains(sc) && sc->use_empty()) {
        auto next = sc.getInput().getDefiningOp<sdy::ShardingConstraintOp>();
        erased.insert(sc);
        rewriter.eraseOp(sc);
        sc = next;
      }
    }
    return success();
  }

 private:
  RegionBlockArgResolver extraRegionBlockArgResolver_;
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
void populateSdyShapeRefinementPatterns(
    MLIRContext* context, RewritePatternSet* patterns,
    RegionBlockArgResolver extraRegionBlockArgResolver) {
  patterns
      ->add<RefineManualComputationOpPattern, RefineNamedComputationOpPattern,
            UpdateSdyRegionTypePattern, RefineInferTypeOpInterfacePattern>(
          context);
  patterns->add<MaterializeShapeConstantsPattern>(
      context, std::move(extraRegionBlockArgResolver));
}

}  // namespace stablehlo_ext
}  // namespace mlir
