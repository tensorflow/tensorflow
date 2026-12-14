/* Copyright 2024 The OpenXLA Authors.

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

#include "xla/service/spmd/shardy/sdy_round_trip/shard_map_import.h"

#include <cassert>
#include <memory>

#include "absl/log/check.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/ErrorHandling.h"
#include "mlir/Analysis/CallGraph.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/TypeID.h"
#include "mlir/Support/WalkResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "shardy/dialect/sdy/ir/constants.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/utils.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/service/spmd/shardy/constants.h"
#include "xla/service/spmd/shardy/utils.h"

namespace xla {
namespace sdy {

namespace {

using ::llvm::ArrayRef;
using ::llvm::SmallVector;
using ::mlir::MLIRContext;
using ::mlir::ModuleOp;
using ::mlir::Operation;
using ::mlir::StringAttr;
using ::mlir::StringRef;
using ::mlir::SymbolTable;
using ::mlir::WalkOrder;
using ::mlir::WalkResult;
using ::mlir::func::CallOp;
using ::mlir::func::FuncOp;
using ::mlir::stablehlo::CustomCallOp;

namespace sdy = ::mlir::sdy;

// Recovers the global in shardings of a manual computation from the
// `@Sharding` custom calls that export wraps around each operand of
// `globalToLocalShape`, and removes those wrappers.
//
// Export materializes the reshard that `sdy.manual_computation` performs
// implicitly on entry as an explicit `@Sharding` op, so that every op's
// sharding describes its own result. Undoing it here makes the round trip an
// identity.
//
// Returns an empty vector, and leaves the IR untouched, if any operand is not
// wrapped - the shardings are only meaningful as a complete set.
SmallVector<sdy::TensorShardingAttr> takeGlobalInShardings(
    CustomCallOp globalToLocalShape, mlir::IRRewriter& rewriter) {
  SmallVector<sdy::TensorShardingAttr> globalInShardings;
  SmallVector<CustomCallOp> shardingOps;
  for (mlir::Value globalOperand : globalToLocalShape.getOperands()) {
    auto shardingOp = globalOperand.getDefiningOp<CustomCallOp>();
    if (!shardingOp ||
        shardingOp.getCallTargetName() != kShardingCustomCallTargetName) {
      return {};
    }
    sdy::TensorShardingAttr sharding =
        sdy::getSharding(shardingOp.getResult(0));
    if (!sharding) {
      return {};
    }
    globalInShardings.push_back(sharding);
    shardingOps.push_back(shardingOp);
  }

  for (auto [i, shardingOp] : llvm::enumerate(shardingOps)) {
    globalToLocalShape->setOperand(i, shardingOp.getOperand(0));
  }
  // The same wrapper can feed several operands, so only visit it once - after
  // the first erase the handle is dangling.
  llvm::SmallDenseSet<Operation*> seen;
  for (CustomCallOp shardingOp : shardingOps) {
    if (seen.insert(shardingOp).second && shardingOp.use_empty()) {
      rewriter.eraseOp(shardingOp);
    }
  }
  return globalInShardings;
}

mlir::LogicalResult rewriteManualComputation(
    CallOp callOp, mlir::IRRewriter& rewriter,
    const mlir::SymbolTable& symbolTable) {
  auto shmapBodyFunc = symbolTable.lookup<FuncOp>(callOp.getCallee());

  // If the callOp has no uses, but has at least one result, then it means
  // all its results have a dimension of size 0 (i.e. 0 num-elements), and
  // therefore they were replaced with constants of the same shape. In which
  // case, we can safely erase the callOp and the manual computation body
  // function.
  if (callOp.use_empty() && !callOp->getResults().empty()) {
    rewriter.eraseOp(callOp);
    return mlir::success();
  }

  // NOTE: if the original `ManualComputationOp` had no operands (results),
  // then a @GlobalToLocalShape (@LocalToGlobalShape) custom call won't be
  // present. So we have to take the operands/results of the newly created
  // `ManualComputationOp` differently depending on whether the original had
  // operands/results.
  CustomCallOp globalToLocalShape;
  SmallVector<mlir::Value> operands(callOp.getOperands());
  if (!operands.empty()) {
    // An input to `sdy.manual_computation` can have a dimension of size 0
    // (i.e. 0 num-elements), in which case, the corresponding result of
    // `GlobalToLocalShape` custom call would be replaced with a constant of
    // the same shape. Therefore, we skip such operands until we find the
    // first one that is produced by the custom call.
    auto customCallResIt = llvm::find_if(operands, [](mlir::Value operand) {
      return operand.getDefiningOp<CustomCallOp>();
    });
    if (customCallResIt == operands.end()) {
      return callOp->emitOpError("expected at least one operand of ")
             << callOp.getCalleeAttr() << " to be produced by a "
             << kGlobalToLocalShapeCallTargetName << " CustomCallOp";
    }
    globalToLocalShape = (*customCallResIt).getDefiningOp<CustomCallOp>();
    CHECK_EQ(globalToLocalShape.getCallTargetName(),
             kGlobalToLocalShapeCallTargetName);
    operands.assign(globalToLocalShape->operand_begin(),
                    globalToLocalShape->operand_end());
  }

  mlir::TypeRange resultTypes = callOp->getResultTypes();
  CustomCallOp localToGlobalShape;
  if (!resultTypes.empty()) {
    // Same as above, a result of `sdy.manual_computation` can have a
    // dimension of size 0, in which case, the corresponding result of
    // `@xla.sdy.manual_computation_body` call would be replaced with a
    // constant. Therefore, we check the first use rather than first result.
    CHECK(!callOp->use_empty());
    localToGlobalShape = mlir::dyn_cast<CustomCallOp>(*callOp->user_begin());
    if (!localToGlobalShape) {
      return callOp->emitOpError("expected the first use of ")
             << callOp.getCalleeAttr() << " to be a "
             << kLocalToGlobalShapeCallTargetName << " CustomCallOp";
    }
    CHECK_EQ(localToGlobalShape.getCallTargetName(),
             kLocalToGlobalShapeCallTargetName);
    resultTypes = localToGlobalShape->getResultTypes();
  }

  MLIRContext* context = rewriter.getContext();
  sdy::TensorShardingPerValueAttr inShardings =
      sdy::TensorShardingPerValueAttr::get(context, {});
  sdy::TensorShardingPerValueAttr outShardings =
      sdy::TensorShardingPerValueAttr::get(context, {});
  sdy::ManualAxesAttr manualAxes = sdy::ManualAxesAttr::get(context, {});

  auto setShardingAttrs = [&manualAxes](
                              CustomCallOp customCallOp,
                              sdy::TensorShardingPerValueAttr& shardings,
                              llvm::StringRef shardingAttrName) {
    if (!customCallOp) {
      return;
    }

    if (mlir::DictionaryAttr frontendAttrs = getFrontendAttrs(customCallOp)) {
      if (hasKey(frontendAttrs, shardingAttrName)) {
        shardings = parseStringAttr<sdy::TensorShardingPerValueAttr>(
            frontendAttrs, shardingAttrName);
      }
      if (manualAxes.empty() && hasKey(frontendAttrs, kManualAxes)) {
        manualAxes =
            parseStringAttr<sdy::ManualAxesAttr>(frontendAttrs, kManualAxes);
      }
    }
  };

  setShardingAttrs(globalToLocalShape, inShardings, kInShardings);
  setShardingAttrs(localToGlobalShape, outShardings, kOutShardings);

  // Under HloShardingV3 the shardings and manual axes round trip as native
  // attributes rather than frontend attributes, so read them directly.
  if (outShardings.empty() && localToGlobalShape) {
    // `LocalToGlobalShape` produces the global tensors, so its own sharding is
    // the global out shardings.
    if (auto sharding =
            localToGlobalShape->getAttrOfType<sdy::TensorShardingPerValueAttr>(
                sdy::kShardingAttr)) {
      outShardings = sharding;
    }
  }

  if (manualAxes.empty()) {
    // A manual computation without operands has no `GlobalToLocalShape`, in
    // which case the body call op is the only carrier of the manual axes.
    for (Operation* op :
         {globalToLocalShape.getOperation(), callOp.getOperation()}) {
      auto axes =
          op ? op->getAttrOfType<sdy::ManualAxesAttr>(kManualAxes) : nullptr;
      if (axes && !axes.empty()) {
        manualAxes = axes;
        break;
      }
    }
  }

  if (inShardings.empty() && globalToLocalShape) {
    SmallVector<sdy::TensorShardingAttr> globalInShardings =
        takeGlobalInShardings(globalToLocalShape, rewriter);
    if (!globalInShardings.empty()) {
      inShardings =
          sdy::TensorShardingPerValueAttr::get(context, globalInShardings);
      // `takeGlobalInShardings` rewired `globalToLocalShape` past the wrappers.
      operands.assign(globalToLocalShape->operand_begin(),
                      globalToLocalShape->operand_end());
    }
  }

  auto manualComputationOp =
      rewriter.replaceOpWithNewOp<sdy::ManualComputationOp>(
          callOp, resultTypes, operands, inShardings, outShardings, manualAxes);
  manualComputationOp->setAttr(sdy::kOriginalFuncName,
                               sdy::getOriginalFuncName(shmapBodyFunc));
  sdy::inlineRegionAndConvertTerminatorOp<sdy::ReturnOp>(
      shmapBodyFunc.getBody(), manualComputationOp.getRegion(), rewriter);
  if (localToGlobalShape) {
    rewriter.replaceAllUsesWith(localToGlobalShape.getResults(),
                                manualComputationOp->getResults());
  }
  return mlir::success();
}

SmallVector<sdy::AxisRefAttr> getManualAxesList(
    ArrayRef<ArrayRef<sdy::AxisRefAttr>> manualAxesStack) {
  SmallVector<sdy::AxisRefAttr> manualAxesList;
  for (ArrayRef<sdy::AxisRefAttr> manualAxesRefs : manualAxesStack) {
    for (sdy::AxisRefAttr manualAxes : manualAxesRefs) {
      manualAxesList.push_back(manualAxes);
    }
  }
  return manualAxesList;
}

class SdyRoundTripShardMapImportPass
    : public mlir::PassWrapper<SdyRoundTripShardMapImportPass,
                               mlir::OperationPass<ModuleOp>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SdyRoundTripShardMapImportPass)

 private:
  void runOnOperation() final {
    ModuleOp module = getOperation();
    mlir::SymbolTableCollection symbolTableCollection;
    SymbolTable& symbolTable = symbolTableCollection.getSymbolTable(module);
    mlir::IRRewriter rewriter(module);

    if (!mlir::sdy::walkCalls(module, [&](CallOp callOp) {
          if (isManualComputation(callOp)) {
            rewriter.setInsertionPoint(callOp);
            if (mlir::failed(
                    rewriteManualComputation(callOp, rewriter, symbolTable))) {
              // TODO(enver): Return callOp.emitError direcly here and
              // elsewhere.
              callOp.emitError(
                  "failed to rewrite func.call to manual computation");
              return mlir::WalkResult::interrupt();
            }
          }
          return mlir::WalkResult::advance();
        })) {
      return signalPassFailure();
    }

    // Erase all `xla.sdy.GlobalToLocalShape` and `xla.sdy.LocalToGlobalShape`
    // custom calls.
    //
    // NOTE: In addition to the ones that were used by calls, at this point,
    // there may be stray `xla.sdy.GlobalToLocalShape` and
    // `xla.sdy.LocalToGlobalShape`, if the `@xla.sdy.manual_computation_body`
    // call was eliminated through DCE and the custom call uses were replaced
    // with constants as they had 0 elements, then it's safe to erase.
    module->walk([](CustomCallOp op) {
      if (op.getCallTargetName() == kGlobalToLocalShapeCallTargetName ||
          op.getCallTargetName() == kLocalToGlobalShapeCallTargetName) {
        CHECK(op.use_empty());
        op.erase();
      }
    });

    // Erase all manual computation func ops as now they have no call ops.
    for (FuncOp funcOp : llvm::make_early_inc_range(module.getOps<FuncOp>())) {
      StringRef funcName = funcOp.getName();
      if (isManualComputationOnName(funcName)) {
        symbolTable.erase(symbolTable.lookup(funcName));
      }
    }

    // Set func manual axes.
    sdy::iterateFuncs(
        module,
        [&](FuncOp funcOp) {
          SmallVector<ArrayRef<sdy::AxisRefAttr>> manualAxesStack;
          if (auto funcManualAxes = funcOp->getAttrOfType<sdy::ManualAxesAttr>(
                  sdy::kFuncManualAxes)) {
            manualAxesStack.push_back(funcManualAxes.getValue());
          }

          funcOp.walk<WalkOrder::PreOrder>([&](Operation* op) {
            if (auto manualComputationOp =
                    mlir::dyn_cast<sdy::ManualComputationOp>(op)) {
              manualAxesStack.push_back(manualComputationOp.getManualAxes());
            } else if (auto callOp = mlir::dyn_cast<CallOp>(op)) {
              if (!manualAxesStack.empty()) {
                FuncOp calledFuncOp =
                    sdy::getFuncOpOrDie(callOp.getCallee(), symbolTable);
                calledFuncOp->setAttr(
                    sdy::kFuncManualAxes,
                    sdy::ManualAxesAttr::get(
                        op->getContext(), getManualAxesList(manualAxesStack)));
              }
            } else if (op->hasTrait<mlir::OpTrait::IsTerminator>() &&
                       mlir::isa<sdy::ManualComputationOp>(op->getParentOp())) {
              manualAxesStack.pop_back();
            }
          });
        },
        /*preOrder=*/true);
  }

  StringRef getArgument() const override {
    return "xla-sdy-round-trip-shard-map-import";
  }

  StringRef getDescription() const override {
    return "converts a CallOp calling a @xla.sdy.manual_computation_body func, "
           "wrapped with a pair of `CustomCallOps` that change the shape of "
           "the arguments/results, to a ManualComputationOp. The in/out "
           "shardings and manual axes are read from frontend attrs, or, under "
           "HloShardingV3, from native attributes on the boundary ops and on "
           "the `@Sharding` custom calls wrapping the operands";
  }
  void getDependentDialects(mlir::DialectRegistry& registry) const final {
    registry.insert<sdy::SdyDialect>();
  }
};

}  // namespace

void registerSdyRoundTripShardMapImportPass() {
  mlir::registerPass(createSdyRoundTripShardMapImportPass);
}

std::unique_ptr<mlir::Pass> createSdyRoundTripShardMapImportPass() {
  return std::make_unique<SdyRoundTripShardMapImportPass>();
}

}  // namespace sdy
}  // namespace xla
