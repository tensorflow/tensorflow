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

#include "xla/service/spmd/shardy/stablehlo_round_trip/shard_map_export.h"

#include <cassert>
#include <cstdint>
#include <memory>
#include <tuple>
#include <utility>

#include "absl/log/check.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/ErrorHandling.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/TypeID.h"
#include "mlir/Support/WalkResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/InliningUtils.h"
#include "shardy/dialect/sdy/ir/constants.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/utils.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/mlir_hlo/mhlo/IR/hlo_ops.h"  // for CopyOp
#include "xla/service/spmd/shardy/constants.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace sdy {

namespace {

using ::mlir::ArrayRef;
using ::mlir::Attribute;
using ::mlir::MLIRContext;
using ::mlir::ModuleOp;
using ::mlir::Operation;
using ::mlir::OperationPass;
using ::mlir::SmallVector;
using ::mlir::StringAttr;
using ::mlir::StringRef;
using ::mlir::Value;
using ::mlir::func::CallOp;
using ::mlir::func::FuncOp;
using ::mlir::mhlo::CopyOp;
using ::mlir::stablehlo::CustomCallOp;

namespace sdy = ::mlir::sdy;

using sdy::AxisRefAttr;
using sdy::kShardingAttr;
using sdy::ManualAxesAttr;
using sdy::ManualComputationOp;
using sdy::MeshAttr;
using sdy::SdyDialect;
using sdy::TensorShardingAttr;
using sdy::TensorShardingPerValueAttr;

// Mapping from ManualComputationOp to all manual axes it's nested in.
using ManualComputationToParentManualAxes =
    llvm::SmallDenseMap<ManualComputationOp, SmallVector<AxisRefAttr>>;

// Cache key for deduplicating exported manual computation functions that
// originated from the same function and have matching manual axes, local
// signature, and in/out shardings. Matches `UnflattenCallGraphPass`: if
// propagation produced different interior shardings for the same boundary
// contract (e.g., via differing user priorities or auto-partitioning), reusing
// the first outlined body remains valid and trades those interior differences
// for deduplication without O(body size) IR comparison.
using ManualComputationKey = std::tuple<
    StringAttr /*originalFuncName*/, ManualAxesAttr /*regionManualAxes*/,
    mlir::FunctionType /*funcType*/, TensorShardingPerValueAttr /*inShardings*/,
    TensorShardingPerValueAttr /*outShardings*/>;
// Mapping from `ManualComputationKey` to the symbol name of the outlined
// `FuncOp` created for that manual computation body.
using ManualComputationCache =
    llvm::SmallDenseMap<ManualComputationKey, StringAttr>;

// Given an ManualComputationOp `op`, `op.getManualAxes()` is the local manual
// axes. `parent` is the manual axes of its parent ManualComputationOp,
// recursively. `region` is the concatenation of `parent` and
// `op.getManualAxes()`.
struct ManualAxesHierarchy {
  ArrayRef<AxisRefAttr> parent;
  SmallVector<AxisRefAttr> region;
};

ManualAxesHierarchy getManualAxesHierarchy(
    ManualComputationOp op,
    const ManualComputationToParentManualAxes& parentManualCompAxes,
    MeshAttr mesh) {
  ManualAxesHierarchy hierarchy;

  if (auto parentManualAxes = parentManualCompAxes.find(op);
      parentManualAxes != parentManualCompAxes.end()) {
    hierarchy.parent = parentManualAxes->getSecond();
  }

  hierarchy.region = SmallVector<AxisRefAttr>(hierarchy.parent.begin(),
                                              hierarchy.parent.end());
  hierarchy.region.append(op.getManualAxes().begin(), op.getManualAxes().end());
  sdy::sortAndMergeAxes(hierarchy.region, mesh);
  return hierarchy;
}

// Returns the first sharding of `op`. If there are no in/out shardings, returns
// nullptr.
TensorShardingAttr getFirstSharding(ManualComputationOp op) {
  auto inOutShardings = llvm::concat<const TensorShardingAttr>(
      op.getInShardings().getShardings(), op.getOutShardings().getShardings());
  if (inOutShardings.begin() == inOutShardings.end()) {
    return nullptr;
  }
  return *inOutShardings.begin();
}

TensorShardingAttr getFullyClosedSharding(MLIRContext* context, mlir::Type type,
                                          Attribute meshOrRef) {
  int64_t rank = 0;
  if (auto tensorType = mlir::dyn_cast_or_null<mlir::ShapedType>(type);
      tensorType && tensorType.hasRank()) {
    rank = tensorType.getRank();
  }
  return TensorShardingAttr::getFullyReplicated(context, rank, meshOrRef,
                                                /*isClosed=*/true);
}

// Builds a closed `TensorSharding` for each type in `types` locally to avoid
// depending on Shardy's Attribute overload which might not be rolled yet.
SmallVector<TensorShardingAttr> getFullyClosedShardings(MLIRContext* context,
                                                        mlir::TypeRange types,
                                                        Attribute meshOrRef) {
  SmallVector<TensorShardingAttr> shardings;
  shardings.reserve(types.size());
  for (mlir::Type type : types) {
    shardings.push_back(getFullyClosedSharding(context, type, meshOrRef));
  }
  return shardings;
}

void setFullyClosedShardingsIfMissing(Operation* op, Attribute meshOrRef) {
  MLIRContext* context = op->getContext();
  if (!op->hasAttrOfType<TensorShardingPerValueAttr>(kShardingAttr)) {
    SmallVector<TensorShardingAttr> shardings =
        getFullyClosedShardings(context, op->getResultTypes(), meshOrRef);
    if (shardings.empty() && !op->hasTrait<mlir::OpTrait::IsTerminator>()) {
      shardings = {TensorShardingAttr::getFullyReplicated(
          context, /*rank=*/0, meshOrRef, /*isClosed=*/true)};
    }
    sdy::setShardings(op, shardings);
  }
}

// Returns true if `sharding` is missing or uses a different mesh, verifying
// that any other mesh has size 1 (including empty and single-device meshes).
bool shouldReplaceWithManualMesh(TensorShardingAttr sharding,
                                 Attribute meshOrRef,
                                 const mlir::SymbolTable& symbolTable) {
  // TODO(b/415378067). Polish how we handle shardings with different meshes.
  if (!sharding) {
    return true;
  }
  if (sharding.getMeshOrRef() == meshOrRef) {
    return false;
  }
  MeshAttr otherMesh = sharding.getMesh(symbolTable);
  CHECK(otherMesh);
  if (otherMesh == sdy::getMeshOrLookup(symbolTable, meshOrRef)) {
    return false;
  }
  CHECK_EQ(otherMesh.getTotalSize(), 1);
  return true;
}

void setOpManualAxes(Operation* op, ManualAxesAttr manualAxes,
                     Attribute meshOrRef,
                     const mlir::SymbolTable& symbolTable) {
  ArrayRef<TensorShardingAttr> shardings = sdy::getShardings(op);
  SmallVector<TensorShardingAttr> updatedShardings;
  for (auto [index, opSharding] : llvm::enumerate(shardings)) {
    if (shouldReplaceWithManualMesh(opSharding, meshOrRef, symbolTable)) {
      if (updatedShardings.empty()) {
        updatedShardings.assign(shardings.begin(), shardings.end());
      }
      mlir::Type resultType = index < op->getNumResults()
                                  ? op->getResult(index).getType()
                                  : mlir::Type();
      updatedShardings[index] =
          getFullyClosedSharding(op->getContext(), resultType, meshOrRef);
    }
  }
  if (!updatedShardings.empty()) {
    sdy::setShardings(op, updatedShardings);
  } else {
    setFullyClosedShardingsIfMissing(op, meshOrRef);
  }
  op->setAttr(kManualAxes, manualAxes);
}

void setManualAxesForOpsInBody(
    ManualComputationOp op, const mlir::SymbolTable& symbolTable,
    ManualComputationToParentManualAxes& parentManualCompAxes);

void setFuncManualAxesRecursively(
    FuncOp funcOp, ManualAxesAttr manualAxes, Attribute meshOrRef,
    const mlir::SymbolTable& symbolTable,
    ManualComputationToParentManualAxes& parentManualCompAxes);

mlir::WalkResult setManualAxes(
    Operation* op, ManualAxesAttr manualAxes, Attribute meshOrRef,
    const mlir::SymbolTable& symbolTable,
    ManualComputationToParentManualAxes& parentManualCompAxes) {
  if (auto manualCompOp = mlir::dyn_cast<ManualComputationOp>(op)) {
    // Record parent manual axes for this manualCompOp and process its body.
    parentManualCompAxes[manualCompOp].assign(manualAxes.getValue().begin(),
                                              manualAxes.getValue().end());
    setManualAxesForOpsInBody(manualCompOp, symbolTable, parentManualCompAxes);
    return mlir::WalkResult::skip();
  }
  if (!mlir::isa<FuncOp, mlir::func::ReturnOp>(op)) {
    setOpManualAxes(op, manualAxes, meshOrRef, symbolTable);
  }
  if (CallOp callOp = mlir::dyn_cast<CallOp>(op)) {
    FuncOp funcOp = symbolTable.lookup<FuncOp>(callOp.getCallee());
    CHECK(funcOp) << "Failed to lookup function: " << callOp.getCallee().str();
    setFuncManualAxesRecursively(funcOp, manualAxes, meshOrRef, symbolTable,
                                 parentManualCompAxes);
  }
  return mlir::WalkResult::advance();
}

void setFuncManualAxesRecursively(
    FuncOp funcOp, ManualAxesAttr manualAxes, Attribute meshOrRef,
    const mlir::SymbolTable& symbolTable,
    ManualComputationToParentManualAxes& parentManualCompAxes) {
  auto setDefaultShardingAndManualAxes = [&](ArrayRef<mlir::Type> types) {
    return [&, types](mlir::NamedAttrList& attrs, int64_t index) {
      bool changed = false;
      auto sharding =
          mlir::dyn_cast_or_null<TensorShardingAttr>(attrs.get(kShardingAttr));
      if (shouldReplaceWithManualMesh(sharding, meshOrRef, symbolTable)) {
        attrs.set(kShardingAttr,
                  TensorShardingAttr::getFullyReplicated(
                      funcOp->getContext(),
                      mlir::sdy::getTensorRank(types[index]), meshOrRef,
                      /*isClosed=*/true));
        changed = true;
      }
      if (attrs.get(kManualAxes) != manualAxes) {
        attrs.set(kManualAxes, manualAxes);
        changed = true;
      }
      return changed;
    };
  };
  sdy::modifyAllArgAttrs(
      funcOp, setDefaultShardingAndManualAxes(funcOp.getArgumentTypes()));
  sdy::modifyAllResultAttrs(
      funcOp, setDefaultShardingAndManualAxes(funcOp.getResultTypes()));

  // Walk in preorder of blocks in order to stop walks on manual computations.
  funcOp->walk<mlir::WalkOrder::PreOrder>([&](Operation* op) {
    return setManualAxes(op, manualAxes, meshOrRef, symbolTable,
                         parentManualCompAxes);
  });
}

// Sets the manual axes of all operations in `op`'s body.
void setManualAxesForOpsInBody(
    ManualComputationOp op, const mlir::SymbolTable& symbolTable,
    ManualComputationToParentManualAxes& parentManualCompAxes) {
  TensorShardingAttr sharding = getFirstSharding(op);
  if (!sharding) {
    // If there are no in/out shardings, op.getManualAxes() must be empty. We do
    // not need to set the manual axes of the body.
    return;
  }

  MeshAttr mesh = sharding.getMesh(symbolTable);
  CHECK(mesh);

  ManualAxesHierarchy manualAxes =
      getManualAxesHierarchy(op, parentManualCompAxes, mesh);
  if (manualAxes.region.empty()) {
    return;
  }

  MLIRContext* context = op.getContext();
  Attribute meshOrRef = sharding.getMeshOrRef();
  ManualAxesAttr manualAxesAttr =
      ManualAxesAttr::get(context, manualAxes.region);

  // Set the manual axes of all operations in the body.
  op.getBody().front().walk<mlir::WalkOrder::PreOrder>(
      [&](Operation* opInBody) {
        return setManualAxes(opInBody, manualAxesAttr, meshOrRef, symbolTable,
                             parentManualCompAxes);
      });
}

void setNonEmptyManualAxes(Operation* op, ManualAxesAttr manualAxesAttr) {
  if (!manualAxesAttr.empty()) {
    op->setAttr(kManualAxes, manualAxesAttr);
  }
}

// Creates a sharding constraint op. If `createHloShardingConstraints` is true,
// creates a `stablehlo.custom_call` op with `call_target_name` equal to
// "Sharding", otherwise creates a `mhlo.copy` op.
Operation* createShardingConstraint(mlir::IRRewriter& rewriter,
                                    mlir::Location loc, Value value,
                                    bool createHloShardingConstraints) {
  if (createHloShardingConstraints) {
    auto customCallOp =
        CustomCallOp::create(rewriter, loc, value.getType(), value);
    customCallOp.setCallTargetName(kShardingCustomCallTargetName);
    return customCallOp;
  }
  return CopyOp::create(rewriter, loc, value);
}

// Outlines the body of `op` into a private `FuncOp` with the given local
// `funcType` and cumulative `regionManualAxesAttr`, returning its symbol name.
StringAttr outlineManualComputationBody(ManualComputationOp op,
                                        mlir::IRRewriter& rewriter,
                                        mlir::SymbolTable& symbolTable,
                                        mlir::FunctionType funcType,
                                        ArrayRef<AxisRefAttr> regionManualAxes,
                                        ManualAxesAttr regionManualAxesAttr,
                                        MeshAttr mesh) {
  rewriter.setInsertionPointToEnd(
      &op->getParentOfType<ModuleOp>().getRegion().front());
  auto funcOp = FuncOp::create(rewriter, op.getLoc(),
                               kInlineableManualComputationFuncName, funcType);
  funcOp.setVisibility(mlir::SymbolTable::Visibility::Private);
  StringAttr funcName = symbolTable.insert(funcOp);
  sdy::inlineRegionAndConvertTerminatorOp<mlir::func::ReturnOp>(
      op.getBody(), funcOp.getBody());
  auto setShardingAndManualAxes = [&](ArrayRef<TensorShardingAttr> shardings) {
    return [&, shardings](mlir::NamedAttrList& attrs, int64_t index) {
      if (TensorShardingAttr sharding = shardings[index]) {
        attrs.set(kShardingAttr,
                  eraseManualAxes(sharding, regionManualAxes, mesh));
        if (!regionManualAxesAttr.empty()) {
          attrs.set(kManualAxes, regionManualAxesAttr);
        }
        return true;
      }
      return false;
    };
  };
  sdy::modifyAllArgAttrs(
      funcOp, setShardingAndManualAxes(op.getInShardings().getShardings()));
  sdy::modifyAllResultAttrs(
      funcOp, setShardingAndManualAxes(op.getOutShardings().getShardings()));
  return funcName;
}

// Returns the symbol name of an existing outlined `FuncOp` matching `op` in
// `manualCompCache`, or outlines `op`'s body into a new `FuncOp` and caches it
// if `op` has an `sdy.original_func_name` attribute.
StringAttr getOrOutlineManualComputationBody(
    ManualComputationOp op, mlir::IRRewriter& rewriter,
    mlir::SymbolTable& symbolTable, mlir::FunctionType funcType,
    ArrayRef<AxisRefAttr> regionManualAxes, ManualAxesAttr regionManualAxesAttr,
    MeshAttr mesh, ManualComputationCache& manualCompCache) {
  auto originalFuncName = op->getAttrOfType<StringAttr>(sdy::kOriginalFuncName);
  if (!originalFuncName) {
    return outlineManualComputationBody(op, rewriter, symbolTable, funcType,
                                        regionManualAxes, regionManualAxesAttr,
                                        mesh);
  }
  ManualComputationKey cacheKey{originalFuncName, regionManualAxesAttr,
                                funcType, op.getInShardings(),
                                op.getOutShardings()};
  auto [it, inserted] = manualCompCache.try_emplace(cacheKey);
  if (inserted) {
    it->second = outlineManualComputationBody(op, rewriter, symbolTable,
                                              funcType, regionManualAxes,
                                              regionManualAxesAttr, mesh);
  }
  return it->second;
}

// Converts `op` to the pattern that XLA recognizes.
//
// The pattern is:
// 1. Sharding-constraint for each operand.
// 2. CustomCall @SPMDFullToShardShape for each operand.
// 3. Inline the body.
// 4. Sharding-constraint for each result.
// 5. CustomCall @SPMDShardToFullShape for each result.
//
// The shardings and manual axes of the sharding-constraints and CustomCall ops
// are set based on the in/out shardings of `op`.
//
// If `createHloShardingConstraints` is true, the sharding-constraints are
// @Sharding custom calls, otherwise they MHLO copy ops.
void convertManualComputationOp(
    ManualComputationOp op,
    const ManualComputationToParentManualAxes& parentManualCompAxes,
    mlir::SymbolTable& symbolTable, bool createHloShardingConstraints,
    ManualComputationCache& manualCompCache) {
  MLIRContext* context = op.getContext();
  mlir::IRRewriter rewriter(op);
  TensorShardingAttr sharding = getFirstSharding(op);
  if (!sharding) {
    // If there are no in/out shardings, op.getManualAxes() must be empty. We
    // directly inline the body and erase the op.
    rewriter.eraseOp(sdy::getBodyTerminator(op));
    rewriter.inlineBlockBefore(&op.getBody().front(), op, op.getOperands());
    rewriter.eraseOp(op);
    return;
  }

  // For a ManualComputationOp, all in/out shardings, shardings in the body,
  // and manual axes must refer to the same mesh.
  MeshAttr mesh = sharding.getMesh(symbolTable);
  CHECK(mesh);

  // The axes that are manual inside `op`'s region.
  ManualAxesHierarchy manualAxes =
      getManualAxesHierarchy(op, parentManualCompAxes, mesh);
  ManualAxesAttr parentManualAxesAttr =
      ManualAxesAttr::get(context, manualAxes.parent);
  ManualAxesAttr regionManualAxesAttr =
      ManualAxesAttr::get(context, manualAxes.region);

  mlir::Location loc = op.getLoc();
  // Add sharding-constraint and custom_call @SPMDFullToShardShape for each
  // operand.
  SmallVector<Value> fullToShardResults;
  for (auto [globalOperand, localArgumentType, inSharding] :
       llvm::zip_equal(op.getOperands(), op.getBody().getArgumentTypes(),
                       op.getInShardings().getShardings())) {
    if (!mlir::isa<mlir::ShapedType>(localArgumentType)) {
      fullToShardResults.push_back(globalOperand);
      continue;
    }
    Operation* shardingConstraint = createShardingConstraint(
        rewriter, loc, globalOperand, createHloShardingConstraints);
    sdy::setShardings(shardingConstraint, inSharding);
    setNonEmptyManualAxes(shardingConstraint, parentManualAxesAttr);

    auto fullToShard = CustomCallOp::create(rewriter, loc, localArgumentType,
                                            shardingConstraint->getResult(0));
    fullToShard.setCallTargetName(kSPMDFullToShardShapeCallTargetName);
    sdy::setShardings(fullToShard,
                      eraseManualAxes(inSharding, manualAxes.region, mesh));
    setNonEmptyManualAxes(fullToShard, regionManualAxesAttr);

    fullToShardResults.push_back(fullToShard.getResult(0));
  }

  Operation* terminator = sdy::getBodyTerminator(op);
  mlir::FunctionType funcType = rewriter.getFunctionType(
      op.getBody().getArgumentTypes(), terminator->getOperandTypes());
  StringAttr funcName = getOrOutlineManualComputationBody(
      op, rewriter, symbolTable, funcType, manualAxes.region,
      regionManualAxesAttr, mesh, manualCompCache);

  rewriter.setInsertionPointAfter(op);
  auto callOp = CallOp::create(rewriter, loc, funcType.getResults(), funcName,
                               fullToShardResults);
  setNonEmptyManualAxes(callOp, regionManualAxesAttr);

  SmallVector<TensorShardingAttr> erasedManualAxisOutShardings;
  erasedManualAxisOutShardings.reserve(op.getNumResults());
  // Add custom_call @SPMDShardToFullShape and sharding-constraint for each
  // operand of terminator.
  for (auto [localResult, oldResult, outSharding] :
       llvm::zip_equal(callOp->getResults(), op.getResults(),
                       op.getOutShardings().getShardings())) {
    erasedManualAxisOutShardings.push_back(
        eraseManualAxes(outSharding, manualAxes.region, mesh));
    if (!mlir::isa<mlir::ShapedType>(oldResult.getType())) {
      oldResult.replaceAllUsesWith(localResult);
      continue;
    }
    Operation* shardingConstraint = createShardingConstraint(
        rewriter, loc, localResult, createHloShardingConstraints);
    sdy::setShardings(shardingConstraint, erasedManualAxisOutShardings.back());
    setNonEmptyManualAxes(shardingConstraint, regionManualAxesAttr);

    auto shardToFull = CustomCallOp::create(rewriter, loc, oldResult.getType(),
                                            shardingConstraint->getResult(0));
    shardToFull.setCallTargetName(kSPMDShardToFullShapeCallTargetName);
    sdy::setShardings(shardToFull, outSharding);
    setNonEmptyManualAxes(shardToFull, parentManualAxesAttr);

    oldResult.replaceAllUsesWith(shardToFull.getResult(0));
  }

  setShardings(callOp, erasedManualAxisOutShardings);
  rewriter.eraseOp(op);
}

class ShardMapExportPass
    : public mlir::PassWrapper<ShardMapExportPass, OperationPass<ModuleOp>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ShardMapExportPass)

  explicit ShardMapExportPass(bool createHloShardingConstraints) {
    this->createHloShardingConstraints = createHloShardingConstraints;
  }

  ShardMapExportPass() = default;

  explicit ShardMapExportPass(const ShardMapExportPass& other) {
    this->createHloShardingConstraints = other.createHloShardingConstraints;
  }

 private:
  void runOnOperation() final {
    ManualComputationToParentManualAxes parentManualCompAxes;
    ModuleOp module = getOperation();
    mlir::SymbolTable symbolTable(module);
    // Need to go from parent into child/nested `ManualComputationOp`s in order
    // to make sure we have the latest `parentManualCompAxes`, so do a pre-order
    // walk.
    module->walk<mlir::WalkOrder::PreOrder>([&](ManualComputationOp op) {
      if (auto parentOp = op->getParentOfType<ManualComputationOp>()) {
        SmallVector<AxisRefAttr> parentAxes;
        if (auto it = parentManualCompAxes.find(parentOp);
            it != parentManualCompAxes.end()) {
          parentAxes = it->second;
        }
        parentAxes.append(parentOp.getManualAxes().begin(),
                          parentOp.getManualAxes().end());
        if (TensorShardingAttr sharding = getFirstSharding(op)) {
          if (MeshAttr mesh = sharding.getMesh(symbolTable)) {
            sdy::sortAndMergeAxes(parentAxes, mesh);
          }
        }
        parentManualCompAxes[op] = std::move(parentAxes);
      }
      setManualAxesForOpsInBody(op, symbolTable, parentManualCompAxes);
    });

    // Need to do a separate post order walk to inline the
    // `ManualComputationOp`s. Inlining causes the walk order to change, which
    // invalidates the existing walk if it were a pre-order walk like the one
    // above.
    ManualComputationCache manualCompCache;
    module->walk([&](ManualComputationOp op) {
      convertManualComputationOp(op, parentManualCompAxes, symbolTable,
                                 createHloShardingConstraints, manualCompCache);
    });
  }

  StringRef getArgument() const override {
    return "xla-sdy-stablehlo-round-trip-shard-map-export";
  }

  StringRef getDescription() const override {
    return "Replaces sdy::ManualComputationOp with the pattern that XLA "
           "recognizes.";
  }

  void getDependentDialects(mlir::DialectRegistry& registry) const final {
    registry.insert<SdyDialect, mlir::mhlo::MhloDialect,
                    mlir::stablehlo::StablehloDialect>();
  }

  Option<bool> createHloShardingConstraints{
      *this, "create-hlo-sharding-constraints",
      llvm::cl::desc(
          "Whether to create @Sharding custom calls or MHLO copy ops."),
      llvm::cl::init(false)};
};

}  // namespace

std::unique_ptr<mlir::Pass> createStablehloRoundTripShardMapExportPass(
    bool createHloShardingConstraints) {
  return std::make_unique<ShardMapExportPass>(createHloShardingConstraints);
}

void registerStablehloRoundTripShardMapExportPass() {
  mlir::registerPass(std::make_unique<ShardMapExportPass>);
}

}  // namespace sdy
}  // namespace xla
