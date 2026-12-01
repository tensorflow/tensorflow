/* Copyright 2025 The OpenXLA Authors.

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

#include "xla/service/spmd/shardy/stablehlo_round_trip/export_manual_reduction_collectives.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <utility>

#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/strings/string_view.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/CommandLine.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Iterators.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/TypeID.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/utils.h"
#include "shardy/dialect/sdy/transforms/export/utils.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/mlir_hlo/mhlo/IR/hlo_ops.h"  // for CopyOp
#include "xla/service/spmd/shardy/utils.h"

namespace xla {
namespace sdy {

namespace {

namespace sdy = ::mlir::sdy;
namespace stablehlo = ::mlir::stablehlo;

using ::mlir::ArrayRef;
using ::mlir::DenseIntElementsAttr;
using ::mlir::ModuleOp;
using ::mlir::OpBuilder;
using ::mlir::OperationPass;
using ::mlir::Pass;
using ::mlir::PassWrapper;
using ::mlir::RankedTensorType;
using ::mlir::SmallVector;
using ::mlir::StringRef;
using ::mlir::Value;

using ::mlir::sdy::AxisRefAttr;
using ::mlir::sdy::AxisRefListAttr;
using ::mlir::sdy::ManualComputationOp;
using ::mlir::sdy::MeshAttr;
using ::mlir::sdy::TensorShardingAttr;

inline constexpr absl::string_view kNonDivisibleShardingError =
    "Non-divisible sharding with unreduced axes isn't supported. Please file a "
    "bug with a reproducer.";

// Returns the channel ID after the maximum channel ID in the given `moduleOp`.
// TODO(b/419222666): remove dependency on `channel_handle` attribute name.
int64_t getNextChannelId(ModuleOp moduleOp) {
  int64_t maxChannelId = 0;
  moduleOp->walk([&](mlir::Operation* op) {
    if (auto channelHandle =
            op->getAttrOfType<stablehlo::ChannelHandleAttr>("channel_handle")) {
      maxChannelId = std::max(maxChannelId, channelHandle.getHandle());
    }
  });
  return maxChannelId + 1;
}

template <class CollectiveTy>
bool inputHasUnreducedAxes(CollectiveTy collective) {
  if (auto sharding = sdy::getSharding(collective.getTensor());
      sharding && !sharding.getUnreducedAxes().empty()) {
    return true;
  }
  return false;
}

// Creates a manual computation, with all axes in `mesh` as manual, and
// populates its body via the `bodyPopulator` function.
// If the input shape is non-divisible along any sharded axis, pads the input
// to divisible shape prior to the manual computation and slices the result
// back.
Value createFullyManualComputation(
    mlir::Location loc, Value input, TensorShardingAttr outSharding,
    MeshAttr mesh, OpBuilder& builder, ArrayRef<AxisRefAttr> unreducedAxes,
    sdy::ReductionOp reductionOp,
    std::function<Value(mlir::BlockArgument arg, OpBuilder& blockBuilder,
                        RankedTensorType paddedGlobalType)>
        bodyPopulator) {
  SmallVector<AxisRefAttr> allMeshAxes;
  allMeshAxes.reserve(mesh.getAxes().size());
  for (sdy::MeshAxisAttr axis : mesh.getAxes()) {
    allMeshAxes.push_back(
        AxisRefAttr::get(builder.getContext(), axis.getName()));
  }
  SmallVector<AxisRefAttr> boundManualAxes;
  if (mlir::Block* block = builder.getInsertionBlock()) {
    for (mlir::Operation* parentOp = block->getParentOp(); parentOp != nullptr;
         parentOp = parentOp->getParentOp()) {
      if (auto parentManual = mlir::dyn_cast<ManualComputationOp>(parentOp)) {
        llvm::append_range(boundManualAxes, parentManual.getManualAxes());
      }
    }
  }
  SmallVector<AxisRefAttr> manualAxes =
      sdy::getAxisSetDiff(allMeshAxes, boundManualAxes, mesh);
  TensorShardingAttr inSharding = sdy::getOrCreateSharding(input, mesh);
  if (!unreducedAxes.empty()) {
    inSharding = inSharding.replaceUnreducedAxes(unreducedAxes, reductionOp);
  }

  auto globalType = mlir::dyn_cast<RankedTensorType>(input.getType());
  CHECK(globalType);

  RankedTensorType paddedGlobalType =
      sdy::getDivisiblePaddedType(globalType, inSharding, outSharding, mesh);

  Value manualInput = input;
  if (paddedGlobalType != globalType) {
    mlir::Attribute identityAttr = sdy::getReductionIdentityAttr(
        globalType.getElementType(), reductionOp, builder);
    CHECK(identityAttr) << "Unsupported element type for reduction padding";
    auto scalarType = RankedTensorType::get({}, globalType.getElementType());
    Value paddingVal = stablehlo::ConstantOp::create(
        builder, loc, mlir::DenseElementsAttr::get(scalarType, identityAttr));
    manualInput = sdy::padHighSideToType(loc, input, paddedGlobalType,
                                         inSharding, builder, paddingVal);
  }

  auto op =
      ManualComputationOp::create(builder, loc, paddedGlobalType, manualInput,
                                  inSharding, outSharding, manualAxes);

  mlir::Block& block = op.getBody().emplaceBlock();
  auto localType = inSharding.getLocalTensorType(paddedGlobalType, mesh,
                                                 /*allowNonDivisible=*/false);
  CHECK(localType) << kNonDivisibleShardingError;

  OpBuilder blockBuilder = OpBuilder::atBlockBegin(&block);
  sdy::ReturnOp::create(
      blockBuilder, loc,
      bodyPopulator(block.addArgument(localType, input.getLoc()), blockBuilder,
                    paddedGlobalType));

  return sdy::sliceHighSideToType(loc, op.getResult(0), globalType, outSharding,
                                  builder);
}

void convertAllReduce(sdy::AllReduceOp op, int64_t channelId,
                      mlir::IRRewriter& rewriter) {
  MeshAttr mesh = op.getOutSharding().getMesh(op);
  rewriter.setInsertionPoint(op);
  Value manualComputation = createFullyManualComputation(
      op.getLoc(), op.getTensor(), op.getOutSharding(), mesh, rewriter,
      /*unreducedAxes=*/{}, op.getReductionOp(),
      [&](mlir::BlockArgument arg, OpBuilder& blockBuilder,
          RankedTensorType /*paddedGlobalType*/) {
        // Channel type is DEVICE_TO_DEVICE.
        auto channelHandle = stablehlo::ChannelHandleAttr::get(
            op->getContext(), /*handle=*/channelId, /*type=*/1);
        // Setting `use_global_device_ids=true` as we are targeting the
        // `CollectiveOpGroupMode::kFlattenedID` mode.
        auto newAllReduce = stablehlo::AllReduceOp::create(
            blockBuilder, op.getLoc(), arg.getType(), arg,
            getReplicaGroups(op.getReductionAxesAttr(), mesh, blockBuilder),
            channelHandle,
            /*use_global_device_ids=*/true);
        // No need to add a sharding to the all-reduce, since it's inside a
        // fully manual computation.
        switch (op.getReductionOp()) {
          case sdy::ReductionOp::SUM:
            stablehlo::buildReduceBody<stablehlo::AddOp>(
                mlir::cast<mlir::ShapedType>(arg.getType()).getElementType(),
                newAllReduce.getComputation(), blockBuilder);
            break;
          case sdy::ReductionOp::MAX:
            stablehlo::buildReduceBody<stablehlo::MaxOp>(
                mlir::cast<mlir::ShapedType>(arg.getType()).getElementType(),
                newAllReduce.getComputation(), blockBuilder);
            break;
          case sdy::ReductionOp::MIN:
            stablehlo::buildReduceBody<stablehlo::MinOp>(
                mlir::cast<mlir::ShapedType>(arg.getType()).getElementType(),
                newAllReduce.getComputation(), blockBuilder);
            break;
        }
        return newAllReduce.getResult(0);
      });
  rewriter.replaceOp(op, manualComputation);
}

int64_t convertReduceScatter(sdy::ReduceScatterOp op, int64_t nextChannelId,
                             mlir::IRRewriter& rewriter) {
  MeshAttr mesh = op.getOutSharding().getMesh(op);
  rewriter.setInsertionPoint(op);
  SmallVector<AxisRefAttr> unreducedAxes;
  for (mlir::Attribute dimAxesAttr : op.getReduceScatterAxes()) {
    if (auto dimAxes = mlir::dyn_cast<AxisRefListAttr>(dimAxesAttr)) {
      llvm::append_range(unreducedAxes, dimAxes.getValue());
    }
  }
  sortAndMergeAxes(unreducedAxes, mesh);
  Value manualComputation = createFullyManualComputation(
      op.getLoc(), op.getTensor(), op.getOutSharding(), mesh, rewriter,
      unreducedAxes, op.getReductionOp(),
      [&](mlir::BlockArgument arg, OpBuilder& blockBuilder,
          RankedTensorType /*paddedGlobalType*/) {
        Value curInput = arg;
        auto inputType = mlir::cast<RankedTensorType>(curInput.getType());
        SmallVector<int64_t> curShape = llvm::to_vector(inputType.getShape());
        for (auto [dim, reductionAxes] :
             llvm::enumerate(op.getReduceScatterAxes())) {
          if (reductionAxes.empty()) {
            continue;
          }
          DenseIntElementsAttr replicaGroups =
              getReplicaGroups(reductionAxes, mesh, blockBuilder);
          int64_t groupSize = replicaGroups.getShapedType().getShape().back();
          CHECK_EQ(curShape[dim] % groupSize, 0) << kNonDivisibleShardingError;
          curShape[dim] /= groupSize;
          // Channel type is DEVICE_TO_DEVICE.
          auto channelHandle = stablehlo::ChannelHandleAttr::get(
              op->getContext(), /*handle=*/nextChannelId++, /*type=*/1);
          // Setting `use_global_device_ids=true` as we are targeting the
          // `CollectiveOpGroupMode::kFlattenedID` mode.
          auto newReduceScatter = stablehlo::ReduceScatterOp::create(
              blockBuilder, op.getLoc(),
              RankedTensorType::get(curShape, inputType.getElementType()),
              curInput, dim, replicaGroups, channelHandle,
              /*use_global_device_ids=*/true);
          // No need to add a sharding to the reduce-scatter, since it's inside
          // a fully manual computation.
          switch (op.getReductionOp()) {
            case sdy::ReductionOp::SUM:
              stablehlo::buildReduceBody<stablehlo::AddOp>(
                  mlir::cast<mlir::ShapedType>(arg.getType()).getElementType(),
                  newReduceScatter.getComputation(), blockBuilder);
              break;
            case sdy::ReductionOp::MAX:
              stablehlo::buildReduceBody<stablehlo::MaxOp>(
                  mlir::cast<mlir::ShapedType>(arg.getType()).getElementType(),
                  newReduceScatter.getComputation(), blockBuilder);
              break;
            case sdy::ReductionOp::MIN:
              stablehlo::buildReduceBody<stablehlo::MinOp>(
                  mlir::cast<mlir::ShapedType>(arg.getType()).getElementType(),
                  newReduceScatter.getComputation(), blockBuilder);
              break;
          }
          curInput = newReduceScatter.getResult();
        }
        return curInput;
      });
  rewriter.replaceOp(op, manualComputation);
  return nextChannelId;
}

std::pair<llvm::StringMap<Value>, llvm::StringMap<Value>>
getAxesCoordinateAndSize(OpBuilder& builder, mlir::Location loc,
                         MeshAttr mesh) {
  Value partitionId = stablehlo::PartitionIdOp::create(builder, loc);
  Value currentRem = stablehlo::ConvertOp::create(
      builder, loc, RankedTensorType::get({}, builder.getIntegerType(32)),
      partitionId);
  llvm::StringMap<Value> axisSizes, axisCoordinates;
  for (sdy::MeshAxisAttr axis : llvm::reverse(mesh.getAxes())) {
    Value axisSize = stablehlo::ConstantOp::create(
        builder, loc, builder.getI32IntegerAttr(axis.getSize()));
    axisSizes[axis.getName()] = axisSize;
    axisCoordinates[axis.getName()] =
        stablehlo::RemOp::create(builder, loc, currentRem, axisSize);
    currentRem = stablehlo::DivOp::create(builder, loc, currentRem, axisSize);
  }
  return {axisCoordinates, axisSizes};
}

void convertShardedToUnreduced(sdy::ShardedToUnreducedOp op,
                               mlir::IRRewriter& rewriter) {
  TensorShardingAttr outSharding = op.getOutSharding();
  // We intentionally do not support non-sum reductions (e.g. `MAX`, `MIN`)
  // because the operation semantics are specific to `SUM` and are not intended
  // to be used with other reduction ops without an explicit use case.
  CHECK_EQ(outSharding.getReductionOp(), sdy::ReductionOp::SUM);
  MeshAttr mesh = outSharding.getMesh(op);
  // If the mesh does not have iota device ids, we need an extra step to convert
  // partition id to logical device id. We do not support this case for now.
  CHECK(mesh.getDeviceIds().empty());

  mlir::Location loc = op.getLoc();
  rewriter.setInsertionPoint(op);

  Value manualComputation = createFullyManualComputation(
      loc, op.getTensor(), outSharding, mesh, rewriter,
      /*unreducedAxes=*/{}, sdy::ReductionOp::SUM,
      [&](mlir::BlockArgument arg, OpBuilder& blockBuilder,
          RankedTensorType paddedGlobalType) {
        RankedTensorType inputType =
            mlir::cast<RankedTensorType>(arg.getType());
        RankedTensorType outputType =
            outSharding.getLocalTensorType(paddedGlobalType, mesh);

        Value zero = sdy::createZeroConstant(
            loc, RankedTensorType::get({}, outputType.getElementType()),
            blockBuilder);
        Value broadcast = stablehlo::BroadcastOp::create(
            blockBuilder, loc, outputType, zero, outputType.getShape());

        auto [axisCoordinates, axisSizes] =
            getAxesCoordinateAndSize(blockBuilder, loc, mesh);

        bool useI64 = sdy::requires64BitIndex(outputType);
        RankedTensorType offsetType = RankedTensorType::get(
            {}, sdy::getIndexOrOffsetType(blockBuilder, useI64));
        SmallVector<Value> offsets;
        offsets.reserve(outputType.getRank());
        Value zeroOffset =
            sdy::createScalarIntConstant(loc, offsetType, 0, blockBuilder);
        for (int64_t dim = 0; dim < outputType.getRank(); ++dim) {
          if (op.getAxes()[dim].empty()) {
            offsets.push_back(zeroOffset);
            continue;
          }

          Value offset, prevAxisSize;
          for (AxisRefAttr axis : op.getAxes()[dim].getValue()) {
            CHECK(!axis.getSubAxisInfo()) << "Sub-axes not supported in "
                                             "ShardedToUnreducedOp.";
            StringRef axisName = axis.getName();
            if (prevAxisSize == nullptr) {
              offset = axisCoordinates[axisName];
            } else {
              offset = stablehlo::MulOp::create(blockBuilder, loc, offset,
                                                prevAxisSize);
              offset = stablehlo::AddOp::create(blockBuilder, loc, offset,
                                                axisCoordinates[axisName]);
            }

            prevAxisSize = axisSizes[axisName];
          }

          if (useI64) {
            offset = stablehlo::ConvertOp::create(blockBuilder, loc, offsetType,
                                                  offset);
          }
          Value localDimSize = sdy::createScalarIntConstant(
              loc, offsetType, inputType.getDimSize(dim), blockBuilder);
          offset =
              stablehlo::MulOp::create(blockBuilder, loc, offset, localDimSize);
          offsets.push_back(offset);
        }

        return stablehlo::DynamicUpdateSliceOp::create(
            blockBuilder, loc, outputType, broadcast, arg, offsets);
      });
  rewriter.replaceOp(op, manualComputation);
}

void convertReplicatedToUnreduced(sdy::ReplicatedToUnreducedOp op,
                                  mlir::IRRewriter& rewriter) {
  TensorShardingAttr outSharding = op.getOutSharding();
  // We intentionally do not support non-sum reductions (e.g. `MAX`, `MIN`)
  // because the operation semantics are specific to `SUM` and are not intended
  // to be used with other reduction ops without an explicit use case.
  CHECK_EQ(outSharding.getReductionOp(), sdy::ReductionOp::SUM);
  MeshAttr mesh = outSharding.getMesh(op);

  mlir::Location loc = op.getLoc();
  rewriter.setInsertionPoint(op);

  Value manualComputation = createFullyManualComputation(
      loc, op.getTensor(), outSharding, mesh, rewriter,
      /*unreducedAxes=*/{}, sdy::ReductionOp::SUM,
      [&](mlir::BlockArgument arg, OpBuilder& blockBuilder,
          RankedTensorType /*paddedGlobalType*/) {
        auto [axisCoordinates, axisSizes] =
            getAxesCoordinateAndSize(blockBuilder, loc, mesh);
        (void)axisSizes;

        Value i32Zero = stablehlo::ConstantOp::create(
            blockBuilder, loc, blockBuilder.getI32IntegerAttr(0));
        Value pred = nullptr;
        for (AxisRefAttr axis : op.getAxes()) {
          CHECK(!axis.getSubAxisInfo()) << "Sub-axes not supported in "
                                           "ReplicatedToUnreducedOp.";
          Value coord = axisCoordinates[axis.getName()];
          Value isZero =
              stablehlo::CompareOp::create(blockBuilder, loc, coord, i32Zero,
                                           stablehlo::ComparisonDirection::EQ);
          pred = pred
                     ? stablehlo::AndOp::create(blockBuilder, loc, pred, isZero)
                     : isZero;
        }
        CHECK(pred != nullptr) << "No replicated-to-unreduced axes.";

        RankedTensorType type = mlir::cast<RankedTensorType>(arg.getType());
        Value zeroVal = sdy::createZeroConstant(
            loc, RankedTensorType::get({}, type.getElementType()),
            blockBuilder);
        Value zeroBroadcast = stablehlo::BroadcastOp::create(
            blockBuilder, loc, type, zeroVal, type.getShape());
        return stablehlo::SelectOp::create(blockBuilder, loc, pred, arg,
                                           zeroBroadcast);
      });
  rewriter.replaceOp(op, manualComputation);
}

void syncInOutUnreducedAxes(mlir::Operation* op) {
  Value input = op->getOperand(0);
  TensorShardingAttr outSharding = sdy::getSharding(op->getResult(0));
  if (mlir::isa<mlir::BlockArgument>(input) || !outSharding ||
      outSharding.getUnreducedAxes().empty()) {
    return;
  }

  TensorShardingAttr inSharding = sdy::getOrCreateSharding(
      input, outSharding.getMeshOrRef(), /*closedIfMissing=*/true);
  if (inSharding.getUnreducedAxes() == outSharding.getUnreducedAxes()) {
    return;
  }

  if (inSharding.anyOfDimShardingOrReplicatedAxis([&](AxisRefAttr inAxis) {
        return llvm::any_of(outSharding.getUnreducedAxes(),
                            [&](AxisRefAttr unreducedAxis) {
                              return inAxis.overlaps(unreducedAxis);
                            });
      })) {
    LOG(WARNING) << toStringView(op->getName().getStringRef())
                 << " has unreduced axes, but input is sharded along one of "
                    "those axes, this can lead to undefined behavior. Please "
                    "contact the Shardy team.";
    return;
  }

  sdy::setSharding(
      input, inSharding.replaceUnreducedAxes(outSharding.getUnreducedAxes(),
                                             outSharding.getReductionOp()));
}

class StablehloExportManualReductionCollectivesPass
    : public mlir::PassWrapper<StablehloExportManualReductionCollectivesPass,
                               OperationPass<ModuleOp>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(
      StablehloExportManualReductionCollectivesPass)

  StablehloExportManualReductionCollectivesPass() = default;

  explicit StablehloExportManualReductionCollectivesPass(
      bool exportAllReduceScatter) {
    this->exportAllReduceScatter = exportAllReduceScatter;
  }

  StablehloExportManualReductionCollectivesPass(
      const StablehloExportManualReductionCollectivesPass& other)
      : PassWrapper(other) {}

  Option<bool> exportAllReduceScatter{
      *this, "export-all-reduce-scatter",
      llvm::cl::desc("Whether to export all sdy.reduce_scatter as native "
                     "stablehlo.reduce_scatter. If false, only ops with "
                     "unreduced axes are exported this way."),
      llvm::cl::init(false)};

 protected:
  void runOnOperation() final {
    ModuleOp moduleOp = getOperation();
    mlir::IRRewriter rewriter(moduleOp.getContext());

    moduleOp.walk([&](mlir::Operation* op) {
      if (auto constant = mlir::dyn_cast<sdy::ConstantOp>(op)) {
        TensorShardingAttr oldSharding = sdy::getSharding(constant);
        if (!oldSharding || oldSharding.getUnreducedAxes().empty()) {
          return;
        }

        TensorShardingAttr newSharding = oldSharding.replaceUnreducedAxes({});
        sdy::setSharding(constant, newSharding);

        rewriter.setInsertionPointAfter(constant);
        sdy::ReplicatedToUnreducedOp replicatedToUnreduced =
            sdy::ReplicatedToUnreducedOp::create(
                rewriter, constant.getLoc(), constant,
                oldSharding.getUnreducedAxes(), oldSharding);
        rewriter.replaceAllUsesExcept(constant, replicatedToUnreduced,
                                      replicatedToUnreduced);
      }
    });

    // Do very restricted backward propagation of unreduced axes along specific
    // ops that don't modify the data.
    moduleOp.walk<mlir::WalkOrder::PostOrder, mlir::ReverseIterator>(
        [&](mlir::Operation* op) {
          if (mlir::isa<stablehlo::TransposeOp, stablehlo::ReshapeOp,
                        mlir::mhlo::CopyOp>(op)) {
            syncInOutUnreducedAxes(op);
          }
        });

    int64_t nextChannelId = getNextChannelId(moduleOp);
    moduleOp.walk([&](mlir::Operation* op) {
      if (auto allReduce = mlir::dyn_cast<sdy::AllReduceOp>(op)) {
        if (inputHasUnreducedAxes(allReduce)) {
          convertAllReduce(allReduce, nextChannelId++, rewriter);
        }
      } else if (auto reduceScatter =
                     mlir::dyn_cast<sdy::ReduceScatterOp>(op)) {
        if (exportAllReduceScatter || inputHasUnreducedAxes(reduceScatter)) {
          nextChannelId =
              convertReduceScatter(reduceScatter, nextChannelId, rewriter);
        }
      } else if (auto shardedToUnreduced =
                     mlir::dyn_cast<sdy::ShardedToUnreducedOp>(op)) {
        convertShardedToUnreduced(shardedToUnreduced, rewriter);
      } else if (auto replicatedToUnreduced =
                     mlir::dyn_cast<sdy::ReplicatedToUnreducedOp>(op)) {
        convertReplicatedToUnreduced(replicatedToUnreduced, rewriter);
      }
    });
  }

 public:
  StringRef getArgument() const override {
    return "xla-sdy-stablehlo-export-manual-reduction-collectives";
  }

  StringRef getDescription() const override {
    return "Exports `sdy.all_reduce`, `sdy.reduce_scatter`, "
           "`sdy.sharded_to_unreduced` and `sdy.replicated_to_unreduced` "
           "that originate from user-defined shardings with unreduced axes "
           "(sdy.reduce_scatter can also be optionally exported "
           "unconditionally). The exported ops are inside a full manual "
           "`sdy.manual_computation`.";
  }

  void getDependentDialects(mlir::DialectRegistry& registry) const final {
    registry.insert<sdy::SdyDialect, stablehlo::StablehloDialect>();
  }
};

}  // namespace

std::unique_ptr<Pass> createStablehloExportManualReductionCollectivesPass(
    bool exportAllReduceScatter) {
  return std::make_unique<StablehloExportManualReductionCollectivesPass>(
      exportAllReduceScatter);
}

void registerStablehloExportManualReductionCollectivesPass() {
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return std::make_unique<StablehloExportManualReductionCollectivesPass>();
  });
}

}  // namespace sdy
}  // namespace xla
