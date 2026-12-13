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

#include "xla/service/spmd/shardy/stablehlo_round_trip/stablehlo_import.h"

#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/LogicalResult.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/TypeID.h"
#include "mlir/Transforms/DialectConversion.h"
#include "shardy/dialect/sdy/ir/constants.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/utils.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/ir/mesh_and_axis.h"
#include "xla/hlo/ir/named_sharding.h"
#include "xla/hlo/ir/tile_assignment.h"
#include "xla/hlo/translate/mhlo_to_hlo/attribute_exporter.h"
#include "xla/mlir_hlo/stablehlo_ext/transforms/passes.h"
#include "xla/service/spmd/shardy/constants.h"
#include "xla/service/spmd/shardy/sdy_round_trip/pipelines.h"
#include "xla/service/spmd/shardy/stablehlo_round_trip/sharding_import_utils.h"
#include "xla/service/spmd/shardy/utils.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace sdy {

namespace {

using ::llvm::SmallDenseMap;
using ::llvm::SmallDenseSet;
using ::mlir::ArrayRef;
using ::mlir::LogicalResult;
using ::mlir::ModuleOp;
using ::mlir::OpBuilder;
using ::mlir::OperationPass;
using ::mlir::Pass;
using ::mlir::PassWrapper;
using ::mlir::SmallVector;
using ::mlir::StringAttr;
using ::mlir::StringRef;
using ::mlir::func::FuncOp;

using ::mlir::sdy::AxisRefAttr;
using ::mlir::sdy::DimensionShardingAttr;
using ::mlir::sdy::kShardingAttr;
using ::mlir::sdy::MeshAttr;
using ::mlir::sdy::MeshAxisAttr;
using ::mlir::sdy::MeshOp;
using ::mlir::sdy::SdyDialect;
using ::mlir::sdy::TensorShardingAttr;
using ::mlir::sdy::TensorShardingPerValueAttr;

}  // namespace

// Parse the string `sharding` to obtain a `xla::HloSharding`.
xla::HloSharding parseShardingFromString(const StringAttr& sharding) {
  const std::optional<xla::OpSharding> shardingProto =
      xla::ConvertSharding(sharding.getValue());
  CHECK(shardingProto) << sharding.getValue().str();
  absl::StatusOr<HloSharding> hloSharding =
      xla::HloSharding::FromProto(*shardingProto);
  CHECK_OK(hloSharding) << shardingProto->DebugString();
  return *hloSharding;
}

namespace {

// Collects shardings with the attribute name kXlaShardingAttr in deterministic
// IR order. Avoids deduplicating by xla::HloSharding equality because
// HloSharding::operator== ignores NamedSharding axis names; instead skips
// identical StringAttr entries before parsing.
SmallVector<xla::HloSharding> collectXlaHloShardings(ModuleOp moduleOp) {
  SmallVector<xla::HloSharding> oldShardings;
  SmallDenseSet<StringAttr> seenShardingAttrs;
  auto addShardingAttr = [&](StringAttr oldSharding) {
    if (!seenShardingAttrs.insert(oldSharding).second) {
      return;
    }
    const xla::HloSharding hloSharding = parseShardingFromString(oldSharding);
    if (hloSharding.IsTuple()) {
      for (const xla::HloSharding& element : hloSharding.tuple_elements()) {
        oldShardings.push_back(element);
      }
    } else {
      oldShardings.push_back(hloSharding);
    }
  };
  for (FuncOp funcOp : moduleOp.getOps<FuncOp>()) {
    for (int64_t argNum = 0; argNum < funcOp.getNumArguments(); ++argNum) {
      if (auto oldSharding =
              funcOp.getArgAttrOfType<StringAttr>(argNum, kXlaShardingAttr)) {
        addShardingAttr(oldSharding);
      }
    }

    for (int64_t resNum = 0; resNum < funcOp.getNumResults(); ++resNum) {
      if (auto oldSharding = funcOp.getResultAttrOfType<StringAttr>(
              resNum, kXlaShardingAttr)) {
        addShardingAttr(oldSharding);
      }
    }

    funcOp.front().walk([&](mlir::Operation* op) {
      if (auto oldSharding = op->getAttrOfType<StringAttr>(kXlaShardingAttr)) {
        addShardingAttr(oldSharding);
      }
    });
  }
  return oldShardings;
}

struct ModuleMeshesAndIds {
  // Distinct non-empty multi-device NamedSharding meshes in first-seen order.
  SmallVector<MeshAttr> namedMeshes;
  // Common factor axis sizes for V2 tiled shardings when no NamedSharding
  // mesh is present.
  SmallVector<int64_t> v2Axes;
  // The device ids for single-device shardings sorted in ascending order
  // without duplicates.
  SmallVector<int64_t> singleDeviceIds;
};

// Collect distinct V3 meshes, V2 common-factor axis sizes, and sorted
// single-device ids from oldShardings in deterministic order.
ModuleMeshesAndIds collectMeshesAndIds(ArrayRef<xla::HloSharding> oldShardings,
                                       mlir::MLIRContext* context) {
  ModuleMeshesAndIds result;
  SmallDenseSet<MeshAttr> seenNamedMeshes;
  SmallVector<int64_t> axes;
  SmallDenseSet<int64_t> singleDeviceIdSet;

  for (const xla::HloSharding& hloSharding : oldShardings) {
    // Handle single-device shardings before UseNamedShardingLeaf because V3
    // single-device shardings also use NamedSharding leaves.
    if (hloSharding.IsSingleDevice()) {
      singleDeviceIdSet.insert(hloSharding.GetUniqueDevice());
      continue;
    }

    if (hloSharding.UseNamedShardingLeaf()) {
      const xla::Mesh& mesh = hloSharding.named_sharding().mesh();
      if (mesh.num_axes() > 0) {
        MeshAttr meshAttr = toSdyMeshAttr(mesh, context);
        if (seenNamedMeshes.insert(meshAttr).second) {
          result.namedMeshes.push_back(meshAttr);
        }
      }
      continue;
    }

    CHECK(!hloSharding.IsTuple());
    if (hloSharding.IsReplicated() || hloSharding.IsManual() ||
        hloSharding.IsUnknown()) {
      continue;
    }

    CHECK(hloSharding.IsTiled());
    std::optional<xla::AnalyzeTileAssignmentResult> analyzed =
        xla::AnalyzeTileAssignment(hloSharding.tile_assignment());

    // TODO(zixuanjiang). We cannot handle the sharding that needs to specify
    // the device list. For example, we cannot handle the V2 sharding
    // {devices=[2,3]<=[2,3]T(1,0)}, which is equivalent to
    // {devices=[2,3]0,3,1,4,2,5}.
    CHECK(analyzed.has_value())
        << "tile assignment: " << hloSharding.tile_assignment().ToString();

    if (axes.empty()) {
      axes.assign(analyzed->local_mesh.begin(), analyzed->local_mesh.end());
    } else {
      std::vector<int64_t> commonFactors = xla::ExtractCommonFactorSequence(
          absl::MakeConstSpan(analyzed->local_mesh), absl::MakeConstSpan(axes));
      axes.assign(commonFactors.begin(), commonFactors.end());
    }
    CHECK(!axes.empty());
    // TODO(zixuanjiang). Support cases without common factorizations.
  }

  result.v2Axes = std::move(axes);
  result.singleDeviceIds = llvm::to_vector(singleDeviceIdSet);
  llvm::sort(result.singleDeviceIds);
  return result;
}

MeshAttr buildV2GlobalMesh(ArrayRef<int64_t> v2Axes,
                           mlir::MLIRContext* context) {
  SmallVector<MeshAxisAttr> namedAxes;
  namedAxes.reserve(v2Axes.size());
  for (auto [axisIndex, axisSize] : llvm::enumerate(v2Axes)) {
    auto name = StringAttr::get(context, absl::StrCat("_axis_", axisIndex));
    namedAxes.push_back(MeshAxisAttr::get(context, name, axisSize));
  }
  return MeshAttr::get(context, namedAxes);
}

mlir::sdy::ReductionOp toSdyReductionOp(xla::ReductionOp reductionOp) {
  switch (reductionOp) {
    case xla::ReductionOp::kSum:
      return mlir::sdy::ReductionOp::SUM;
    case xla::ReductionOp::kMax:
      return mlir::sdy::ReductionOp::MAX;
    case xla::ReductionOp::kMin:
      return mlir::sdy::ReductionOp::MIN;
  }
  return mlir::sdy::ReductionOp::SUM;
}

TensorShardingAttr convertToSdyShardingImpl(
    const xla::HloSharding& hloSharding, MeshAttr globalMesh,
    const SmallDenseMap<MeshAttr, StringRef>& meshAttrToName,
    const SmallDenseMap<int64_t, StringRef>& deviceIdToSingleDeviceMeshName,
    int64_t rank, bool openDims, bool inlineMesh) {
  mlir::MLIRContext* ctx = globalMesh.getContext();

  // If the sharding is a single-device sharding, return a fully closed
  // sharding. The exact sharding does not matter since the tensor can only
  // exist on one device.
  if (hloSharding.IsSingleDevice()) {
    if (inlineMesh) {
      return TensorShardingAttr::getFullyClosed(
          ctx, /*rank=*/0,
          MeshAttr::getSingleDevice(ctx, hloSharding.GetUniqueDevice()));
    }
    return TensorShardingAttr::getFullyClosed(
        ctx, /*rank=*/0,
        deviceIdToSingleDeviceMeshName.lookup(hloSharding.GetUniqueDevice()));
  }
  CHECK(!hloSharding.IsTuple());

  if (hloSharding.UseNamedShardingLeaf()) {
    const xla::NamedSharding& namedSharding = hloSharding.named_sharding();
    const xla::Mesh& mesh = namedSharding.mesh();
    bool hasMeshAxes = mesh.num_axes() > 0;
    SmallVector<DimensionShardingAttr, 4> dimShardings;
    if (namedSharding.dim_shardings().empty() &&
        (namedSharding.IsReplicated() || namedSharding.IsManual() ||
         namedSharding.IsUnreduced())) {
      dimShardings.assign(
          rank, DimensionShardingAttr::get(ctx, {}, /*isClosed=*/!openDims));
    } else {
      dimShardings.reserve(namedSharding.dim_shardings().size());
      for (const auto& dimSharding : namedSharding.dim_shardings()) {
        SmallVector<AxisRefAttr, 4> axes;
        axes.reserve(dimSharding.axes().size());
        for (const xla::AxisRef& axis : dimSharding.axes()) {
          axes.push_back(toSdyAxisRefAttr(axis, mesh, ctx));
        }
        dimShardings.push_back(DimensionShardingAttr::get(
            ctx, axes, dimSharding.is_closed() || !openDims));
      }
    }

    auto convertAxes = [&](absl::Span<const xla::AxisRef> axisRefs) {
      SmallVector<AxisRefAttr, 4> sdyAxes;
      sdyAxes.reserve(axisRefs.size());
      for (const xla::AxisRef& axis : axisRefs) {
        sdyAxes.push_back(toSdyAxisRefAttr(axis, mesh, ctx));
      }
      return sdyAxes;
    };
    SmallVector<AxisRefAttr, 4> replicatedAxes =
        convertAxes(namedSharding.replicated_axes());
    SmallVector<AxisRefAttr, 4> unreducedAxes =
        convertAxes(namedSharding.unreduced_axes());

    mlir::Attribute meshOrRef;
    if (hasMeshAxes) {
      MeshAttr meshAttr = toSdyMeshAttr(mesh, ctx);
      if (inlineMesh) {
        meshOrRef = meshAttr;
      } else if (auto it = meshAttrToName.find(meshAttr);
                 it != meshAttrToName.end()) {
        meshOrRef = mlir::FlatSymbolRefAttr::get(ctx, it->second);
      } else {
        meshOrRef = mlir::FlatSymbolRefAttr::get(ctx, kGlobalMeshName);
      }
    } else if (inlineMesh) {
      meshOrRef = globalMesh;
    } else {
      meshOrRef = mlir::FlatSymbolRefAttr::get(ctx, kGlobalMeshName);
    }

    return TensorShardingAttr::get(
        ctx, meshOrRef, dimShardings, replicatedAxes, unreducedAxes,
        toSdyReductionOp(namedSharding.reduction_op()));
  }

  if (hloSharding.IsReplicated() || hloSharding.IsManual() ||
      hloSharding.IsUnknown()) {
    SmallVector<DimensionShardingAttr> dimShardings(
        rank, DimensionShardingAttr::get(
                  ctx, {}, !hloSharding.IsUnknown() && !openDims));
    mlir::Attribute meshOrRef =
        inlineMesh ? mlir::Attribute(globalMesh)
                   : mlir::Attribute(
                         mlir::FlatSymbolRefAttr::get(ctx, kGlobalMeshName));
    return TensorShardingAttr::get(
        ctx, meshOrRef, dimShardings,
        /*replicatedAxes=*/{},
        /*unreducedAxes=*/{}, toSdyReductionOp(hloSharding.reduction_op()));
  }

  CHECK(hloSharding.IsTiled());
  std::optional<xla::AnalyzeTileAssignmentResult> result =
      xla::AnalyzeTileAssignment(hloSharding.tile_assignment());

  // TODO(zixuanjiang). We cannot handle the sharding that needs to specify the
  // device list. For example, we cannot handle the V2 sharding
  // {devices=[2,3]<=[2,3]T(1,0)}, which is equivalent to
  // {devices=[2,3]0,3,1,4,2,5}.
  CHECK(result.has_value())
      << "tile assignment: " << hloSharding.tile_assignment().ToString();

  absl::StatusOr<TileFactorizationResult> factorized =
      factorizeTileAssignmentToSdy(*result, globalMesh, rank,
                                   openDims ? ShardingDimClosedness::kOpen
                                            : ShardingDimClosedness::kClosed);
  CHECK_OK(factorized.status());

  SmallVector<AxisRefAttr> replicatedAxes;
  SmallVector<AxisRefAttr> unreducedAxes;
  for (auto [localAxisIndex, subDimInfo] : llvm::enumerate(result->sub_dims)) {
    if (subDimInfo.tile_dim_index >= rank) {
      int64_t subgroupIndex = subDimInfo.tile_sub_dim_index;
      if (subgroupIndex < hloSharding.subgroup_types().size()) {
        auto subgroupType = hloSharding.subgroup_types()[subgroupIndex];
        if (subgroupType == xla::OpSharding::REPLICATED) {
          absl::c_copy(factorized->localAxisIndexToGlobalAxes[localAxisIndex],
                       std::back_inserter(replicatedAxes));
        } else if (subgroupType == xla::OpSharding::UNREDUCED) {
          absl::c_copy(factorized->localAxisIndexToGlobalAxes[localAxisIndex],
                       std::back_inserter(unreducedAxes));
        }
      }
    }
  }

  mlir::sdy::ReductionOp reductionOp =
      unreducedAxes.empty() ? mlir::sdy::ReductionOp::SUM
                            : toSdyReductionOp(hloSharding.reduction_op());

  if (inlineMesh) {
    return TensorShardingAttr::get(ctx, globalMesh, factorized->dimShardings,
                                   replicatedAxes, unreducedAxes, reductionOp);
  }
  return TensorShardingAttr::get(ctx, StringAttr::get(ctx, kGlobalMeshName),
                                 factorized->dimShardings, replicatedAxes,
                                 unreducedAxes, reductionOp);
}

}  // namespace

SmallVector<int64_t> getAxisSizes(const TileAssignment& tileAssignment) {
  std::optional<xla::AnalyzeTileAssignmentResult> result =
      xla::AnalyzeTileAssignment(tileAssignment);
  // TODO(zixuanjiang). We cannot handle the sharding that needs to specify the
  // device list. For example, we cannot handle the V2 sharding
  // {devices=[2,3]<=[2,3]T(1,0)}, which is equivalent to
  // {devices=[2,3]0,3,1,4,2,5}.
  CHECK(result.has_value()) << "tile assignment: " << tileAssignment.ToString();
  return SmallVector<int64_t>(result->local_mesh.begin(),
                              result->local_mesh.end());
}

std::string convertToSdySharding(const xla::OpSharding& opSharding,
                                 xla::Shape shape, bool openDims,
                                 bool inlineMesh, bool isSingleArg) {
  mlir::MLIRContext context;
  context.loadDialect<SdyDialect>();

  absl::StatusOr<xla::HloSharding> hloSharding =
      xla::HloSharding::FromProto(opSharding);
  CHECK_OK(hloSharding) << "Failed to parse sharding: "
                        << opSharding.DebugString();

  auto getMeshForShardings = [&](ArrayRef<xla::HloSharding> shardings) {
    ModuleMeshesAndIds meshes = collectMeshesAndIds(shardings, &context);
    return meshes.namedMeshes.empty()
               ? buildV2GlobalMesh(meshes.v2Axes, &context)
               : meshes.namedMeshes.front();
  };

  if (hloSharding->IsTuple()) {
    CHECK(shape.IsTuple());
    SmallVector<TensorShardingAttr> sdyShardings;
    MeshAttr meshAttr = getMeshForShardings(hloSharding->tuple_elements());
    for (auto [indexedShape, elementSharding] :
         llvm::zip_equal(xla::ShapeUtil::GetLeafShapes(shape),
                         hloSharding->tuple_elements())) {
      sdyShardings.push_back(convertToSdySharding(
          elementSharding, meshAttr,
          llvm::SmallDenseMap<int64_t, mlir::StringRef>(),
          indexedShape.shape.dimensions().size(), openDims, inlineMesh));
    }

    return mlir::sdy::attributeToString(
        TensorShardingPerValueAttr::get(&context, sdyShardings));
  }

  MeshAttr meshAttr = getMeshForShardings(*hloSharding);
  mlir::sdy::TensorShardingAttr sdySharding = convertToSdySharding(
      *hloSharding, meshAttr, llvm::SmallDenseMap<int64_t, mlir::StringRef>(),
      shape.dimensions().size(), openDims, inlineMesh);
  return mlir::sdy::attributeToString(
      isSingleArg ? static_cast<mlir::Attribute>(sdySharding)
                  : TensorShardingPerValueAttr::get(&context, sdySharding));
}

// Convert the `hloSharding` into a `TensorShardingAttr` based on the
// `globalMesh`.
TensorShardingAttr convertToSdySharding(
    const xla::HloSharding& hloSharding, MeshAttr globalMesh,
    const SmallDenseMap<int64_t, StringRef>& deviceIdToSingleDeviceMeshName,
    int64_t rank, bool openDims, bool inlineMesh) {
  return convertToSdyShardingImpl(
      hloSharding, globalMesh, SmallDenseMap<MeshAttr, StringRef>(),
      deviceIdToSingleDeviceMeshName, rank, openDims, inlineMesh);
}

namespace {

bool shouldOpenDims(ArrayRef<bool> allowPropagationToTensors, int64_t index) {
  if (allowPropagationToTensors.empty()) {
    // Default to false for all tensors.
    return false;
  }
  if (allowPropagationToTensors.size() == 1) {
    // This means the only element in `allowPropagationToTensors` applies for
    // all tensors, i.e., any index.
    return allowPropagationToTensors.front();
  }
  // Otherwise, we assume that that `allowPropagationToTensors` has the same
  // size as the number of tensors.
  CHECK_LT(index, allowPropagationToTensors.size());
  return allowPropagationToTensors[index];
}

// Convert the shardings in `funcOp` from kXlaShardingAttr into kShardingAttr.
LogicalResult importShardings(
    FuncOp funcOp, MeshAttr globalMesh,
    const SmallDenseMap<MeshAttr, StringRef>& meshAttrToName,
    const SmallDenseMap<int64_t, StringRef>& deviceIdToSingleDeviceMeshName,
    ArrayRef<bool> allowPropagationToArgs,
    ArrayRef<bool> allowPropagationToResults, bool inlineMesh) {
  for (auto [argNum, argType] : llvm::enumerate(funcOp.getArgumentTypes())) {
    if (auto oldSharding =
            funcOp.getArgAttrOfType<StringAttr>(argNum, kXlaShardingAttr)) {
      funcOp.setArgAttr(
          argNum, kShardingAttr,
          convertToSdyShardingImpl(
              parseShardingFromString(oldSharding), globalMesh, meshAttrToName,
              deviceIdToSingleDeviceMeshName, mlir::sdy::getTensorRank(argType),
              shouldOpenDims(allowPropagationToArgs, argNum), inlineMesh));
      funcOp.removeArgAttr(argNum, kXlaShardingAttr);
    }
  }

  for (auto [resNum, resType] : llvm::enumerate(funcOp.getResultTypes())) {
    if (auto oldSharding =
            funcOp.getResultAttrOfType<StringAttr>(resNum, kXlaShardingAttr)) {
      funcOp.setResultAttr(
          resNum, kShardingAttr,
          convertToSdyShardingImpl(
              parseShardingFromString(oldSharding), globalMesh, meshAttrToName,
              deviceIdToSingleDeviceMeshName, mlir::sdy::getTensorRank(resType),
              shouldOpenDims(allowPropagationToResults, resNum), inlineMesh));
      funcOp.removeResultAttr(
          resNum, StringAttr::get(funcOp.getContext(), kXlaShardingAttr));
    }
  }

  funcOp.front().walk([&](mlir::Operation* op) {
    if (auto oldSharding = op->getAttrOfType<StringAttr>(kXlaShardingAttr)) {
      const xla::HloSharding hloSharding = parseShardingFromString(oldSharding);
      ArrayRef<xla::HloSharding> flatHloSharding = hloSharding;
      if (hloSharding.IsTuple()) {
        flatHloSharding = hloSharding.tuple_elements();
      }
      SmallVector<TensorShardingAttr> newShardings;
      if (op->getNumResults() == 0) {
        const xla::HloSharding& leafSharding = flatHloSharding.front();
        newShardings.push_back(convertToSdyShardingImpl(
            leafSharding, globalMesh, meshAttrToName,
            deviceIdToSingleDeviceMeshName,
            /*rank=*/0, /*openDims=*/false, inlineMesh));
      } else {
        newShardings.reserve(op->getNumResults());
        for (const auto& [resHloSharding, resType] :
             llvm::zip_equal(flatHloSharding, op->getResultTypes())) {
          newShardings.push_back(convertToSdyShardingImpl(
              resHloSharding, globalMesh, meshAttrToName,
              deviceIdToSingleDeviceMeshName, mlir::sdy::getTensorRank(resType),
              /*openDims=*/false, inlineMesh));
        }
      }
      mlir::sdy::setShardings(op, newShardings);
      op->removeAttr(kXlaShardingAttr);
    }
  });

  return mlir::success();
}

class ImportShardingsPass
    : public PassWrapper<ImportShardingsPass, OperationPass<ModuleOp>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ImportShardingsPass)

  ImportShardingsPass(ArrayRef<bool> allowPropagationToArgs,
                      ArrayRef<bool> allowPropagationToResults, bool inlineMesh)
      : allowPropagationToArgs(allowPropagationToArgs),
        allowPropagationToResults(allowPropagationToResults),
        inlineMesh(inlineMesh) {}

 protected:
  void runOnOperation() final {
    ModuleOp moduleOp = getOperation();
    mlir::MLIRContext* context = moduleOp.getContext();

    SmallVector<xla::HloSharding> oldShardings =
        collectXlaHloShardings(moduleOp);
    auto [namedMeshes, v2Axes, singleDeviceIds] =
        collectMeshesAndIds(oldShardings, context);
    if (namedMeshes.empty() && v2Axes.empty() && singleDeviceIds.empty()) {
      // There are no shardings in the `moduleOp`.
      return;
    }

    mlir::SymbolTableCollection symbolTableCollection;
    mlir::SymbolTable& symbolTable =
        symbolTableCollection.getSymbolTable(moduleOp);

    OpBuilder opBuilder = mlir::OpBuilder::atBlockBegin(moduleOp.getBody());
    SmallDenseMap<MeshAttr, StringRef> meshAttrToName;
    MeshAttr globalMesh;

    if (!namedMeshes.empty()) {
      globalMesh = namedMeshes.front();
      for (MeshAttr meshAttr : namedMeshes) {
        auto meshOp = MeshOp::create(opBuilder, moduleOp.getLoc(),
                                     kGlobalMeshName, meshAttr);
        meshAttrToName[meshAttr] = symbolTable.insert(meshOp);
      }
    } else {
      globalMesh = buildV2GlobalMesh(v2Axes, context);
      symbolTable.insert(MeshOp::create(opBuilder, moduleOp.getLoc(),
                                        kGlobalMeshName, globalMesh));
    }

    SmallDenseMap<int64_t, StringRef> deviceIdToSingleDeviceMeshName;
    for (int64_t deviceId : singleDeviceIds) {
      // Create a mesh name with its deviceId as a suffix for each single-device
      // mesh.
      std::string meshName = absl::StrCat("single_device_", deviceId);
      auto meshOp =
          MeshOp::create(opBuilder, moduleOp.getLoc(), meshName,
                         MeshAttr::getSingleDevice(context, deviceId));
      symbolTable.insert(meshOp);
      deviceIdToSingleDeviceMeshName[deviceId] = meshOp.getSymName();
    }

    for (FuncOp funcOp : moduleOp.getOps<FuncOp>()) {
      // `allowPropagationToArgs` and `allowPropagationToResults` apply
      // only to the main/entry function.
      bool isMain = funcOp.getSymName() == "main";
      if (mlir::failed(importShardings(
              funcOp, globalMesh, meshAttrToName,
              deviceIdToSingleDeviceMeshName,
              isMain ? allowPropagationToArgs : ArrayRef<bool>(),
              isMain ? allowPropagationToResults : ArrayRef<bool>(),
              inlineMesh))) {
        signalPassFailure();
      }
    }
  }

 public:
  StringRef getArgument() const override { return "xla-sdy-import-shardings"; }

  StringRef getDescription() const override {
    return "Builds the mesh and converts the shardings from kXlaShardingAttr "
           "to kShardingAttr.";
  }

  void getDependentDialects(mlir::DialectRegistry& registry) const final {
    registry.insert<SdyDialect>();
  }

 private:
  ArrayRef<bool> allowPropagationToArgs;
  ArrayRef<bool> allowPropagationToResults;
  bool inlineMesh;
};

}  // namespace

std::unique_ptr<mlir::Pass> createImportShardingsPass(
    ArrayRef<bool> allowPropagationToArgs,
    ArrayRef<bool> allowPropagationToResults, bool inlineMesh) {
  return std::make_unique<ImportShardingsPass>(
      allowPropagationToArgs, allowPropagationToResults, inlineMesh);
}

void registerStablehloImportShardingsPass() {
  mlir::registerPass([]() {
    return createImportShardingsPass(ArrayRef<bool>(), ArrayRef<bool>(),
                                     /*inlineMesh=*/false);
  });
}

// NOTE: Keep it as a wrapper of SDY import pipeline that first converts from
// mhlo shardings to Shardy dialect shardings and calls SDY import pipeline.
// This way Shardy XLA Pass tests run the logic that actually runs in prod.
void addStablehloImportPipeline(mlir::OpPassManager& pm,
                                ArrayRef<bool> allowPropagationToArgs,
                                ArrayRef<bool> allowPropagationToResults,
                                bool enableHloShardingV3) {
  pm.addNestedPass<FuncOp>(
      mlir::stablehlo_ext::createStablehloCanonicalizeFromHloImportPass());
  pm.addPass(createImportShardingsPass(allowPropagationToArgs,
                                       allowPropagationToResults));
  addSdyRoundTripImportPipeline(pm, /*enableConstantImport=*/true,
                                /*liftAndDedupMeshes=*/false,
                                enableHloShardingV3);
}

void registerStablehloImportPipeline() {
  mlir::PassPipelineRegistration<> importPipeline(
      "xla-sdy-stablehlo-import-pipeline",
      "Run passes to import a StableHLO module with `mhlo.shardings` into the "
      "SDY (Shardy) dialect.",
      [](mlir::OpPassManager& pm) {
        addStablehloImportPipeline(pm, ArrayRef<bool>(), ArrayRef<bool>());
      });
}

}  // namespace sdy
}  // namespace xla
