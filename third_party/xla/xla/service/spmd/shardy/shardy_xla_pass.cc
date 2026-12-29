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

#include "xla/service/spmd/shardy/shardy_xla_pass.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "shardy/common/file_utils.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/utils.h"
#include "shardy/dialect/sdy/transforms/common/partitioner_stage.h"
#include "shardy/dialect/sdy/transforms/common/propagation_options.h"
#include "shardy/dialect/sdy/transforms/export/utils.h"
#include "shardy/dialect/sdy/transforms/propagation/passes.h"
#include "re2/re2.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_input_output_alias_config.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_module_metadata.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/ir/stack_frames.h"
#include "xla/hlo/parallel/hlo_parallel_utils.h"
#include "xla/hlo/pass/hlo_pass_context.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/hlo/pass/hlo_pass_options.h"
#include "xla/hlo/pass/hlo_pass_registry.h"
#include "xla/hlo/transforms/simplifiers/hlo_dce.h"
#include "xla/hlo/transforms/simplifiers/tuple_simplifier.h"
#include "xla/hlo/translate/stablehlo.h"
#include "xla/hlo/utils/hlo_sharding_util.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/overflow_util.h"
#include "xla/service/computation_layout.h"
#include "xla/service/dump.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/spmd/shardy/constants.h"
#include "xla/service/spmd/shardy/sdy_round_trip/pipelines.h"
#include "xla/service/spmd/shardy/stablehlo_round_trip/stablehlo_export.h"
#include "xla/service/spmd/shardy/stablehlo_round_trip/stablehlo_import.h"
#include "xla/service/spmd/shardy/utils.h"
#include "xla/shape.h"
#include "xla/shape_layout.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/tsl/framework/mlir/status_scoped_diagnostic_handler.h"
#include "xla/tsl/platform/env.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/path.h"
#include "tsl/platform/platform.h"

namespace xla {
namespace sdy {

namespace {

std::string uniqueModuleName(const HloModule& module) {
  std::string result;
  absl::StrAppendFormat(&result, "module_%04d", module.unique_id());
  if (!module.name().empty()) {
    absl::StrAppend(&result, ".", module.name());
  }
  return result;
}

// Creates a vector of HloComputation, which is used to replace the old
// computations in the HloModule. It is adapted from CreateAndSanitizeFromProto
// in internal xla/tests/fuzzing/hlo_fuzzer_utils.cc.
absl::Status createFromProtoAndReplaceComputations(
    HloModule* module, const HloModuleProto& proto) {
  absl::flat_hash_map<int64_t, HloComputation*> idToComputation;
  std::vector<std::unique_ptr<HloComputation>> computations;
  HloComputation* entryComputation = nullptr;

  // Create HLO computations from proto.
  for (const HloComputationProto& computationProto : proto.computations()) {
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<HloComputation> computation,
        HloComputation::CreateFromProto(computationProto, idToComputation));
    CHECK_NE(computation.get(), nullptr);
    const int64_t computationId = computationProto.id();
    CHECK_NE(computationId, -1);
    CHECK(!idToComputation.contains(computationId));
    idToComputation[computationId] = computation.get();
    if (computationId == proto.entry_computation_id()) {
      CHECK_EQ(entryComputation, nullptr);
      entryComputation = computation.get();
    }
    computations.push_back(std::move(computation));
  }

  CHECK_NE(entryComputation, nullptr);

  // Sort the computations by their proto id.
  absl::c_sort(computations, [](const std::unique_ptr<HloComputation>& a,
                                const std::unique_ptr<HloComputation>& b) {
    return a->unique_id() < b->unique_id();
  });
  // Add computations to the module. Make computation and instruction names
  // unique. Re-assign unique IDs to the computations and instructions.
  for (std::unique_ptr<HloComputation>& computation : computations) {
    HloComputation* newComputation =
        module->AddComputationAndUnifyNamesAndIds(std::move(computation),
                                                  /*is_entry=*/false);
    if (newComputation == entryComputation) {
      module->ReplaceEntryComputation(newComputation);
    }
  }

  // Remove the old computations, which are currently dead.
  CHECK_OK(HloDCE().Run(module));

  ABSL_ASSIGN_OR_RETURN(StackFrames stack_frames,
                   StackFrames::FromProto(proto.stack_frame_index()));
  module->set_stack_frames(std::move(stack_frames));

  return absl::OkStatus();
}

// A map from the original shape indices of each parameter to the flattened
// parameter number.
using OriginalParamIndexToFlattenedNum =
    std::vector<absl::flat_hash_map<ShapeIndex, int64_t>>;

int64_t getFlattenedParamNumber(
    const OriginalParamIndexToFlattenedNum& originalParamIndexToFlattenedNum,
    int64_t paramNumber, const ShapeIndex& paramIndex) {
  return originalParamIndexToFlattenedNum[paramNumber].at(paramIndex);
}

// Returns a map from the original shape indices of each parameter to the
// flattened parameter number.
OriginalParamIndexToFlattenedNum getOriginalParamIndexToFlattenedNum(
    HloModule* hloModule) {
  OriginalParamIndexToFlattenedNum originalParamIndexToFlattened;
  HloComputation* entryComputation = hloModule->entry_computation();
  originalParamIndexToFlattened.reserve(entryComputation->num_parameters());
  int64_t paramNumber = 0;
  for (HloInstruction* paramInstruction :
       entryComputation->parameter_instructions()) {
    auto& paramMap = originalParamIndexToFlattened.emplace_back();
    ShapeUtil::ForEachLeafShape(paramInstruction->shape(),
                                [&](const Shape&, const ShapeIndex& index) {
                                  paramMap[index] = paramNumber++;
                                });
  }
  return originalParamIndexToFlattened;
}

// Flattens the given `shape`.
Shape getFlattenedShape(const Shape& shape) {
  std::vector<Shape> flattenedShapes;
  ShapeUtil::ForEachLeafShape(shape,
                              [&](const Shape& subShape, const ShapeIndex&) {
                                flattenedShapes.push_back(subShape);
                              });
  return ShapeUtil::MakeValidatedMaybeTupleShape(flattenedShapes).value();
}

// Get the flattened version of a computation layout.
//
// If `useTupleArgs` is true, the returned flattened computation layout will
// account for the flattened parameters being wrapped in a single tuple
// parameter.
ComputationLayout getFlattenedComputationLayout(
    const ComputationLayout& computationLayout, bool useTupleArgs) {
  // Flatten the result layout.
  ComputationLayout flattenedComputationLayout = ComputationLayout(
      ShapeLayout(getFlattenedShape(computationLayout.result_shape())));

  // Flatten the parameter layout.
  // When `useTupleArgs` is true, we will use a single flattened tuple for the
  // params. So this single Shape will hold the layout of all params.
  Shape tupleShape;
  tupleShape.set_element_type(PrimitiveType::TUPLE);
  for (int64_t i = 0; i != computationLayout.parameter_count(); ++i) {
    ShapeUtil::ForEachLeafShape(
        computationLayout.parameter_shape(i),
        [&](const Shape& subShape, const ShapeIndex&) {
          if (useTupleArgs) {
            *tupleShape.add_tuple_shapes() = subShape;
          } else {
            flattenedComputationLayout.add_parameter_layout(
                ShapeLayout(subShape));
          }
        });
  }
  if (useTupleArgs) {
    flattenedComputationLayout.add_parameter_layout(ShapeLayout(tupleShape));
  }
  return flattenedComputationLayout;
}

bool allowsPropagation(absl::Span<const bool> flags, int64_t index,
                       bool isTuple = false) {
  if (isTuple) {
    return absl::c_any_of(flags, [](bool allowed) { return allowed; });
  }
  return flags.size() == 1
             ? flags[0]
             : (index >= 0 && index < static_cast<int64_t>(flags.size()) &&
                flags[index]);
}

// Updates the entry computation layout of `hloModule` after Shardy device local
// code generation by copying layouts from `oldLayout` to the new local program
// shape and canonicalizing layouts for any parameter or output whose shape
// changed during partitioning or allows sharding propagation.
absl::Status updateEntryComputationLayout(HloModule* hloModule,
                                          const ComputationLayout& oldLayout) {
  ProgramShape newProgramShape =
      hloModule->entry_computation()->ComputeProgramShape();
  absl::Span<const bool> allowParams =
      hloModule->config().allow_spmd_sharding_propagation_to_parameters();
  absl::Span<const bool> allowOutput =
      hloModule->config().allow_spmd_sharding_propagation_to_output();

  // Record which parameters changed shape or allow sharding propagation and
  // copy the original parameter layouts onto the new local parameter shapes.
  mlir::SmallVector<bool> updateParametersLayout(
      newProgramShape.parameters_size());
  for (int64_t i = 0; i < newProgramShape.parameters_size(); ++i) {
    const Shape& oldParamShape = oldLayout.parameter_shape(i);
    Shape* newParamShape = newProgramShape.mutable_parameters(i);
    updateParametersLayout[i] =
        allowsPropagation(allowParams, i, newParamShape->IsTuple()) ||
        !Shape::Equal().IgnoreLayout()(oldParamShape, *newParamShape);
    ABSL_RETURN_IF_ERROR(
        LayoutUtil::CopyLayoutBetweenShapes(oldParamShape, newParamShape));
  }

  // Record which outputs changed shape or allow sharding propagation and copy
  // the original result layout onto the new local result shape.
  const Shape& oldResultShape = oldLayout.result_shape();
  Shape* newResultShape = newProgramShape.mutable_result();
  mlir::SmallVector<bool> updateOutputLayout;
  if (newResultShape->IsTuple()) {
    updateOutputLayout.reserve(newResultShape->tuple_shapes().size());
    for (int64_t i = 0; i < newResultShape->tuple_shapes().size(); ++i) {
      updateOutputLayout.push_back(
          allowsPropagation(allowOutput, i) ||
          !Shape::Equal().IgnoreLayout()(oldResultShape.tuple_shapes(i),
                                         newResultShape->tuple_shapes(i)));
    }
  } else {
    updateOutputLayout.push_back(
        allowsPropagation(allowOutput, 0) ||
        !Shape::Equal().IgnoreLayout()(oldResultShape, *newResultShape));
  }
  ABSL_RETURN_IF_ERROR(
      LayoutUtil::CopyLayoutBetweenShapes(oldResultShape, newResultShape));
  *hloModule->mutable_entry_computation_layout() =
      ComputationLayout(newProgramShape, /*ignore_layouts=*/false);

  // Give the changed or propagation allowed parameter and output shapes
  // canonical layouts.
  return hlo_sharding_util::CanonicalizeLayoutAfterShardingPropagation(
      hloModule, updateOutputLayout, updateParametersLayout);
}

// Returns the corresponding parameter number and index dependent on whether the
// returned HLO module will have a single tuple level tuple.
// - If `useTupleArgs` is true, then the param number will be 0 since there is
//   only one tuple param (holding the flattened params), with the param index
//   holding the location in that single tuple.
// - If `useTupleArgs` is false, then the param index will be ShapeIndex() since
//   all params are fully flattened with no tuple, and param number will be the
//   location in the flattened params.
std::pair<int64_t, ShapeIndex> getFlattenedParamNumberAndIndex(
    const OriginalParamIndexToFlattenedNum& originalParamIndexToFlattenedNum,
    int64_t parameterNumber, const ShapeIndex& parameterIndex,
    bool useTupleArgs) {
  int64_t flattenedIndex = getFlattenedParamNumber(
      originalParamIndexToFlattenedNum, parameterNumber, parameterIndex);
  if (useTupleArgs) {
    return {0, ShapeIndex{flattenedIndex}};
  }
  return {flattenedIndex, ShapeIndex()};
}

// Get the flattened version of a input-output alias config.
//
// If `useTupleArgs` is true, the returned flattened alias config will
// account for the flattened parameters being wrapped in a single tuple
// parameter.
HloInputOutputAliasConfig getFlattenedInputOutputAliasConfig(
    const HloInputOutputAliasConfig& inputOutputAliasConfig,
    const Shape& flattenedOutputShape,
    const OriginalParamIndexToFlattenedNum& originalParamIndexToFlattenedNum,
    bool useTupleArgs) {
  HloInputOutputAliasConfig flattenedInputOutputAliasConfig(
      flattenedOutputShape);
  int64_t resultIndex = 0;
  ShapeUtil::ForEachLeafShape(
      inputOutputAliasConfig.shape(),
      [&](const Shape&, const ShapeIndex& index) {
        if (const std::optional<HloInputOutputAliasConfig::Alias>& alias =
                inputOutputAliasConfig.GetAliasedParameter(index)) {
          auto [paramNumber, paramIndex] = getFlattenedParamNumberAndIndex(
              originalParamIndexToFlattenedNum, alias->parameter_number,
              alias->parameter_index, useTupleArgs);
          CHECK_OK(flattenedInputOutputAliasConfig.SetUpAlias(
              flattenedInputOutputAliasConfig.shape().IsTuple()
                  ? ShapeIndex{resultIndex}
                  : ShapeIndex(),
              paramNumber, paramIndex, alias->kind));
        }
        ++resultIndex;
      });
  return flattenedInputOutputAliasConfig;
}

// Get the flattened version of a buffer donors config.
//
// If `useTupleArgs` is true, the returned flattened buffer donors config will
// account for the flattened parameters being wrapped in a single tuple
// parameter.
HloBufferDonorConfig getFlattenedBufferDonorsConfig(
    const HloBufferDonorConfig& bufferDonorsConfig,
    const OriginalParamIndexToFlattenedNum& originalParamIndexToFlattenedNum,
    bool useTupleArgs) {
  HloBufferDonorConfig flattenedBufferDonorsConfig;
  for (const HloBufferDonorConfig::BufferDonor& bufferDonor :
       bufferDonorsConfig.buffer_donor()) {
    auto [paramNumber, paramIndex] = getFlattenedParamNumberAndIndex(
        originalParamIndexToFlattenedNum, bufferDonor.param_number,
        bufferDonor.param_index, useTupleArgs);
    CHECK_OK(
        flattenedBufferDonorsConfig.AddBufferDonor(paramNumber, paramIndex));
  }
  return flattenedBufferDonorsConfig;
}

// Remove `attributeNames` from the frontend attributes of `hloModule`.
void removeFrontendAttributes(HloModule* hloModule,
                              mlir::ArrayRef<mlir::StringRef> attributeNames) {
  FrontendAttributes feAttrs = hloModule->frontend_attributes();
  auto* map = feAttrs.mutable_map();
  for (const auto& attributeName : attributeNames) {
    map->erase(attributeName);
  }
  hloModule->set_frontend_attributes(feAttrs);
}

std::string getShardyDirIfShouldDump(const HloModule& hloModule,
                                     absl::string_view passName,
                                     bool isShardyVerbose) {
  const DebugOptions& debugOptions = hloModule.config().debug_options();
  if (!debugOptions.xla_enable_dumping()) {
    return "";
  }
  std::string shardyDir = debugOptions.xla_dump_to();
  if (shardyDir.empty()) {
    return "";
  }
  if (!DumpingEnabledForHloModule(hloModule)) {
    return "";
  }
  if (isShardyVerbose) {
    return shardyDir;
  }
  absl::string_view regex = debugOptions.xla_dump_hlo_pass_re();
  if (regex.empty() || !RE2::PartialMatch(passName, regex)) {
    return "";
  }
  return shardyDir;
}

constexpr size_t kMaxDisplayedAttrLength = 512;

std::string truncateForDiagnostic(absl::string_view value) {
  if (value.size() <= kMaxDisplayedAttrLength) {
    return std::string(value);
  }
  return absl::StrCat(value.substr(0, kMaxDisplayedAttrLength), "...");
}

std::string formatModuleConfig(const HloModule& hloModule) {
  std::string config =
      absl::StrCat("num_partitions=", hloModule.config().num_partitions());
  if (int64_t replicaCount = hloModule.config().replica_count();
      replicaCount > 1) {
    absl::StrAppend(&config, " and replica_count=", replicaCount);
  }
  return config;
}

// Checks that every imported `sdy.manual_computation` mesh matches the device
// count being partitioned over. Runs after Shardy import so V2 and V3 shardings
// share one representation. Modules with `num_partitions == 1` and neither SPMD
// partitioning nor Shardy device-local partitioning enabled are skipped so
// standalone propagation tests that omit `num_partitions` continue to run.
absl::Status validateManualComputationMeshes(
    const HloModule& hloModule, mlir::ModuleOp mlirModule,
    const mlir::sdy::PropagationOptions& options) {
  int64_t numPartitions = hloModule.config().num_partitions();
  int64_t replicaCount = hloModule.config().replica_count();
  bool generatesDeviceCode = mlir::sdy::shardyGeneratesDeviceCode(options);
  if (numPartitions < 1 ||
      (numPartitions == 1 && !hloModule.config().use_spmd_partitioning() &&
       !generatesDeviceCode)) {
    return absl::OkStatus();
  }
  // With `num_partitions == 1` and `replica_count > 1`,
  // `ConvertGlobalToLocalPass` partitions across replicas (see
  // `mlir::sdy::usePartitionId`). Avoid calling `usePartitionId` directly
  // because it CHECK-fails when both counts exceed 1.
  bool partitionOverReplicas =
      generatesDeviceCode && numPartitions == 1 && replicaCount > 1;
  int64_t expectedDevices =
      partitionOverReplicas ? replicaCount : numPartitions;

  std::optional<mlir::SymbolTable> symbolTable;
  absl::Status status = absl::OkStatus();
  mlirModule.walk<mlir::WalkOrder::PreOrder>(
      [&](mlir::sdy::ManualComputationOp op) {
        if (!symbolTable.has_value()) {
          symbolTable.emplace(mlirModule);
        }
        mlir::sdy::MeshAttr mesh = mlir::sdy::getCommonMesh(
            op.getInShardings().getShardings(),
            op.getOutShardings().getShardings(), *symbolTable);
        if (!mesh || mesh.empty()) {
          return mlir::WalkResult::advance();
        }

        std::string mismatch;
        if (std::optional<int64_t> deviceId = mesh.getSingleDeviceId()) {
          // `MeshAttr::verify` already rejects negative device IDs.
          if (*deviceId >= expectedDevices) {
            mismatch = absl::StrCat(" with device id ", *deviceId,
                                    " outside [0, ", expectedDevices, ")");
          }
        } else {
          // `MeshAttr::verify` ensures explicit `device_ids` on meshes with
          // axes are a permutation of `[0, product(axes))`, so checking the
          // axis product suffices.
          std::optional<int64_t> numDevices = 1;
          for (mlir::sdy::MeshAxisAttr axis : mesh.getAxes()) {
            auto [product, overflow] =
                OverflowSafeMultiply(*numDevices, axis.getSize());
            if (overflow) {
              numDevices = std::nullopt;
              break;
            }
            numDevices = product;
          }
          if (!numDevices.has_value()) {
            mismatch =
                " whose device count overflows int64_t and cannot be "
                "partitioned";
          } else if (*numDevices != expectedDevices) {
            mismatch = absl::StrCat(" with ", *numDevices,
                                    *numDevices == 1 ? " device" : " devices",
                                    ", which cannot be partitioned");
          }
        }
        if (mismatch.empty()) {
          return mlir::WalkResult::advance();
        }

        std::vector<std::string> details;
        if (!op.getManualAxes().empty()) {
          details.push_back(absl::StrCat(
              "manual_axes=",
              truncateForDiagnostic(
                  mlir::sdy::attributeToString(op.getManualAxesAttr()))));
        }
        if (!mlir::isa<mlir::UnknownLoc>(op.getLoc())) {
          details.push_back(absl::StrCat(
              "location=", truncateForDiagnostic(
                               mlir::sdy::attributeToString(op.getLoc()))));
        }
        std::string detailsClause =
            details.empty()
                ? ""
                : absl::StrCat(" (", absl::StrJoin(details, ", "), ")");
        status = absl::InvalidArgumentError(absl::StrCat(
            "Shardy manual computation (shard_map) uses mesh ",
            truncateForDiagnostic(mlir::sdy::attributeToString(mesh)), mismatch,
            " for a module compiled with ", formatModuleConfig(hloModule),
            detailsClause,
            ". Ensure the enclosing computation is compiled with a mesh and ",
            partitionOverReplicas ? "replica" : "partition",
            " count matching the manual computation."));
        return mlir::WalkResult::interrupt();
      });
  return status;
}

absl::Status runShardingPropagation(HloModule* hloModule,
                                    mlir::ModuleOp mlirModule,
                                    bool importMhloShardings,
                                    mlir::sdy::PropagationOptions options,
                                    absl::string_view passName) {
  VLOG(1) << "Using Shardy for XLA SPMD propagation.";

  const DebugOptions& debugOptions = hloModule->config().debug_options();
  bool isShardyVerbose =
      absl::StrContains(debugOptions.xla_dump_hlo_pass_re(), kShardyVerbose);
  std::string shardyDir =
      getShardyDirIfShouldDump(*hloModule, passName, isShardyVerbose);

  if (shardyDir == "sponge") {
    if (tsl::io::GetTestUndeclaredOutputsDir(&shardyDir) &&
        !shardyDir.empty()) {
      LOG(INFO) << "Shardy dump directory is sponge on undeclared outputs dir: "
                << shardyDir;
    } else {
      shardyDir.clear();
      LOG(WARNING) << "\"sponge\" specified as dump directory but "
                      "TEST_UNDECLARED_OUTPUTS_DIR is not set!";
    }
  }

  if (isShardyVerbose) {
    options.verifySingleMeshConsistency = true;
  }

  if (!shardyDir.empty()) {
    if (isShardyVerbose) {
      options.debugPropagationEdgeSharding = true;
      options.debugShardingOrigins = true;
    }
    shardyDir =
        tsl::io::JoinPath(shardyDir, "shardy", uniqueModuleName(*hloModule));
    LOG(INFO) << "Using Shardy output directory: " << shardyDir;
    ABSL_RETURN_IF_ERROR(tsl::Env::Default()->RecursivelyCreateDir(shardyDir));
  }
  // MLIR pipeline: (1) import, (2) Shardy, and (3) export.

  bool enableVerifier = false;
  if constexpr (tsl::kIsDebugBuild) {
    enableVerifier = true;
  }

  mlir::PassManager importPm(mlirModule->getContext());
  importPm.enableVerifier(enableVerifier);
  int dumpIndex = 0;
  importPm.addPass(mlir::sdy::createSaveModuleOpPass(shardyDir, "input_module",
                                                     dumpIndex++));

  bool enableHloShardingV3 =
      hloModule->config().debug_options().xla_enable_hlo_sharding_v3();
  // Fallback is required to support models exported earlier with mixed
  // serialization disabled. One such use case is ifrt where support for mixed
  // serialization was added recently here cl/900438035 but we need to wait for
  // 6 months compatibility window.
  // TODO (b/519501636): Remove this fallback once 6 months compatibility window
  // for ifrt has passed in Nov'2026.
  if (enableHloShardingV3 && (xla::sdy::hasFrontendMhloShardings(mlirModule) ||
                              xla::sdy::hasFrontendMeshes(mlirModule))) {
    // Fallback checks for mhlo sharding is not sufficient, we need to check for
    // meshes as well to handle shard map cases.
    LOG(WARNING)
        << "Module contains sdy shardings or meshes in frontend_attributes "
           "even when HloShardingV3 is enabled. This is probably due to stale "
           "model export, try re-exporting the model on HEAD (with "
           "HloShardingV3 enabled). Disabling HloShardingV3 here to prevent "
           "conflicts during Shardy import";
    hloModule->mutable_config()
        .mutable_debug_options()
        .set_xla_enable_hlo_sharding_v3(false);
    enableHloShardingV3 = false;
  }

  if (importMhloShardings) {
    // This branch is only used for testing. It allows us to test the module
    // with hlo shardings without the frontend attributes.
    LOG(WARNING) << "ShardyXLA is run against a module with HLO shardings. It "
                    "should be used only for testing.";
    auto spanToArrayRef = [](absl::Span<const bool> span) {
      return mlir::ArrayRef<bool>(span.data(), span.size());
    };

    addStablehloImportPipeline(
        importPm,
        spanToArrayRef(hloModule->config()
                           .allow_spmd_sharding_propagation_to_parameters()),
        spanToArrayRef(
            hloModule->config().allow_spmd_sharding_propagation_to_output()),
        enableHloShardingV3);
  } else {
    // This branch is in production.
    addSdyRoundTripImportPipeline(importPm, /*enableConstantImport=*/true,
                                  /*liftAndDedupMeshes=*/true,
                                  enableHloShardingV3);
  }
  {
    tsl::StatusScopedDiagnosticHandler diagnosticHandler(
        mlirModule->getContext());
    ABSL_RETURN_IF_ERROR(diagnosticHandler.consumeStatus(importPm.run(mlirModule)));
  }

  ABSL_RETURN_IF_ERROR(
      validateManualComputationMeshes(*hloModule, mlirModule, options));

  mlir::PassManager pm(mlirModule->getContext());
  pm.enableVerifier(enableVerifier);

  // NOTE: if we are using auto-spmd, we will use conservative propagation
  // since the TOAST cost model cannot account for split axes or padding.
  options.dumpDirectory = shardyDir;
  options.conservativePropagation = hloModule->use_auto_spmd_partitioning();
  options.enableAutoPartitioning = hloModule->use_auto_spmd_partitioning();
  mlir::sdy::addPropagationPipeline(pm, dumpIndex, options);

  bool shardyGeneratesDeviceCode =
      !options.avoidExportForPartitioning &&
      !options.enablePerInstructionPartitioning &&
      options.partitionerStage ==
          mlir::sdy::PartitionerStage::kConvertGlobalToLocal;
  xla::sdy::StablehloExportPipelineOptions stablehloExportPipelineOptions;
  stablehloExportPipelineOptions.addMissingShardingToControlFlow =
      !shardyGeneratesDeviceCode;
  stablehloExportPipelineOptions.enableHloShardingV3 = enableHloShardingV3;
  stablehloExportPipelineOptions.exportAllReduceScatter =
      debugOptions.xla_sdy_export_all_reduce_scatter();
  stablehloExportPipelineOptions.simplifyReplicatedShardings = true;
  stablehloExportPipelineOptions.clearReverseOpSharding =
      options.clearReverseOpSharding;
  addStablehloExportPipeline(pm, stablehloExportPipelineOptions);
  pm.addPass(mlir::sdy::createSaveModuleOpPass(shardyDir, "output_module",
                                               dumpIndex++));
  tsl::StatusScopedDiagnosticHandler diagnosticHandler(
      mlirModule->getContext());
  return diagnosticHandler.consumeStatus(pm.run(mlirModule));
}

bool isManualComputationShapeCustomCall(const HloInstruction* instruction) {
  return instruction->IsCustomCall(
      {toStringView(kGlobalToLocalShapeCallTargetName),
       toStringView(kLocalToGlobalShapeCallTargetName)});
}

std::string formatSourceLocation(const HloModule& hloModule,
                                 const HloInstruction& instruction) {
  const OpMetadata& metadata = instruction.metadata();
  if (metadata.stack_frame_id() != 0) {
    HloStackFrame frame =
        hloModule.get_stack_frame(StackFrameId{metadata.stack_frame_id()});
    if (!frame.empty()) {
      return absl::StrCat(frame);
    }
  }
  if (!metadata.source_file().empty()) {
    if (metadata.source_line() > 0) {
      return absl::StrCat(metadata.source_file(), ":", metadata.source_line());
    }
    return metadata.source_file();
  }
  return "";
}

absl::Status formatUnloweredManualComputationError(
    const HloModule& hloModule, const HloInstruction& instruction) {
  int64_t numPartitions = hloModule.config().num_partitions();
  std::string moduleConfig = formatModuleConfig(hloModule);
  if (numPartitions > 1 && !hloModule.config().use_spmd_partitioning()) {
    absl::StrAppend(&moduleConfig, " and use_spmd_partitioning=false");
  }

  bool isGlobalToLocal = instruction.custom_call_target() ==
                         toStringView(kGlobalToLocalShapeCallTargetName);
  std::string operandShapes = truncateForDiagnostic(
      instruction.operand_count() == 1
          ? ShapeUtil::HumanString(instruction.operand(0)->shape())
          : absl::StrCat(
                "(",
                absl::StrJoin(instruction.operands(), ", ",
                              [](std::string* out, const HloInstruction* op) {
                                absl::StrAppend(
                                    out, ShapeUtil::HumanString(op->shape()));
                              }),
                ")"));
  std::string resultShapes =
      truncateForDiagnostic(ShapeUtil::HumanString(instruction.shape()));
  std::vector<std::string> details = {
      absl::StrCat("instruction %", instruction.name()),
      absl::StrCat("target ", instruction.custom_call_target()),
      isGlobalToLocal ? absl::StrCat("global shape ", operandShapes,
                                     " -> local shape ", resultShapes)
                      : absl::StrCat("local shape ", operandShapes,
                                     " -> global shape ", resultShapes),
  };

  if (instruction.has_sharding()) {
    details.push_back(absl::StrCat(
        "sharding=", truncateForDiagnostic(instruction.sharding().ToString())));
  }
  absl::string_view shardingsKey =
      toStringView(isGlobalToLocal ? kInShardings : kOutShardings);
  for (absl::string_view key : {shardingsKey, toStringView(kManualAxes)}) {
    if (std::optional<std::string> value =
            instruction.get_frontend_attribute(key)) {
      details.push_back(absl::StrCat(key, "=", truncateForDiagnostic(*value)));
    }
  }
  const auto& moduleAttrs = hloModule.frontend_attributes().map();
  if (auto it = moduleAttrs.find(toStringView(kMeshesRoundTripAttr));
      it != moduleAttrs.end()) {
    details.push_back(absl::StrCat(toStringView(kMeshesRoundTripAttr), "=",
                                   truncateForDiagnostic(it->second)));
  }
  if (!instruction.metadata().op_name().empty()) {
    details.push_back(
        absl::StrCat("op_name=\"", instruction.metadata().op_name(), "\""));
  }
  if (std::string sourceLocation = formatSourceLocation(hloModule, instruction);
      !sourceLocation.empty()) {
    details.push_back(absl::StrCat("source ", sourceLocation));
  }

  absl::string_view guidance =
      numPartitions > 1
          ? "Enable SPMD partitioning with Shardy sharding propagation for "
            "this module."
          : "Ensure the enclosing computation is compiled with a mesh and "
            "partition count matching the manual computation.";
  return absl::InvalidArgumentError(absl::StrCat(
      "Shardy manual computation (shard_map) cannot be partitioned because "
      "Shardy sharding propagation is disabled for a module compiled with ",
      moduleConfig, " (", absl::StrJoin(details, ", "), "). ", guidance));
}

// When Shardy sharding propagation is disabled, placeholder
// `xla.sdy.GlobalToLocalShape` and `xla.sdy.LocalToGlobalShape` custom calls
// are not imported by `SdyRoundTripShardMapImportPass` and have no backend
// emitter (trivial `sdy.manual_computation` ops whose manual-axis sizes
// multiply to 1 are already canonicalized away in
// `addSdyRoundTripExportPipeline`), so reject any remaining reachable call.
absl::Status validateNoManualComputationCustomCalls(
    const HloModule& hloModule,
    const absl::flat_hash_set<absl::string_view>& executionThreads) {
  auto hasShapeCustomCall = [](const HloComputation* computation) {
    return absl::c_any_of(computation->instructions(),
                          isManualComputationShapeCustomCall);
  };
  // Scan directly first so valid compiles avoid post-order DFS allocations.
  if (!hloModule.has_entry_computation() ||
      !absl::c_any_of(hloModule.computations(executionThreads),
                      hasShapeCustomCall)) {
    return absl::OkStatus();
  }

  // Filter to computations reachable from the entry computation so dead
  // computations (removed later by HloDCE) are not rejected. Visit callers
  // before callees and instructions in post-order so the error reports the
  // outermost `GlobalToLocalShape` before `LocalToGlobalShape`.
  HloComputation* entry = hloModule.entry_computation();
  std::vector<HloComputation*> computations =
      entry->MakeEmbeddedComputationsList();
  computations.push_back(entry);
  for (auto it = computations.rbegin(); it != computations.rend(); ++it) {
    const HloComputation* computation = *it;
    if ((!executionThreads.empty() &&
         !executionThreads.contains(computation->execution_thread())) ||
        !hasShapeCustomCall(computation)) {
      continue;
    }
    for (const HloInstruction* instruction :
         computation->MakeInstructionPostOrder()) {
      if (isManualComputationShapeCustomCall(instruction)) {
        return formatUnloweredManualComputationError(hloModule, *instruction);
      }
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<bool> eraseInlineableAttrForShardyManualComputations(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& executionThreads) {
  std::vector<HloComputation*> calleesToRename;
  absl::flat_hash_set<HloComputation*> seenCallees;
  for (HloComputation* computation : module->computations(executionThreads)) {
    for (HloInstruction* instruction : computation->instructions()) {
      if (instruction->opcode() == HloOpcode::kCall &&
          absl::StrContains(instruction->to_apply()->name(),
                            toStringView(kManualComputationFuncName))) {
        if (std::optional<std::string> inlineable =
                instruction->get_frontend_attribute(
                    parallel::kInlineableAttr)) {
          absl::string_view value = *inlineable;
          TF_RET_CHECK(value == "false" ||
                       value == parallel::kXlaLateInlinePolicy ||
                       value == "auto")
              << "Unexpected inlineable attribute value: " << value;
          instruction->erase_frontend_attribute(parallel::kInlineableAttr);
          HloComputation* callee = instruction->to_apply();
          if (seenCallees.insert(callee).second) {
            calleesToRename.push_back(callee);
          }
        }
      }
    }
  }
  // TODO(b/436603025). CallInliner do not inline the Shardy related manual
  // computations based on the callee name. We have to rename the callee to a
  // name such that it can be inlined. If we can remove the special handling in
  // CallInliner, we can remove this renaming. Rename in a second pass so every
  // call site sharing a callee is visited before its name changes, preserving
  // traversal order for deterministic uniquified names.
  for (HloComputation* callee : calleesToRename) {
    module->SetAndUniquifyComputationName(callee, "inlineable_callee");
  }
  return !calleesToRename.empty();
}

}  // namespace

absl::StatusOr<bool> ShardyXLA::RunImpl(
    HloModule* hloModule,
    const absl::flat_hash_set<absl::string_view>& executionThreads) {
  auto moduleFrontendAttrs = hloModule->frontend_attributes().map();
  bool useTupleArgs = moduleFrontendAttrs.contains(kUseTupleArgs);
  bool importMhloShardings = moduleFrontendAttrs.contains(kImportMhloShardings);

  // If propagation is enabled, we don't need to erase the inlineable attribute
  // for manual computations, since StablehloExportPipeline can handle it.
  if (!runSdyShardingPropagation) {
    ABSL_RETURN_IF_ERROR(
        validateNoManualComputationCustomCalls(*hloModule, executionThreads));
    ABSL_ASSIGN_OR_RETURN(bool changed,
                     eraseInlineableAttrForShardyManualComputations(
                         hloModule, executionThreads));
    if (!useTupleArgs) {
      // Nothing more to do.
      return changed;
    }
  }

  // The auto-spmd flag is present in both the HLO module and the config. Apply
  // auto spmd partitioning if either is true.
  if (hloModule->use_auto_spmd_partitioning() ||
      hloModule->config().use_auto_spmd_partitioning()) {
    hloModule->set_use_auto_spmd_partitioning(true);
  }

  // HLO -> StableHLO
  auto mlirContext = std::make_unique<mlir::MLIRContext>();
  loadAllRequiredDialects(mlirContext.get());
  ABSL_ASSIGN_OR_RETURN(mlir::OwningOpRef<mlir::ModuleOp> mlirModule,
                   xla::ConvertHloToStablehlo(*mlirContext.get(), hloModule));

  // Store the entry computation layout, input-output alias config, and buffer
  // donors, which will be restored in the end, since MLIR does not preserve
  // those properties.
  ComputationLayout flattenedEntryComputationLayout =
      getFlattenedComputationLayout(hloModule->entry_computation_layout(),
                                    useTupleArgs);
  OriginalParamIndexToFlattenedNum originalParamIndexToFlattenedNum =
      getOriginalParamIndexToFlattenedNum(hloModule);
  HloInputOutputAliasConfig oldInputOutputAliasConfig =
      hloModule->input_output_alias_config();
  HloBufferDonorConfig flattenedBufferDonorsConfig =
      getFlattenedBufferDonorsConfig(hloModule->buffer_donor_config(),
                                     originalParamIndexToFlattenedNum,
                                     useTupleArgs);

  if (runSdyShardingPropagation) {
    propagationOptions.replicaCount = hloModule->config().replica_count();
    propagationOptions.partitionCount = hloModule->config().num_partitions();
    ABSL_RETURN_IF_ERROR(runShardingPropagation(hloModule, mlirModule.get(),
                                           importMhloShardings,
                                           propagationOptions, name()));
  }

  // TODO(b/431836696): Remove once issue is fixed.
  if (useTupleArgs) {
    mlirModule.get()->removeAttr(
        "mhlo.xla_entry_computation_parameter_layouts");
    mlirModule.get()->removeAttr("mhlo.xla_entry_computation_parameter_tiles");
  }

  // StableHlo -> HLO
  HloProto hloProto;
  ABSL_RETURN_IF_ERROR(ConvertStablehloWithManyArgsToHloProto(*mlirModule, &hloProto,
                                                         useTupleArgs));
  ABSL_RETURN_IF_ERROR(
      createFromProtoAndReplaceComputations(hloModule, hloProto.hlo_module()));

  // If the module returns a single tensor as result with sharding,
  // ConvertMlirHloToHlo still generates the tuple and get-tuple-element as the
  // root instructions. We use the TupleSimplifier as a temporary solution.
  CHECK_OK(TupleSimplifier().Run(hloModule));

  hloModule->set_input_output_alias_config(getFlattenedInputOutputAliasConfig(
      oldInputOutputAliasConfig,
      hloModule->entry_computation()->root_instruction()->shape(),
      originalParamIndexToFlattenedNum, useTupleArgs));
  hloModule->set_buffer_donor_config(std::move(flattenedBufferDonorsConfig));

  if (runSdyShardingPropagation &&
      mlir::sdy::shardyGeneratesDeviceCode(propagationOptions)) {
    const HloModuleProto& proto = hloProto.hlo_module();
    if (proto.has_spmd_output_sharding()) {
      ABSL_ASSIGN_OR_RETURN(HloSharding hlo_sharding,
                       HloSharding::FromProto(proto.spmd_output_sharding()));
      hloModule->set_spmd_output_sharding(std::move(hlo_sharding));
    }
    if (!proto.spmd_parameters_shardings().empty() ||
        proto.has_spmd_output_sharding()) {
      std::vector<HloSharding> param_shardings;
      param_shardings.reserve(proto.spmd_parameters_shardings_size());
      for (const auto& sharding_proto : proto.spmd_parameters_shardings()) {
        ABSL_ASSIGN_OR_RETURN(HloSharding sharding,
                         HloSharding::FromProto(sharding_proto));
        param_shardings.push_back(std::move(sharding));
      }
      hloModule->set_spmd_parameters_shardings(std::move(param_shardings));
    }

    ABSL_RETURN_IF_ERROR(updateEntryComputationLayout(
        hloModule, flattenedEntryComputationLayout));
  } else {
    // Restore entry computation layout.
    *hloModule->mutable_entry_computation_layout() =
        std::move(flattenedEntryComputationLayout);

    ABSL_RETURN_IF_ERROR(
        hlo_sharding_util::CanonicalizeLayoutAfterShardingPropagation(
            hloModule,
            hloModule->config().allow_spmd_sharding_propagation_to_output(),
            hloModule->config()
                .allow_spmd_sharding_propagation_to_parameters()));
  }

  // We don't fully replace the HLO module, so it will continue to have the
  // temporary frontend attributes. So clean them up as XLA won't need them.
  removeFrontendAttributes(
      hloModule, {kUseTupleArgs, kImportMhloShardings, kMeshesRoundTripAttr,
                  kInTupleShardings, kOutTupleShardings});

  return true;
}

namespace {

class ShardyXLAFactory : public HloPassFactory {
 public:
  absl::string_view name() const override { return "shardy-xla"; }

  absl::StatusOr<std::unique_ptr<HloPassInterface>> Create(
      const HloPassContext&, const HloPassOptions& options) const override {
    return std::make_unique<ShardyXLA>(
        options.Get<bool>("run_sharding_propagation").value_or(true));
  }
};

const HloPassFactory* const kShardyXLARegistration =
    RegisterHloPassFactory<ShardyXLAFactory>();

}  // namespace

}  // namespace sdy
}  // namespace xla
