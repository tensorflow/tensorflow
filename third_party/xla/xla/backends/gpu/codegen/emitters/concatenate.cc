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

#include "xla/backends/gpu/codegen/emitters/concatenate.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "xla/backends/gpu/core/launch_dimensions.h"
#include "xla/backends/gpu/hlo/analysis/gpu_fusible.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/backends/gpu/runtime/gpu_constants.h"
#include "xla/codegen/emitters/computation_partitioner.h"
#include "xla/codegen/emitters/concatenate_kernel_emitter.h"
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/codegen/emitters/kernel_arguments.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/indexing_map.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/runtime/work_dimensions.h"
#include "xla/service/buffer_assignment.h"

namespace xla {
namespace gpu {

using KernelEmitter = emitters::ConcatenateFusionKernelEmitter;

ConcatenateFusion::ConcatenateFusion(const HloFusionAnalysis& analysis)
    : analysis_(analysis),
      largest_shape_(KernelEmitter::GetIndexingShape(analysis_.fusion_spec())),
      unroll_factor_(ComputeLoopFusionConfig(analysis_, largest_shape_)) {
  unroll_factor_ = KernelEmitter::GetValidUnrollFactor(analysis_.fusion_spec(),
                                                       unroll_factor_);
}

LaunchDimensions ConcatenateFusion::launch_dimensions() const {
  return MaybeSplitLaunchDimensionsX(
      CalculateLaunchDimensions(largest_shape_, analysis_.device_info(),
                                unroll_factor_),
      analysis_.device_info());
}

std::optional<IndexingMap> ConcatenateFusion::ComputeThreadIdToOutputIndexing(
    int64_t root_index, SymbolicExprContext* ctx) const {
  return std::nullopt;
}

std::optional<std::vector<IndexingMap>>
ConcatenateFusion::ComputeThreadIdToInputIndexing(
    int64_t root_index, SymbolicExprContext* ctx) const {
  IndexingMap map_for_largest_shape =
      KernelEmitter::ComputeWorkItemIdToOutputIndexing(GetWorkDimensions(),
                                                       largest_shape_, ctx);
  // TODO(b/331356433): Handle other hero operands correctly.
  std::vector<IndexingMap> result(
      analysis_.fusion_hero(root_index).GetOperands().size(),
      map_for_largest_shape);
  return result;
}

absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>>
ConcatenateFusion::CreateMLIRModule(
    mlir::MLIRContext& mlir_context, const HloFusionInstruction& fusion,
    const std::string& entry_function_name,
    const BufferAssignment* buffer_assignment,
    emitters::KernelArguments::Options kernel_arguments_options) const {
  emitters::ConcatenateFusionKernelEmitter emitter(
      mlir_context, fusion, analysis_.fusion_spec(), buffer_assignment,
      GetDefaultBufferAlignment(), GetWorkDimensions(), entry_function_name,
      BackendKind::kGpu, kernel_arguments_options);

  ABSL_ASSIGN_OR_RETURN(auto kernel_definition, emitter.EmitKernelDefinition());
  return std::move(kernel_definition).TakeSource().TakeModule();
}

absl::Status ConcatenateFusion::EmitEntryFunction(
    const emitters::PartitionedComputations& computations,
    const emitters::CallTargetProvider& call_targets,
    mlir::func::FuncOp entry_function,
    const HloFusionInstruction& fusion) const {
  return absl::UnimplementedError("This shouldn never be called.");
}

WorkDimensions ConcatenateFusion::GetWorkDimensions() const {
  WorkDimensions work_dimensions = launch_dimensions().AsWorkDimensions();
  work_dimensions.work_tile_size.dimensions.push_back(unroll_factor_);
  return work_dimensions;
}

}  // namespace gpu
}  // namespace xla
