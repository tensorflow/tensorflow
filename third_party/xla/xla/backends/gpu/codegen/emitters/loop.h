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
#ifndef XLA_BACKENDS_GPU_CODEGEN_EMITTERS_LOOP_H_
#define XLA_BACKENDS_GPU_CODEGEN_EMITTERS_LOOP_H_

#include <cstdint>
#include <optional>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/codegen/emitters/mlir_kernel_emitter.h"
#include "xla/backends/gpu/core/launch_dimensions.h"
#include "xla/backends/gpu/hlo/analysis/gpu_fusible.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/codegen/emitters/computation_partitioner.h"
#include "xla/codegen/emitters/kernel_arguments.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/indexing_map.h"
#include "xla/hlo/ir/hlo_instructions.h"

namespace xla {
namespace gpu {

// Generic loop fusion.
class LoopFusion final : public MlirKernelEmitter {
 public:
  explicit LoopFusion(
      const HloFusionAnalysis& analysis,
      std::optional<int64_t> max_threads_per_block = std::nullopt)
      : analysis_(analysis),
        unroll_factor_(ComputeLoopFusionConfig(analysis)),
        max_threads_per_block_(max_threads_per_block) {}
  LaunchDimensions launch_dimensions() const override;
  int unroll_factor() const override { return unroll_factor_; }
  bool WritesOutputsContiguously() const override { return true; }
  const HloFusionAnalysis* fusion_analysis() const override {
    return &analysis_;
  }

  std::optional<IndexingMap> ComputeThreadIdToOutputIndexing(
      int64_t root_index,
      SymbolicExprContext* symbolic_expr_context) const override;

  std::optional<std::vector<IndexingMap>> ComputeThreadIdToInputIndexing(
      int64_t root_index,
      SymbolicExprContext* symbolic_expr_context) const override;

 private:
  absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> CreateMLIRModule(
      mlir::MLIRContext& context, const HloFusionInstruction& fusion,
      const std::string& entry_function_name,
      const BufferAssignment* buffer_assignment,
      emitters::KernelArguments::Options kernel_arguments_options)
      const override;

  absl::Status EmitEntryFunction(
      const emitters::PartitionedComputations& computations,
      const emitters::CallTargetProvider& call_targets,
      mlir::func::FuncOp entry_function,
      const HloFusionInstruction& fusion) const override;

  WorkDimensions GetWorkDimensions() const;

 private:
  const HloFusionAnalysis& analysis_;
  int unroll_factor_;
  std::optional<int64_t> max_threads_per_block_;
};

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_CODEGEN_EMITTERS_LOOP_H_
