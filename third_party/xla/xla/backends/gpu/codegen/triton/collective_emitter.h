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

#ifndef XLA_BACKENDS_GPU_CODEGEN_TRITON_COLLECTIVE_EMITTER_H_
#define XLA_BACKENDS_GPU_CODEGEN_TRITON_COLLECTIVE_EMITTER_H_

#include <cstdint>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/core/launch_dimensions.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/backends/gpu/runtime/collective_config.h"
#include "xla/backends/gpu/runtime/collective_params.h"
#include "xla/codegen/emitters/kernel_arguments.h"
#include "xla/codegen/xtile/codegen/emitter_helpers.h"
#include "xla/codegen/xtile/ir/xtile_ops.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/service/buffer_assignment.h"
#include "xla/shape.h"
#include "xla/types.h"  // IWYU pragma: keep

namespace xla {
class DeviceAssignment;
class GpuTopology;
}  // namespace xla

namespace xla::gpu {

// Returns the block level fusion config for the collective kernel.
// For now only all-reduce is supported.
// If an std::nullopt is returned, it implies that the collective kernel is
// not supported and cannot be emitted.
absl::StatusOr<xla::xtile::BlockLevelFusionConfig>
GetCollectiveBlockLevelFusionConfig(
    const GpuTopology& gpu_topology, const HloFusionInstruction* fusion_instr,
    const DeviceAssignment* device_assignment = nullptr);

// Codegen info for a collective fusion.
// Example: 2 GPUs, 1-shot all-reduce -> entry_spec has 1 scratch slot.
// TODO(b/579307586): Add the peer-op graph here for peer-op fusions.
struct CollectiveCodegenInfo {
  xtile::CollectiveEntrySpec entry_spec;
};

// Launch info for a collective fusion, built by `BuildCollectiveLaunchInfo`.
// Example: 2 GPUs, 1-shot all-reduce:
//  - BuildKernelArguments: buffer args plus scratch/signal tables and rank.
//  - BuildKernelSpec: signal and scratch allocations for the launch.
//  - `fusion` and `gpu_topology` passed to the builder must outlive this
//    object.
class CollectiveLaunchInfo {
 public:
  const CollectiveCodegenInfo& codegen() const { return codegen_; }
  const CollectiveConfig& collective_config() const& {
    return collective_config_;
  }
  CollectiveConfig&& collective_config() && {
    return std::move(collective_config_);
  }
  SymmetricMemoryType symmetric_memory_type() const {
    return symmetric_memory_type_;
  }
  const HloFusionInstruction* absl_nonnull fusion() const { return fusion_; }
  const GpuTopology* absl_nonnull gpu_topology() const { return gpu_topology_; }

  // Builds kernel arguments for this collective fusion, including trailing
  // unmanaged scratch/signal tables, rank, and peer-pointer-table flags.
  //  - The `SliceProvider` overload resolves managed buffer slices via the
  //    supplied callback.
  //  - The `BufferAssignment` overload resolves slices with
  //    `buffer_assignment.GetUniqueSlice`.
  absl::StatusOr<emitters::KernelArguments> BuildKernelArguments(
      emitters::KernelArguments::SliceProvider slice_provider,
      const emitters::KernelArguments::BufferAlignment& buffer_alignment,
      emitters::KernelArguments::Options options = {}) const;
  absl::StatusOr<emitters::KernelArguments> BuildKernelArguments(
      const BufferAssignment& buffer_assignment,
      const emitters::KernelArguments::BufferAlignment& buffer_alignment,
      emitters::KernelArguments::Options options = {}) const;

  // Builds the `CollectiveKernelSpec` (signal and scratch allocations) for
  // `launch_dimensions`, passing `nullptr` for `DeviceAssignment`.
  absl::StatusOr<CollectiveKernelSpec> BuildKernelSpec(
      const LaunchDimensions& launch_dimensions) const;

 private:
  friend absl::StatusOr<CollectiveLaunchInfo> BuildCollectiveLaunchInfo(
      const HloFusionInstruction* absl_nonnull fusion,
      const HloFusionAnalysis& analysis,
      const GpuTopology* absl_nonnull gpu_topology);

  CollectiveLaunchInfo(CollectiveCodegenInfo codegen,
                       CollectiveConfig collective_config,
                       SymmetricMemoryType symmetric_memory_type,
                       const HloFusionInstruction* absl_nonnull fusion,
                       const GpuTopology* absl_nonnull gpu_topology)
      : codegen_(std::move(codegen)),
        collective_config_(std::move(collective_config)),
        symmetric_memory_type_(symmetric_memory_type),
        fusion_(fusion),
        gpu_topology_(gpu_topology) {}

  CollectiveCodegenInfo codegen_;
  CollectiveConfig collective_config_;
  SymmetricMemoryType symmetric_memory_type_;
  const HloFusionInstruction* absl_nonnull fusion_;
  const GpuTopology* absl_nonnull gpu_topology_;
};

// Returns true if `fusion` contains @all_to_all custom calls and no collective
// hero. Returns an error if both a collective and @all_to_all custom calls
// appear in the same fusion.
absl::StatusOr<bool> IsPeerOpsFusion(const HloFusionInstruction& fusion);

// Builds the codegen-only metadata for a collective `fusion`.
// Returns an error if `fusion` has no collective hero.
absl::StatusOr<CollectiveCodegenInfo> BuildCollectiveCodegenInfo(
    const HloFusionInstruction& fusion);

// Builds the full launch metadata for a collective `fusion` described by
// `analysis` and targeting `gpu_topology`.
//  - Returns an error if `analysis` is not a collective Triton fusion, uses
//    `num_ctas > 1`, does not have a single collective fusion hero, or if
//    `fusion` has no collective hero.
//  - `fusion` and `gpu_topology` must outlive the returned object.
absl::StatusOr<CollectiveLaunchInfo> BuildCollectiveLaunchInfo(
    const HloFusionInstruction* absl_nonnull fusion,
    const HloFusionAnalysis& analysis,
    const GpuTopology* absl_nonnull gpu_topology);

// Sets the BlockLevelFusionConfig for a collective op inside the
// GpuBackendConfig for the fusion instruction.
// Returns an error in case the collective configuration cannot be set.
absl::Status TrySetGpuBackendConfigForCollective(
    const GpuTopology& gpu_topology, HloFusionInstruction* fusion_instr,
    const DeviceAssignment* device_assignment = nullptr);

// Rewrites stablehlo all-reduce op to a triton implementation.
mlir::LogicalResult RewriteAllReduce(mlir::stablehlo::AllReduceOp op,
                                     mlir::PatternRewriter& rewriter);

// Rewrites stablehlo all-gather op to a triton implementation.
mlir::LogicalResult RewriteAllGather(mlir::stablehlo::AllGatherOp op,
                                     mlir::PatternRewriter& rewriter);

// Rewrites stablehlo all-to-all op to a triton implementation.
mlir::LogicalResult RewriteAllToAll(mlir::stablehlo::AllToAllOp op,
                                    mlir::PatternRewriter& rewriter);

// Rewrites xtile reduce-scatter op to a triton implementation.
mlir::LogicalResult RewriteReduceScatter(xla::xtile::ReduceScatterOp op,
                                         mlir::PatternRewriter& rewriter);

// Returns the symmetric memory type for the scratch or symmetric IO buffers of
// the collective kernel emitted for `instr` (a collective or a collective
// fusion), or an error if the collective is cross-host and cross-host symmetric
// memory collectives are not supported on `gpu_topology`.
absl::StatusOr<SymmetricMemoryType> GetSymmetricMemoryType(
    const GpuTopology& gpu_topology, const HloInstruction& instr,
    const DeviceAssignment* device_assignment = nullptr);
// Creates a CollectiveKernelSpec for a given collective or fusion instruction.
// `symmetric_memory_type` is used for collective symmetric buffers.
absl::StatusOr<CollectiveKernelSpec> CreateCollectiveKernelSpec(
    const GpuTopology& gpu_topology, const HloInstruction* instr,
    const LaunchDimensions& launch_dimensions,
    SymmetricMemoryType symmetric_memory_type,
    const DeviceAssignment* device_assignment);

// Returns true if `rs` needs to be reshaped by `FlattenReduceScatterFusion`
// before tiling: either an output is not divisible by the replica group size
// along the scatter dimension, or its per-rank element count is not a power of
// two.
bool ShouldFlattenReduceScatter(
    const HloReduceScatterInstruction* absl_nonnull rs);

// Reshapes a reduce-scatter fusion so every operand is scattered along dim 0
// with output dim 0 equal to R (the number of ranks per group), and wraps the
// fusion inputs and outputs in bitcasts in the parent computation.
// For example, with R = 2, an operand `f32[2,4,8] -> f32[1,4,8]` is reshaped
// to `f32[4,16] -> f32[2,16]`.
absl::Status FlattenReduceScatterFusion(
    HloFusionInstruction* absl_nonnull fusion_instr);

// Returns the collective instruction (all-reduce, all-gather, all-to-all, or
// reduce-scatter) of a collective fusion computation, or nullptr if there is
// none.
const HloInstruction* GetCollectiveHero(const HloComputation* computation);
HloInstruction* GetMutableCollectiveHero(HloComputation* computation);

}  // namespace xla::gpu
#endif  // XLA_BACKENDS_GPU_CODEGEN_TRITON_COLLECTIVE_EMITTER_H_
