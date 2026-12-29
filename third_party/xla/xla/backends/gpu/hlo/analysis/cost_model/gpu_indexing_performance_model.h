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

#ifndef XLA_BACKENDS_GPU_HLO_ANALYSIS_COST_MODEL_GPU_INDEXING_PERFORMANCE_MODEL_H_
#define XLA_BACKENDS_GPU_HLO_ANALYSIS_COST_MODEL_GPU_INDEXING_PERFORMANCE_MODEL_H_

#include <cstdint>
#include <string>
#include <variant>

#include "absl/base/attributes.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/function_ref.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/fusion_analysis_cache.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_hlo_cost_analysis.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model_base.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/hlo_op_profiles.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/tiling/tiled_hlo.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/transforms/instruction_fusion.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tsl/concurrency/executor.h"
#include "xla/tsl/concurrency/future.h"

namespace xla {
namespace gpu {

// Contains informations about block level parameters and run time of a fusion.
struct TiledRunTimeData {
  EstimateRunTimeData runtime_data;
  xla::xtile::BlockLevelParameters block_level_parameters;

  std::string ToString() const {
    return absl::StrCat("block_config: {", block_level_parameters.ToString(),
                        "}, ", runtime_data.ToString());
  }

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const TiledRunTimeData& data) {
    sink.Append(data.ToString());
  }
};

using TiledRunTimeDataOrError = std::variant<TiledRunTimeData, FusionDecision>;

using TopKTiledRunTimeDataOrError =
    std::variant<absl::InlinedVector<TiledRunTimeData, 4>, FusionDecision>;

// Implementation of Cost Model that uses indexing analysis to estimate amount
// of compute and memory access time.
class GpuPerformanceModelWithIndexingAnalysis : public GpuPerformanceModelBase {
 public:
  // When `symbolic_expr_context_pool` is non-null, contexts are borrowed from
  // it (and the caller must ensure it outlives this model and any pending
  // futures). Otherwise the model uses its own lazy pool of single-threaded
  // contexts.
  explicit GpuPerformanceModelWithIndexingAnalysis(
      const se::DeviceDescription* device_info,
      HloFusionAnalysisCache* fusion_analysis_cache,
      HloCostAnalysis::ShapeSizeFunction shape_size,
      bool enable_same_shape_multi_output_fusion,
      SymbolicExprContextPool* absl_nullable symbolic_expr_context_pool
          ABSL_ATTRIBUTE_LIFETIME_BOUND = nullptr)
      : hlo_op_profile_(&HloOpProfiles::Singleton().GetProfile(*device_info)),
        device_info_(device_info),
        fusion_analysis_cache_(fusion_analysis_cache),
        shape_size_(shape_size),
        cost_analysis_(
            GpuHloCostAnalysis::Options{shape_size_,
                                        /*per_second_rates=*/{},
                                        /*min_latencies_seconds=*/{},
                                        /*count_multiple_input_accesses=*/true},
            *hlo_op_profile_, device_info_->threads_per_warp()),
        owned_symbolic_expr_context_pool_(CreateSymbolicExprContextPool()),
        symbolic_expr_context_pool_(symbolic_expr_context_pool != nullptr
                                        ? symbolic_expr_context_pool
                                        : &owned_symbolic_expr_context_pool_),
        enable_same_shape_multi_output_fusion_(
            enable_same_shape_multi_output_fusion) {}

  // Returns the number of warps for `tiled_hlo_computation`, a tiling of
  // `fusion_adaptor`.
  static int64_t EstimateNumWarps(
      const HloFusionAdaptor& fusion_adaptor,
      const TiledHloComputation& tiled_hlo_computation);

  absl::StatusOr<EstimateRunTimeData> EstimateRunTimeForTiledHloComputation(
      const HloFusionAdaptor& fusion_adaptor,
      const TiledHloComputation& tiled_hlo_computation,
      const xla::xtile::BlockLevelParameters& block_level_parameters);

  // Estimate the run time of the fusion with the given launch dimensions and
  // output tile sizes.
  //
  // The model uses TilingSpace to build a TiledHloComputation with the given
  // tile sizes. This way it can better estimate the amount of memory access and
  // computation.
  absl::StatusOr<EstimateRunTimeData> EstimateRunTimeForTiledFusion(
      const HloFusionAdaptor& fusion_adaptor,
      const xla::xtile::BlockLevelParameters& block_level_parameters);

  // Estimate the run time of an Hlo instruction assuming it is emitted by
  // Triton.
  absl::StatusOr<EstimateRunTimeData> EstimateRunTimeForTriton(
      const HloInstruction* instr,
      const xla::xtile::BlockLevelParameters* block_level_parameters = nullptr);

  // Estimates the best tile sizes for the given fusion. Iterates over all the
  // good tile sizes provided by TilingSpace, estimates the run time for each of
  // them.
  //
  // Returns status if there is an error that we can't recover from.
  // Returns FusionDecision if the fusion can't be tiled or there are no valid
  // block level parameters.
  // Otherwise returns block level parameters that give the best execution time.
  //
  // NOTE: `fusion_adaptor` and `this` are captured; callers must ensure both
  // `fusion_adaptor` and this model instance outlive the returned
  // `tsl::Future`. If executor is nullptr, defaults to
  // tsl::InlineExecutor::Instance().
  tsl::Future<TiledRunTimeDataOrError> TryFindBestTilingForFusionAsync(
      const HloFusionAdaptor& fusion_adaptor,
      tsl::Executor* executor = nullptr);

  // Returns top_k (possibly fewer if not enough valid tilings are found) block
  // level parameters for the given fusion.
  //
  // NOTE: `fusion_adaptor` and `this` are captured; callers must ensure both
  // `fusion_adaptor` and this model instance outlive the returned
  // `tsl::Future`. If executor is nullptr, defaults to
  // tsl::InlineExecutor::Instance().
  tsl::Future<TopKTiledRunTimeDataOrError> TryFindTopKBestTilingsForFusionAsync(
      const HloFusionAdaptor& fusion_adaptor, int top_k,
      tsl::Executor* executor = nullptr);

  // Returns an estimate how many FLOPs will be used to produce one element of
  // the output.
  int64_t FlopsPerElement(const HloInstruction* instr) const;

 private:
  const HloOpProfiles::HloOpProfile* hlo_op_profile_;
  const se::DeviceDescription* device_info_;
  HloFusionAnalysisCache* fusion_analysis_cache_;
  HloCostAnalysis::ShapeSizeFunction shape_size_;
  const GpuHloCostAnalysis cost_analysis_;
  // Must be declared before `symbolic_expr_context_pool_`.
  SymbolicExprContextPool owned_symbolic_expr_context_pool_;
  SymbolicExprContextPool* absl_nonnull symbolic_expr_context_pool_;
  bool enable_same_shape_multi_output_fusion_;
};

namespace internal {

// Checks if all tiles in the computation fit in registers.
//
// There is no way to know for sure if emitted computation will not spill
// registers, so we use a heuristic based on the tile sizes of instructions in
// the computation. The heuristic can give both false positives and false
// negatives.
bool DoesComputationFitInRegisters(
    const HloFusionAdaptor& fusion_adaptor,
    const TiledHloComputation& tiled_hlo_computation,
    const se::DeviceDescription& device_info);

// Checks if the tiles of a symbolic tiled computation fit in registers for the
// given tile sizes.
bool DoesTilingFitInRegisters(
    const HloFusionAdaptor& fusion_adaptor,
    const TiledHloComputation& symbolic_tiled_computation,
    absl::Span<const int64_t> tile_sizes,
    const se::DeviceDescription& device_info);

// Estimates the shared memory usage in bytes per block for a tiled HLO
// computation.
int64_t EstimateSharedMemoryUsagePerBlock(
    const TiledHloComputation& tiled_hlo_computation,
    const se::DeviceDescription& device_info);

// Checks if the tiles of a symbolic tiled computation fit in shared memory for
// the given tile sizes.
bool DoesTilingFitInSharedMemory(
    const TiledHloComputation& symbolic_tiled_computation,
    absl::Span<const int64_t> tile_sizes,
    const se::DeviceDescription& device_info);

// Precomputes FLOPs per element for all instructions in the fusion adaptor.
absl::flat_hash_map<const HloInstruction*, int64_t> PrecomputeFlopsMap(
    const HloFusionAdaptor& fusion_adaptor,
    absl::FunctionRef<int64_t(const HloInstruction*)> flops_per_element_fn);

}  // namespace internal

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_ANALYSIS_COST_MODEL_GPU_INDEXING_PERFORMANCE_MODEL_H_
