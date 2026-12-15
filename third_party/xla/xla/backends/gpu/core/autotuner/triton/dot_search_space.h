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

#ifndef XLA_BACKENDS_GPU_CORE_AUTOTUNER_TRITON_DOT_SEARCH_SPACE_H_
#define XLA_BACKENDS_GPU_CORE_AUTOTUNER_TRITON_DOT_SEARCH_SPACE_H_

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "absl/types/span.h"
#include "xla/backends/gpu/codegen/triton/triton_gemm_config.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {

// Generates the space of promising Triton configs for a given dot fusion
// and hardware.
//
// Takes into account the properties of the problem (e.g., operand and result
// shapes, fused instructions), and the hardware (e.g., number of cores,
// available registers and memory per core).
//
// Internal doc with rationale: go/xla-gpu-dot-search
class TritonDotFusionSearchSpace {
 public:
  TritonDotFusionSearchSpace(const se::DeviceDescription& device_description,
                             const HloDotInstruction* dot);

  // Generates the list of promising configs in the search space for the
  // autotuner to try.
  //
  // If true, `autotune_warp_specialization` extends the search space with warp
  // specialization support.
  std::vector<TritonGemmConfig> GenerateConfigs(
      bool autotune_warp_specialization = false) const;

  // Generates the list of promising configs in the search space and optimizes
  // them against the provided hints.
  //
  // If true, `autotune_warp_specialization` extends the search space with warp
  // specialization support.
  std::vector<TritonGemmConfig> GenerateAndOptimizeConfigs(
      absl::Span<const TritonGemmConfig> hints,
      bool autotune_warp_specialization = false) const;

  // Restrict the set of configs to the ones compatible with the hints list.
  // Generally, this will mean that configs are restricted to the ones that
  // appear in hints. The implementation is allowed to deviate though, and
  // slightly change the hints list if it thinks that the exact configs in the
  // hints are unlikely to be performant (e.g., if the RHS side of a config in
  // hints list is larger than the problem's RHS side, it might restrict that
  // config to the problem's RHS size).
  //
  // If `autotune_warp_specialization` is true, the warp-specialized variant of
  // each compatible hint is kept as well.
  std::vector<TritonGemmConfig> OptimizeConfigSet(
      absl::Span<const TritonGemmConfig> configs,
      absl::Span<const TritonGemmConfig> hints,
      bool autotune_warp_specialization = false) const;

  // Serializes the search space to a human-readable string.
  std::string ToString() const;

 private:
  // Groups together the tiling of the dot's output dimensions: the parallel
  // dimensions of the left and right hand sides. We assume that any batch
  // dimensions are tiled by a factor of 1.
  struct OutputTile {
    int lhs_dim = 0;  // LHS tiling (aka. block_m).
    int rhs_dim = 0;  // RHS tiling (aka. block_n).
  };

  // Adds notes to configs, which carry additional information we need to
  // consider while generating the search space.
  struct ConfigWithNotes {
    TritonGemmConfig config;
    // Too few result tiles to keep the cores this dot can use busy.
    bool not_enough_tiles = false;

    std::string ToString() const { return config.ToString(); }
  };

  // Newer NVIDIA GPUs can achieve good enough occupancy with as
  // few as 2 warps per Cooperative Thread Array (CTA). See
  // https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#features-and-technical-specifications-technical-specifications-per-compute-capability
  static constexpr int kMinWarpsPerCtaForOccupancy = 2;
  // To use Hopper's wgmma instructions, we need at least a single "warp
  // group" (4 warps) within a CTA to cooperate on a single instruction.
  /// https://docs.nvidia.com/cuda/parallel-thread-execution/#asynchronous-warpgroup-level-matrix-instructions
  static constexpr int kMinWarpsPerCtaForWgmma = 4;
  // Range of warps per scheduler we want to oversubscribe the SMs with to
  // overlap different GPU pipes (memory, tensor core, ALU, special function
  // unit, etc.). Memory-bound dots use up to kMaxWarpsPerScheduler to hide
  // memory latency, while compute-bound dots scale down to
  // kMinWarpsPerScheduler to avoid resource contention and thrashing.
  static constexpr int kMinWarpsPerScheduler = 2;
  static constexpr int kMaxWarpsPerScheduler = 5;

  // Callback type for `ExtendConfigs`. The method should append zero or more
  // extensions of `config` to the `updated_configs` vector.
  using ExtendConfigCallback = void (TritonDotFusionSearchSpace::*)(
      const ConfigWithNotes& config,
      std::vector<ConfigWithNotes>& updated_configs) const;

  // Extends Triton gemm configs by repeatedly calling `*extend_config()` on
  // each config in `configs`. Expects that after all calls to `extend_config`,
  // the updated list of configs is non-empty.
  void ExtendConfigs(std::vector<ConfigWithNotes>& configs,
                     ExtendConfigCallback extend_config) const;

  bool HasExpensiveTransitiveParent(const HloInstruction* operand) const;

  // Computes the maximum number of total warps we should have to sufficiently
  // saturate the GPU based on hardware properties and the dot's arithmetic
  // intensity.
  //
  // We're counting warps instead of blocks here, since we already need this
  // value as a consideration to decide how large the blocks should be (which
  // then impacts how many of them we should have).
  int GetDesiredTotalWarps() const;

  // Computes the arithmetic intensity (FLOPs / byte) of the dot operation.
  double GetArithmeticIntensity() const;

  // Computes the hardware ridge-point arithmetic intensity (FLOPs / byte)
  // where the dot transitions from memory-bound to compute-bound, based on
  // device peak matrix ops and memory bandwidth.
  double GetRidgePoint() const;

  // Arithmetic intensity over the ridge point, clamped to [0, 1].
  double GetComputeIntensityRatio() const;

  // Computes the maximum sensible size of the output tile (block_m, block_n)
  // based on the dot shape and element type, and the available registers on
  // the core.
  OutputTile GetMaxOutputTile() const;

  // Computes the number of result tiles we would have for a given output tile.
  int64_t GetNumResultTiles(OutputTile output_tile) const;

  // Decides if the problem is small enough so it makes sense to trade off
  // compute for occupancy efficiency.
  bool ShouldOptimizeForOccupancy() const;

  // Computes the minimum sensible size of the output tile (block_m, block_n).
  OutputTile GetMinOutputTile() const;

  // Computes the minimum number of warps we want to try using per Cooperative
  // Thread Array (CTA).
  int GetMinWarpsPerCta() const;

  // Computes how many warps per Cooperative Thread Array (aka. CTA, aka. CUDA
  // block) is reasonable for the given output tile and restrictions on
  // instruction shape.
  int GetMaxWarpsPerCta(OutputTile output_tile) const;

  // Computes the minimum reasonable tile size for the contracting dimension
  // given the element types of the operands.
  int GetMinContractingTileSize() const;

  // Computes the size limit for contracting dimension, based on the shared
  // memory budget.
  int GetContractingSizeLimitToFitSharedMemory(OutputTile output_tile) const;

  // Computes the maximum reasonable tile size for the contracting dimension for
  // the given output tile.
  int GetMaxContractingTileSize(OutputTile output_tile) const;

  // Computes the maximum reasonable number of stages for the given output and
  // input tilings.
  int GetMaxNumStages(OutputTile output_tile, int contracting_tile_size) const;

  // Finds all promising output shape tilings (block_m, block_n) based on
  // `config` and appends them to `updated_configs`. Each config in the input
  // list might yield zero or more configs in the output.
  void AddOutputTilings(const ConfigWithNotes& config,
                        std::vector<ConfigWithNotes>& updated_configs) const;

  // Finds all promising values for the Cooperative Thread Array (aka. CTA, aka.
  // CUDA block) size (num_warps), based on `config` with already determined
  // output tiling and appends them to `updated_configs`. Each config in the
  // input list might yield zero or more configs in the output.
  void AddCtaSizeParameter(const ConfigWithNotes& config,
                           std::vector<ConfigWithNotes>& updated_configs) const;

  // Finds all promising values for the contracting dimension tile size
  // (block_k), based on `config` with already determined output tiling, and
  // appends them to `updated_configs`. Each config in the input list might
  // yield zero or more configs in the output.
  void AddContractingTiling(
      const ConfigWithNotes& config,
      std::vector<ConfigWithNotes>& updated_configs) const;

  // Finds all promising values for the pipelining parameter, based on
  // `config` with already determined output tiling and contracting tile size,
  // and appends them to `updated_configs`. Each config in the input list might
  // yield zero or more configs in the output.
  void AddPipeliningParameter(
      const ConfigWithNotes& config,
      std::vector<ConfigWithNotes>& updated_configs) const;

  // Removes configs that are marked with `not_enough_tiles` from the list. If
  // this results in an empty list, adds a config that should be the most
  // optimal one even though it does not occupy all cores.
  void EliminateLowOccupancyConfigs(
      std::vector<ConfigWithNotes>& configs) const;

  // Extend the passed configs with TMA parameterization.
  void AddTmaParameter(const ConfigWithNotes& config,
                       std::vector<ConfigWithNotes>& updated_configs) const;

  // Extend the passed configs with automatic warp specialization.
  void AddWarpSpecializationParameter(
      const ConfigWithNotes& config,
      std::vector<ConfigWithNotes>& updated_configs) const;

  // Extend the passed configs with waves_per_eu values.
  void AddWavesPerEuParameter(
      const ConfigWithNotes& config,
      std::vector<ConfigWithNotes>& updated_configs) const;

  // Extend the passed configs with mfma_size values.
  void AddMfmaSizeParameter(
      const ConfigWithNotes& config,
      std::vector<ConfigWithNotes>& updated_configs) const;

  // Extend the passed configs with kpack values.
  void AddKpackParameter(const ConfigWithNotes& config,
                         std::vector<ConfigWithNotes>& updated_configs) const;

  // The order of these fields is important: the values of those defined earlier
  // are used to compute the values of later ones.
  se::DeviceDescription device_description_;
  int64_t contracting_size_;
  int64_t batch_size_;
  int64_t lhs_parallel_size_;
  int64_t rhs_parallel_size_;
  int operand_bitwidth_;
  int compute_bitwidth_;
  PrimitiveType operand_type_;
  PrimitiveType compute_type_;
  bool lhs_has_expensive_op_;
  bool rhs_has_expensive_op_;
  int desired_total_warps_;
  OutputTile max_out_tile_;
  bool should_optimize_for_occupancy_;
  OutputTile min_out_tile_;
  int min_warps_per_cta_;
  int min_contracting_tile_size_;
  bool exhaustive_tiling_search_;
  bool has_concatenate_ = false;
};

// Returns the mfma_size to try on top of auto for this tile, or 0 if none.
int MfmaSizeToTry(int block_m, int block_n);

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_CORE_AUTOTUNER_TRITON_DOT_SEARCH_SPACE_H_
