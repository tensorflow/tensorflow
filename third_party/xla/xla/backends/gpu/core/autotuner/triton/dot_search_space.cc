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

#include "xla/backends/gpu/core/autotuner/triton/dot_search_space.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "llvm/ADT/STLExtras.h"
#include "google/protobuf/repeated_field.h"
#include "xla/backends/gpu/codegen/triton/triton_gemm_config.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model_base.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/primitive_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu/tma_metadata.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/tsl/lib/core/bits.h"
#include "xla/util.h"
#include "tsl/platform/protobuf.h"

namespace xla::gpu {
namespace {

// Recommends whether to attempt using TMA for a given configuration. This helps
// prune the search space and avoid compile-time regressions from trying out all
// configurations.
//
// The current recommendation is based on analyzing the E2E "Nucleo" group
// data. It might make sense to re-evaluate this recommendation later if we
// believe there are missed opportunities.
bool IsTmaRecommended(const TritonGemmConfig& config) {
  return config.num_warps <= 8 &&
         (config.num_stages == 1 || config.num_stages == 3 ||
          config.num_stages == 4) &&
         config.block_m <= 256 && config.block_n <= 256 &&
         config.block_k <= 256;
}

// Returns the size (in number of elements) of the subshape of `shape` defined
// by `dimensions`.
int64_t GetSizeInDimensions(
    const Shape& shape,
    const tsl::protobuf::RepeatedField<int64_t>& dimensions) {
  int64_t size = 1;
  for (int64_t dim : dimensions) {
    size *= shape.dimensions(dim);
  }
  return size;
}

// Finds the next power of two larger than or equal to x.
//
// Unlike tsl::NextPowerOfTwo, doesn't crash for 0.
int64_t NextPowerOfTwo(int64_t x) {
  if (x == 0) {
    return 1;
  }
  return tsl::NextPowerOfTwoS64(x);
}

// Finds the previous power of two, smaller or equal to x.
//
// Returns 1 for an edge case of x = 0 (which we can get as a result of integer
// division). This might feel a bit weird, but it does the right thing when
// calculating tile sizes, since we need a strictly positive size.
int64_t PreviousPowerOfTwo(int64_t x) {
  if (x == 0) {
    return 1;
  }
  return tsl::NextPowerOfTwoS64(x + 1) / 2;
}

// Returns true if `config` may be compiled with Triton's automatic warp
// specialization.
bool IsWarpSpecializationCompatible(const TritonGemmConfig& config,
                                    bool has_concatenate) {
  // Warp specialization probably only makes sense if TMA is enabled. Other
  // restrictions are required for compatibility with Triton, including:
  // - num_warps must be a multiple of 4.
  // - num_warps must be <= 16. This is because the next step for num_warps is
  // 32, which would break with auto warp specialization, because the feature
  // will employ `worker warps` that will mean we exceed the maximum block size
  // of 1024 threads.
  // - num_stages = 2 is filtered out due to b/456723426. A
  // CUDA_ERROR_MISALIGNED_ADDRESS error occurs when the kernel also has a
  // broadcast of an input parameter. This is potentially related to b/421858850
  // where TMA-enabled parameters that have a broadcast consumer with num_stages
  // > 2 also run into address misalignment issues. It might be more precise to
  // also check for a broadcast consumer, but that would complicate the code
  // here.
  // - No concatenate operation in the module due to b/483385760. A
  // CUDA_ERROR_ILLEGAL_ADDRESS error occurs due to a bug in Triton for this
  // category of GEMMs.
  return !has_concatenate && config.is_tma_allowed && config.num_warps <= 16 &&
         config.num_warps % 4 == 0 && config.num_stages != 2;
}

}  // namespace

TritonDotFusionSearchSpace::TritonDotFusionSearchSpace(
    const se::DeviceDescription& device_description,
    const HloDotInstruction* dot)
    :  // Set up basic information about the hardware and the problem.
      device_description_(device_description),
      contracting_size_(GetSizeInDimensions(
          dot->operand(0)->shape(),
          dot->dot_dimension_numbers().lhs_contracting_dimensions())),
      batch_size_(GetSizeInDimensions(
          dot->operand(0)->shape(),
          dot->dot_dimension_numbers().lhs_batch_dimensions())),
      lhs_parallel_size_(ShapeUtil::ElementsIn(dot->operand(0)->shape()) /
                         (contracting_size_ * batch_size_)),
      rhs_parallel_size_(ShapeUtil::ElementsIn(dot->operand(1)->shape()) /
                         (contracting_size_ * batch_size_)),
      operand_bitwidth_(  // The bitwitdth of both operands is the same.
          primitive_util::BitWidth(dot->operand(0)->shape().element_type())),
      compute_bitwidth_(primitive_util::BitWidth(dot->shape().element_type())),
      operand_type_(dot->operand(0)->shape().element_type()),
      compute_type_(dot->shape().element_type()),
      // Figure out some basic limitations on tiling based on the above.
      lhs_has_expensive_op_(HasExpensiveTransitiveParent(dot->operand(0))),
      rhs_has_expensive_op_(HasExpensiveTransitiveParent(dot->operand(1))),
      desired_total_warps_(GetDesiredTotalWarps()),
      max_out_tile_(GetMaxOutputTile()),
      should_optimize_for_occupancy_(ShouldOptimizeForOccupancy()),
      min_out_tile_(GetMinOutputTile()),
      min_warps_per_cta_(GetMinWarpsPerCta()),
      min_contracting_tile_size_(GetMinContractingTileSize()) {
  // Make sure that the range of output tile sizes is not empty
  // (min_output_tile_ is a hard limit, while max_output_tile_ is a soft one).
  max_out_tile_.lhs_dim =
      std::max(min_out_tile_.lhs_dim, max_out_tile_.lhs_dim);
  max_out_tile_.rhs_dim =
      std::max(min_out_tile_.rhs_dim, max_out_tile_.rhs_dim);
  exhaustive_tiling_search_ = dot->GetModule()
                                  ->config()
                                  .debug_options()
                                  .xla_gpu_exhaustive_tiling_search();
  has_concatenate_ = HloBfsAnyOf({dot}, [](const HloInstruction* instr) {
    return instr->opcode() == HloOpcode::kConcatenate;
  });
}

std::vector<TritonGemmConfig> TritonDotFusionSearchSpace::GenerateConfigs(
    bool autotune_warp_specialization) const {
  std::vector<ConfigWithNotes> configs(1);

  ExtendConfigs(configs, &TritonDotFusionSearchSpace::AddOutputTilings);
  EliminateLowOccupancyConfigs(configs);
  ExtendConfigs(configs, &TritonDotFusionSearchSpace::AddCtaSizeParameter);
  ExtendConfigs(configs, &TritonDotFusionSearchSpace::AddContractingTiling);
  ExtendConfigs(configs, &TritonDotFusionSearchSpace::AddPipeliningParameter);
  if (stream_executor::gpu::IsTmaAvailableForDevice(device_description_)) {
    ExtendConfigs(configs, &TritonDotFusionSearchSpace::AddTmaParameter);
  }
  if (autotune_warp_specialization) {
    ExtendConfigs(configs,
                  &TritonDotFusionSearchSpace::AddWarpSpecializationParameter);
  }
  if (device_description_.gpu_compute_capability().IsRocm()) {
    ExtendConfigs(configs, &TritonDotFusionSearchSpace::AddWavesPerEuParameter);
    // The default path keeps only configs listed in the hint tables, and only
    // mi300.txtpb lists the variants.
    const stream_executor::RocmComputeCapability& rocm_cc =
        *device_description_.gpu_compute_capability().rocm_compute_capability();
    if (rocm_cc.has_mfma_instr_support()) {
      ExtendConfigs(configs, &TritonDotFusionSearchSpace::AddMfmaSizeParameter);
    }
    // gfx950 always runs with kpack 1.
    if (rocm_cc.has_mfma_instr_support() && !rocm_cc.gfx9_mi350()) {
      ExtendConfigs(configs, &TritonDotFusionSearchSpace::AddKpackParameter);
    }
  }

  std::vector<TritonGemmConfig> result;
  result.reserve(configs.size());
  for (ConfigWithNotes& config_with_notes : configs) {
    TritonGemmConfig& config = config_with_notes.config;
    // TODO: b/408386169 - Implement CTA cluster support.
    config.num_ctas = 1;
    result.push_back(config);
  }
  return result;
}

std::vector<TritonGemmConfig>
TritonDotFusionSearchSpace::GenerateAndOptimizeConfigs(
    absl::Span<const TritonGemmConfig> hints,
    bool autotune_warp_specialization) const {
  std::vector<TritonGemmConfig> gemm_configs =
      GenerateConfigs(autotune_warp_specialization);
  if (hints.empty()) {
    return gemm_configs;
  }
  return OptimizeConfigSet(gemm_configs, hints, autotune_warp_specialization);
}

std::vector<TritonGemmConfig> TritonDotFusionSearchSpace::OptimizeConfigSet(
    absl::Span<const TritonGemmConfig> configs,
    absl::Span<const TritonGemmConfig> hints,
    bool autotune_warp_specialization) const {
  if (hints.empty() || configs.empty()) {
    return std::vector<TritonGemmConfig>(configs.begin(), configs.end());
  }

  absl::flat_hash_set<TritonGemmConfig> filter;
  for (TritonGemmConfig config : hints) {
    // Our default config set does not take problem size into account, so we
    // might not even have some of them in the "exhaustive set", since they
    // might be outside of the efficient config range. Hence, we limit the tile
    // to what can appear in the exhaustive set.
    config.block_m = std::clamp(config.block_m, min_out_tile_.lhs_dim,
                                max_out_tile_.lhs_dim);
    config.block_n = std::clamp(config.block_n, min_out_tile_.rhs_dim,
                                max_out_tile_.rhs_dim);
    config.block_k =
        std::clamp(config.block_k, min_contracting_tile_size_,
                   GetMaxContractingTileSize({config.block_m, config.block_n}));

    VLOG(10) << "Adding config to hint filter: " << config.ToString();
    filter.insert(config);
    // Mirror `AddWarpSpecializationParameter`, so hints also keep the
    // warp-specialized variant of each config when it is being autotuned.
    if (autotune_warp_specialization &&
        IsWarpSpecializationCompatible(config, has_concatenate_)) {
      TritonGemmConfig ws_config = config;
      ws_config.is_warp_specialization_allowed = true;
      filter.insert(ws_config);
    }
  }

  std::vector<TritonGemmConfig> result_configs;
  for (const TritonGemmConfig& config : configs) {
    if (!filter.contains(config)) {
      continue;
    }
    VLOG(10) << "Filtering out configs based on hints: surviving config = "
             << config.ToString();
    result_configs.push_back(config);
  };

  if (result_configs.empty()) {
    LOG(INFO) << "All configs were filtered out because none of them "
                 "sufficiently match the hints. Maybe the hints set does "
                 "not contain a good representative set of valid configs? "
                 "Working around this by using the full hints set instead.";
    return std::vector<TritonGemmConfig>(hints.begin(), hints.end());
  }
  return result_configs;
}

std::string TritonDotFusionSearchSpace::ToString() const {
  return absl::StrFormat(
      "problem_size_BxMxNxKxE: %dx%dx%dx%dx(%d->%d) "
      "tile_range_MxNxK: [%d-%d]x[%d-%d]x[%d-?] "
      "desired_total_warps: %d occupancy_optimization: %d "
      "warps_per_cta: [%d-?]",
      batch_size_, lhs_parallel_size_, rhs_parallel_size_, contracting_size_,
      operand_bitwidth_, compute_bitwidth_, min_out_tile_.lhs_dim,
      max_out_tile_.lhs_dim, min_out_tile_.rhs_dim, max_out_tile_.rhs_dim,
      min_contracting_tile_size_, desired_total_warps_,
      should_optimize_for_occupancy_, min_warps_per_cta_);
}

bool TritonDotFusionSearchSpace::HasExpensiveTransitiveParent(
    const HloInstruction* operand) const {
  return HloBfsAnyOf({operand}, [](const HloInstruction* instr) {
    // XLA uses old absl that doesn't have absl:NoDestructor, so have to use
    // new instead to prevent the destructor from being called.
    static const auto kExpensiveOps = new absl::flat_hash_set<HloOpcode>{
        HloOpcode::kAtan2,    HloOpcode::kCos,   HloOpcode::kExp,
        HloOpcode::kExpm1,    HloOpcode::kLog,   HloOpcode::kLog1p,
        HloOpcode::kLogistic, HloOpcode::kPower, HloOpcode::kRsqrt,
        HloOpcode::kSin,      HloOpcode::kSqrt,  HloOpcode::kTan,
        HloOpcode::kTanh,
    };
    return kExpensiveOps->contains(instr->opcode());
  });
}

double TritonDotFusionSearchSpace::GetArithmeticIntensity() const {
  const double m = static_cast<double>(lhs_parallel_size_);
  const double n = static_cast<double>(rhs_parallel_size_);
  const double k = static_cast<double>(contracting_size_);
  const double flops = 2.0 * m * n * k;
  const double lhs_bytes = m * k * (operand_bitwidth_ / 8.0);
  const double rhs_bytes = k * n * (operand_bitwidth_ / 8.0);
  const double out_bytes = m * n * (compute_bitwidth_ / 8.0);
  const double total_bytes = lhs_bytes + rhs_bytes + out_bytes;
  return total_bytes > 0 ? flops / total_bytes : 0.0;
}

double TritonDotFusionSearchSpace::GetRidgePoint() const {
  const int64_t peak_matrix_ops_per_ns =
      GpuPerformanceModelBase::CalculatePeakMatrixOpsPerNs(device_description_,
                                                           operand_type_);
  const int64_t memory_bandwidth = device_description_.memory_bandwidth();
  if (peak_matrix_ops_per_ns > 0 && memory_bandwidth > 0) {
    // Ridge point = (peak FLOPs / s) / (memory bandwidth in bytes / s)
    //             = (peak_matrix_ops_per_ns * 1e9) / memory_bandwidth.
    return (static_cast<double>(peak_matrix_ops_per_ns) * 1e9) /
           static_cast<double>(memory_bandwidth);
  }
  // Fallback if matrix unit description or bandwidth is unavailable:
  // ~300 FLOP/B for 16-bit Tensor Cores on Hopper/Blackwell, scaling inversely
  // with operand bitwidth.
  return operand_bitwidth_ > 0 ? 4800.0 / operand_bitwidth_ : 300.0;
}

double TritonDotFusionSearchSpace::GetComputeIntensityRatio() const {
  const double ridge_point = GetRidgePoint();
  CHECK_GT(ridge_point, 0.0);
  return std::clamp(GetArithmeticIntensity() / ridge_point, 0.0, 1.0);
}

int TritonDotFusionSearchSpace::GetDesiredTotalWarps() const {
  constexpr int kSchedulersPerCore = 4;
  const double compute_intensity_ratio = GetComputeIntensityRatio();

  // Memory-bound dots benefit from higher warp oversubscription (up to
  // kMaxWarpsPerScheduler) to overlap memory latency, while compute-bound dots
  // scale down to kMinWarpsPerScheduler to avoid thrashing and contention.
  const int desired_warps_per_scheduler = static_cast<int>(
      std::round(kMaxWarpsPerScheduler -
                 compute_intensity_ratio *
                     (kMaxWarpsPerScheduler - kMinWarpsPerScheduler)));
  const int desired_warps_per_core =
      desired_warps_per_scheduler * kSchedulersPerCore;
  return desired_warps_per_core * device_description_.core_count();
}

TritonDotFusionSearchSpace::OutputTile
TritonDotFusionSearchSpace::GetMaxOutputTile() const {
  constexpr int kRegisterSizeInBits = 32;
  const int64_t max_elements_per_cta =
      device_description_.registers_per_block_limit() * kRegisterSizeInBits /
      compute_bitwidth_;
  auto limit_other_size_to_fit = [max_elements_per_cta](int64_t this_size) {
    return PreviousPowerOfTwo(max_elements_per_cta / this_size);
  };
  // We generally want to have square-ish tiles if possible to get maximal
  // reuse. For wgmma the optimal instruction shape is 64x256, so optimizing for
  // larger RHS given the choice.
  OutputTile max_tile;
  max_tile.lhs_dim = PreviousPowerOfTwo(std::sqrt(max_elements_per_cta));
  max_tile.rhs_dim = limit_other_size_to_fit(max_tile.lhs_dim);
  VLOG(5) << "Computing max_output_tile: Based on available registers, "
             "max_output_tile = "
          << max_tile.lhs_dim << "x" << max_tile.rhs_dim;

  const int64_t lhs_parallel_limit = NextPowerOfTwo(lhs_parallel_size_);
  const int64_t rhs_parallel_limit = NextPowerOfTwo(rhs_parallel_size_);
  if (lhs_parallel_limit < max_tile.lhs_dim) {
    max_tile.lhs_dim = lhs_parallel_limit;
    max_tile.rhs_dim = std::min(limit_other_size_to_fit(lhs_parallel_limit),
                                rhs_parallel_limit);
    VLOG(5) << "Computing max_tile: However, due to small LHS parallel size,"
               "max_output_tile = "
            << max_tile.lhs_dim << "x" << max_tile.rhs_dim;
  }
  if (rhs_parallel_limit < max_tile.rhs_dim) {
    max_tile.lhs_dim = std::min(limit_other_size_to_fit(rhs_parallel_limit),
                                lhs_parallel_limit);
    max_tile.rhs_dim = rhs_parallel_limit;
    VLOG(5) << "Computing max_tile: However, due to small RHS parallel "
               "size, max_output_tile = "
            << max_tile.lhs_dim << "x" << max_tile.rhs_dim;
  }
  return max_tile;
}

bool TritonDotFusionSearchSpace::ShouldOptimizeForOccupancy() const {
  const int64_t desired_num_ctas =
      desired_total_warps_ / kMinWarpsPerCtaForWgmma;
  const int64_t min_result_tiles = GetNumResultTiles(max_out_tile_);
  if (desired_num_ctas > min_result_tiles) {
    VLOG(5) << "Occupancy optimization: Might have as few as "
            << min_result_tiles << " tiles, but want at least "
            << desired_num_ctas
            << " CTAs. Will consider trading off compute performance for "
               "occupancy.";
    return true;
  }
  return false;
}

TritonDotFusionSearchSpace::OutputTile
TritonDotFusionSearchSpace::GetMinOutputTile() const {
  // TODO: b/395572776 - Calculate tile sizes based on the requested algorithm
  // (e.g., if we want to use wgmma vs mma vs fma, the minimal reasonable tile
  // size is different).
  constexpr OutputTile kMinSupportedTile = {16, 8};
  constexpr OutputTile kMinWgmmaTile = {64, 8};
  if (device_description_.cuda_compute_capability().IsAtLeastHopper() &&
      !should_optimize_for_occupancy_) {
    VLOG(5) << "Computing output_tile: Want to use wgmma, so output_tile >= "
            << kMinWgmmaTile.lhs_dim << "x" << kMinWgmmaTile.rhs_dim;
    return kMinWgmmaTile;
  }
  VLOG(5)
      << "Computing output_tile: Might want to target mma, so output_tile >= "
      << kMinSupportedTile.lhs_dim << "x" << kMinSupportedTile.rhs_dim;
  return kMinSupportedTile;
}

int TritonDotFusionSearchSpace::GetMinWarpsPerCta() const {
  if (operand_bitwidth_ >= 32) {
    // Triton is generating quite suboptimal code for 32-bit dots, especially
    // when we use wgmma, or larger blocks.
    // TODO: b/422419331 - Remove this once Triton properly handles 32-bit dots.
    return kMinWarpsPerCtaForOccupancy;
  }
  if (device_description_.cuda_compute_capability().IsAtLeastHopper() &&
      !should_optimize_for_occupancy_) {
    VLOG(5) << "Computing num_warps: Want to use wgmma, so num_warps >= "
            << kMinWarpsPerCtaForWgmma;
    return kMinWarpsPerCtaForWgmma;
  }
  VLOG(5) << "Computing num_warps: Considering occupancy, so num_warps >= "
          << kMinWarpsPerCtaForOccupancy;
  return kMinWarpsPerCtaForOccupancy;
}

int64_t TritonDotFusionSearchSpace::GetNumResultTiles(
    OutputTile output_tile) const {
  return batch_size_ *
         CeilOfRatio<int64_t>(lhs_parallel_size_, output_tile.lhs_dim) *
         CeilOfRatio<int64_t>(rhs_parallel_size_, output_tile.rhs_dim);
}

int TritonDotFusionSearchSpace::GetMaxWarpsPerCta(OutputTile tile) const {
  // A single mma instruction is of output shape at least 16x8 (the same
  // also holds for wgmma: the warp-group level instruction is at least
  // 64x8, and split 4-ways across the 4 warps in the group).
  constexpr OutputTile kMmaSubTile = {16, 8};
  const int max_warps =
      device_description_.threads_per_block_limit() /
      std::max<int>(device_description_.threads_per_warp(), 1);
  const int lhs_warps = CeilOfRatio(tile.lhs_dim, kMmaSubTile.lhs_dim);
  const int rhs_warps = CeilOfRatio(tile.rhs_dim, kMmaSubTile.rhs_dim);
  return std::max(min_warps_per_cta_,
                  std::min(max_warps, lhs_warps * rhs_warps));
}

int TritonDotFusionSearchSpace::GetMinContractingTileSize() const {
  // Minimum contracting dimension bitwidth expected by matrix instructions:
  // Triton's NVIDIA MMA/WGMMA/tcgen05 lowering requires 256 bits
  // (https://docs.nvidia.com/cuda/parallel-thread-execution/#asynchronous-warpgroup-level-matrix-shape),
  // whereas AMD 32x32 MFMA instructions use a 128-bit K step.
  const int mma_contracting_bitwidth =
      device_description_.gpu_compute_capability().IsRocm() ? 128 : 256;
  /// TODO: b/395572776 - Triton currently requires at least 16 elements, but we
  // should be able to relax this and remove this limit here.
  constexpr int kTritonLowerLimit = 16;
  const int min_contracting_tile_size =
      std::max(mma_contracting_bitwidth / operand_bitwidth_, kTritonLowerLimit);
  VLOG(5) << "Computing min_contracting_tile_size: Based on bitwidth of "
          << operand_bitwidth_
          << ", min_contracting_tile_size = " << min_contracting_tile_size;
  return min_contracting_tile_size;
}

int TritonDotFusionSearchSpace::GetContractingSizeLimitToFitSharedMemory(
    OutputTile output_tile) const {
  const int64_t shared_memory_budget =
      device_description_.shared_memory_per_block_optin();
  // Need to satisfy:
  //   (lhs_dim  + rhs_dim) * contracting_dim * bitwidth <= budget_in_bits
  return 8 * shared_memory_budget / compute_bitwidth_ /
         (output_tile.lhs_dim + output_tile.rhs_dim);
}

int TritonDotFusionSearchSpace::GetMaxContractingTileSize(
    OutputTile output_tile) const {
  const int64_t available_size = contracting_size_;
  const int size_limit = GetContractingSizeLimitToFitSharedMemory(output_tile);
  const int max_size =
      std::min(NextPowerOfTwo(available_size), PreviousPowerOfTwo(size_limit));
  VLOG(5) << "Computing max_contracting_tile_size for tiling BxMxN = " << 1
          << "x" << output_tile.lhs_dim << "x" << output_tile.rhs_dim
          << ": limit based on problem is " << available_size
          << ", limit based on available shared memory is " << size_limit
          << ", max_contracting_tile_size = " << max_size;
  return std::max(min_contracting_tile_size_, max_size);
}

int TritonDotFusionSearchSpace::GetMaxNumStages(
    OutputTile output_tile, int contracting_tile_size) const {
  const int64_t available_stages =
      CeilOfRatio<int64_t>(contracting_size_, contracting_tile_size);
  const int64_t stage_limit = std::max(
      1, CeilOfRatio(GetContractingSizeLimitToFitSharedMemory(output_tile),
                     contracting_tile_size));
  // Number of stages is basically a replacement for oversubscription, so
  // the maximum number we want is also limited by kMaxWarpsPerScheduler.
  const int stages = std::min({available_stages, stage_limit,
                               static_cast<int64_t>(kMaxWarpsPerScheduler)});
  VLOG(5) << "Computing max_num_stages for tiling BxMxNxK = " << 1 << "x"
          << output_tile.lhs_dim << "x" << output_tile.rhs_dim << "x"
          << contracting_tile_size << ": limit based on problem is "
          << available_stages << ", limit based on available shared memory is "
          << stage_limit << ", max_num_stages = " << stages;
  return stages;
}

void TritonDotFusionSearchSpace::ExtendConfigs(
    std::vector<ConfigWithNotes>& configs,
    ExtendConfigCallback extend_config) const {
  CHECK(!configs.empty());
  std::vector<ConfigWithNotes> updated_configs;
  for (ConfigWithNotes& config : configs) {
    (this->*extend_config)(config, updated_configs);
  }
  CHECK(!updated_configs.empty());
  configs = std::move(updated_configs);
}

void TritonDotFusionSearchSpace::AddOutputTilings(
    const ConfigWithNotes& config,
    std::vector<ConfigWithNotes>& updated_configs) const {
  ConfigWithNotes new_config = config;
  // Roofline: with t busy cores the math dominates the memory traffic only
  // while t < core_count * arithmetic_intensity / ridge_point.
  const int64_t min_result_tiles = static_cast<int64_t>(
      std::ceil(device_description_.core_count() * GetComputeIntensityRatio()));
  for (int m = min_out_tile_.lhs_dim; m <= max_out_tile_.lhs_dim; m *= 2) {
    int min_n = min_out_tile_.rhs_dim;
    int max_n = max_out_tile_.rhs_dim;
    // If there are square-ish tiles contained within the search space, it is
    // extremely unlikely that a non-square-ish tile will perform better, since
    // it does not optimize data reuse. The one exception to this is the
    // edge-case where one of the dimensions is small: m >= LHS dim, or max_n >=
    // RHS dim.
    //
    // Thus, as soon as there are square-ish tiles in the search space, and
    // we're not in the edge case (i.e., m < LHS dim; the requirement on max_n
    // is satisfied by construction as soon as [m/2, m*2] and [min_n, max_n]
    // overlap), we can restrict the n-space to only these tiles.
    auto overlaps = [](std::pair<int, int> a, std::pair<int, int> b) {
      return !(a.second < b.first || b.second < a.first);
    };
    if (m < lhs_parallel_size_ && overlaps({m / 2, m * 2}, {min_n, max_n})) {
      // If one of the sides has an expensive op fused in, then we should allow
      // the tile of the other side to be larger, as that reduce the amount of
      // recomputation of the expensive op.
      if (!rhs_has_expensive_op_) {
        min_n = std::max(m / 2, min_n);
      }
      if (!lhs_has_expensive_op_) {
        max_n = std::min(m * 2, max_n);
      }
      VLOG(5) << "Computing output tile: For m = " << m
              << ", restricting n-space to [" << min_n << "," << max_n
              << "] to have square-ish tiles.";
    }
    for (int n = min_n; n <= max_n; n *= 2) {
      OutputTile tile = {m, n};
      new_config.not_enough_tiles = GetNumResultTiles(tile) < min_result_tiles;
      new_config.config.block_m = m;
      new_config.config.block_n = n;
      VLOG(10) << "Adding output tiling: config = " << new_config.ToString();
      updated_configs.push_back(new_config);
    }
  }
}

void TritonDotFusionSearchSpace::AddCtaSizeParameter(
    const ConfigWithNotes& config,
    std::vector<ConfigWithNotes>& updated_configs) const {
  ConfigWithNotes new_config = config;
  const int tile_rows = config.config.block_m;
  const int tile_cols = config.config.block_n;
  CHECK_GT(tile_rows * tile_cols, 0)
      << "Need configs with output tilings determined.";
  const int max_warps = GetMaxWarpsPerCta({tile_rows, tile_cols});
  VLOG(5) << "Computing max_warps: For output_tile = " << tile_rows << "x"
          << tile_cols
          << " and (wg)mma instruction shape, max_warps = " << max_warps;
  for (int warps = min_warps_per_cta_; warps <= max_warps; warps *= 2) {
    new_config.config.num_warps = warps;
    VLOG(10) << "Adding CTA size parameter: config = " << new_config.ToString();
    updated_configs.push_back(new_config);
  }
}

void TritonDotFusionSearchSpace::AddContractingTiling(
    const ConfigWithNotes& config,
    std::vector<ConfigWithNotes>& updated_configs) const {
  const int tile_rows = config.config.block_m;
  const int tile_cols = config.config.block_n;
  CHECK_GT(tile_rows * tile_cols, 0)
      << "Need configs with output tilings determined.";
  int max_tile_size =
      std::max(GetMaxContractingTileSize({tile_rows, tile_cols}),
               min_contracting_tile_size_);
  ConfigWithNotes new_config = config;
  for (int k = min_contracting_tile_size_; k <= max_tile_size; k *= 2) {
    new_config.config.block_k = k;
    VLOG(10) << "Adding contracting tiling: config = " << new_config.ToString();
    updated_configs.push_back(new_config);
  }
}

void TritonDotFusionSearchSpace::AddPipeliningParameter(
    const ConfigWithNotes& config,
    std::vector<ConfigWithNotes>& updated_configs) const {
  const int tile_rows = config.config.block_m;
  const int tile_cols = config.config.block_n;
  const int tile_contracting = config.config.block_k;
  CHECK_GT(tile_rows * tile_cols, 0)
      << "Need config with output tilings determined.";
  CHECK_GT(tile_contracting, 0)
      << "Need config with contracting tiling determined.";
  int max_stages = GetMaxNumStages({tile_rows, tile_cols}, tile_contracting);
  ConfigWithNotes new_config = config;
  for (int num_stages = 1; num_stages <= max_stages; ++num_stages) {
    new_config.config.num_stages = num_stages;
    VLOG(10) << "Adding pipelining parameter: config = "
             << new_config.ToString();
    updated_configs.push_back(new_config);
  }
}

void TritonDotFusionSearchSpace::AddTmaParameter(
    const ConfigWithNotes& config,
    std::vector<ConfigWithNotes>& updated_configs) const {
  ConfigWithNotes new_config = config;
  new_config.config.is_tma_allowed = false;
  updated_configs.push_back(new_config);

  if (exhaustive_tiling_search_ || IsTmaRecommended(config.config)) {
    new_config.config.is_tma_allowed = true;
    updated_configs.push_back(new_config);
  }
}

void TritonDotFusionSearchSpace::AddWarpSpecializationParameter(
    const ConfigWithNotes& config,
    std::vector<ConfigWithNotes>& updated_configs) const {
  ConfigWithNotes new_config = config;
  new_config.config.is_warp_specialization_allowed = false;
  updated_configs.push_back(new_config);

  if (IsWarpSpecializationCompatible(config.config, has_concatenate_)) {
    new_config.config.is_warp_specialization_allowed = true;
    VLOG(10) << "Adding warp specialization parameter: config = "
             << new_config.ToString();
    updated_configs.push_back(new_config);
  }
}

void TritonDotFusionSearchSpace::EliminateLowOccupancyConfigs(
    std::vector<ConfigWithNotes>& configs) const {
  CHECK(!configs.empty());

  if (exhaustive_tiling_search_) {
    VLOG(10) << "Exhaustive tiling search is enabled, skipping occupancy "
                "optimization.";
    return;
  }

  constexpr int kMinConfigsForOccupancyOptimization = 24;
  if (configs.size() < kMinConfigsForOccupancyOptimization) {
    VLOG(10) << "Skipping occupancy optimization for small search spaces. "
                "Configs size: "
             << configs.size() << " < " << kMinConfigsForOccupancyOptimization;
    return;
  }

  ConfigWithNotes last_config = configs.back();
  auto has_too_few_tiles = [](const ConfigWithNotes& config) {
    if (config.not_enough_tiles) {
      VLOG(10) << "Skipping due to too few result tiles, config = "
               << config.ToString();
    }
    return config.not_enough_tiles;
  };
  int num_configs = configs.size();
  configs.erase(llvm::remove_if(configs, has_too_few_tiles), configs.end());
  if (configs.empty()) {
    // We can get no configs if the problem is small enough to not even occupy
    // all cores. In that case, we just use the smallest tiling.
    last_config.config.block_m = min_out_tile_.lhs_dim;
    last_config.config.block_n = min_out_tile_.rhs_dim;
    VLOG(10) << "No configs with sufficient occupancy, using config = "
             << last_config.ToString();
    configs.push_back(last_config);
  }
  VLOG(10) << "Eliminated " << num_configs - configs.size() << " configs.";
}

void TritonDotFusionSearchSpace::AddWavesPerEuParameter(
    const ConfigWithNotes& config,
    std::vector<ConfigWithNotes>& updated_configs) const {
  // Hints the LLVM backend to reduce VGPR usage so that the given number of
  // wavefronts can run concurrently on each Execution Unit (EU). On MI300X
  // each EU has 512 VGPRs allocated in blocks of 16, giving:
  //
  //   Num VGPRs   Waves/EU   Waves/CU
  //   <= 64          8          32
  //   <= 96          5          20
  //   <= 128         4          16
  //   <= 168         3          12
  //   <= 256         2           8
  //   > 256          1           4
  //
  // 0 means no restriction (the default). Higher values force tighter register
  // budgets, potentially increasing occupancy at the cost of more spilling.
  //
  // Actual occupancy also depends on LDS (shared memory) and num_warps:
  //   occ = min(floor(occ_vgpr * 4 / num_warps),
  //             floor(65536 / lds_bytes)) * num_warps / 4
  // where occ_vgpr is from the table above. Neither lds_bytes nor
  // the VGPR count are known at search space construction time, so we
  // enumerate a few values and let the autotuner pick the best one.
  static constexpr int kWavesPerEuValues[] = {0, 1, 2, 4};
  for (int waves : kWavesPerEuValues) {
    ConfigWithNotes new_config = config;
    new_config.config.waves_per_eu = waves;
    VLOG(10) << "Adding waves_per_eu parameter: config = "
             << new_config.ToString();
    updated_configs.push_back(new_config);
  }
}

void TritonDotFusionSearchSpace::AddMfmaSizeParameter(
    const ConfigWithNotes& config,
    std::vector<ConfigWithNotes>& updated_configs) const {
  updated_configs.push_back(config);
  const int mfma_size =
      MfmaSizeToTry(config.config.block_m, config.config.block_n);
  if (mfma_size == 0) {
    return;
  }
  ConfigWithNotes new_config = config;
  new_config.config.mfma_size = mfma_size;
  VLOG(10) << "Adding mfma_size parameter: config = " << new_config.ToString();
  updated_configs.push_back(new_config);
}

void TritonDotFusionSearchSpace::AddKpackParameter(
    const ConfigWithNotes& config,
    std::vector<ConfigWithNotes>& updated_configs) const {
  updated_configs.push_back(config);
  const TritonGemmConfig& c = config.config;
  // Triton does not pack the 4x64 MFMAs used on tiles under 16.
  if (std::min(c.block_m, c.block_n) < 16) {
    return;
  }
  // Triton ignores kpack unless block_k spans two MFMA K steps: 128 bits on
  // 32x32 MFMAs, 256 bits on 16x16 (always used for f64).
  const bool uses_mfma_32 = c.mfma_size == 0 && operand_bitwidth_ < 64 &&
                            std::min(c.block_m, c.block_n) >= 32;
  const int64_t k_step_bits = uses_mfma_32 ? 128 : 256;
  if (c.block_k * operand_bitwidth_ < 2 * k_step_bits) {
    return;
  }
  ConfigWithNotes new_config = config;
  new_config.config.kpack = 2;
  VLOG(10) << "Adding kpack parameter: config = " << new_config.ToString();
  updated_configs.push_back(new_config);
}

int MfmaSizeToTry(int block_m, int block_n) {
  // Triton's auto MFMA choice takes the largest instruction that fits the
  // tile, which is not always the fastest. Auto already picks 16 on tiles in
  // [16, 32), and under 16 Triton skips its divisibility check for a forced
  // size and miscompiles.
  constexpr int kSmallMfmaSize = 16;
  return std::min(block_m, block_n) >= 2 * kSmallMfmaSize ? kSmallMfmaSize : 0;
}

}  // namespace xla::gpu
