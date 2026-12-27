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

#ifndef XLA_BACKENDS_GPU_HLO_ANALYSIS_COST_MODEL_TRITON_EMITTER_CONSTRAINTS_H_
#define XLA_BACKENDS_GPU_HLO_ANALYSIS_COST_MODEL_TRITON_EMITTER_CONSTRAINTS_H_

#include <cstdint>

#include "absl/types/span.h"
#include "xla/hlo/analysis/tiling/scheduling.h"
#include "xla/hlo/analysis/tiling/tiled_hlo.h"
#include "xla/hlo/analysis/tiling/tiling_space.h"
#include "xla/service/decision.h"
#include "xla/stream_executor/device_description.h"

namespace xla {
namespace gpu {

// Triton enforces that all tensors in the program have at most 1048576
// elements, otherwise it will fail to compile. (See `TRITON_MAX_TENSOR_NUMEL`
// in the Triton codebase.)
inline constexpr int64_t kMaxTensorNumElements = 1048576;

// Evaluates a subset of Triton hardware and emitter constraints on candidate
// tile sizes without requiring construction of concrete tiled HLO instructions.
// This allows us to prune invalid tiling candidates early, but doesn't replace
// the full verification in `VerifyTritonConstraints`.
//
// `padded_tile_sizes` must match the ordering produced by
// `TilingSpace::GetCandidateTilings` (excluding `kReplica` dimensions).
Decision VerifySubsetOfTritonConstraints(
    absl::Span<const int64_t> padded_tile_sizes,
    const TilingSpace& tiling_space, const se::DeviceDescription& device_info);

// Verifies Triton hardware and emitter constraints on `tiled_computation`
// using `schedule` (requiring `schedule.num_pids` to be positive and at most
// `device_info.block_dim_limit().x`). The second overload derives `Schedule`
// via `GetSchedule(tiled_computation, num_tiles_per_pid)`.
Decision VerifyTritonConstraints(const TiledHloComputation& tiled_computation,
                                 const Schedule& schedule,
                                 const se::DeviceDescription& device_info);

Decision VerifyTritonConstraints(const TiledHloComputation& tiled_computation,
                                 const se::DeviceDescription& device_info,
                                 int32_t num_tiles_per_pid = 1);

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_ANALYSIS_COST_MODEL_TRITON_EMITTER_CONSTRAINTS_H_
