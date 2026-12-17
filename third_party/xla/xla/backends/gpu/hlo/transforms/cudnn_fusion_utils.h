/* Copyright 2026 The OpenXLA Authors.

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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_CUDNN_FUSION_UTILS_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_CUDNN_FUSION_UTILS_H_

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/functional/function_ref.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/analysis/hlo_reachability.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

// Sizes, strides and optional slices of a tensor in the format expected by
// cuDNN.
struct CudnnTensorLayout {
  std::vector<int64_t> sizes;
  std::vector<int64_t> strides;
  // [start, limit) ranges of every dimension. Only set if the tensor is sliced.
  std::optional<std::vector<std::pair<int64_t, int64_t>>> slices;
};

// Returns whether cuDNN supports convert between src_type and dst_type
// on the given GPU device / compute capability.
bool IsCuDnnConvertSupported(PrimitiveType src_type, PrimitiveType dst_type,
                             const se::DeviceDescription& device_info);

// Returns true if hlo is a scalar f32 reduce that cuDNN can run as an AMAX
// reduction: maximum over abs(x) (through bitcasts) with a zero or -inf init.
bool IsCudnnAmaxReduce(const HloInstruction& hlo);

// Returns the PrecisionConfig for a cuDNN fusion instruction.
// Precedence order:
// 1. Outer GpuBackendConfig (`cudnn_fusion_config.precision_config`), if set.
// 2. Inner hero instruction (`kDot`, `kConvolution`, `kScaledDot`,
// `kRaggedDot`).
// 3. Default empty PrecisionConfig if neither is set.
PrecisionConfig GetPrecisionConfig(const HloInstruction& hlo);

// Manages the growth of the fusion subgraph during DFS epilogue search.
// Supports snapshot/restore for backtracking when a consumer branch is invalid.
// Relies on the property that instructions are only ever appended to
// fusible_users and fusion_outputs, so RestoreSnapshot works by resizing.
struct FusionState {
  std::vector<HloInstruction*>& fusible_users;
  std::vector<HloInstruction*>& fusion_outputs;
  bool& can_fuse_reduce;

  struct Snapshot {
    int fusible_users_size;
    int fusion_outputs_size;
    bool can_fuse_reduce;
  };

  Snapshot TakeSnapshot() const;
  void RestoreSnapshot(const Snapshot& snapshot);
};

// Clones all instructions in fusible_users into builder using fused_hlo_map to
// resolve already-fused operands. Operands not yet in fused_hlo_map become new
// fusion parameters appended to fusion_params.
// is_nchw and output_feature_dim must match the values used in GrowFusionDFS.
void FuseTowardUsers(
    HloComputation::Builder& builder,
    std::vector<HloInstruction*>& fusion_params,
    std::vector<HloInstruction*>& fusible_users,
    absl::flat_hash_map<HloInstruction*, HloInstruction*>& fused_hlo_map,
    const se::DeviceDescription& device_info, bool is_nchw,
    int64_t output_feature_dim);

// Performs a DFS from hlo through its users to collect all instructions that
// can be fused into a cuDNN epilogue. Updates state.fusible_users with nodes
// to clone and state.fusion_outputs with the boundary outputs.
//
// is_outputs_valid is called whenever the output set changes; it should return
// false if the current set of outputs is not supported (e.g. too many outputs).
// is_nchw disables all epilogue fusing (for NCHW convolutions).
// output_feature_dim is the convolution's logical output feature dimension,
// used to restrict 1D epilogue broadcasts to channel broadcasts.
//
// Returns false if hlo or any descendant forms an invalid subgraph.
bool GrowFusionDFS(HloInstruction* hlo, HloReachabilityMap* reachability,
                   FusionState& state,
                   absl::flat_hash_map<HloInstruction*, bool>& fusible_cache,
                   const se::DeviceDescription& device_info, bool is_nchw,
                   int64_t output_feature_dim,
                   absl::FunctionRef<bool(const std::vector<HloInstruction*>&)>
                       is_outputs_valid);

inline constexpr absl::string_view kWorkspaceAllocationCustomCallTarget =
    "__nop";

// Detects `ROOT tuple(..., custom-call())` used to allocate workspace buffers.
bool IsWorkspaceAllocationRoot(const HloInstruction& root);

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_CUDNN_FUSION_UTILS_H_
