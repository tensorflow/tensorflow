/* Copyright 2024 The TensorFlow Authors. All Rights Reserved.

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

#ifndef XLA_CODEGEN_XTILE_BLOCK_LEVEL_PARAMETERS_H_
#define XLA_CODEGEN_XTILE_BLOCK_LEVEL_PARAMETERS_H_

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/analysis/tiling/tiling_config.pb.h"

namespace xla::xtile {

// A container for block-level parameters. Currently only used for Triton
// fusions.
struct BlockLevelParameters {
  std::vector<std::vector<int64_t>> output_tile_sizes;

  // Triton-specific parameters.
  int64_t num_warps = 1;
  int num_ctas = 1;
  int num_stages = 1;
  int64_t global_scratch_memory_size = 0;
  bool is_tma_allowed = false;
  bool is_warp_specialization_allowed = false;
  int num_tiles_per_pid = 1;
  int group_size = 1;
  int waves_per_eu = 0;
  int mfma_size = 0;
  int kpack = 1;

  // Tile sizes of the sequential dimensions, in tiling space order. Empty when
  // sequential tile sizes are not set in the fusion config.
  std::vector<int64_t> sequential_tile_sizes;

  // Anchor-based tiling configuration. When set, supersedes the legacy tiling
  // fields (`output_tile_sizes`, `sequential_tile_sizes`, `num_tiles_per_pid`,
  // and `group_size`). Use `effective_num_tiles_per_pid()` and
  // `effective_group_size()` to read those values consistently across both
  // representations.
  // TODO(b/538986250): Remove legacy fields once migration completes.
  std::optional<TilingConfig> tiling;

  int effective_num_tiles_per_pid() const {
    return std::max(1, tiling.has_value() ? tiling->num_tiles_per_pid()
                                          : num_tiles_per_pid);
  }

  int effective_group_size() const {
    return std::max(1, tiling.has_value() ? tiling->group_size() : group_size);
  }

  // Returns a BlockLevelParameters struct from a BlockLevelFusionConfig proto.
  static BlockLevelParameters FromBlockLevelFusionConfig(
      const BlockLevelFusionConfig& config);

  // Returns a BlockLevelFusionConfig proto from a BlockLevelParameters struct.
  BlockLevelFusionConfig ToBlockLevelFusionConfig() const;

  std::string ToString() const {
    return ToBlockLevelFusionConfig().ShortDebugString();
  }

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const BlockLevelParameters& params) {
    sink.Append(params.ToString());
  }
};

}  // namespace xla::xtile

#endif  // XLA_CODEGEN_XTILE_BLOCK_LEVEL_PARAMETERS_H_
