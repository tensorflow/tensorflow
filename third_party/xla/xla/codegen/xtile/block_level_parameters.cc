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

#include "xla/codegen/xtile/block_level_parameters.h"

#include <algorithm>
#include <cstdint>
#include <vector>

#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/analysis/tiling/tiling_config.pb.h"

namespace xla::xtile {

BlockLevelParameters BlockLevelParameters::FromBlockLevelFusionConfig(
    const BlockLevelFusionConfig& config) {
  BlockLevelParameters result;
  if (config.has_tiling()) {
    result.tiling = config.tiling();
    result.num_tiles_per_pid = std::max(1, config.tiling().num_tiles_per_pid());
    result.group_size = std::max(1, config.tiling().group_size());
  } else {
    result.num_tiles_per_pid = std::max(1, config.num_tiles_per_pid());
    result.group_size = std::max(1, config.group_size());
    result.output_tile_sizes.reserve(config.output_tiles_size());
    for (const auto& tile : config.output_tiles()) {
      result.output_tile_sizes.push_back(
          std::vector<int64_t>(tile.sizes().begin(), tile.sizes().end()));
    }
    result.sequential_tile_sizes.assign(config.sequential_tile_sizes().begin(),
                                        config.sequential_tile_sizes().end());
  }
  result.num_warps = config.num_warps();
  result.num_ctas = config.num_ctas();
  result.num_stages = config.num_stages();
  result.is_tma_allowed = config.is_tma_allowed();
  result.is_warp_specialization_allowed =
      config.is_warp_specialization_allowed();
  result.waves_per_eu = config.waves_per_eu();
  result.mfma_size = config.mfma_size();
  result.kpack = std::max(1, config.kpack());
  return result;
}

BlockLevelFusionConfig BlockLevelParameters::ToBlockLevelFusionConfig() const {
  BlockLevelFusionConfig config;
  if (tiling.has_value()) {
    *config.mutable_tiling() = *tiling;
  } else {
    for (const auto& tile_sizes : output_tile_sizes) {
      Tile tile;
      tile.mutable_sizes()->Add(tile_sizes.begin(), tile_sizes.end());
      *config.add_output_tiles() = tile;
    }
    config.mutable_sequential_tile_sizes()->Add(sequential_tile_sizes.begin(),
                                                sequential_tile_sizes.end());
    if (num_tiles_per_pid > 1) {
      config.set_num_tiles_per_pid(num_tiles_per_pid);
    }
    if (group_size > 1) {
      config.set_group_size(group_size);
    }
  }
  config.set_num_warps(num_warps);
  config.set_num_ctas(num_ctas);
  config.set_num_stages(num_stages);
  config.set_is_tma_allowed(is_tma_allowed);
  config.set_is_warp_specialization_allowed(is_warp_specialization_allowed);
  config.set_waves_per_eu(waves_per_eu);
  config.set_mfma_size(mfma_size);
  if (kpack > 1) {
    config.set_kpack(kpack);
  }
  return config;
}

}  // namespace xla::xtile
