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

#ifndef XLA_HLO_ANALYSIS_TILING_TILE_PROPAGATION_H_
#define XLA_HLO_ANALYSIS_TILING_TILE_PROPAGATION_H_

#include <cstdint>
#include <string>

#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "llvm/ADT/SmallVector.h"
#include "xla/hlo/analysis/tiling/tile.h"
#include "xla/hlo/analysis/tiling/tiling_space.h"
#include "xla/hlo/ir/hlo_instruction.h"

namespace xla {

using Tiles = llvm::SmallVector<OpTile, 2>;

std::string ToString(const Tiles& tiles);

absl::StatusOr<Tiles> PropagateTileToInput(TilingSpace& tiling_space,
                                           const HloInstruction& hlo,
                                           const OpTile& output_tile,
                                           int64_t output_index);

absl::StatusOr<Tiles> PropagateTilesToInputs(
    TilingSpace& tiling_space, const HloInstruction& hlo,
    absl::Span<const OpTile> output_tiles);

absl::StatusOr<Tiles> PropagateTileToOutput(TilingSpace& tiling_space,
                                            const HloInstruction& hlo,
                                            const OpTile& input_tile,
                                            int64_t input_index);

}  // namespace xla

#endif  // XLA_HLO_ANALYSIS_TILING_TILE_PROPAGATION_H_
