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

#include "xla/hlo/analysis/tiling/tiling_util.h"

#include <cstdint>
#include <string>

#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/source_location.h"
#include "absl/types/span.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/shape.h"
#include "xla/xla.pb.h"

namespace xla {

bool IsSameShapeMultiOutputFusion(absl::Span<const HloInstructionAdaptor> roots,
                                  Shape::Equal eq) {
  if (roots.size() <= 1) {
    return false;
  }
  return absl::c_all_of(roots.subspan(1),
                        [&](const HloInstructionAdaptor& root) {
                          return eq(roots[0].shape(), root.shape());
                        });
}

bool IsSameShapeMultiOutputFusion(const HloFusionInstruction& fusion,
                                  Shape::Equal eq) {
  const Shape& root_shape = fusion.shape();
  if (!root_shape.IsTuple() || root_shape.tuple_shapes().size() <= 1) {
    return false;
  }

  const Shape& first_subshape = root_shape.tuple_shapes()[0];
  return absl::c_all_of(
      absl::MakeSpan(root_shape.tuple_shapes()).subspan(1),
      [&](const Shape& shape) { return eq(first_subshape, shape); });
}

llvm::SmallVector<int64_t> GetPaddedTileSizes(
    llvm::ArrayRef<int64_t> tile_sizes) {
  llvm::SmallVector<int64_t> result;
  result.reserve(tile_sizes.size());
  for (int64_t value : tile_sizes) {
    // If tile size is 0, treat it as 1 to avoid crash and empty tensors.
    result.push_back(value == 0 ? 1 : llvm::PowerOf2Ceil(value));
  }
  return result;
}

absl::Status BadTileError(const HloInstruction& op,
                          absl::Span<const int64_t> tile,
                          absl::string_view reason, absl::SourceLocation loc) {
  return absl::Status(absl::StatusCode::kInvalidArgument,
                      absl::StrCat("Bad tile for ", op.name(), ": ", reason,
                                   " (tile {", absl::StrJoin(tile, ","),
                                   "}, shape ", op.shape().ToString(), ")"),
                      loc);
}

absl::StatusOr<llvm::SmallVector<int64_t>> GetCheckedPaddedTileSizes(
    const HloInstruction& op, absl::Span<const int64_t> tile_sizes,
    int64_t max_tile_elements, absl::SourceLocation loc) {
  for (int64_t s : tile_sizes) {
    CHECK_GT(s, 0) << "Bad tile for " << op.name() << ": sizes must be > 0";
  }
  const std::string limit_reason = absl::StrCat(
      "padded tile exceeds the ", max_tile_elements, "-element limit");
  if (max_tile_elements <= 0 ||
      absl::c_any_of(tile_sizes, [max_tile_elements](int64_t s) {
        return s > max_tile_elements;
      })) {
    return BadTileError(op, tile_sizes, limit_reason, loc);
  }
  llvm::SmallVector<int64_t> padded =
      GetPaddedTileSizes(llvm::ArrayRef<int64_t>(tile_sizes));
  int64_t product = 1;
  for (int64_t dim : padded) {
    if (dim <= 0 || dim > max_tile_elements / product) {
      return BadTileError(op, tile_sizes, limit_reason, loc);
    }
    product *= dim;
  }
  return padded;
}

bool IsExperimentalTilingOptionEnabled(
    const HloInstruction& instr,
    DebugOptions::ExperimentalTilingOption option) {
  const HloModule* module = instr.GetModule();
  if (module == nullptr) {
    return false;
  }
  return absl::c_any_of(
      module->config().debug_options().xla_experimental_tiling_options(),
      [option](int enabled) {
        return enabled == DebugOptions::EXPERIMENTAL_TILING_OPTION_ALL ||
               enabled == option;
      });
}

}  // namespace xla
