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
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/shape.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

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

bool HasIndependentOutputs(const HloInstruction& hlo) {
  return HloPredicateIsOp<HloOpcode::kAllGather, HloOpcode::kReduceScatter>(
             &hlo) &&
         hlo.operand_count() > 1;
}

llvm::SmallVector<SequentialDimension, 4> GetSequentialDimensions(
    const HloInstruction& hlo) {
  llvm::SmallVector<SequentialDimension, 4> result;
  switch (hlo.opcode()) {
    case HloOpcode::kDot:
    case HloOpcode::kScaledDot: {
      const Shape& lhs_shape = hlo.operand(0)->shape();
      const DotDimensionNumbers& dim_numbers = hlo.dot_dimension_numbers();
      const int64_t output_rank = hlo.shape().dimensions().size();
      for (auto [index, contracting_dim_id] :
           llvm::enumerate(dim_numbers.lhs_contracting_dimensions())) {
        result.push_back({output_rank + static_cast<int64_t>(index),
                          lhs_shape.dimensions(contracting_dim_id)});
      }
      break;
    }
    case HloOpcode::kReduce: {
      const auto* reduce = Cast<HloReduceInstruction>(&hlo);
      const Shape& input_shape = reduce->operand(0)->shape();
      const Shape& output_shape = reduce->shape().IsTuple()
                                      ? reduce->shape().tuple_shapes(0)
                                      : reduce->shape();
      const int64_t output_rank = output_shape.dimensions().size();
      for (auto [index, reduction_dim_id] :
           llvm::enumerate(reduce->dimensions())) {
        result.push_back({output_rank + static_cast<int64_t>(index),
                          input_shape.dimensions(reduction_dim_id)});
      }
      break;
    }
    case HloOpcode::kRaggedDot: {
      const auto* ragged_dot = Cast<HloRaggedDotInstruction>(&hlo);
      const RaggedDotDimensionNumbers& ragged_dims =
          ragged_dot->ragged_dot_dimension_numbers();
      const DotDimensionNumbers& dot_dims = ragged_dims.dot_dimension_numbers();
      const int64_t lhs_ragged_dim = ragged_dims.lhs_ragged_dimensions(0);
      const Shape& lhs_shape = hlo.operand(0)->shape();
      const int64_t output_rank = hlo.shape().dimensions().size();

      if (absl::c_linear_search(dot_dims.lhs_batch_dimensions(),
                                lhs_ragged_dim)) {
        // kRaggedBatch: only contracting dimensions are sequential.
        for (auto [index, lhs_k_dim] :
             llvm::enumerate(dot_dims.lhs_contracting_dimensions())) {
          result.push_back({output_rank + static_cast<int64_t>(index),
                            lhs_shape.dimensions(lhs_k_dim)});
        }
      } else if (!absl::c_linear_search(dot_dims.lhs_contracting_dimensions(),
                                        lhs_ragged_dim)) {
        // kRaggedNonContracting: outer group loop G followed by K contracting
        // dimension(s).
        const int64_t group_size = hlo.operand(1)->shape().dimensions(
            ragged_dims.rhs_group_dimensions(0));
        result.push_back({output_rank, group_size});
        for (auto [index, lhs_k_dim] :
             llvm::enumerate(dot_dims.lhs_contracting_dimensions())) {
          result.push_back({output_rank + 1 + static_cast<int64_t>(index),
                            lhs_shape.dimensions(lhs_k_dim)});
        }
      } else {
        // kRaggedContracting: ragged contracting dimension M is sequential.
        result.push_back({output_rank, lhs_shape.dimensions(lhs_ragged_dim)});
      }
      break;
    }
    default:
      break;
  }
  return result;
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
