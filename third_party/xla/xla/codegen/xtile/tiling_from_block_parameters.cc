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

#include "xla/codegen/xtile/tiling_from_block_parameters.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/types/span.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/codegen/emitters/symbolic_expr_context_mlir.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/tiling/tiled_hlo.h"
#include "xla/hlo/analysis/tiling/tiling_config.h"
#include "xla/hlo/analysis/tiling/tiling_config.pb.h"
#include "xla/hlo/analysis/tiling/tiling_space.h"
#include "xla/hlo/analysis/tiling/tiling_util.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/shape.h"
#include "xla/status_macros.h"
#include "xla/util.h"
#include "xla/xla.pb.h"

namespace xla::xtile {

namespace {

using ::xla::xtile::BlockLevelParameters;
using DimensionSemantics = ::xla::TilingSpace::DimensionSemantics;

absl::StatusOr<llvm::SmallVector<int64_t>> GetParallelTileSizes(
    const ::xla::TilingSpace& tiling_space,
    const BlockLevelParameters& block_level_parameters,
    bool enable_same_shape_multi_output_fusion) {
  TF_RET_CHECK(!block_level_parameters.output_tile_sizes.empty())
      << "output_tile_sizes cannot be empty.";

  if (block_level_parameters.output_tile_sizes.size() == 1) {
    return llvm::to_vector(
        llvm::ArrayRef(block_level_parameters.output_tile_sizes[0]));
  }

  // If the tiling space has one set of parallel dimensions per root (e.g.
  // fusions with independent-output instructions such as a variadic all-gather,
  // see TilingSpace::Create), the per-root tile sizes are concatenated in root
  // order.
  if (tiling_space.HasPerOutputTiles()) {
    llvm::SmallVector<int64_t> parallel_tile_sizes;
    parallel_tile_sizes.reserve(tiling_space.num_parallel_dimensions());
    for (const auto& output_tile_sizes :
         block_level_parameters.output_tile_sizes) {
      parallel_tile_sizes.append(output_tile_sizes.begin(),
                                 output_tile_sizes.end());
    }
    return parallel_tile_sizes;
  }

  if (!enable_same_shape_multi_output_fusion) {
    return Unimplemented(
        "Only single-result fusions are supported for now. Received %d "
        "roots.",
        block_level_parameters.output_tile_sizes.size());
  }

  // For multi-output fusions with identical shapes, we enforce that all
  // outputs share the same tiling. Therefore, the block-level parameters must
  // specify identical tile sizes for all outputs.
  // TODO(b/502910372): Support arbitrary multi-output fusions.
  llvm::SmallVector<int64_t> parallel_tile_sizes = llvm::to_vector(
      llvm::ArrayRef(block_level_parameters.output_tile_sizes[0]));
  for (size_t i = 1; i < block_level_parameters.output_tile_sizes.size(); ++i) {
    if (!absl::c_equal(parallel_tile_sizes,
                       block_level_parameters.output_tile_sizes[i])) {
      return Unimplemented(
          "Same-shape multi-output fusions must have identical tile sizes "
          "for all outputs. Received different tile sizes for root 0 [%s] "
          "and root %d [%s].",
          absl::StrJoin(parallel_tile_sizes, ", "), i,
          absl::StrJoin(block_level_parameters.output_tile_sizes[i], ", "));
    }
  }
  return parallel_tile_sizes;
}

bool IsSupportedSizingAnchor(const HloInstruction& root, AnchorRef ref) {
  const bool is_tuple_root = root.opcode() == HloOpcode::kTuple;
  if (ref.instruction == &root) {
    return is_tuple_root || ref.output_index.value_or(0) == 0;
  }
  return is_tuple_root && ref.output_index.value_or(0) == 0 &&
         absl::c_linear_search(root.operands(), ref.instruction);
}

// Returns the unique sizing anchor instruction for `tiling_config` (unwrapping
// `kTuple` anchors to the selected operand), or nullptr for scalar roots or
// multi-anchor configs such as variadic collectives.
absl::StatusOr<const HloInstruction* absl_nullable> ResolveSizingAnchor(
    const HloComputation& fusion_body, const TilingConfig& tiling_config) {
  const TilingConfig::Anchor* sizing_anchor = nullptr;
  for (const TilingConfig::Anchor& anchor : tiling_config.anchors()) {
    if (anchor.output().empty()) {
      continue;
    }
    if (sizing_anchor != nullptr) {
      // Multiple sizing anchors (for example, per-output variadic collectives)
      // do not have a single anchor instruction.
      return nullptr;
    }
    sizing_anchor = &anchor;
  }
  if (sizing_anchor == nullptr) {
    // Scalar root with no output dimensions.
    return nullptr;
  }
  ABSL_ASSIGN_OR_RETURN(AnchorRef ref,
                   ResolveAnchorRef(fusion_body, sizing_anchor->instruction()));
  if (ref.instruction->opcode() == HloOpcode::kTuple) {
    return ref.instruction->operand(*ref.output_index);
  }
  return ref.instruction;
}

// Scan keeps full-rank output tile sizes in `output` and has no `extra` entry,
// while TilingSpace marks its scan output dimension as kSequential with hlo
// pointing to the scan instruction.
bool IsOutputTileDim(const ::xla::TilingSpace::DimensionInfo& dim) {
  return dim.type == DimensionSemantics::kParallel ||
         (dim.type == DimensionSemantics::kSequential &&
          dim.hlo->opcode() == HloOpcode::kScan);
}

// Validates `output_tile_sizes` against a tuple `root` and `dims`.
// Preconditions: `root` must have a tuple shape, and `dims` is assumed to list
// each tuple output's `IsOutputTileDim` entries consecutively in root order.
// A single-entry `output_tile_sizes` is treated as concatenated and skips
// per-root count and arity checks while still verifying array outputs and
// sufficient tiling-space output dimensions.
absl::Status ValidatePerOutputTileSizes(
    const HloInstruction& root,
    absl::Span<const ::xla::TilingSpace::DimensionInfo> dims,
    absl::Span<const std::vector<int64_t>> output_tile_sizes) {
  const std::vector<Shape>& tuple_shapes = root.shape().tuple_shapes();
  const bool check_per_root_tiles = output_tile_sizes.size() > 1;
  if (check_per_root_tiles && output_tile_sizes.size() != tuple_shapes.size()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Expected ", tuple_shapes.size(),
                     " output_tile_sizes entries for tuple root ", root.name(),
                     ", got ", output_tile_sizes.size(), "."));
  }
  size_t dim_idx = 0;
  for (size_t i = 0; i < tuple_shapes.size(); ++i) {
    if (!tuple_shapes[i].IsArray()) {
      return absl::InvalidArgumentError(
          absl::StrCat("Output ", i, " of ", root.name(), " is not an array."));
    }
    const int64_t output_rank =
        static_cast<int64_t>(tuple_shapes[i].dimensions().size());
    int64_t seen_output_dims = 0;
    int64_t parallel_dims = 0;
    while (seen_output_dims < output_rank && dim_idx < dims.size()) {
      const ::xla::TilingSpace::DimensionInfo& dim = dims[dim_idx++];
      if (!IsOutputTileDim(dim)) {
        continue;
      }
      ++seen_output_dims;
      if (dim.type == DimensionSemantics::kParallel) {
        ++parallel_dims;
      }
    }
    if (seen_output_dims != output_rank) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Tiling space has too few output dimensions for tuple root ",
          root.name(), " output ", i, " (expected ", output_rank, ", got ",
          seen_output_dims, ")."));
    }
    if (check_per_root_tiles &&
        static_cast<int64_t>(output_tile_sizes[i].size()) != parallel_dims) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Output ", i, " of ", root.name(), " expects ", parallel_dims,
          " parallel tile sizes, got ", output_tile_sizes[i].size(), "."));
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<llvm::SmallVector<int64_t>> GetTilingSpaceConcreteSizesImpl(
    const ::xla::TilingSpace& tiling_space, const TilingConfig& tiling_config,
    const HloComputation& fusion_body, bool allow_instruction_backend_config) {
  struct SizingAnchor {
    int64_t output_index;
    const TilingConfig::Anchor* anchor;
  };
  llvm::SmallVector<SizingAnchor, 2> sizing_anchors;
  absl::flat_hash_map<const HloInstruction*, const TilingConfig::Anchor*>
      extra_anchors;

  for (const TilingConfig::Anchor& anchor : tiling_config.anchors()) {
    ABSL_ASSIGN_OR_RETURN(AnchorRef ref,
                     ResolveAnchorRef(fusion_body, anchor.instruction()));
    if (!anchor.output().empty()) {
      // TODO(b/599284276): Allow non-root sizing anchors once TilingSpace
      // supports internal anchor seeding.
      if (!IsSupportedSizingAnchor(*fusion_body.root_instruction(), ref)) {
        return Unimplemented(
            "Sizing anchor '%s' is not supported; only the fusion root "
            "(output 0 for non-tuple roots) or output 0 of an operand of a "
            "tuple root is supported.",
            anchor.instruction());
      }
      sizing_anchors.push_back(
          SizingAnchor{ref.output_index.value_or(0), &anchor});
    }
    if (!anchor.extra().empty()) {
      extra_anchors[ref.instruction] = &anchor;
    }
  }

  absl::c_sort(sizing_anchors,
               [](const SizingAnchor& lhs, const SizingAnchor& rhs) {
                 return lhs.output_index < rhs.output_index;
               });
  llvm::SmallVector<int64_t> output_tile_sizes;
  for (const SizingAnchor& entry : sizing_anchors) {
    output_tile_sizes.append(entry.anchor->output().begin(),
                             entry.anchor->output().end());
  }

  const llvm::SmallVector<::xla::TilingSpace::DimensionInfo, 4> dims =
      tiling_space.dimensions();
  const int64_t num_output_dims = absl::c_count_if(dims, IsOutputTileDim);
  if (num_output_dims != static_cast<int64_t>(output_tile_sizes.size())) {
    return Internal(
        "Number of output tile dimensions in the tiling space (%d) does not "
        "match the number of output tile sizes (%d) from sizing anchor(s) "
        "[%s].",
        num_output_dims, output_tile_sizes.size(),
        absl::StrJoin(sizing_anchors, ", ",
                      [](std::string* out, const SizingAnchor& entry) {
                        absl::StrAppend(out, entry.anchor->instruction());
                      }));
  }

  llvm::SmallVector<int64_t> tile_sizes;
  tile_sizes.reserve(dims.size());
  size_t output_idx = 0;
  for (const ::xla::TilingSpace::DimensionInfo& dim : dims) {
    switch (dim.type) {
      case DimensionSemantics::kParallel:
        tile_sizes.push_back(output_tile_sizes[output_idx++]);
        continue;
      case DimensionSemantics::kReplica:
      case DimensionSemantics::kWindowIndex:
        continue;
      case DimensionSemantics::kSequential: {
        if (!allow_instruction_backend_config &&
            dim.hlo->has_backend_config()) {
          return InvalidArgument(
              "Instruction %s has a backend config, which cannot be combined "
              "with TilingConfig.",
              dim.hlo->name());
        }
        if (IsOutputTileDim(dim)) {
          tile_sizes.push_back(output_tile_sizes[output_idx++]);
          continue;
        }
        auto it = extra_anchors.find(dim.hlo);
        if (it == extra_anchors.end()) {
          tile_sizes.push_back(dim.dimension_size);
          continue;
        }
        const int64_t output_rank =
            static_cast<int64_t>(GetFirstShape(dim.hlo).dimensions().size());
        const int64_t extra_idx = dim.dim_position - output_rank;
        const TilingConfig::Anchor& anchor = *it->second;
        TF_RET_CHECK(extra_idx >= 0 && extra_idx < anchor.extra_size())
            << "Extra dimension index " << extra_idx
            << " is out of bounds for anchor '" << anchor.instruction()
            << "' with " << anchor.extra_size() << " extra sizes.";
        tile_sizes.push_back(anchor.extra(extra_idx));
        continue;
      }
    }
    return Internal("Unsupported dimension type: %d", dim.type);
  }
  return tile_sizes;
}

}  // namespace

absl::StatusOr<BlockLevelParameters> ParseAndVerifyBlockLevelParameters(
    const HloComputation& fusion_body, const BlockLevelFusionConfig& config) {
  if (config.has_tiling()) {
    if (!config.output_tiles().empty() ||
        !config.sequential_tile_sizes().empty() ||
        config.num_tiles_per_pid() != 0 || config.group_size() != 0) {
      return absl::InvalidArgumentError(
          "Cannot combine tiling with output_tiles, sequential_tile_sizes, "
          "num_tiles_per_pid, or group_size");
    }
    ABSL_RETURN_IF_ERROR(VerifyTilingConfig(fusion_body, config.tiling()));
  }
  return BlockLevelParameters::FromBlockLevelFusionConfig(config);
}

absl::StatusOr<llvm::SmallVector<int64_t>> GetTilingSpaceConcreteSizes(
    const ::xla::TilingSpace& tiling_space,
    const BlockLevelParameters& block_level_parameters,
    bool enable_same_shape_multi_output_fusion) {
  if (block_level_parameters.tiling.has_value()) {
    return InvalidArgument(
        "Use the TilingConfig overload of GetTilingSpaceConcreteSizes when "
        "block_level_parameters.tiling is set.");
  }
  ABSL_ASSIGN_OR_RETURN(llvm::SmallVector<int64_t> parallel_tile_sizes,
                   GetParallelTileSizes(tiling_space, block_level_parameters,
                                        enable_same_shape_multi_output_fusion));
  const int64_t num_parallel_dims = tiling_space.num_parallel_dimensions();
  if (num_parallel_dims != parallel_tile_sizes.size()) {
    return Internal(
        "Number of parallel dimensions in the tiling space (%d) does not match "
        "the number of output tile sizes in the block level fusion config "
        "(%d).",
        num_parallel_dims, parallel_tile_sizes.size());
  }
  const int64_t num_sequential_dims = tiling_space.num_sequential_dimensions();
  const auto& sequential_tile_sizes =
      block_level_parameters.sequential_tile_sizes;
  if (!sequential_tile_sizes.empty() &&
      sequential_tile_sizes.size() != num_sequential_dims) {
    return Internal(
        "Number of sequential dimensions in the tiling space (%d) does not "
        "match the number of sequential tile sizes in the block level fusion "
        "config (%d).",
        num_sequential_dims, sequential_tile_sizes.size());
  }
  llvm::SmallVector<int64_t> tile_sizes;
  tile_sizes.reserve(tiling_space.dimensions().size());
  int parallel_dim_count = 0;
  int sequential_dim_count = 0;
  for (const xla::TilingSpace::DimensionInfo& dim : tiling_space.dimensions()) {
    switch (dim.type) {
      case DimensionSemantics::kParallel: {
        const int64_t tile_size = parallel_tile_sizes[parallel_dim_count];
        if (tile_size <= 0) {
          return absl::InvalidArgumentError(absl::StrCat(
              "Output tile size for parallel dimension ", parallel_dim_count,
              " must be positive, got ", tile_size, "."));
        }
        tile_sizes.push_back(tile_size);
        parallel_dim_count++;
        break;
      }
      case DimensionSemantics::kReplica:
      case DimensionSemantics::kWindowIndex:
        break;
      case DimensionSemantics::kSequential: {
        if (!sequential_tile_sizes.empty()) {
          if (dim.hlo->has_backend_config()) {
            return Internal(
                "Instruction %s has a backend config while "
                "sequential_tile_sizes is set in the block level fusion "
                "config.",
                dim.hlo->name());
          }
          const int64_t tile_size = sequential_tile_sizes[sequential_dim_count];
          if (tile_size <= 0) {
            return absl::InvalidArgumentError(absl::StrCat(
                "Sequential tile size for dimension ", sequential_dim_count,
                " must be positive, got ", tile_size, "."));
          }
          tile_sizes.push_back(tile_size);
          sequential_dim_count++;
          break;
        }
        if (dim.hlo->has_backend_config()) {
          ABSL_ASSIGN_OR_RETURN(xla::xtile::Tile config,
                           dim.hlo->backend_config<xla::xtile::Tile>());
          // For reductions/dots, sequential (reduction/contracting) dimensions
          // are indexed after output dimensions in TilingSpace, so their index
          // in config.sizes is offset by output_rank. For scans and scatters,
          // config.sizes contains only the single sequential dimension at index
          // 0.
          int64_t config_dim_idx = 0;
          if (dim.hlo->opcode() != HloOpcode::kScan &&
              dim.hlo->opcode() != HloOpcode::kScatter) {
            int64_t output_rank = GetFirstShape(dim.hlo).dimensions().size();
            config_dim_idx = dim.dim_position - output_rank;
          }
          if (config_dim_idx < 0 || config_dim_idx >= config.sizes_size()) {
            return Internal(
                "Sequential dimension index %d is out of bounds for backend "
                "config sizes of size %d.",
                config_dim_idx, config.sizes_size());
          }
          const int64_t tile_size = config.sizes(config_dim_idx);
          if (tile_size <= 0) {
            return absl::InvalidArgumentError(
                absl::StrCat("Sequential tile size for instruction ",
                             dim.hlo->name(), " dimension ", config_dim_idx,
                             " must be positive, got ", tile_size, "."));
          }
          tile_sizes.push_back(tile_size);
          break;
        }
        VLOG(1) << "No backend_config set for HLO instruction of dimension "
                << dim.ToString() << ". Using dimension size as tile size.";
        tile_sizes.push_back(dim.dimension_size);
        break;
      }
      default:
        return Internal("Unsupported dimension type: %d", dim.type);
    }
  }
  return std::move(tile_sizes);
}

absl::StatusOr<llvm::SmallVector<int64_t>> GetTilingSpaceConcreteSizes(
    const ::xla::TilingSpace& tiling_space, const TilingConfig& tiling_config,
    const HloComputation& fusion_body) {
  ABSL_RETURN_IF_ERROR(VerifyTilingConfig(fusion_body, tiling_config));
  return GetTilingSpaceConcreteSizesImpl(
      tiling_space, tiling_config, fusion_body,
      /*allow_instruction_backend_config=*/false);
}

absl::StatusOr<TilingConfig> ToTilingConfig(
    const ::xla::TilingSpace& tiling_space, const HloComputation& fusion_body,
    const BlockLevelParameters& block_level_parameters,
    bool enable_same_shape_multi_output_fusion) {
  if (block_level_parameters.tiling.has_value()) {
    if (!block_level_parameters.output_tile_sizes.empty() ||
        !block_level_parameters.sequential_tile_sizes.empty()) {
      return absl::InvalidArgumentError(
          "Cannot combine tiling with output_tile_sizes or "
          "sequential_tile_sizes.");
    }
    ABSL_RETURN_IF_ERROR(
        VerifyTilingConfig(fusion_body, *block_level_parameters.tiling));
    return *block_level_parameters.tiling;
  }

  if (block_level_parameters.output_tile_sizes.empty()) {
    return absl::InvalidArgumentError("output_tile_sizes cannot be empty.");
  }

  std::vector<HloInstruction*> post_order =
      fusion_body.MakeInstructionPostOrder();
  for (const HloInstruction* instr : post_order) {
    if (instr->opcode() == HloOpcode::kScatter) {
      return Unimplemented(
          "ToTilingConfig does not support scatter instruction %s.",
          instr->name());
    }
  }

  const HloInstruction* root = fusion_body.root_instruction();
  ABSL_RETURN_IF_ERROR(ValidateNotIndependentOutputRoot(*root));
  const bool per_output = RequiresPerOutputSizingAnchors(fusion_body);
  const llvm::SmallVector<::xla::TilingSpace::DimensionInfo, 4> dims =
      tiling_space.dimensions();
  if (per_output) {
    if (block_level_parameters.output_tile_sizes.size() > 1 &&
        !tiling_space.HasPerOutputTiles()) {
      return Unimplemented(
          "Per-output tiling for tuple root %s requires an independent-output "
          "instruction to be tracked by TilingSpace.",
          root->name());
    }
    ABSL_RETURN_IF_ERROR(ValidatePerOutputTileSizes(
        *root, dims, block_level_parameters.output_tile_sizes));
  }

  ABSL_ASSIGN_OR_RETURN(
      llvm::SmallVector<int64_t> concrete_sizes,
      GetTilingSpaceConcreteSizes(tiling_space, block_level_parameters,
                                  enable_same_shape_multi_output_fusion));

  llvm::SmallVector<int64_t> full_root_output;
  absl::flat_hash_map<const HloInstruction*, llvm::SmallVector<int64_t, 4>>
      extra_by_instr;
  size_t size_idx = 0;
  for (const ::xla::TilingSpace::DimensionInfo& dim : dims) {
    if (dim.type == DimensionSemantics::kReplica ||
        dim.type == DimensionSemantics::kWindowIndex) {
      continue;
    }
    TF_RET_CHECK(size_idx < concrete_sizes.size());
    const int64_t size = concrete_sizes[size_idx++];
    if (IsOutputTileDim(dim)) {
      // Untiled zero-sized scan output dimensions report size 0, while
      // VerifyTilingConfig requires strictly positive output tile sizes.
      // Clamp to 1 to match GetPaddedTileSizes.
      full_root_output.push_back(dim.type == DimensionSemantics::kSequential
                                     ? std::max<int64_t>(1, size)
                                     : size);
      continue;
    }
    if (!block_level_parameters.sequential_tile_sizes.empty() ||
        dim.hlo->has_backend_config()) {
      extra_by_instr[dim.hlo].push_back(size);
    }
  }
  TF_RET_CHECK(size_idx == concrete_sizes.size());

  auto make_anchor_ref = [](const HloInstruction* instr) {
    return AnchorRef{instr, instr->shape().IsTuple() ? std::optional<int64_t>(0)
                                                     : std::nullopt};
  };

  TilingConfigBuilder builder(&fusion_body);
  if (per_output) {
    const std::vector<Shape>& tuple_shapes = root->shape().tuple_shapes();
    size_t offset = 0;
    for (size_t i = 0; i < tuple_shapes.size(); ++i) {
      const size_t rank = tuple_shapes[i].dimensions().size();
      if (rank == 0) {
        continue;
      }
      TF_RET_CHECK(offset + rank <= full_root_output.size());
      ABSL_RETURN_IF_ERROR(builder.AddAnchor(
          AnchorRef{root, static_cast<int64_t>(i)},
          absl::MakeConstSpan(full_root_output).subspan(offset, rank)));
      offset += rank;
    }
    if (offset != full_root_output.size()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Too many output tile sizes (", full_root_output.size(),
          ") for tuple root ", root->name(), " (expected ", offset, ")."));
    }
  } else if (!full_root_output.empty()) {
    if (auto it = extra_by_instr.find(root); it != extra_by_instr.end()) {
      ABSL_RETURN_IF_ERROR(builder.AddAnchor(make_anchor_ref(root), full_root_output,
                                        it->second));
      extra_by_instr.erase(it);
    } else {
      ABSL_RETURN_IF_ERROR(
          builder.AddAnchor(make_anchor_ref(root), full_root_output));
    }
  }

  for (const HloInstruction* instr : post_order) {
    auto it = extra_by_instr.find(instr);
    if (it == extra_by_instr.end()) {
      continue;
    }
    ABSL_RETURN_IF_ERROR(
        builder.AddAnchor(make_anchor_ref(instr), /*output=*/{}, it->second));
  }

  if (const int num_tiles_per_pid =
          block_level_parameters.effective_num_tiles_per_pid();
      num_tiles_per_pid > 1) {
    builder.set_num_tiles_per_pid(num_tiles_per_pid);
  }
  if (const int group_size = block_level_parameters.effective_group_size();
      group_size > 1) {
    builder.set_group_size(group_size);
  }
  return builder.Build();
}

absl::StatusOr<TiledHloComputation> TileFusionFromBlockParameters(
    const HloFusionAdaptor& fusion,
    const BlockLevelParameters& block_level_parameters,
    bool enable_same_shape_multi_output_fusion,
    mlir::MLIRContext* absl_nonnull mlir_context) {
  RegisterSymbolicExprStorage(mlir_context);
  return TileFusionFromBlockParameters(fusion, block_level_parameters,
                                       enable_same_shape_multi_output_fusion,
                                       GetSymbolicExprContext(mlir_context));
}

absl::StatusOr<TiledHloComputation> TileFusionFromBlockParameters(
    const HloFusionAdaptor& fusion,
    const BlockLevelParameters& block_level_parameters,
    bool enable_same_shape_multi_output_fusion,
    SymbolicExprContext* absl_nonnull symbolic_expr_context) {
  std::unique_ptr<TilingSpace> tiling_space;
  llvm::SmallVector<int64_t> tile_sizes;
  if (block_level_parameters.tiling.has_value()) {
    const HloComputation* fusion_body = fusion.SingleFusionComputation();
    if (fusion_body == nullptr) {
      return Unimplemented(
          "TilingConfig is only supported for single fusion computations.");
    }
    // TODO(b/538986250): Remove this flag gate once TilingConfig migration
    // completes.
    if (!IsExperimentalTilingOptionEnabled(
            *fusion_body->root_instruction(),
            DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG)) {
      return absl::InvalidArgumentError(
          "TilingConfig requires "
          "--xla_experimental_tiling_options=new_config.");
    }
    ABSL_RETURN_IF_ERROR(
        VerifyTilingConfig(*fusion_body, *block_level_parameters.tiling));
    ABSL_ASSIGN_OR_RETURN(
        const HloInstruction* anchor,
        ResolveSizingAnchor(*fusion_body, *block_level_parameters.tiling));
    ABSL_ASSIGN_OR_RETURN(tiling_space, TilingSpace::Create(
                                       fusion, symbolic_expr_context, anchor));
    ABSL_ASSIGN_OR_RETURN(
        tile_sizes,
        GetTilingSpaceConcreteSizesImpl(
            *tiling_space, *block_level_parameters.tiling, *fusion_body,
            /*allow_instruction_backend_config=*/false));
  } else {
    ABSL_ASSIGN_OR_RETURN(tiling_space,
                     TilingSpace::Create(fusion, symbolic_expr_context));
    const HloComputation* fusion_body = fusion.SingleFusionComputation();
    // TODO(b/601455503): Remove once ToTilingConfig supports kScatter.
    const bool has_scatter =
        fusion_body != nullptr &&
        absl::c_any_of(fusion_body->instructions(),
                       [](const HloInstruction* instr) {
                         return instr->opcode() == HloOpcode::kScatter;
                       });
    if (fusion_body != nullptr && !has_scatter &&
        IsExperimentalTilingOptionEnabled(
            *fusion_body->root_instruction(),
            DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG)) {
      ABSL_ASSIGN_OR_RETURN(
          TilingConfig tiling_config,
          ToTilingConfig(*tiling_space, *fusion_body, block_level_parameters,
                         enable_same_shape_multi_output_fusion));
      ABSL_ASSIGN_OR_RETURN(tile_sizes,
                       GetTilingSpaceConcreteSizesImpl(
                           *tiling_space, tiling_config, *fusion_body,
                           /*allow_instruction_backend_config=*/true));
    } else {
      ABSL_ASSIGN_OR_RETURN(tile_sizes, GetTilingSpaceConcreteSizes(
                                       *tiling_space, block_level_parameters,
                                       enable_same_shape_multi_output_fusion));
    }
  }
  ABSL_RETURN_IF_ERROR(
      tiling_space->AssignTileSizes(GetPaddedTileSizes(tile_sizes)));
  return TiledHloComputation::Tile(fusion, std::move(tiling_space));
}

}  // namespace xla::xtile
