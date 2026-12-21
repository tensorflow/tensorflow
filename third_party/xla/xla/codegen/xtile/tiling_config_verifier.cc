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

#include "xla/codegen/xtile/tiling_config_verifier.h"

#include <cstdint>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_cat.h"
#include "llvm/ADT/SmallVector.h"
#include "xla/codegen/xtile/anchor_ref.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/analysis/tiling/tiling_util.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/shape.h"

namespace xla::xtile {
namespace {

absl::Status VerifyParallelSizes(const TilingConfig::Anchor& anchor,
                                 const Shape& output) {
  if (anchor.parallel_size() != static_cast<int>(output.dimensions().size())) {
    return absl::InvalidArgumentError(
        absl::StrCat(anchor.instruction(), ": expected ",
                     output.dimensions().size(), " parallel sizes for ",
                     output.ToString(), ", got ", anchor.parallel_size()));
  }
  for (int i = 0; i < anchor.parallel_size(); ++i) {
    if (anchor.parallel(i) <= 0) {
      return absl::InvalidArgumentError(
          absl::StrCat(anchor.instruction(), ": parallel size for dimension ",
                       i, " must be positive, got ", anchor.parallel(i)));
    }
  }
  return absl::OkStatus();
}

bool HasParallelDimensions(const Shape& shape) {
  if (shape.IsArray()) {
    return !shape.dimensions().empty();
  }
  if (shape.IsTuple()) {
    return absl::c_any_of(shape.tuple_shapes(), HasParallelDimensions);
  }
  return false;
}

absl::Status VerifySequentialSizes(const TilingConfig::Anchor& anchor,
                                   const HloInstruction& instruction) {
  llvm::SmallVector<SequentialDimension, 4> sequential_dims =
      GetSequentialDimensions(instruction);
  if (anchor.sequential_size() != static_cast<int>(sequential_dims.size())) {
    return absl::InvalidArgumentError(
        absl::StrCat(anchor.instruction(), ": expected ",
                     sequential_dims.size(), " sequential sizes for ",
                     instruction.name(), ", got ", anchor.sequential_size()));
  }
  for (int i = 0; i < anchor.sequential_size(); ++i) {
    if (anchor.sequential(i) <= 0) {
      return absl::InvalidArgumentError(
          absl::StrCat(anchor.instruction(), ": sequential size for loop ", i,
                       " must be positive, got ", anchor.sequential(i)));
    }
  }
  return absl::OkStatus();
}

}  // namespace

absl::Status VerifyTilingConfig(const HloComputation& fusion,
                                const TilingConfig& config) {
  HloInstruction* root = fusion.root_instruction();
  if (HasIndependentOutputs(*root)) {
    return absl::InvalidArgumentError(
        absl::StrCat(root->name(),
                     ": variadic collective root must be decomposed through "
                     "get-tuple-element into a tuple root"));
  }
  const bool per_output =
      root->opcode() == HloOpcode::kTuple &&
      absl::c_any_of(fusion.MakeInstructionPostOrderFrom(*root),
                     [](const HloInstruction* instruction) {
                       return HasIndependentOutputs(*instruction);
                     });
  absl::flat_hash_set<const HloInstruction*> sequential_instructions;
  absl::flat_hash_set<int64_t> tiled_outputs;
  int sizing_anchors = 0;
  for (const TilingConfig::Anchor& anchor : config.anchors()) {
    ABSL_ASSIGN_OR_RETURN(AnchorRef ref,
                     ResolveAnchorRef(fusion, anchor.instruction()));
    const Shape& shape = ref.instruction->shape();
    const Shape& output = ref.output_index.has_value()
                              ? shape.tuple_shapes(*ref.output_index)
                              : shape;
    if (!anchor.sequential().empty()) {
      if (!sequential_instructions.insert(ref.instruction).second) {
        return absl::InvalidArgumentError(absl::StrCat(
            anchor.instruction(), ": multiple sequential anchors for ",
            ref.instruction->name()));
      }
      ABSL_RETURN_IF_ERROR(VerifySequentialSizes(anchor, *ref.instruction));
    }
    if (anchor.parallel().empty()) {
      if (anchor.sequential().empty()) {
        return absl::InvalidArgumentError(absl::StrCat(
            anchor.instruction(), ": expected parallel or sequential sizes"));
      }
      continue;
    }
    ABSL_RETURN_IF_ERROR(VerifyParallelSizes(anchor, output));
    ++sizing_anchors;
    if (per_output) {
      if (ref.instruction != root) {
        return absl::InvalidArgumentError(absl::StrCat(
            anchor.instruction(),
            ": expected one parallel anchor per collective root output, got "
            "non-root instruction ",
            ref.instruction->name()));
      }
      if (!tiled_outputs.insert(*ref.output_index).second) {
        return absl::InvalidArgumentError(absl::StrCat(
            anchor.instruction(),
            ": expected one parallel anchor per collective root output, got "
            "duplicate output ",
            *ref.output_index));
      }
    }
  }
  const bool has_parallel_output = HasParallelDimensions(root->shape());
  if (per_output) {
    if (sizing_anchors !=
        static_cast<int>(root->shape().tuple_shapes().size())) {
      return absl::InvalidArgumentError(absl::StrCat(
          root->name(),
          ": expected one parallel anchor per collective root output, got ",
          sizing_anchors, " for ", root->shape().tuple_shapes().size(),
          " outputs"));
    }
  } else if (has_parallel_output) {
    if (sizing_anchors != 1) {
      return absl::InvalidArgumentError(absl::StrCat(
          fusion.name(), ": expected exactly one sizing anchor, got ",
          sizing_anchors));
    }
  } else if (sizing_anchors != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        fusion.name(),
        ": expected no parallel sizing anchors for scalar root, got ",
        sizing_anchors));
  }
  return absl::OkStatus();
}

absl::Status VerifyTilingConfig(const HloComputation& fusion,
                                const BlockLevelFusionConfig& config) {
  if (!config.has_tiling()) {
    return absl::OkStatus();
  }
  if (!config.output_tiles().empty() ||
      !config.sequential_tile_sizes().empty() ||
      config.num_tiles_per_pid() != 0 || config.group_size() != 0) {
    return absl::InvalidArgumentError(
        "Cannot combine tiling with output_tiles, sequential_tile_sizes, "
        "num_tiles_per_pid, or group_size");
  }
  return VerifyTilingConfig(fusion, config.tiling());
}

}  // namespace xla::xtile
