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

#include "xla/backends/cpu/codegen/work_dimensions_util.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <utility>

#include "absl/algorithm/container.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/numeric/bits.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/backends/cpu/core/backend_config.pb.h"
#include "xla/codegen/hlo_fusion_spec.h"
#include "xla/codegen/hlo_fusion_utils.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/layout_util.h"
#include "xla/primitive_util.h"
#include "xla/runtime/work_cluster.h"
#include "xla/runtime/work_dimensions.h"
#include "xla/runtime/work_group.h"
#include "xla/runtime/work_item.h"
#include "xla/runtime/work_tile_size.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/util.h"

namespace xla::cpu {
namespace {

CpuWorkPartition FoldPhysicalWorkPartition(const Shape& indexing_shape,
                                           int64_t sub_byte_alignment,
                                           int64_t clamped_work_groups,
                                           WorkTileSize* out_tile_size) {
  CpuWorkPartition partition;
  int64_t remaining_work_groups = std::max<int64_t>(1, clamped_work_groups);
  int64_t folded_dims = 1;

  absl::Span<const int64_t> minor_to_major =
      LayoutUtil::MinorToMajor(indexing_shape.layout());
  for (auto it = minor_to_major.rbegin(); it != minor_to_major.rend(); ++it) {
    const int64_t dim_size = ShapeUtil::GetDimension(indexing_shape, *it);
    const int64_t accumulated_dim_size = folded_dims * dim_size;
    if (accumulated_dim_size < remaining_work_groups) {
      folded_dims = accumulated_dim_size;
    } else if (remaining_work_groups != 1) {
      // Round `split_tile` up to `sub_byte_alignment` so that
      // `split_tile * (product of minor dims)` is a whole number of bytes.
      const int64_t split_tile =
          RoundUpTo(CeilOfRatio(accumulated_dim_size, remaining_work_groups),
                    sub_byte_alignment);
      const int64_t actual_work_groups =
          CeilOfRatio(accumulated_dim_size, split_tile);
      partition.num_work_groups = actual_work_groups;
      partition.partitioned_dim_size = accumulated_dim_size;
      partition.split_tile_size = split_tile;
      partition.has_in_bounds_guard =
          actual_work_groups > 1 &&
          split_tile * actual_work_groups != accumulated_dim_size;
      if (out_tile_size != nullptr) {
        out_tile_size->dimensions.push_back(split_tile);
      }
      remaining_work_groups = 1;
    } else if (out_tile_size != nullptr) {
      out_tile_size->dimensions.push_back(dim_size);
    }
  }

  return partition;
}

}  // namespace

HloInstructionAdaptor FindCpuNonTrivialHero(
    const HloInstructionAdaptor& instr) {
  HloInstructionAdaptor hero = instr;

  // Walk up any chain of unary elementwise or bitcast operations (excluding
  // layout changing copies).
  while (IsIntermediate(&hero.instruction(), /*allowed_operand_count=*/1) &&
         hero.parent().ContainsInstruction(hero.GetOperand(0))) {
    hero = hero.GetOperand(0);
  }

  // Also match concatenate heroes through multi operand elementwise epilogues.
  auto is_concatenate = [](const HloInstruction& node) {
    return node.opcode() == HloOpcode::kConcatenate;
  };
  if (std::optional<HloInstructionAdaptor> concatenate =
          FindHero(hero, std::move(is_concatenate));
      concatenate.has_value()) {
    return *concatenate;
  }

  return instr;
}

const HloInstruction& FindCpuNonTrivialHero(const HloInstruction& instr) {
  CHECK_NE(instr.opcode(), HloOpcode::kFusion);
  std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
      HloFusionAdaptor::ForComputation(instr.parent());
  HloInstructionAdaptor instr_adaptor(instr, fusion_adaptor.get());
  return FindCpuNonTrivialHero(instr_adaptor).instruction();
}

const HloInstruction* FindCpuConcatenateFusionHero(
    const HloFusionInstruction& fusion) {
  if (fusion.fusion_kind() != HloFusionInstruction::FusionKind::kLoop &&
      fusion.fusion_kind() != HloFusionInstruction::FusionKind::kOutput) {
    return nullptr;
  }
  const HloInstruction& hero =
      FindCpuNonTrivialHero(*fusion.fused_expression_root());
  return hero.opcode() == HloOpcode::kConcatenate ? &hero : nullptr;
}

HloFusionSpec GetCpuLoopFusionSpec(const HloFusionInstruction& fusion) {
  CHECK(fusion.fusion_kind() == HloFusionInstruction::FusionKind::kLoop ||
        fusion.fusion_kind() == HloFusionInstruction::FusionKind::kOutput);

  std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
      HloFusionAdaptor::ForInstruction(&fusion);
  absl::InlinedVector<HloInstructionAdaptor, 2> roots =
      fusion_adaptor->GetRoots();
  absl::InlinedVector<HloInstructionAdaptor, 2> heroes = {
      FindCpuNonTrivialHero(fusion_adaptor->GetRoots().front())};

  return HloFusionSpec(std::move(fusion_adaptor), std::move(roots),
                       std::move(heroes));
}

absl::StatusOr<bool> CanEmitCpuDynamicUpdateSliceFusion(
    const HloFusionSpec& fusion_spec) {
  if (!IsDynamicUpdateSliceFusion(fusion_spec)) {
    return false;
  }
  return CanEmitFusedDynamicUpdateSlice(fusion_spec.fusion());
}

bool IsCpuDynamicUpdateSliceFusion(const HloFusionInstruction& fusion) {
  if (fusion.fusion_kind() != HloFusionInstruction::FusionKind::kLoop &&
      fusion.fusion_kind() != HloFusionInstruction::FusionKind::kOutput) {
    return false;
  }
  HloFusionSpec fusion_spec = GetCpuLoopFusionSpec(fusion);
  if (fusion_spec.fusion_hero(0).opcode() == HloOpcode::kConcatenate) {
    return false;
  }
  absl::StatusOr<bool> can_emit =
      CanEmitCpuDynamicUpdateSliceFusion(fusion_spec);
  return can_emit.ok() && *can_emit;
}

int64_t GetCpuFusionWorkGroupCount(const HloFusionInstruction& fusion) {
  absl::StatusOr<BackendConfig> backend_config =
      fusion.backend_config<BackendConfig>();
  if (!backend_config.ok()) {
    return 1;
  }
  int64_t work_groups = 1;
  for (int64_t dim_partitions : backend_config->outer_dimension_partitions()) {
    if (dim_partitions <= 0) {
      return 1;
    }
    if (dim_partitions == 1) {
      continue;
    }
    if (work_groups > std::numeric_limits<int64_t>::max() / dim_partitions) {
      work_groups = std::numeric_limits<int64_t>::max();
      continue;
    }
    work_groups *= dim_partitions;
  }
  return work_groups;
}

int64_t GetMaxSubByteElementsPerByte(const Shape& shape) {
  int64_t max_elements_per_byte = 1;
  ShapeUtil::ForEachSubshape(
      shape, [&](const Shape& subshape, const ShapeIndex& /*index*/) {
        if (subshape.IsArray() &&
            primitive_util::IsSubByteNonPredType(subshape.element_type())) {
          const int64_t bit_width =
              primitive_util::BitWidth(subshape.element_type());
          CHECK(absl::has_single_bit(static_cast<uint64_t>(bit_width)))
              << "Expected power-of-2 sub-byte bit width, got " << bit_width;
          max_elements_per_byte =
              std::max<int64_t>(max_elements_per_byte, 8 / bit_width);
        }
      });
  return max_elements_per_byte;
}

CpuWorkPartitioner CpuWorkPartitioner::ForLoopShape(
    const Shape& indexing_shape, const Shape& output_shape,
    SubByteWorkGroupPolicy sub_byte_policy) {
  CpuWorkPartitioner partitioner;
  partitioner.indexing_shape_ = &indexing_shape;
  if (!indexing_shape.IsArray() || indexing_shape.is_unbounded_dynamic() ||
      indexing_shape.dimensions().empty()) {
    return partitioner;
  }
  const int64_t total_elements = ShapeUtil::ElementsIn(indexing_shape);
  if (total_elements <= 1) {
    return partitioner;
  }
  const int64_t sub_byte_alignment = GetMaxSubByteElementsPerByte(output_shape);
  if (sub_byte_policy == SubByteWorkGroupPolicy::kForceSingleWorkGroup &&
      sub_byte_alignment > 1) {
    return partitioner;
  }
  partitioner.kind_ = Kind::kFoldedPhysicalDims;
  partitioner.max_work_groups_ = total_elements;
  partitioner.sub_byte_alignment_ = sub_byte_alignment;
  return partitioner;
}

CpuWorkPartitioner CpuWorkPartitioner::ForFastConcatenate(
    const HloInstruction& concatenate) {
  CpuWorkPartitioner partitioner;
  partitioner.indexing_shape_ = &concatenate.shape();
  if (ShapeUtil::IsZeroElementArray(concatenate.shape())) {
    return partitioner;
  }
  std::optional<int64_t> outer_dim =
      GetFastCpuConcatenateOuterDimSize(concatenate);
  if (!outer_dim.has_value() || *outer_dim <= 1) {
    return partitioner;
  }
  partitioner.kind_ = Kind::kFastConcatenate;
  partitioner.max_work_groups_ = *outer_dim;
  return partitioner;
}

CpuWorkPartitioner CpuWorkPartitioner::ForInstruction(
    const HloInstruction& instruction) {
  if (instruction.opcode() == HloOpcode::kFusion &&
      (instruction.fusion_kind() == HloFusionInstruction::FusionKind::kLoop ||
       instruction.fusion_kind() ==
           HloFusionInstruction::FusionKind::kOutput)) {
    const auto& fusion = *Cast<HloFusionInstruction>(&instruction);
    HloFusionSpec fusion_spec = GetCpuLoopFusionSpec(fusion);
    if (fusion_spec.fusion_hero(0).opcode() == HloOpcode::kConcatenate) {
      if (CanEmitFastCpuConcatenateCopy(fusion_spec)) {
        return ForFastConcatenate(fusion_spec.fusion_root(0).instruction());
      }
      return ForLoopShape(GetConcatenateIndexingShape(fusion_spec),
                          fusion.shape(),
                          SubByteWorkGroupPolicy::kForceSingleWorkGroup);
    }
    if (absl::StatusOr<bool> is_dus =
            CanEmitCpuDynamicUpdateSliceFusion(fusion_spec);
        is_dus.ok() && *is_dus) {
      return ForLoopShape(GetDynamicUpdateSliceIndexingShape(fusion_spec),
                          fusion.shape(),
                          SubByteWorkGroupPolicy::kForceSingleWorkGroup);
    }
    return ForLoopShape(GetLoopFusionIndexingShape(fusion_spec), fusion.shape(),
                        SubByteWorkGroupPolicy::kAlignTileToByte);
  }

  if (instruction.opcode() == HloOpcode::kConcatenate) {
    // When wrapped into a single op `kLoop` fusion by `FusionWrapper`, every
    // operand becomes a `kParameter`, so fast copy eligibility checks only
    // byte addressability and matching layouts.
    const Shape& output_shape = instruction.shape();
    const int bit_width =
        primitive_util::StorageBitWidth(output_shape.element_type());
    const bool can_fast_copy =
        bit_width >= 8 && bit_width % 8 == 0 &&
        absl::c_all_of(instruction.operands(), [&](const HloInstruction* op) {
          return LayoutUtil::Equal(op->shape().layout(), output_shape.layout());
        });
    if (can_fast_copy) {
      return ForFastConcatenate(instruction);
    }
    std::unique_ptr<HloFusionAdaptor> adaptor =
        HloFusionAdaptor::ForInstruction(&instruction);
    absl::InlinedVector<HloInstructionAdaptor, 2> roots = adaptor->GetRoots();
    absl::InlinedVector<HloInstructionAdaptor, 2> heroes = roots;
    HloFusionSpec fusion_spec(std::move(adaptor), std::move(roots),
                              std::move(heroes));
    return ForLoopShape(GetConcatenateIndexingShape(fusion_spec), output_shape,
                        SubByteWorkGroupPolicy::kForceSingleWorkGroup);
  }

  const Shape* indexing_shape = &instruction.shape();
  for (int level = 0; level < 2 && indexing_shape->IsTuple() &&
                      !indexing_shape->tuple_shapes().empty();
       ++level) {
    indexing_shape = &indexing_shape->tuple_shapes(0);
  }
  return ForLoopShape(*indexing_shape, instruction.shape(),
                      SubByteWorkGroupPolicy::kAlignTileToByte);
}

CpuWorkPartition CpuWorkPartitioner::Partition(
    int64_t requested_work_groups) const {
  if (requested_work_groups <= 1 || kind_ == Kind::kSingleWorkGroup) {
    return CpuWorkPartition{};
  }
  const int64_t clamped_work_groups =
      std::min(requested_work_groups, max_work_groups_);
  if (kind_ == Kind::kFastConcatenate) {
    const int64_t split_tile =
        CeilOfRatio(max_work_groups_, clamped_work_groups);
    return CpuWorkPartition{clamped_work_groups, max_work_groups_, split_tile,
                            /*has_in_bounds_guard=*/false};
  }
  return FoldPhysicalWorkPartition(*indexing_shape_, sub_byte_alignment_,
                                   clamped_work_groups,
                                   /*out_tile_size=*/nullptr);
}

WorkDimensions GetCpuWorkDimensions(const Shape& indexing_shape,
                                    const Shape& output_shape,
                                    int64_t requested_work_groups,
                                    SubByteWorkGroupPolicy sub_byte_policy) {
  if (!indexing_shape.IsArray() || indexing_shape.dimensions().empty()) {
    return WorkDimensions{};
  }
  const int64_t total_elements = ShapeUtil::ElementsIn(indexing_shape);
  if (total_elements == 0) {
    return WorkDimensions{};
  }

  const int64_t sub_byte_alignment = GetMaxSubByteElementsPerByte(output_shape);
  const bool can_parallelize =
      sub_byte_policy == SubByteWorkGroupPolicy::kAlignTileToByte ||
      sub_byte_alignment <= 1;
  const int64_t clamped_work_groups =
      can_parallelize ? std::max<int64_t>(
                            1, std::min(requested_work_groups, total_elements))
                      : 1;

  WorkTileSize work_tile_size;
  const CpuWorkPartition partition = FoldPhysicalWorkPartition(
      indexing_shape, sub_byte_alignment, clamped_work_groups, &work_tile_size);
  return WorkDimensions{
      NumWorkClusters{},
      NumWorkGroups{static_cast<uint64_t>(partition.num_work_groups)},
      NumWorkItems{}, std::move(work_tile_size)};
}

WorkDimensions GetCpuLoopWorkDimensions(const HloFusionInstruction& fusion,
                                        const HloFusionSpec& fusion_spec) {
  return GetCpuWorkDimensions(GetLoopFusionIndexingShape(fusion_spec),
                              fusion.shape(),
                              GetCpuFusionWorkGroupCount(fusion));
}

WorkDimensions GetCpuConcatenateWorkDimensions(
    const HloFusionInstruction& fusion, const HloFusionSpec& fusion_spec) {
  if (CanEmitFastCpuConcatenateCopy(fusion_spec)) {
    const HloInstruction& concat = fusion_spec.fusion_root(0).instruction();
    if (ShapeUtil::IsZeroElementArray(concat.shape())) {
      return WorkDimensions{};
    }
    std::optional<int64_t> outer_dim_size =
        GetFastCpuConcatenateOuterDimSize(concat);
    if (!outer_dim_size.has_value()) {
      return WorkDimensions{};
    }
    const uint64_t num_groups = static_cast<uint64_t>(std::max<int64_t>(
        1, std::min(GetCpuFusionWorkGroupCount(fusion), *outer_dim_size)));
    return WorkDimensions{NumWorkClusters{}, NumWorkGroups{num_groups},
                          NumWorkItems{}, WorkTileSize{}};
  }
  return GetCpuWorkDimensions(GetConcatenateIndexingShape(fusion_spec),
                              fusion.shape(),
                              GetCpuFusionWorkGroupCount(fusion),
                              SubByteWorkGroupPolicy::kForceSingleWorkGroup);
}

WorkDimensions GetCpuDynamicUpdateSliceWorkDimensions(
    const HloFusionInstruction& fusion, const HloFusionSpec& fusion_spec) {
  return GetCpuWorkDimensions(GetDynamicUpdateSliceIndexingShape(fusion_spec),
                              fusion.shape(),
                              GetCpuFusionWorkGroupCount(fusion),
                              SubByteWorkGroupPolicy::kForceSingleWorkGroup);
}

}  // namespace xla::cpu
