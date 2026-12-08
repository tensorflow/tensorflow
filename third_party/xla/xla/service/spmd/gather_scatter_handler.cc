/* Copyright 2020 The OpenXLA Authors.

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

#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/comparison_util.h"
#include "xla/core/collectives/reduction_kind.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/ir/mesh_and_axis.h"
#include "xla/hlo/ir/named_sharding.h"
#include "xla/hlo/utils/hlo_sharding_util.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/service/collective_ops_utils.h"
#include "xla/service/spmd/shardy/constants.h"
#include "xla/service/spmd/spmd_partitioner.h"
#include "xla/service/spmd/spmd_partitioner_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace spmd {
namespace {
using hlo_sharding_util::GroupedSharding;

// Generates per-group partitioned hlo based on given grouped sharding.
PartitionedHlo PerGroupPartitionedHlo(
    PartitionedHlo& phlo, const GroupedSharding& grouped_sharding,
    SpmdBuilder* b, absl::InlinedVector<std::function<void()>, 3>& clean_ups,
    std::optional<Literal> pad_value = std::nullopt) {
  // Make sure the shardings are in consistent state.
  phlo = phlo.Reshard(UngroupSharding(grouped_sharding), std::move(pad_value));
  auto per_group_partitioner_state = CreatePerGroupPartitioningState(
      phlo.state(), grouped_sharding.device_groups, b);
  // Create per-group partitioned hlo, and restore to old sharding of the
  // underlying hlo after done using the per-group partitioned hlo, since it
  // might be used elsewhere.
  const HloSharding old_sharding = phlo.hlo()->sharding();
  HloInstruction* hlo = phlo.hlo();
  phlo.hlo()->set_sharding(grouped_sharding.sharding);
  clean_ups.push_back(
      [old_sharding, hlo]() { hlo->set_sharding(old_sharding); });
  return PartitionedHlo(
      phlo.hlo(), GetPerGroupBaseShape(grouped_sharding, phlo.base_shape()),
      per_group_partitioner_state);
}

// Helper to get multiple per-group partitioned hlos.
std::vector<PartitionedHlo> PerGroupPartitionedHlos(
    std::vector<PartitionedHlo>& phlos, const GroupedSharding& grouped_sharding,
    SpmdBuilder* b, absl::InlinedVector<std::function<void()>, 3>& clean_ups) {
  // Cache per-group partitioned hlos to avoid group-partitioning it more than
  // once.
  absl::flat_hash_map<HloInstruction*, PartitionedHlo> cached_per_group_hlos;
  std::vector<HloInstruction*> hlos;
  absl::c_transform(phlos, std::back_inserter(hlos),
                    [&](PartitionedHlo phlo) { return phlo.hlo(); });

  std::vector<PartitionedHlo> per_group_phlos;
  for (int i = 0; i != hlos.size(); ++i) {
    if (!cached_per_group_hlos.contains(hlos[i])) {
      cached_per_group_hlos.emplace(std::make_pair(
          hlos[i],
          PerGroupPartitionedHlo(phlos[i], grouped_sharding, b, clean_ups)));
    }
    per_group_phlos.push_back(cached_per_group_hlos.at(hlos[i]));
  }
  return per_group_phlos;
}

// Returns whether partitioning in the scatter operand only happens in
// dimensions with scatter slice size 1. Note that `inserted_window_dims` may
// contain trivial slice dimensions that are not in
// `scatter_dims_to_operand_dims`.
std::optional<std::vector<int64_t>>
GatherScatterOperandPartitionedOnTrivialSliceDims(
    const PartitionedHlo& operand, absl::Span<const int64_t> index_map,
    absl::Span<const int64_t> slice_size) {
  if (operand.sharding().IsReplicatedOrSingleDevice()) {
    return std::nullopt;
  }
  std::vector<int64_t> slice_dims;
  int64_t trivial_slice_dims_partitions = 1;
  for (int64_t dim : index_map) {
    if (slice_size[dim] == 1) {
      trivial_slice_dims_partitions *= operand.sharding().dimension(dim);
      slice_dims.push_back(dim);
    }
  }
  if (trivial_slice_dims_partitions != 1) {
    return slice_dims;
  }
  return std::nullopt;
}

// Returns operand dimensions with slice size 1 outside `operand_batching_dims`
// (including dimensions absent from `start_index_map`) when any is partitioned.
std::optional<std::vector<int64_t>> GatherOperandPartitionedOnTrivialSliceDims(
    const PartitionedHlo& operand, const HloGatherInstruction* gather,
    absl::Span<const int64_t> slice_sizes) {
  if (operand.sharding().IsReplicatedOrSingleDevice()) {
    return std::nullopt;
  }
  const GatherDimensionNumbers& dnums = gather->gather_dimension_numbers();
  std::vector<int64_t> slice_dims;
  int64_t trivial_slice_dims_partitions = 1;
  for (int64_t dim = 0; dim < operand.num_dimensions(); ++dim) {
    if (slice_sizes[dim] == 1 && operand.base_shape().dimensions(dim) != 1 &&
        !absl::c_linear_search(dnums.operand_batching_dims(), dim)) {
      trivial_slice_dims_partitions *= operand.sharding().dimension(dim);
      slice_dims.push_back(dim);
    }
  }
  if (trivial_slice_dims_partitions != 1) {
    return slice_dims;
  }
  return std::nullopt;
}

// Priority for operand dimensions in gather from lowest to highest, in case of
// needing to replicate a dimension, start from the lowest first.
std::vector<int64_t> GatherOperandDimsByPriority(
    const PartitionedHlo& operand, const HloGatherInstruction* gather,
    absl::Span<const int64_t> slice_sizes) {
  std::vector<int64_t> priority_dims_for_operand;
  if (const std::optional<std::vector<int64_t>> trivial_slice_dims =
          GatherOperandPartitionedOnTrivialSliceDims(operand, gather,
                                                     slice_sizes)) {
    absl::c_copy(trivial_slice_dims.value(),
                 std::back_inserter(priority_dims_for_operand));
  }
  const auto operand_passthrough_dims =
      hlo_sharding_util::GetGatherOperandPassthroughDims(*gather, slice_sizes);
  absl::c_copy(operand_passthrough_dims.operand_dims,
               std::back_inserter(priority_dims_for_operand));
  return priority_dims_for_operand;
}

// Priority for index dimensions in gather from lowest to highest, in case of
// needing to replicate a dimension, start from the lowest first. Priority from
// lowest to highest is:
// 1. index_vector_dim
// 2. index_passthrough_dims
// 3. start_indices_batching_dims
std::vector<int64_t> GatherIndexDimsByPriority(
    const HloGatherInstruction* gather) {
  int64_t indices_rank = gather->operand(1)->shape().dimensions().size();
  const GatherDimensionNumbers& dnums = gather->gather_dimension_numbers();

  std::vector<int64_t> priority_dims_for_indices;
  if (dnums.index_vector_dim() < indices_rank) {
    priority_dims_for_indices.push_back(dnums.index_vector_dim());
  }

  for (int64_t i = 0; i < indices_rank; ++i) {
    if (i != dnums.index_vector_dim() &&
        !absl::c_linear_search(dnums.start_indices_batching_dims(), i)) {
      priority_dims_for_indices.push_back(i);
    }
  }

  absl::c_copy(dnums.start_indices_batching_dims(),
               std::back_inserter(priority_dims_for_indices));
  return priority_dims_for_indices;
}

// Priority for output dimensions in gather from lowest to highest, in case of
// needing to replicate a dimension, start from the lowest first.
std::vector<int64_t> GatherOutputDimsByPriority(
    const Shape& output_shape, const PartitionedHlo& operand,
    const HloGatherInstruction* gather, absl::Span<const int64_t> slice_sizes) {
  // Try preserve operand passthrough dims as typically operand is larger in
  // size than indices, and preserving operand pass-through dims avoid more
  // costly reshard in operand passthrough case.
  // TODO(b/303295109): Use better cost-model based decision to determine the
  // priority ordering for scatter update.
  std::vector<int64_t> priority_dims_for_output;
  auto operand_passthrough_output_dims =
      hlo_sharding_util::GetGatherOperandPassthroughDims(*gather, slice_sizes)
          .output_dims;
  for (int i = 0; i != output_shape.dimensions().size(); ++i) {
    if (!absl::c_linear_search(operand_passthrough_output_dims, i)) {
      priority_dims_for_output.push_back(i);
    }
  }
  absl::c_copy(operand_passthrough_output_dims,
               std::back_inserter(priority_dims_for_output));
  return priority_dims_for_output;
}

template <typename T>
HloInstruction* CreateMaxIndicesConstant(
    const Shape& operand_base_shape, absl::Span<const int64_t> start_index_map,
    SpmdBuilder* b) {
  std::vector<T> max_indices_values;
  max_indices_values.reserve(start_index_map.size());
  for (int64_t operand_dim : start_index_map) {
    max_indices_values.push_back(
        static_cast<T>(operand_base_shape.dimensions(operand_dim) - 1));
  }
  return b->AddInstruction(HloInstruction::CreateConstant(
      LiteralUtil::CreateR1<T>(max_indices_values)));
}

int64_t MaxIndexValue(PrimitiveType type) {
  switch (type) {
    case S8:
      return std::numeric_limits<int8_t>::max();
    case U8:
      return std::numeric_limits<uint8_t>::max();
    case S16:
      return std::numeric_limits<int16_t>::max();
    case U16:
      return std::numeric_limits<uint16_t>::max();
    case S32:
      return std::numeric_limits<int32_t>::max();
    case U32:
      return std::numeric_limits<uint32_t>::max();
    case S64:
    case U64:
      return std::numeric_limits<int64_t>::max();
    default:
      return 0;
  }
}

PartitionedHlo WidenIndicesToS64(const PartitionedHlo& indices,
                                 SpmdBuilder* b) {
  if (indices.base_shape().element_type() == S64) {
    return indices;
  }
  HloInstruction* s64_indices = b->AddInstruction(HloInstruction::CreateConvert(
      ShapeUtil::ChangeElementType(indices.hlo()->shape(), S64),
      indices.hlo()));
  s64_indices->set_sharding(indices.sharding());
  return PartitionedHlo(s64_indices,
                        ShapeUtil::ChangeElementType(indices.base_shape(), S64),
                        indices.state());
}

bool IndicesNeedWidenToS64(PrimitiveType indices_type,
                           const Shape& operand_base_shape,
                           const HloSharding& operand_sharding,
                           absl::Span<const int64_t> dims) {
  if (indices_type == S64 || indices_type == U64) {
    return false;
  }
  int64_t max_val = MaxIndexValue(indices_type);
  Shape padded_shape =
      GetPaddedShapeForUnevenPartitioning(operand_base_shape, operand_sharding);
  if (dims.empty()) {
    for (int64_t i = 0; i < operand_base_shape.dimensions().size(); ++i) {
      if (operand_base_shape.dimensions(i) > max_val ||
          padded_shape.dimensions(i) > max_val) {
        return true;
      }
    }
    return false;
  }
  return absl::c_any_of(dims, [&](int64_t dim) {
    return operand_base_shape.dimensions(dim) > max_val ||
           padded_shape.dimensions(dim) > max_val;
  });
}

// Widens scatter indices to S64 when widen_if_needed is true and required by
// the operand shape or sharding, then reshards to target_sharding while
// padding uneven slots with -1 so padded indices remain out of bounds.
PartitionedHlo ReshardScatterIndices(PartitionedHlo indices,
                                     const Shape& operand_base_shape,
                                     const HloSharding& operand_sharding,
                                     absl::Span<const int64_t> dims_to_check,
                                     const HloSharding& target_sharding,
                                     SpmdBuilder* b,
                                     bool widen_if_needed = true) {
  if (widen_if_needed &&
      IndicesNeedWidenToS64(indices.base_shape().element_type(),
                            operand_base_shape, operand_sharding,
                            dims_to_check)) {
    indices = WidenIndicesToS64(indices, b);
  }
  return indices.Reshard(target_sharding,
                         /*pad_value=*/LiteralUtil::CreateR0(
                             indices.base_shape().element_type(), -1));
}

PartitionedHlo ClampGatherIndices(const PartitionedHlo& indices,
                                  const PartitionedHlo& operand,
                                  absl::Span<const int64_t> start_index_map,
                                  int64_t index_vector_dim, SpmdBuilder* b) {
  if (start_index_map.empty()) {
    return indices;
  }
  PartitionedHlo current_indices = indices;
  if (IndicesNeedWidenToS64(indices.base_shape().element_type(),
                            operand.base_shape(), operand.sharding(),
                            start_index_map)) {
    current_indices = WidenIndicesToS64(indices, b);
  }
  const PrimitiveType indices_type =
      current_indices.hlo()->shape().element_type();
  const Shape& operand_base_shape = operand.base_shape();

  HloInstruction* max_indices;
  if (index_vector_dim < current_indices.num_dimensions()) {
    switch (indices_type) {
      case S8:
        max_indices = CreateMaxIndicesConstant<int8_t>(operand_base_shape,
                                                       start_index_map, b);
        break;
      case U8:
        max_indices = CreateMaxIndicesConstant<uint8_t>(operand_base_shape,
                                                        start_index_map, b);
        break;
      case S16:
        max_indices = CreateMaxIndicesConstant<int16_t>(operand_base_shape,
                                                        start_index_map, b);
        break;
      case U16:
        max_indices = CreateMaxIndicesConstant<uint16_t>(operand_base_shape,
                                                         start_index_map, b);
        break;
      case S32:
        max_indices = CreateMaxIndicesConstant<int32_t>(operand_base_shape,
                                                        start_index_map, b);
        break;
      case U32:
        max_indices = CreateMaxIndicesConstant<uint32_t>(operand_base_shape,
                                                         start_index_map, b);
        break;
      case S64:
        max_indices = CreateMaxIndicesConstant<int64_t>(operand_base_shape,
                                                        start_index_map, b);
        break;
      case U64:
        max_indices = CreateMaxIndicesConstant<uint64_t>(operand_base_shape,
                                                         start_index_map, b);
        break;
      default:
        LOG(FATAL) << "Unsupported indices type: "
                   << PrimitiveType_Name(indices_type);
    }
    max_indices = b->AddInstruction(HloInstruction::CreateBroadcast(
        current_indices.hlo()->shape(), max_indices, {index_vector_dim}));
  } else {
    CHECK_EQ(start_index_map.size(), 1);
    max_indices = CreateR0WithType<int64_t>(
        indices_type, operand_base_shape.dimensions(start_index_map[0]) - 1, b);
    max_indices = b->AddInstruction(HloInstruction::CreateBroadcast(
        current_indices.hlo()->shape(), max_indices, {}));
  }

  HloInstruction* constant_zero = CreateR0WithType<int64_t>(indices_type, 0, b);
  HloInstruction* min_indices =
      b->AddInstruction(HloInstruction::CreateBroadcast(
          current_indices.hlo()->shape(), constant_zero, {}));

  HloInstruction* clamped_indices =
      b->AddInstruction(HloInstruction::CreateTernary(
          current_indices.hlo()->shape(), HloOpcode::kClamp, min_indices,
          current_indices.hlo(), max_indices));
  clamped_indices->set_sharding(current_indices.sharding());
  return PartitionedHlo(clamped_indices, current_indices.base_shape(),
                        current_indices.state());
}

// Returns the min and max for the indices in a scatter/gather which has the
// operand partitioned on trivial slice dimensions (slice size 1).
std::pair<HloInstruction*, HloInstruction*>
IndexBoundsForGatherScatterOperandPartitionedOnTrivialSliceDims(
    const PartitionedHlo& operand, const PartitionedHlo& indices,
    HloInstruction* partition_id, absl::Span<const int64_t> index_map,
    absl::Span<const int64_t> trivial_slice_dims, int64_t index_vector_dim,
    SpmdBuilder* b) {
  if (index_map.empty()) {
    HloInstruction* empty = CreateZero(indices.hlo()->shape(), b);
    return {empty, empty};
  }
  const PrimitiveType indices_type = indices.hlo()->shape().element_type();
  auto operand_offsets = MakePartitionOffsets(
      operand.base_shape(), operand.sharding(), partition_id, b, indices_type);
  // Find the per-dimension index bounds.
  std::vector<HloInstruction*> min_indices;
  std::vector<HloInstruction*> max_indices;
  for (const int64_t dim : index_map) {
    int64_t partitions = operand.sharding().dimension(dim);
    if (partitions == 1 || !absl::c_linear_search(trivial_slice_dims, dim)) {
      min_indices.push_back(CreateR0WithType<int64_t>(indices_type, 0, b));
      max_indices.push_back(CreateR0WithType<int64_t>(
          indices_type, operand.base_shape().dimensions(dim), b));
      continue;
    }
    auto offset = operand_offsets[dim];
    min_indices.push_back(offset);
    auto partition_size_minus_1 = CreateR0WithType<int64_t>(
        indices_type, operand.hlo()->shape().dimensions(dim) - 1, b);
    max_indices.push_back(b->AddInstruction(HloInstruction::CreateBinary(
        offset->shape(), HloOpcode::kAdd, offset, partition_size_minus_1)));
  }
  // Broadcast the index bounds to the same shape as the indices.
  HloInstruction* broadcast_min;
  HloInstruction* broadcast_max;
  if (index_vector_dim < indices.num_dimensions()) {
    // The index vector is an R1, we need to reshape individual bounds to
    // [1], and concat them if there are more than one.
    for (int64_t i = 0; i < min_indices.size(); ++i) {
      min_indices[i] = b->AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(indices_type, {1}), min_indices[i]));
      max_indices[i] = b->AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(indices_type, {1}), max_indices[i]));
    }
    int64_t slice_dims = max_indices.size();
    if (slice_dims > 1) {
      min_indices[0] = b->AddInstruction(HloInstruction::CreateConcatenate(
          ShapeUtil::MakeShape(indices_type, {slice_dims}), min_indices, 0));
      max_indices[0] = b->AddInstruction(HloInstruction::CreateConcatenate(
          min_indices[0]->shape(), max_indices, 0));
    }
    broadcast_min = b->AddInstruction(HloInstruction::CreateBroadcast(
        indices.hlo()->shape(), min_indices[0], {index_vector_dim}));
    broadcast_max = b->AddInstruction(HloInstruction::CreateBroadcast(
        indices.hlo()->shape(), max_indices[0], {index_vector_dim}));
  } else {
    CHECK_EQ(max_indices.size(), 1);
    broadcast_min = b->AddInstruction(HloInstruction::CreateBroadcast(
        indices.hlo()->shape(), min_indices[0], {}));
    broadcast_max = b->AddInstruction(HloInstruction::CreateBroadcast(
        indices.hlo()->shape(), max_indices[0], {}));
  }
  return {broadcast_min, broadcast_max};
}

// Creates an all false gather mask matching the batch dimensions of
// `pgather_shape` when `start_index_map` is empty.
HloInstruction* CreateFalseGatherFilter(const Shape& pgather_shape,
                                        absl::Span<const int64_t> offset_dims,
                                        SpmdBuilder* b) {
  std::vector<int64_t> filter_dims;
  std::vector<bool> filter_dyn_dims;
  for (int64_t i = 0; i < pgather_shape.dimensions().size(); ++i) {
    if (!absl::c_linear_search(offset_dims, i)) {
      filter_dims.push_back(pgather_shape.dimensions(i));
      filter_dyn_dims.push_back(pgather_shape.is_dynamic_dimension(i));
    }
  }
  return CreateZero(ShapeUtil::MakeShape(PRED, filter_dims, filter_dyn_dims),
                    b);
}

// Masks out shards whose partition offset along any unindexed trivial slice
// dimension is nonzero, since unindexed dimensions have an implicit global
// start index of 0.
HloInstruction* MaskUnindexedTrivialSliceDims(
    const Shape& operand_base_shape, const HloSharding& operand_sharding,
    HloInstruction* filter, HloInstruction* partition_id,
    absl::Span<const int64_t> start_index_map,
    absl::Span<const int64_t> trivial_slice_dims, SpmdBuilder* b) {
  std::vector<int64_t> unindexed_dims;
  for (int64_t dim : trivial_slice_dims) {
    if (operand_sharding.dimension(dim) > 1 &&
        !absl::c_linear_search(start_index_map, dim)) {
      unindexed_dims.push_back(dim);
    }
  }
  if (unindexed_dims.empty()) {
    return filter;
  }
  std::vector<HloInstruction*> operand_offsets = MakePartitionOffsets(
      operand_base_shape, operand_sharding, partition_id, b, unindexed_dims);
  HloInstruction* zero =
      CreateZero(operand_offsets[unindexed_dims[0]]->shape(), b);
  HloInstruction* unindexed_oob = nullptr;
  for (int64_t dim : unindexed_dims) {
    HloInstruction* ne_zero = b->AddInstruction(HloInstruction::CreateCompare(
        ShapeUtil::MakeScalarShape(PRED), operand_offsets[dim], zero,
        ComparisonDirection::kNe));
    unindexed_oob = unindexed_oob == nullptr
                        ? ne_zero
                        : b->AddInstruction(HloInstruction::CreateBinary(
                              ShapeUtil::MakeScalarShape(PRED), HloOpcode::kOr,
                              unindexed_oob, ne_zero));
  }
  HloInstruction* broadcast_oob = b->AddInstruction(
      HloInstruction::CreateBroadcast(filter->shape(), unindexed_oob, {}));
  return b->AddInstruction(HloInstruction::CreateBinary(
      filter->shape(), HloOpcode::kOr, filter, broadcast_oob));
}

// Function that tries to perform recursive partitioning of Gather.
absl::StatusOr<HloInstruction*> PartitionGather(
    const HloGatherInstruction* gather, PartitionedHlo operand,
    PartitionedHlo indices, const Shape& output_shape,
    const HloSharding& output_sharding, absl::Span<const int64_t> batch_dims,
    absl::Span<const int64_t> slice_sizes, SpmdPartitioningVisitor* visitor,
    bool allow_recursive = true);

// Perform partitioning of Gather when the indices are partitioned on the
// non-index vector dimension.
absl::StatusOr<HloInstruction*> PartitionGatherIndexPassthroughDimensions(
    const HloGatherInstruction* gather, PartitionedHlo operand,
    PartitionedHlo indices, const Shape& output_shape,
    const HloSharding& output_sharding, absl::Span<const int64_t> batch_dims,
    absl::Span<const int64_t> slice_sizes, SpmdPartitioningVisitor* visitor,
    bool allow_recursive) {
  if (indices.sharding().IsReplicatedOrSingleDevice()) {
    return nullptr;
  }

  // Perform clean up actions upon exiting function scope.
  absl::InlinedVector<std::function<void()>, 3> clean_ups;
  absl::Cleanup cleaner = [&clean_ups] {
    for (auto& clean_up : clean_ups) {
      clean_up();
    }
  };

  SpmdBuilder* b = visitor->builder();

  const hlo_sharding_util::GatherScatterDims index_passthrough_dims =
      hlo_sharding_util::GetGatherScatterIndexPassThroughDims(
          *gather, visitor->call_graph());

  // Improve indices sharding from the output sharding.
  HloSharding indices_sharding = indices.sharding();
  if (hlo_sharding_util::MergeShardingIfCompatible(
          hlo_sharding_util::PropagateShardingAlongDimsAndReplicateOthers(
              output_sharding, index_passthrough_dims.output_dims,
              index_passthrough_dims.indices_dims, indices.num_dimensions()),
          &indices_sharding)) {
    indices = indices.Reshard(indices_sharding);
  }

  // Compute output sharding.
  HloSharding passthrough_sharding =
      hlo_sharding_util::PropagateShardingAlongDimsAndReplicateOthers(
          indices.sharding(), index_passthrough_dims.indices_dims,
          index_passthrough_dims.output_dims,
          gather->shape().dimensions().size());
  if (passthrough_sharding.IsReplicatedOrSingleDevice()) {
    return nullptr;
  }
  hlo_sharding_util::MergeShardingIfCompatible(
      hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(
          output_sharding, index_passthrough_dims.output_dims),
      &passthrough_sharding);
  // Group shardings on index pass-through dimensions.
  const GroupedSharding output_grouped = hlo_sharding_util::GroupShardingOnDims(
      passthrough_sharding, index_passthrough_dims.output_dims);
  const GroupedSharding indices_grouped = AlignGroupsWith(
      hlo_sharding_util::GroupShardingOnDims(
          indices.sharding(), index_passthrough_dims.indices_dims),
      output_grouped);
  // See if we can group partially replicated dimensions from the operand
  // otherwise replicate it.
  const int64_t num_groups =
      indices.sharding().NumTiles(index_passthrough_dims.indices_dims);
  const int64_t num_tiles = indices.sharding().TotalNumTiles();
  const GroupedSharding operand_grouped = AlignGroupsWith(
      hlo_sharding_util::GroupShardingOnReplicatedDim(
          operand.sharding(), num_groups, num_tiles, operand.num_dimensions(),
          GatherOperandDimsByPriority(operand, gather, slice_sizes)),
      output_grouped);
  PartitionedHlo per_group_operand =
      PerGroupPartitionedHlo(operand, operand_grouped, b, clean_ups);
  PartitionedHlo per_group_indices =
      PerGroupPartitionedHlo(indices, indices_grouped, b, clean_ups);
  const Shape pshape = GetPerGroupBaseShape(output_grouped, output_shape);
  ABSL_ASSIGN_OR_RETURN(HloInstruction * pgather,
                   PartitionGather(gather, per_group_operand, per_group_indices,
                                   pshape, output_grouped.sharding, batch_dims,
                                   slice_sizes, visitor, allow_recursive));
  pgather->set_sharding(passthrough_sharding);
  if (allow_recursive) {
    VLOG(5) << "[Gather partitioning]: Partitioned as index only";
  }
  return PartitionedHlo(pgather, gather->shape(), operand.state())
      .Reshard(output_sharding)
      .hlo();
}

// Perform partitioning of Gather when the operand is split in a offset
// dimension that is passed through (slice size is the same size of the operand
// dimension).
absl::StatusOr<HloInstruction*> PartitionGatherOperandPassthroughDimensions(
    const HloGatherInstruction* gather, PartitionedHlo operand,
    PartitionedHlo indices, const Shape& output_shape,
    const HloSharding& output_sharding, absl::Span<const int64_t> batch_dims,
    absl::Span<const int64_t> slice_sizes, SpmdPartitioningVisitor* visitor,
    bool allow_recursive) {
  if (operand.sharding().IsReplicatedOrSingleDevice()) {
    return nullptr;
  }
  // Perform clean up actions upon exiting function scope.
  absl::InlinedVector<std::function<void()>, 3> clean_ups;
  absl::Cleanup cleaner = [&clean_ups] {
    for (auto& clean_up : clean_ups) {
      clean_up();
    }
  };

  SpmdBuilder* b = visitor->builder();
  if (auto maybe_passthrough = hlo_sharding_util::
          GatherOutputShardingFromOperandOperandPassthroughDimensions(
              operand.base_shape(), operand.sharding(), *gather, slice_sizes)) {
    const auto operand_grouping_dims =
        hlo_sharding_util::GetGatherOperandPassthroughDims(*gather, slice_sizes)
            .operand_dims;
    const int64_t num_groups =
        operand.sharding().NumTiles(operand_grouping_dims);
    const int64_t num_tiles = operand.sharding().TotalNumTiles();
    absl::InlinedVector<int64_t, 4> output_grouping_dims;
    for (int64_t i = 0; i < maybe_passthrough->TiledDataRank(); ++i) {
      if (maybe_passthrough->dimension(i) != 1) {
        output_grouping_dims.push_back(i);
      }
    }
    std::vector<int64_t> pslice_sizes(slice_sizes.begin(), slice_sizes.end());
    for (int64_t i = 0; i < pslice_sizes.size(); ++i) {
      if (absl::c_linear_search(operand_grouping_dims, i)) {
        pslice_sizes[i] = operand.hlo()->shape().dimensions(i);
      }
    }
    // Merge non-grouping dimension shardings from output_sharding into the
    // suggested passthrough sharding.
    hlo_sharding_util::MergeShardingIfCompatible(
        hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(
            output_sharding, output_grouping_dims),
        &*maybe_passthrough);
    // Group shardings on operand pass-through dimensions.
    const GroupedSharding output_grouped =
        hlo_sharding_util::GroupShardingOnDims(*maybe_passthrough,
                                               output_grouping_dims);
    const GroupedSharding operand_grouped =
        AlignGroupsWith(hlo_sharding_util::GroupShardingOnDims(
                            operand.sharding(), operand_grouping_dims),
                        output_grouped);
    // See if we can group partially replicated dimensions from the indices
    // otherwise replicate it.
    const GroupedSharding indices_grouped = AlignGroupsWith(
        hlo_sharding_util::GroupShardingOnReplicatedDim(
            indices.sharding(), num_groups, num_tiles, indices.num_dimensions(),
            GatherIndexDimsByPriority(gather)),
        output_grouped);
    PartitionedHlo per_group_operand =
        PerGroupPartitionedHlo(operand, operand_grouped, b, clean_ups);
    PartitionedHlo per_group_indices =
        PerGroupPartitionedHlo(indices, indices_grouped, b, clean_ups);
    const Shape pshape = GetPerGroupBaseShape(output_grouped, output_shape);
    ABSL_ASSIGN_OR_RETURN(
        HloInstruction * pgather,
        PartitionGather(gather, per_group_operand, per_group_indices, pshape,
                        output_grouped.sharding, batch_dims, pslice_sizes,
                        visitor, allow_recursive));
    pgather->set_sharding(*maybe_passthrough);
    if (allow_recursive) {
      VLOG(5) << "[Gather partitioning]: Partitioned as operand passthrough "
                 "offset_dim";
    }
    return PartitionedHlo(pgather, output_shape, operand.state())
        .Reshard(output_sharding)
        .hlo();
  }
  return nullptr;
}

// Partition a Gather when its sliced in a dimension in the operand that is
// trivially sliced (sliced with slice size of 1).
absl::StatusOr<HloInstruction*> PartitionGatherTrivialSlicedOperandDimensions(
    const HloGatherInstruction* gather, PartitionedHlo operand,
    PartitionedHlo indices, const Shape& output_shape,
    const HloSharding& output_sharding, absl::Span<const int64_t> batch_dims,
    absl::Span<const int64_t> slice_sizes, SpmdPartitioningVisitor* visitor,
    bool allow_recursive) {
  // Perform clean up actions upon exiting function scope.
  absl::InlinedVector<std::function<void()>, 3> clean_ups;
  absl::Cleanup cleaner = [&clean_ups] {
    for (auto& clean_up : clean_ups) {
      clean_up();
    }
  };

  SpmdBuilder* b = visitor->builder();
  const GatherDimensionNumbers& dnums = gather->gather_dimension_numbers();
  if (std::optional<std::vector<int64_t>> trivial_slice_dims =
          GatherOperandPartitionedOnTrivialSliceDims(operand, gather,
                                                     slice_sizes)) {
    const HloSharding original_operand_sharding = operand.sharding();
    const int64_t num_groups = operand.sharding().NumTiles(*trivial_slice_dims);
    const int64_t num_tiles = operand.sharding().TotalNumTiles();
    const GroupedSharding operand_grouped =
        hlo_sharding_util::GroupShardingOnDims(operand.sharding(),
                                               *trivial_slice_dims);
    // See if we can group partially replicated dimensions from the indices
    // otherwise replicate it.
    GroupedSharding indices_grouped = AlignGroupsWith(
        hlo_sharding_util::GroupShardingOnReplicatedDim(
            indices.sharding(), num_groups, num_tiles, indices.num_dimensions(),
            GatherIndexDimsByPriority(gather)),
        operand_grouped);
    GroupedSharding output_grouped =
        AlignGroupsWith(hlo_sharding_util::GroupShardingOnReplicatedDim(
                            output_sharding, num_groups, num_tiles,
                            output_shape.dimensions().size(),
                            GatherOutputDimsByPriority(output_shape, operand,
                                                       gather, slice_sizes)),
                        operand_grouped);
    // For index and output sharding, if one is grouped partially but the other
    // is replicated, pass through the partially grouped sharding to the other
    // one.
    if (!indices_grouped.sharding.IsReplicatedOrSingleDevice() &&
        output_grouped.sharding.IsReplicatedOrSingleDevice()) {
      const HloSharding new_output_sharding =
          hlo_sharding_util::GatherOutputShardingFromIndex(indices.sharding(),
                                                           gather);
      output_grouped =
          AlignGroupsWith(hlo_sharding_util::GroupShardingOnReplicatedDim(
                              new_output_sharding, num_groups, num_tiles,
                              output_shape.dimensions().size(),
                              GatherOutputDimsByPriority(output_shape, operand,
                                                         gather, slice_sizes)),
                          operand_grouped);
    }
    if (indices_grouped.sharding.IsReplicatedOrSingleDevice() &&
        !output_grouped.sharding.IsReplicatedOrSingleDevice()) {
      const HloSharding new_indices_sharding =
          hlo_sharding_util::GatherIndexShardingFromOutput(output_sharding,
                                                           gather);
      indices_grouped = AlignGroupsWith(
          hlo_sharding_util::GroupShardingOnReplicatedDim(
              new_indices_sharding, num_groups, num_tiles,
              indices.num_dimensions(), GatherIndexDimsByPriority(gather)),
          operand_grouped);
    }
    // Reshard indices to its intended sharding before clamping and adjusting.
    indices =
        indices.Reshard(hlo_sharding_util::UngroupSharding(indices_grouped));
    HloInstruction* indices_min = nullptr;
    HloInstruction* indices_max = nullptr;
    PartitionedHlo new_indices = indices;
    if (!dnums.start_index_map().empty()) {
      indices = ClampGatherIndices(indices, operand, dnums.start_index_map(),
                                   dnums.index_vector_dim(), b);
      // Now the operand is partitioned in trivial slice dimensions, and the
      // indices are replicated. We execute a gather on partitioned operand,
      // with full number of indices, where out-of-bounds indices are clamped,
      // and masked out with 0 in the result; then we use all-reduce to combine
      // results. Although gather will not get faster, we avoided the need to
      // replicate the operand.
      std::tie(indices_min, indices_max) =
          IndexBoundsForGatherScatterOperandPartitionedOnTrivialSliceDims(
              operand, indices, operand.state().partition_id,
              dnums.start_index_map(), *trivial_slice_dims,
              dnums.index_vector_dim(), b);
      // Adjust the indices by subtracting the offset.
      auto adjusted_indices = b->AddInstruction(HloInstruction::CreateBinary(
          indices.hlo()->shape(), HloOpcode::kSubtract, indices.hlo(),
          indices_min));
      new_indices = indices.CloneWithNewHlo(adjusted_indices);
    }

    PartitionedHlo per_group_operand =
        PerGroupPartitionedHlo(operand, operand_grouped, b, clean_ups);
    PartitionedHlo per_group_new_indices =
        PerGroupPartitionedHlo(new_indices, indices_grouped, b, clean_ups);
    const Shape pshape = GetPerGroupBaseShape(output_grouped, output_shape);
    // Gather on adjusted indices.
    ABSL_ASSIGN_OR_RETURN(
        HloInstruction * pgather,
        PartitionGather(gather, per_group_operand, per_group_new_indices,
                        pshape, output_grouped.sharding, batch_dims,
                        slice_sizes, visitor, allow_recursive));
    // Mask out invalid results.
    HloInstruction* filter;
    if (dnums.start_index_map().empty()) {
      filter =
          CreateFalseGatherFilter(pgather->shape(), dnums.offset_dims(), b);
    } else {
      const Shape filter_shape =
          ShapeUtil::ChangeElementType(indices.hlo()->shape(), PRED);
      const Shape filter_base_shape =
          ShapeUtil::ChangeElementType(indices.base_shape(), PRED);
      HloInstruction* compare_lt = b->AddInstruction(
          HloInstruction::CreateCompare(filter_shape, indices.hlo(),
                                        indices_min, ComparisonDirection::kLt));
      HloInstruction* compare_gt = b->AddInstruction(
          HloInstruction::CreateCompare(filter_shape, indices.hlo(),
                                        indices_max, ComparisonDirection::kGt));
      filter = b->AddInstruction(HloInstruction::CreateBinary(
          filter_shape, HloOpcode::kOr, compare_lt, compare_gt));
      // `indices_min` and `indices_max` vary across operand trivial slice
      // groups, so reshard `filter` to match `pgather` strictly within each
      // group.
      filter->set_sharding(indices_grouped.sharding);
      PartitionedHlo pfilter(
          filter, GetPerGroupBaseShape(indices_grouped, filter_base_shape),
          per_group_new_indices.state());
      pfilter =
          pfilter.Reshard(hlo_sharding_util::GatherIndexShardingFromOutput(
              output_grouped.sharding, gather));
      filter = pfilter.hlo();

      if (dnums.index_vector_dim() < indices.num_dimensions()) {
        std::vector<int64_t> reduced_filter_dims;
        for (int64_t i = 0; i < filter->shape().dimensions().size(); ++i) {
          if (i != dnums.index_vector_dim()) {
            reduced_filter_dims.push_back(filter->shape().dimensions(i));
          }
        }
        filter = b->AddInstruction(HloInstruction::CreateReduce(
            ShapeUtil::MakeShape(PRED, reduced_filter_dims), filter,
            CreateR0WithType(PRED, false, b), {dnums.index_vector_dim()},
            MakeBinaryAdd(PRED, indices.state().module)));
      }
    }
    filter = MaskUnindexedTrivialSliceDims(
        operand.base_shape(), original_operand_sharding, filter,
        operand.state().partition_id, dnums.start_index_map(),
        *trivial_slice_dims, b);
    std::vector<int64_t> gather_batch_dims;
    for (int64_t i = 0; i < pgather->shape().dimensions().size(); ++i) {
      if (!absl::c_linear_search(dnums.offset_dims(), i)) {
        gather_batch_dims.push_back(i);
      }
    }
    auto broadcast_filter = b->AddInstruction(HloInstruction::CreateBroadcast(
        ShapeUtil::ChangeElementType(pgather->shape(), PRED), filter,
        gather_batch_dims));

    const PrimitiveType type = pgather->shape().element_type();
    pgather = BitcastTo(b, pgather, type == F8E8M0FNU ? U8 : type);
    auto filtered = b->AddInstruction(HloInstruction::CreateTernary(
        pgather->shape(), HloOpcode::kSelect, broadcast_filter,
        CreateZero(pgather->shape(), b), pgather));
    if (gather->has_frontend_attribute(sdy::kHasUnreducedAxes)) {
      filtered->add_frontend_attribute(sdy::kHasUnreducedAxes, "true");
    }
    // All-reduce along trivially sliced dimensions.
    auto ar = operand.state().partitioner->AllReduceAlongShardingDims(
        b, filtered, original_operand_sharding, operand.state().next_channel_id,
        *trivial_slice_dims, operand.state().collective_ops_creator,
        MakeBinaryAdd(filtered->shape().element_type(),
                      operand.state().module));
    ar = BitcastTo(b, ar, type);
    if (allow_recursive) {
      VLOG(5) << "[Gather partitioning]: Partitioned as trivial operand "
                 "batch_dim slice";
    }
    ar->set_sharding(hlo_sharding_util::UngroupSharding(output_grouped));
    return PartitionedHlo(ar, output_shape, operand.state())
        .Reshard(output_sharding)
        .hlo();
  }
  return nullptr;
}

absl::StatusOr<HloInstruction*> PartitionGatherParallelDimensions(
    const HloGatherInstruction* gather, PartitionedHlo operand,
    PartitionedHlo indices, const Shape& output_shape,
    const HloSharding& output_sharding, absl::Span<const int64_t> batch_dims,
    absl::Span<const int64_t> slice_sizes, SpmdPartitioningVisitor* visitor,
    bool allow_recursive,
    const hlo_sharding_util::GatherScatterDims& parallel_dims,
    bool need_offset) {
  auto gather_sharding = GatherScatterOperandsShardedAcrossParallelDims(
      *operand.hlo(), *indices.hlo(), parallel_dims);
  if (!gather_sharding.has_value()) {
    return nullptr;
  }

  // Perform clean up actions upon exiting function scope.
  absl::InlinedVector<std::function<void()>, 3> clean_ups;
  absl::Cleanup cleaner = [&clean_ups] {
    for (auto& clean_up : clean_ups) {
      clean_up();
    }
  };

  SpmdBuilder* b = visitor->builder();
  const GatherDimensionNumbers& dnums = gather->gather_dimension_numbers();
  const int64_t index_dim = dnums.index_vector_dim();

  const auto& indices_parallel_dims = parallel_dims.indices_dims;
  const auto& operand_parallel_dims = parallel_dims.operand_dims;
  const auto output_parallel_dims = parallel_dims.output_dims;
  operand = operand.Reshard(gather_sharding->operand_sharding);
  indices = indices.Reshard(gather_sharding->indices_sharding);
  HloSharding gather_output_sharding =
      hlo_sharding_util::GatherOutputShardingFromIndex(indices.sharding(),
                                                       gather);

  // Refine output sharding from the operand. it should be inferred from
  // operand sharding, so that the partitioned gather can be either 1)
  // directly created on the partitioned operand, or 2) recursively created
  // without aligning the groups.
  if (auto maybe_passthrough = hlo_sharding_util::
          GatherOutputShardingFromOperandOperandPassthroughDimensions(
              operand.base_shape(),
              hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(
                  operand.sharding(), operand_parallel_dims),
              *gather, slice_sizes)) {
    hlo_sharding_util::MergeShardingIfCompatible(*maybe_passthrough,
                                                 &gather_output_sharding);
  }

  // Construct the offsets for the operand sharding to be used to adjust
  // the indices. Because we know the only dimensions partitioned are the
  // parallel ones and because the partitioning is the same across indices
  // and operands we can apply the offsets on the operands on the indices.
  PartitionedHlo new_indices = indices;
  if (need_offset) {
    if (IndicesNeedWidenToS64(indices.base_shape().element_type(),
                              operand.base_shape(), operand.sharding(),
                              operand_parallel_dims)) {
      indices = WidenIndicesToS64(indices, b);
      new_indices = indices;
    }
    const PrimitiveType index_type = indices.hlo()->shape().element_type();
    std::vector<HloInstruction*> operand_offsets = MakePartitionOffsets(
        operand.base_shape(), operand.sharding(), operand.state().partition_id,
        b, index_type, operand_parallel_dims);
    absl::InlinedVector<HloInstruction*, 4> index_offsets;
    for (int start_idx = 0; start_idx < dnums.start_index_map_size();
         ++start_idx) {
      HloInstruction* index_offset =
          indices.num_dimensions() > index_dim
              ? b->AddInstruction(HloInstruction::CreateReshape(
                    ShapeUtil::MakeShape(index_type, {1}),
                    operand_offsets[dnums.start_index_map(start_idx)]))
              : operand_offsets[dnums.start_index_map(start_idx)];
      index_offsets.push_back(index_offset);
    }
    HloInstruction* adjusted_indices = nullptr;
    if (indices.num_dimensions() > index_dim) {
      // Concatenate the offsets for the parallel dimensions to subtract.
      adjusted_indices = b->AddInstruction(HloInstruction::CreateConcatenate(
          ShapeUtil::MakeShape(index_type,
                               {indices.base_shape().dimensions(index_dim)}),
          index_offsets, 0));
    } else {
      CHECK_EQ(index_offsets.size(), 1);
      adjusted_indices = index_offsets[0];
    }
    if (adjusted_indices->shape().dimensions().size() == 0) {
      adjusted_indices = b->AddInstruction(HloInstruction::CreateBroadcast(
          indices.hlo()->shape(), adjusted_indices, {}));
    } else {
      adjusted_indices = b->AddInstruction(HloInstruction::CreateBroadcast(
          indices.hlo()->shape(), adjusted_indices, {index_dim}));
    }
    // Adjust indices by subtracting the offsets based on the partition id.
    adjusted_indices = b->AddInstruction(HloInstruction::CreateBinary(
        indices.hlo()->shape(), HloOpcode::kSubtract, indices.hlo(),
        adjusted_indices));
    new_indices = indices.CloneWithNewHlo(adjusted_indices);
  }

  const GroupedSharding new_indices_grouped =
      hlo_sharding_util::GroupShardingOnDims(new_indices.sharding(),
                                             indices_parallel_dims);
  const GroupedSharding operand_grouped =
      AlignGroupsWith(hlo_sharding_util::GroupShardingOnDims(
                          operand.sharding(), operand_parallel_dims),
                      new_indices_grouped);
  const GroupedSharding output_grouped =
      AlignGroupsWith(hlo_sharding_util::GroupShardingOnDims(
                          gather_output_sharding, output_parallel_dims),
                      new_indices_grouped);
  PartitionedHlo per_group_operand =
      PerGroupPartitionedHlo(operand, operand_grouped, b, clean_ups);
  PartitionedHlo per_group_new_indices =
      PerGroupPartitionedHlo(new_indices, new_indices_grouped, b, clean_ups);
  const Shape pshape = GetPerGroupBaseShape(output_grouped, output_shape);
  ABSL_ASSIGN_OR_RETURN(
      HloInstruction * pgather,
      PartitionGather(gather, per_group_operand, per_group_new_indices, pshape,
                      output_grouped.sharding, batch_dims, slice_sizes, visitor,
                      allow_recursive));
  if (allow_recursive) {
    VLOG(5) << "[Gather partitioning]: Partitioned as parallel batch_dim";
  }
  pgather->set_sharding(hlo_sharding_util::UngroupSharding(output_grouped));
  return PartitionedHlo(pgather, output_shape, operand.state())
      .Reshard(output_sharding)
      .hlo();
}

// Partition a gather over indices dimensions that are considered parallel
// (which means that the indices access the operand in a monotonically
// increasing way across the respective operand dimension referenced by the
// index).
absl::StatusOr<HloInstruction*> PartitionGatherIndexParallelDimensions(
    const HloGatherInstruction* gather, PartitionedHlo operand,
    PartitionedHlo indices, const Shape& output_shape,
    const HloSharding& output_sharding, absl::Span<const int64_t> batch_dims,
    absl::Span<const int64_t> slice_sizes, SpmdPartitioningVisitor* visitor,
    bool allow_recursive) {
  std::optional<hlo_sharding_util::GatherScatterDims> parallel_dims =
      hlo_sharding_util::GetGatherParallelBatchDims(*gather,
                                                    visitor->call_graph());
  if (!parallel_dims.has_value()) {
    return nullptr;
  }
  return PartitionGatherParallelDimensions(
      gather, operand, indices, output_shape, output_sharding, batch_dims,
      slice_sizes, visitor, allow_recursive, *parallel_dims,
      /*need_offset=*/true);
}

// Partition a gather over explicit batch dimensions defined in
// operand_batching_dims and start_indices_batching_dims.
absl::StatusOr<HloInstruction*> PartitionGatherExplicitBatchDimensions(
    const HloGatherInstruction* gather, PartitionedHlo operand,
    PartitionedHlo indices, const Shape& output_shape,
    const HloSharding& output_sharding, absl::Span<const int64_t> batch_dims,
    absl::Span<const int64_t> slice_sizes, SpmdPartitioningVisitor* visitor,
    bool allow_recursive) {
  const GatherDimensionNumbers& dnums = gather->gather_dimension_numbers();
  if (dnums.operand_batching_dims().empty()) {
    return nullptr;
  }

  hlo_sharding_util::GatherScatterDims parallel_dims;
  parallel_dims.operand_dims.assign(dnums.operand_batching_dims().begin(),
                                    dnums.operand_batching_dims().end());
  parallel_dims.indices_dims.assign(dnums.start_indices_batching_dims().begin(),
                                    dnums.start_indices_batching_dims().end());
  parallel_dims.FillOutputDimsWithIndicesDims(dnums.index_vector_dim(),
                                              dnums.offset_dims());

  return PartitionGatherParallelDimensions(
      gather, operand, indices, output_shape, output_sharding, batch_dims,
      slice_sizes, visitor, allow_recursive, parallel_dims,
      /*need_offset=*/false);
}

// Returns a full list of partitioning methods used for gather.
std::vector<std::pair<decltype(PartitionGather)*, absl::string_view>>
GatherPartitionMethods() {
  return {{PartitionGatherExplicitBatchDimensions,
           "PartitionGatherExplicitBatchDimensions"},
          {PartitionGatherIndexParallelDimensions,
           "PartitionGatherIndexParallelDimensions"},
          {PartitionGatherOperandPassthroughDimensions,
           "PartitionGatherOperandPassthroughDimensions"},
          {PartitionGatherTrivialSlicedOperandDimensions,
           "PartitionGatherTrivialSlicedOperandDimensions"},
          {PartitionGatherIndexPassthroughDimensions,
           "PartitionGatherIndexPassthroughDimensions"}};
}

// Helper function to get the gather partitioning method.
decltype(PartitionGather)* GetGatherPartitionMethod(
    GatherScatterPartitioningMethod method) {
  switch (method) {
    case GatherScatterPartitioningMethod::kExplicitBatch:
      return PartitionGatherExplicitBatchDimensions;
    case GatherScatterPartitioningMethod::kIndexParallel:
      return PartitionGatherIndexParallelDimensions;
    case GatherScatterPartitioningMethod::kOperandPassthrough:
      return PartitionGatherOperandPassthroughDimensions;
    case GatherScatterPartitioningMethod::kTrivialSlicedOperand:
      return PartitionGatherTrivialSlicedOperandDimensions;
    case GatherScatterPartitioningMethod::kIndexPassthrough:
      return PartitionGatherIndexPassthroughDimensions;
    default:
      return PartitionGatherExplicitBatchDimensions;
  }
}

// Estimates the memory and communication cost for each partitioning methods for
// gather.
std::pair<int64_t, int64_t> GatherPartitionMethodCostModel(
    decltype(PartitionGather)* partition_method,
    const HloGatherInstruction* gather, const PartitionedHlo& operand,
    const PartitionedHlo& indices, const Shape& output_shape,
    const HloSharding& output_sharding, absl::Span<const int64_t> batch_dims,
    absl::Span<const int64_t> slice_sizes, SpmdPartitioningVisitor* visitor) {
  if (absl::c_any_of(
          visitor->options().preferred_gather_partition_methods,
          [&](const GatherScatterPartitioningMethod& preferred_method) {
            return GetGatherPartitionMethod(preferred_method) ==
                   partition_method;
          })) {
    // Always prioritize the user's chosen partitioning, and assume it has zero
    // cost. The default method is kExplicitBatch.
    return {0, 0};
  }
  return EvaluatePartitionCost(gather, partition_method, gather, operand,
                               indices, output_shape, output_sharding,
                               batch_dims, slice_sizes, visitor,
                               /*allow_recursive=*/false)
      .value();
}

// Returns a full list of partitioning methods for gather ordered by the
// estimated partitioning cost from low to high.
// TODO(b/245443033): Take recursion of gather/scatter partitioning into
// consideration of the cost model.
std::vector<decltype(PartitionGather)*> GatherPartitionMethodsOrderedByCost(
    const HloGatherInstruction* gather, const PartitionedHlo& operand,
    const PartitionedHlo& indices, const Shape& output_shape,
    const HloSharding& output_sharding, absl::Span<const int64_t> batch_dims,
    absl::Span<const int64_t> slice_sizes, SpmdPartitioningVisitor* visitor) {
  std::vector<decltype(PartitionGather)*> ordered_partition_methods;
  absl::flat_hash_map<decltype(PartitionGather)*, std::pair<int64_t, int64_t>>
      partition_method_costs;
  auto gather_partition_methods = GatherPartitionMethods();
  for (auto [partition_method, method_name] : gather_partition_methods) {
    auto [memory_cost, communication_cost] = GatherPartitionMethodCostModel(
        partition_method, gather, operand, indices, output_shape,
        output_sharding, batch_dims, slice_sizes, visitor);
    VLOG(5) << method_name << " has memory cost of " << memory_cost << " bytes"
            << " and communication cost of " << communication_cost << " bytes";
    partition_method_costs.emplace(
        partition_method, std::make_pair(memory_cost, communication_cost));
    ordered_partition_methods.push_back(partition_method);
  }
  absl::c_stable_sort(
      ordered_partition_methods,
      [&](decltype(PartitionGather)* lhs, decltype(PartitionGather)* rhs) {
        return partition_method_costs[lhs] < partition_method_costs[rhs];
      });
  VLOG(5) << "Gather partitioning methods(ordered by cost):";
  for (auto partition_method : ordered_partition_methods) {
    VLOG(5) << "  "
            << absl::c_find_if(gather_partition_methods,
                               [&](const std::pair<decltype(PartitionGather)*,
                                                   absl::string_view>& p) {
                                 return p.first == partition_method;
                               })
                   ->second;
  }
  return ordered_partition_methods;
}

absl::StatusOr<HloInstruction*> PartitionGather(
    const HloGatherInstruction* gather, PartitionedHlo operand,
    PartitionedHlo indices, const Shape& output_shape,
    const HloSharding& output_sharding, absl::Span<const int64_t> batch_dims,
    absl::Span<const int64_t> slice_sizes, SpmdPartitioningVisitor* visitor,
    bool allow_recursive) {
  if (allow_recursive) {
    HloInstruction* partitioned_gather;
    for (auto partition_method : GatherPartitionMethodsOrderedByCost(
             gather, operand, indices, output_shape, output_sharding,
             batch_dims, slice_sizes, visitor)) {
      ABSL_ASSIGN_OR_RETURN(partitioned_gather,
                       partition_method(gather, operand, indices, output_shape,
                                        output_sharding, batch_dims,
                                        slice_sizes, visitor, allow_recursive));
      if (partitioned_gather) {
        return partitioned_gather;
      }
    }
  }
  HloInstruction* new_gather =
      visitor->builder()->AddInstruction(HloInstruction::CreateGather(
          output_shape, operand.Replicate().hlo(), indices.Replicate().hlo(),
          gather->gather_dimension_numbers(), slice_sizes,
          gather->indices_are_sorted()));
  new_gather->set_frontend_attributes(gather->frontend_attributes());
  new_gather->set_sharding(HloSharding::Replicate());
  new_gather = PartitionedHlo(new_gather, new_gather->shape(), operand.state())
                   .Reshard(output_sharding)
                   .hlo();
  return new_gather;
}

}  // namespace

absl::Status SpmdPartitioningVisitor::HandleGatherWithoutConflicts(
    HloInstruction* hlo) {
  auto gather = Cast<HloGatherInstruction>(hlo);
  // Bind by value so local clamping or copying does not mutate cached operands.
  PartitionedHlo operand = GetPartitionedHlo(gather->operand(0));
  PartitionedHlo indices = GetPartitionedHlo(gather->operand(1));
  if (operand.hlo() == indices.hlo()) {
    indices = MakeACopyAndReturnItsPartitionedHlo(indices, builder());
  }

  const GatherDimensionNumbers& dnums = gather->gather_dimension_numbers();
  absl::Span<const int64_t> slice_sizes = gather->gather_slice_sizes();

  std::vector<int64_t> pslice_sizes(slice_sizes.begin(), slice_sizes.end());
  for (int64_t i = 0; i < slice_sizes.size(); ++i) {
    if (slice_sizes[i] == gather->operand(0)->shape().dimensions(i)) {
      pslice_sizes[i] = operand.hlo()->shape().dimensions(i);
    }
  }
  Shape pshape = MakePartitionedShape(gather->shape(), gather->sharding());

  std::vector<int64_t> trivial_slice_dims;
  for (int64_t i = 0; i < operand.base_shape().dimensions().size(); ++i) {
    if (operand.sharding().dimension(i) > 1 && slice_sizes[i] == 1 &&
        operand.base_shape().dimensions(i) != 1 &&
        !absl::c_linear_search(dnums.operand_batching_dims(), i)) {
      trivial_slice_dims.push_back(i);
    }
  }

  if (trivial_slice_dims.empty()) {
    HloInstruction* phlo =
        builder()->AddInstruction(HloInstruction::CreateGather(
            pshape, operand.hlo(), indices.hlo(), dnums, pslice_sizes,
            gather->indices_are_sorted()));
    phlo->set_frontend_attributes(gather->frontend_attributes());

    SetPartitionedHlo(hlo, phlo);
    return absl::OkStatus();
  }

  // If the trivial slice dims are not empty, we do not need to replicate the
  // operand. Instead, we apply gather locally with clamped indices, and mask
  // the results with a filter. Finally, an all-reduce is applied along the
  // sharding axes along these trivial slice dims.
  SpmdBuilder* b = builder();
  HloInstruction* indices_min = nullptr;
  HloInstruction* indices_max = nullptr;
  HloInstruction* adjusted_indices_hlo = indices.hlo();
  if (!dnums.start_index_map().empty()) {
    indices = ClampGatherIndices(indices, operand, dnums.start_index_map(),
                                 dnums.index_vector_dim(), b);
    std::tie(indices_min, indices_max) =
        IndexBoundsForGatherScatterOperandPartitionedOnTrivialSliceDims(
            operand, indices, operand.state().partition_id,
            dnums.start_index_map(), trivial_slice_dims,
            dnums.index_vector_dim(), b);
    adjusted_indices_hlo = b->AddInstruction(HloInstruction::CreateBinary(
        indices.hlo()->shape(), HloOpcode::kSubtract, indices.hlo(),
        indices_min));
  }
  HloInstruction* pgather = b->AddInstruction(HloInstruction::CreateGather(
      pshape, operand.hlo(), adjusted_indices_hlo, dnums, pslice_sizes,
      gather->indices_are_sorted()));
  pgather->set_frontend_attributes(gather->frontend_attributes());

  HloInstruction* filter;
  if (dnums.start_index_map().empty()) {
    filter = CreateFalseGatherFilter(pgather->shape(), dnums.offset_dims(), b);
  } else {
    const Shape filter_shape =
        ShapeUtil::ChangeElementType(indices.hlo()->shape(), PRED);
    filter = b->AddInstruction(HloInstruction::CreateBinary(
        filter_shape, HloOpcode::kOr,
        b->AddInstruction(HloInstruction::CreateCompare(
            filter_shape, indices.hlo(), indices_min,
            ComparisonDirection::kLt)),
        b->AddInstruction(HloInstruction::CreateCompare(
            filter_shape, indices.hlo(), indices_max,
            ComparisonDirection::kGt))));

    if (dnums.index_vector_dim() < indices.num_dimensions()) {
      std::vector<int64_t> reduced_filter_dims;
      for (int64_t i = 0; i < filter->shape().dimensions().size(); ++i) {
        if (i != dnums.index_vector_dim()) {
          reduced_filter_dims.push_back(filter->shape().dimensions(i));
        }
      }
      filter = b->AddInstruction(HloInstruction::CreateReduce(
          ShapeUtil::MakeShape(PRED, reduced_filter_dims), filter,
          CreateR0WithType(PRED, false, b), {dnums.index_vector_dim()},
          MakeBinaryAdd(PRED, hlo->GetModule())));
    }
  }
  filter = MaskUnindexedTrivialSliceDims(
      operand.base_shape(), operand.sharding(), filter,
      operand.state().partition_id, dnums.start_index_map(), trivial_slice_dims,
      b);

  std::vector<int64_t> gather_batch_dims;
  for (int64_t i = 0; i < pgather->shape().dimensions().size(); ++i) {
    if (!absl::c_linear_search(dnums.offset_dims(), i)) {
      gather_batch_dims.push_back(i);
    }
  }
  HloInstruction* broadcast_filter =
      b->AddInstruction(HloInstruction::CreateBroadcast(
          ShapeUtil::ChangeElementType(pgather->shape(), PRED), filter,
          gather_batch_dims));

  const PrimitiveType type = pgather->shape().element_type();
  pgather = BitcastTo(b, pgather, type == F8E8M0FNU ? U8 : type);
  HloInstruction* filtered = b->AddInstruction(HloInstruction::CreateTernary(
      pgather->shape(), HloOpcode::kSelect, broadcast_filter,
      CreateZero(pgather->shape(), b), pgather));
  if (hlo->has_frontend_attribute(sdy::kHasUnreducedAxes)) {
    filtered->add_frontend_attribute(sdy::kHasUnreducedAxes, "true");
  }

  HloInstruction* ar = operand.state().partitioner->AllReduceAlongShardingDims(
      b, filtered, operand.sharding(), operand.state().next_channel_id,
      trivial_slice_dims, operand.state().collective_ops_creator,
      MakeBinaryAdd(filtered->shape().element_type(), hlo->GetModule()));

  SetPartitionedHlo(hlo, BitcastTo(b, ar, type));
  return absl::OkStatus();
}

absl::Status SpmdPartitioningVisitor::HandleGather(HloInstruction* hlo) {
  if (hlo->sharding().IsSingleDevice()) {
    return DefaultAction(hlo);
  }
  if (!options_.need_resolve_conflicts) {
    return HandleGatherWithoutConflicts(hlo);
  }
  auto gather = Cast<HloGatherInstruction>(hlo);
  const auto& dnums = gather->gather_dimension_numbers();
  auto operand = GetPartitionedHlo(gather->operand(0));
  auto raw_indices = GetPartitionedHlo(gather->operand(1));
  auto indices =
      (operand.hlo() == raw_indices.hlo())
          ? MakeACopyAndReturnItsPartitionedHlo(raw_indices, builder())
          : raw_indices;

  std::vector<int64_t> batch_dims;
  for (int64_t i = 0; i < gather->shape().dimensions().size(); ++i) {
    if (!absl::c_linear_search(dnums.offset_dims(), i)) {
      batch_dims.push_back(i);
    }
  }
  ABSL_ASSIGN_OR_RETURN(
      HloInstruction * pgather,
      PartitionGather(gather, operand, indices, gather->shape(),
                      gather->sharding(), absl::MakeConstSpan(batch_dims),
                      gather->gather_slice_sizes(), this));
  SetPartitionedHlo(gather, pgather);
  return absl::OkStatus();
}

namespace {

template <typename T, typename F>
int64_t ShapeSizeInBytesSum(absl::Span<const T> operands, F&& get_shape) {
  return absl::c_accumulate(operands, int64_t{0},
                            [&](int64_t sum, const T& operand) {
                              return sum + ShapeSizeInBytes(get_shape(operand));
                            });
}

Shape MaybeMakeTupleShape(absl::Span<const HloInstruction* const> hlos) {
  if (hlos.size() == 1) {
    return hlos[0]->shape();
  }
  absl::InlinedVector<const Shape*, 2> element_shapes;
  element_shapes.reserve(hlos.size());
  for (const HloInstruction* hlo : hlos) {
    element_shapes.push_back(&hlo->shape());
  }
  return ShapeUtil::MakeTupleShapeWithPtrs(element_shapes);
}

Shape MaybeGetTuplePerGroupBaseShape(const GroupedSharding& grouped_sharding,
                                     const Shape& original_base_shape) {
  if (original_base_shape.IsArray()) {
    return GetPerGroupBaseShape(grouped_sharding, original_base_shape);
  }
  absl::InlinedVector<Shape, 2> element_shapes;
  element_shapes.reserve(original_base_shape.tuple_shapes().size());
  for (const Shape& shape : original_base_shape.tuple_shapes()) {
    element_shapes.push_back(GetPerGroupBaseShape(grouped_sharding, shape));
  }
  return ShapeUtil::MakeTupleShape(element_shapes);
}

// Priority for operand dimensions in scatter from lowest to highest, in case of
// needing to replicate a dimension, start from the lowest first.
std::vector<int64_t> ScatterOperandDimsByPriority(
    const PartitionedHlo& operand, const HloScatterInstruction* scatter,
    absl::Span<const int64_t> slice_sizes) {
  const ScatterDimensionNumbers& dnums = scatter->scatter_dimension_numbers();
  std::vector<int64_t> priority_dims_for_operand;
  if (const std::optional<std::vector<int64_t>> trivial_slice_dims =
          GatherScatterOperandPartitionedOnTrivialSliceDims(
              operand, dnums.scatter_dims_to_operand_dims(), slice_sizes)) {
    absl::c_copy(trivial_slice_dims.value(),
                 std::back_inserter(priority_dims_for_operand));
  }
  const auto operand_passthrough_dims =
      hlo_sharding_util::GetScatterOperandPassthroughDims(*scatter,
                                                          slice_sizes);
  absl::c_copy(operand_passthrough_dims.operand_dims,
               std::back_inserter(priority_dims_for_operand));
  return priority_dims_for_operand;
}

// Priority for index dimensions in scatter from lowest to highest, in case of
// needing to replicate a dimension, start from the lowest first. Priority from
// lowest to highest is:
// 1. index_vector_dim
// 2. index_passthrough_dims
// 3. scatter_indices_batching_dims
std::vector<int64_t> ScatterIndexDimsByPriority(
    const HloScatterInstruction* scatter) {
  int64_t indices_rank =
      scatter->scatter_indices()->shape().dimensions().size();
  const ScatterDimensionNumbers& dnums = scatter->scatter_dimension_numbers();

  std::vector<int64_t> priority_dims_for_indices;
  if (dnums.index_vector_dim() < indices_rank) {
    priority_dims_for_indices.push_back(dnums.index_vector_dim());
  }

  for (int64_t i = 0; i < indices_rank; ++i) {
    if (i != dnums.index_vector_dim() &&
        !absl::c_linear_search(dnums.scatter_indices_batching_dims(), i)) {
      priority_dims_for_indices.push_back(i);
    }
  }

  absl::c_copy(dnums.scatter_indices_batching_dims(),
               std::back_inserter(priority_dims_for_indices));
  return priority_dims_for_indices;
}

// Priority for update dimensions in scatter from lowest to highest, in case of
// needing to replicate a dimension, start from the lowest first.
std::vector<int64_t> ScatterUpdateDimsByPriority(
    const Shape& update_shape, const PartitionedHlo& operand,
    const HloScatterInstruction* scatter,
    absl::Span<const int64_t> slice_sizes) {
  // Try preserve operand passthrough dims as typically operand is larger in
  // size than indices, and preserving operand pass-through dims avoid more
  // costly reshard in operand passthrough case.
  // TODO(b/303295109): Use better cost-model based decision to determine the
  // priority ordering for scatter update.
  std::vector<int64_t> priority_dims_for_output;
  auto operand_passthrough_update_dims =
      hlo_sharding_util::GetScatterOperandPassthroughDims(*scatter, slice_sizes)
          .output_dims;
  for (int i = 0; i != update_shape.dimensions().size(); ++i) {
    if (!absl::c_linear_search(operand_passthrough_update_dims, i)) {
      priority_dims_for_output.push_back(i);
    }
  }
  absl::c_copy(operand_passthrough_update_dims,
               std::back_inserter(priority_dims_for_output));
  return priority_dims_for_output;
}

absl::StatusOr<HloInstruction*> PartitionScatter(
    const HloScatterInstruction* scatter, std::vector<PartitionedHlo> operands,
    PartitionedHlo indices, std::vector<PartitionedHlo> updates,
    const Shape& output_shape, const HloSharding& output_sharding,
    absl::Span<const int64_t> slice_sizes, SpmdPartitioningVisitor* visitor,
    bool allow_recursive = true);

absl::StatusOr<HloInstruction*> PartitionScatterParallelDimensions(
    const HloScatterInstruction* scatter, std::vector<PartitionedHlo> operands,
    PartitionedHlo indices, std::vector<PartitionedHlo> updates,
    const Shape& output_shape, const HloSharding& output_sharding,
    absl::Span<const int64_t> slice_sizes, SpmdPartitioningVisitor* visitor,
    bool allow_recursive,
    const hlo_sharding_util::GatherScatterDims& parallel_dims,
    bool need_offset) {
  auto scatter_sharding = GatherScatterOperandsShardedAcrossParallelDims(
      *operands[0].hlo(), *indices.hlo(), parallel_dims);
  if (!scatter_sharding) {
    return nullptr;
  }

  // Perform clean up actions upon exiting function scope.
  absl::InlinedVector<std::function<void()>, 3> clean_ups;
  absl::Cleanup cleaner = [&clean_ups] {
    for (auto& clean_up : clean_ups) {
      clean_up();
    }
  };

  SpmdBuilder* b = visitor->builder();
  const auto& dnums = scatter->scatter_dimension_numbers();
  const int64_t index_dim = dnums.index_vector_dim();

  const auto operand_parallel_dims = parallel_dims.operand_dims;
  const auto indices_parallel_dims = parallel_dims.indices_dims;
  const auto update_parallel_dims = parallel_dims.output_dims;
  for (auto& operand : operands) {
    operand = operand.Reshard(scatter_sharding->operand_sharding);
  }
  indices = ReshardScatterIndices(indices, operands[0].base_shape(),
                                  operands[0].sharding(), operand_parallel_dims,
                                  scatter_sharding->indices_sharding, b,
                                  /*widen_if_needed=*/need_offset);
  HloSharding update_sharding =
      hlo_sharding_util::ScatterUpdateShardingFromIndex(indices.sharding(),
                                                        scatter);

  // Refine update sharding from the operand. it should be inferred from
  // operand sharding, so that the partitioned scatter can be either 1)
  // directly created on the partitioned operand, or 2) recursively created
  // without aligning the groups.
  if (auto maybe_passthrough = hlo_sharding_util::
          ScatterUpdateShardingFromOutputOperandPassthroughDimensions(
              operands[0].base_shape(),
              hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(
                  operands[0].sharding(), operand_parallel_dims),
              *scatter, slice_sizes)) {
    hlo_sharding_util::MergeShardingIfCompatible(*maybe_passthrough,
                                                 &update_sharding);
  }

  for (auto& update : updates) {
    update = update.Reshard(update_sharding);
  }

  // Construct the offsets for the operand sharding to be used to adjust
  // the indices. Because we know the only dimensions partitioned are the
  // parallel ones and because the partitioning is the same across indices
  // and operands we can apply the offsets on the operands on the indices.
  PartitionedHlo new_indices = indices;
  if (need_offset) {
    const PrimitiveType index_type = indices.hlo()->shape().element_type();
    std::vector<HloInstruction*> operand_offsets = MakePartitionOffsets(
        operands[0].base_shape(), operands[0].sharding(),
        operands[0].state().partition_id, b, index_type, operand_parallel_dims);
    absl::InlinedVector<HloInstruction*, 4> index_offsets;
    for (int start_idx = 0;
         start_idx < dnums.scatter_dims_to_operand_dims_size(); ++start_idx) {
      HloInstruction* index_offset =
          indices.base_shape().dimensions().size() > index_dim
              ? b->AddInstruction(HloInstruction::CreateReshape(
                    ShapeUtil::MakeShape(index_type, {1}),
                    operand_offsets[dnums.scatter_dims_to_operand_dims(
                        start_idx)]))
              : operand_offsets[dnums.scatter_dims_to_operand_dims(start_idx)];
      index_offsets.push_back(index_offset);
    }
    HloInstruction* adjusted_indices = nullptr;
    if (indices.base_shape().dimensions().size() > index_dim) {
      // Concatenate the offsets for the parallel dimensions to subtract.
      adjusted_indices = b->AddInstruction(HloInstruction::CreateConcatenate(
          ShapeUtil::MakeShape(index_type,
                               {indices.base_shape().dimensions(index_dim)}),
          index_offsets, 0));
    } else {
      CHECK_EQ(index_offsets.size(), 1);
      adjusted_indices = index_offsets[0];
    }
    if (adjusted_indices->shape().dimensions().size() == 0) {
      adjusted_indices = b->AddInstruction(HloInstruction::CreateBroadcast(
          indices.hlo()->shape(), adjusted_indices, {}));
    } else {
      adjusted_indices = b->AddInstruction(HloInstruction::CreateBroadcast(
          indices.hlo()->shape(), adjusted_indices, {index_dim}));
    }
    // Adjust indices by subtracting the offsets based on the partition id.
    adjusted_indices = b->AddInstruction(HloInstruction::CreateBinary(
        indices.hlo()->shape(), HloOpcode::kSubtract, indices.hlo(),
        adjusted_indices));
    new_indices = indices.CloneWithNewHlo(adjusted_indices);
  }

  const GroupedSharding new_indices_grouped =
      hlo_sharding_util::GroupShardingOnDims(new_indices.sharding(),
                                             indices_parallel_dims);
  const GroupedSharding operand_grouped =
      AlignGroupsWith(hlo_sharding_util::GroupShardingOnDims(
                          operands[0].sharding(), operand_parallel_dims),
                      new_indices_grouped);
  const GroupedSharding update_grouped =
      AlignGroupsWith(hlo_sharding_util::GroupShardingOnDims(
                          updates[0].sharding(), update_parallel_dims),
                      new_indices_grouped);
  const GroupedSharding& output_grouped = operand_grouped;
  std::vector<PartitionedHlo> per_group_operands =
      PerGroupPartitionedHlos(operands, operand_grouped, b, clean_ups);
  std::vector<PartitionedHlo> per_group_updates =
      PerGroupPartitionedHlos(updates, update_grouped, b, clean_ups);
  PartitionedHlo per_group_new_indices = PerGroupPartitionedHlo(
      new_indices, new_indices_grouped, b, clean_ups,
      /*pad_value=*/
      LiteralUtil::CreateR0(new_indices.base_shape().element_type(), -1));
  auto pshape = MaybeGetTuplePerGroupBaseShape(output_grouped, output_shape);
  ABSL_ASSIGN_OR_RETURN(
      HloInstruction * pscatter,
      PartitionScatter(
          scatter, per_group_operands, per_group_new_indices, per_group_updates,
          pshape,
          HloSharding::Single(scatter->shape(), output_grouped.sharding),
          slice_sizes, visitor, allow_recursive));
  pscatter->set_sharding(HloSharding::Single(
      pscatter->shape(), hlo_sharding_util::UngroupSharding(output_grouped)));
  if (allow_recursive) {
    VLOG(5) << "[Scatter partitioning]: Partitioned as index parallel";
  }
  return PartitionedHlo(pscatter, output_shape, operands[0].state())
      .Reshard(output_sharding)
      .hlo();
}

// Partition a scatter over a indices dimensions that are considered parallel
// (which means that the indices access the operand in a monotonically
// increasing way across the respective operand dimension referenced by the
// index).
absl::StatusOr<HloInstruction*> PartitionScatterIndexParallelDimensions(
    const HloScatterInstruction* scatter, std::vector<PartitionedHlo> operands,
    PartitionedHlo indices, std::vector<PartitionedHlo> updates,
    const Shape& output_shape, const HloSharding& output_sharding,
    absl::Span<const int64_t> slice_sizes, SpmdPartitioningVisitor* visitor,
    bool allow_recursive) {
  std::optional<hlo_sharding_util::GatherScatterDims> parallel_dims =
      hlo_sharding_util::GetScatterParallelBatchDims(*scatter,
                                                     visitor->call_graph());
  if (!parallel_dims) {
    return nullptr;
  }

  return PartitionScatterParallelDimensions(
      scatter, operands, indices, updates, output_shape, output_sharding,
      slice_sizes, visitor, allow_recursive, *parallel_dims, true);
}

// Partition a scatter over explicit batch dimensions defined in
// input_batching_dims and scatter_indices_batching_dims.
absl::StatusOr<HloInstruction*> PartitionScatterExplicitBatchDimensions(
    const HloScatterInstruction* scatter, std::vector<PartitionedHlo> operands,
    PartitionedHlo indices, std::vector<PartitionedHlo> updates,
    const Shape& output_shape, const HloSharding& output_sharding,
    absl::Span<const int64_t> slice_sizes, SpmdPartitioningVisitor* visitor,
    bool allow_recursive) {
  const ScatterDimensionNumbers& dnums = scatter->scatter_dimension_numbers();
  if (dnums.input_batching_dims().empty()) {
    return nullptr;
  }

  hlo_sharding_util::GatherScatterDims parallel_dims;
  parallel_dims.operand_dims.assign(dnums.input_batching_dims().begin(),
                                    dnums.input_batching_dims().end());
  parallel_dims.indices_dims.assign(
      dnums.scatter_indices_batching_dims().begin(),
      dnums.scatter_indices_batching_dims().end());
  parallel_dims.FillOutputDimsWithIndicesDims(dnums.index_vector_dim(),
                                              dnums.update_window_dims());

  return PartitionScatterParallelDimensions(
      scatter, operands, indices, updates, output_shape, output_sharding,
      slice_sizes, visitor, allow_recursive, parallel_dims, false);
}

// Perform partitioning of Scatter when the operand is split in a update window
// dimension that is passed through (slice size is the same size of the operand
// dimension).
absl::StatusOr<HloInstruction*> PartitionScatterOperandPassthroughDimensions(
    const HloScatterInstruction* scatter, std::vector<PartitionedHlo> operands,
    PartitionedHlo indices, std::vector<PartitionedHlo> updates,
    const Shape& output_shape, const HloSharding& output_sharding,
    absl::Span<const int64_t> slice_sizes, SpmdPartitioningVisitor* visitor,
    bool allow_recursive) {
  if (operands[0].sharding().IsReplicatedOrSingleDevice()) {
    return nullptr;
  }
  // Perform clean up actions upon exiting function scope.
  absl::InlinedVector<std::function<void()>, 3> clean_ups;
  absl::Cleanup cleaner = [&clean_ups] {
    for (auto& clean_up : clean_ups) {
      clean_up();
    }
  };

  SpmdBuilder* b = visitor->builder();
  if (auto maybe_passthrough = hlo_sharding_util::
          ScatterUpdateShardingFromOutputOperandPassthroughDimensions(
              operands[0].base_shape(), operands[0].sharding(), *scatter,
              slice_sizes)) {
    const auto operand_grouping_dims =
        hlo_sharding_util::GetScatterOperandPassthroughDims(*scatter,
                                                            slice_sizes)
            .operand_dims;
    const int64_t num_groups =
        operands[0].sharding().NumTiles(operand_grouping_dims);
    const int64_t num_tiles = operands[0].sharding().TotalNumTiles();
    absl::InlinedVector<int64_t, 4> update_grouping_dims;
    for (int64_t i = 0; i < maybe_passthrough->TiledDataRank(); ++i) {
      if (maybe_passthrough->dimension(i) != 1) {
        update_grouping_dims.push_back(i);
      }
    }
    std::vector<int64_t> pslice_sizes(slice_sizes.begin(), slice_sizes.end());
    for (int64_t i = 0; i < pslice_sizes.size(); ++i) {
      if (absl::c_linear_search(operand_grouping_dims, i)) {
        pslice_sizes[i] = operands[0].hlo()->shape().dimensions(i);
      }
    }
    // Merge non-grouping dimension shardings from update_sharding into the
    // suggested passthrough sharding.
    hlo_sharding_util::MergeShardingIfCompatible(
        hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(
            updates[0].sharding(), update_grouping_dims),
        &*maybe_passthrough);
    // Group shardings on operand pass-through dimensions.
    const GroupedSharding update_grouped =
        hlo_sharding_util::GroupShardingOnDims(*maybe_passthrough,
                                               update_grouping_dims);
    const GroupedSharding operand_grouped =
        AlignGroupsWith(hlo_sharding_util::GroupShardingOnDims(
                            operands[0].sharding(), operand_grouping_dims),
                        update_grouped);
    // See if we can group partially replicated dimensions from the operand
    // otherwise replicate it.
    const GroupedSharding indices_grouped = AlignGroupsWith(
        hlo_sharding_util::GroupShardingOnReplicatedDim(
            indices.sharding(), num_groups, num_tiles, indices.num_dimensions(),
            ScatterIndexDimsByPriority(scatter)),
        update_grouped);
    const GroupedSharding& output_grouped = operand_grouped;
    std::vector<PartitionedHlo> per_group_operands =
        PerGroupPartitionedHlos(operands, operand_grouped, b, clean_ups);
    std::vector<PartitionedHlo> per_group_updates =
        PerGroupPartitionedHlos(updates, update_grouped, b, clean_ups);
    PartitionedHlo per_group_indices = PerGroupPartitionedHlo(
        indices, indices_grouped, b, clean_ups,
        /*pad_value=*/
        LiteralUtil::CreateR0(indices.base_shape().element_type(), -1));
    auto pshape = MaybeGetTuplePerGroupBaseShape(output_grouped, output_shape);
    ABSL_ASSIGN_OR_RETURN(
        HloInstruction * pscatter,
        PartitionScatter(
            scatter, per_group_operands, per_group_indices, per_group_updates,
            pshape,
            HloSharding::Single(scatter->shape(), output_grouped.sharding),
            pslice_sizes, visitor, allow_recursive));
    pscatter->set_sharding(HloSharding::Single(
        pscatter->shape(), hlo_sharding_util::UngroupSharding(output_grouped)));
    if (allow_recursive) {
      VLOG(5) << "[Scatter partitioning]: Partitioned as operand passthrough "
                 "update_window_dims";
    }
    return PartitionedHlo(pscatter, output_shape, operands[0].state())
        .Reshard(output_sharding)
        .hlo();
  }
  return nullptr;
}

// Clamps negative signed indices to -1 and converts unsigned indices to signed
// (capping same width values at signed max) so subtracting shard offsets cannot
// wrap and break sortedness when `indices_are_sorted` is true.
PartitionedHlo ClampSorted(const PartitionedHlo& o, const PartitionedHlo& i) {
  HloInstruction* h = i.hlo();
  SpmdBuilder* b = i.state().b;
  PrimitiveType t = h->shape().element_type(), st = t == U64 ? S64 : S32;
  st = GetOffsetType(o.base_shape(), o.sharding()) == S64 ? S64 : st;
  st = ShapeUtil::ElementIsSigned(h->shape()) ? t : st;
  int64_t m = st == t ? -1 : MaxIndexValue(t == U32 && st == S32 ? S32 : t);
  HloInstruction* c = CreateR0WithType(t, m, b);
  c = b->AddInstruction(HloInstruction::CreateBroadcast(h->shape(), c, {}));
  h = b->AddInstruction(HloInstruction::CreateBinary(
      h->shape(), st == t ? HloOpcode::kMaximum : HloOpcode::kMinimum, h, c));
  Shape sh = ShapeUtil::ChangeElementType(h->shape(), st);
  h = st == t ? h : b->AddInstruction(HloInstruction::CreateConvert(sh, h));
  Shape bs = ShapeUtil::ChangeElementType(i.base_shape(), st);
  return PartitionedHlo(i.CloneWithNewHlo(h).hlo(), bs, i.state());
}

HloInstruction* SelectOperandForScatterIndexPassthroughDimensions(
    const HloScatterInstruction* scatter, const PartitionedHlo& indices,
    const PartitionedHlo& per_group_operand,
    absl::Span<const int64_t> index_passthrough_indices_dims, SpmdBuilder* b) {
  std::optional<ReductionKind> reduction_kind =
      MatchReductionComputation(scatter->to_apply());
  if (!reduction_kind) {
    // XOR is not supported for now, as it will need to keep the operand around
    // in buffer after local scatter to XOR with the final all-reduced results.
    return nullptr;
  }
  std::optional<Literal> identity_literal =
      GetReductionIdentity(*reduction_kind, scatter->shape().element_type());
  if (!identity_literal) {
    return nullptr;
  }
  HloInstruction* identity = CreateConstant(per_group_operand.hlo()->shape(),
                                            std::move(*identity_literal), b);
  // Update partition_id for partial replicate or non-passthrough sharded dims.
  auto partition_id = indices.state().partition_id;
  if (!indices.sharding().IsReplicatedOrSingleDevice()) {
    HloSharding tiled_sharding =
        indices.sharding().UseNamedShardingLeaf()
            ? HloSharding::V3ToV2Sharding(indices.sharding().named_sharding())
            : indices.sharding();
    std::vector<int64_t> group_dims;
    for (int64_t i = 0; i < tiled_sharding.num_dimensions(); ++i) {
      if (tiled_sharding.dimension(i) > 1 &&
          !absl::c_linear_search(index_passthrough_indices_dims, i)) {
        group_dims.push_back(i);
      }
    }
    if (!group_dims.empty()) {
      auto sharding_grouped =
          hlo_sharding_util::GroupShardingOnDims(tiled_sharding, group_dims);
      partition_id = GetInGroupPartitionId(partition_id,
                                           sharding_grouped.device_groups, b);
    }
  }
  // To avoid accumulating the initial operand multiple times during all-reduce,
  // we use identity operands for all non-zero partitions.
  auto not_partition_zero = b->AddInstruction(HloInstruction::CreateConvert(
      ShapeUtil::MakeScalarShape(PRED), partition_id));
  not_partition_zero = b->AddInstruction(HloInstruction::CreateBroadcast(
      ShapeUtil::ChangeElementType(identity->shape(), PRED), not_partition_zero,
      {}));
  return b->AddInstruction(HloInstruction::HloInstruction::CreateTernary(
      identity->shape(), HloOpcode::kSelect, not_partition_zero, identity,
      per_group_operand.hlo()));
}

// Perform partitioning of Scatter when the indices are partitioned on the
// non-index vector dimension.

static std::vector<int64_t> GetScatterOperandReductionConflictDims(
    const HloScatterInstruction* scatter, const HloInstruction* operand,
    const HloInstruction* updates) {
  const auto& dnums = scatter->scatter_dimension_numbers();
  if (dnums.update_window_dims().empty()) {
    return {};
  }
  auto is_window_dim = [&](int64_t dim) {
    return absl::c_linear_search(dnums.update_window_dims(), dim);
  };
  std::vector<int64_t> reduction_update_dims;
  for (int64_t i = 0; i < updates->shape().dimensions().size(); ++i) {
    if (!is_window_dim(i)) {
      reduction_update_dims.push_back(i);
    }
  }

  if (reduction_update_dims.empty()) {
    return {};
  }

  if (!operand->has_sharding() || !updates->has_sharding()) {
    return {};
  }

  auto operand_sharding = operand->sharding();
  auto updates_sharding = updates->sharding();
  if (operand_sharding.IsTuple() || updates_sharding.IsTuple()) {
    return {};
  }
  if (operand_sharding.IsReplicatedOrSingleDevice() ||
      updates_sharding.IsReplicatedOrSingleDevice()) {
    return {};
  }

  std::vector<int64_t> conflict_dims;
  if (operand_sharding.IsTiled() && updates_sharding.IsTiled()) {
    auto operand_named = HloSharding::ToNamedSharding(operand_sharding);
    auto updates_named = HloSharding::ToNamedSharding(updates_sharding);
    if (operand_named.mesh().device_assignment().dimensions() !=
        updates_named.mesh().device_assignment().dimensions()) {
      return {};
    }
    for (int64_t reduction_dim : reduction_update_dims) {
      bool has_conflict = false;
      for (int64_t operand_dim : dnums.scatter_dims_to_operand_dims()) {
        auto operand_axes = operand_named.dim_sharding(operand_dim).axes();
        auto updates_axes = updates_named.dim_sharding(reduction_dim).axes();
        for (const auto& op_axis : operand_axes) {
          for (const auto& up_axis : updates_axes) {
            if (op_axis == up_axis) {
              has_conflict = true;
            }
          }
        }
      }
      if (has_conflict) {
        conflict_dims.push_back(reduction_dim);
      }
    }
  }
  return conflict_dims;
}

absl::StatusOr<HloInstruction*> PartitionScatterIndexPassthroughDimensions(
    const HloScatterInstruction* scatter, std::vector<PartitionedHlo> operands,
    PartitionedHlo indices, std::vector<PartitionedHlo> updates,
    const Shape& output_shape, const HloSharding& output_sharding,
    absl::Span<const int64_t> slice_sizes, SpmdPartitioningVisitor* visitor,
    bool allow_recursive) {
  // Perform clean up actions upon exiting function scope.
  absl::InlinedVector<std::function<void()>, 3> clean_ups;
  absl::Cleanup cleaner = [&clean_ups] {
    for (auto& clean_up : clean_ups) {
      clean_up();
    }
  };

  SpmdBuilder* b = visitor->builder();
  // Parse non-variadic computation only. Variadic case will be replicated.
  const hlo_sharding_util::GatherScatterDims index_passthrough_dims =
      hlo_sharding_util::GetGatherScatterIndexPassThroughDims(
          *scatter, visitor->call_graph());

  std::vector<int64_t> conflict_dims;
  if (allow_recursive) {
    for (size_t i = 0; i < operands.size(); ++i) {
      auto curr_dims = GetScatterOperandReductionConflictDims(
          scatter, operands[i].hlo(), updates[i].hlo());
      for (auto dim : curr_dims) {
        if (!absl::c_linear_search(conflict_dims, dim)) {
          conflict_dims.push_back(dim);
        }
      }
    }
    for (size_t i = 0; i < updates.size(); ++i) {
      if (updates[i].sharding().IsTiled()) {
        auto new_sharding =
            hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(
                updates[i].sharding(), conflict_dims);
        updates[i] = updates[i].Reshard(new_sharding);
      }
    }
  }

  // Improve indices sharding from the update sharding.
  HloSharding indices_sharding = indices.sharding();
  if (hlo_sharding_util::MergeShardingIfCompatible(
          hlo_sharding_util::PropagateShardingAlongDimsAndReplicateOthers(
              updates[0].sharding(), index_passthrough_dims.output_dims,
              index_passthrough_dims.indices_dims, indices.num_dimensions()),
          &indices_sharding)) {
    indices = ReshardScatterIndices(
        indices, operands[0].base_shape(), operands[0].sharding(),
        scatter->scatter_dimension_numbers().scatter_dims_to_operand_dims(),
        indices_sharding, b);
  }

  HloSharding passthrough_sharding =
      hlo_sharding_util::PropagateShardingAlongDimsAndReplicateOthers(
          indices.sharding(), index_passthrough_dims.indices_dims,
          index_passthrough_dims.output_dims,
          scatter->scatter_updates()[0]->shape().dimensions().size());
  if (passthrough_sharding.IsReplicatedOrSingleDevice()) {
    return nullptr;
  }
  hlo_sharding_util::MergeShardingIfCompatible(
      hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(
          updates[0].sharding(), index_passthrough_dims.output_dims),
      &passthrough_sharding);
  const GroupedSharding update_grouped = hlo_sharding_util::GroupShardingOnDims(
      passthrough_sharding, index_passthrough_dims.output_dims);
  // See if we can group partially replicated dimensions from the operand
  // otherwise replicate it.
  const int64_t num_groups =
      indices.sharding().NumTiles(index_passthrough_dims.indices_dims);
  const int64_t num_tiles = indices.sharding().TotalNumTiles();
  const GroupedSharding operand_grouped = AlignGroupsWith(
      hlo_sharding_util::GroupShardingOnReplicatedDim(
          operands[0].sharding(), num_groups, num_tiles,
          operands[0].num_dimensions(),
          ScatterOperandDimsByPriority(operands[0], scatter, slice_sizes)),
      update_grouped);
  const GroupedSharding indices_grouped = AlignGroupsWith(
      hlo_sharding_util::GroupShardingOnDims(
          indices.sharding(), index_passthrough_dims.indices_dims),
      update_grouped);
  const GroupedSharding& output_grouped = operand_grouped;
  PartitionedHlo per_group_operand =
      PerGroupPartitionedHlo(operands[0], operand_grouped, b, clean_ups);

  HloInstruction* select_operand =
      SelectOperandForScatterIndexPassthroughDimensions(
          scatter, indices, per_group_operand,
          index_passthrough_dims.indices_dims, b);
  if (select_operand == nullptr) {
    return nullptr;
  }

  PartitionedHlo new_operand =
      per_group_operand.CloneWithNewHlo(select_operand);
  std::vector<PartitionedHlo> per_group_new_operands = {new_operand};
  std::vector<PartitionedHlo> per_group_updates = {
      PerGroupPartitionedHlo(updates[0], update_grouped, b, clean_ups)};
  PartitionedHlo per_group_indices = PerGroupPartitionedHlo(
      indices, indices_grouped, b, clean_ups,
      /*pad_value=*/
      LiteralUtil::CreateR0(indices.base_shape().element_type(), -1));
  auto pshape = MaybeGetTuplePerGroupBaseShape(output_grouped, output_shape);
  ABSL_ASSIGN_OR_RETURN(
      HloInstruction * pscatter,
      PartitionScatter(
          scatter, per_group_new_operands, per_group_indices, per_group_updates,
          pshape,
          HloSharding::Single(scatter->shape(), output_grouped.sharding),
          slice_sizes, visitor, allow_recursive));
  // Reduce along passthrough_sharding so replica groups match the operand and
  // update shards aligned to update_grouped.
  auto all_reduce = operands[0].state().partitioner->AllReduceAlongShardingDims(
      b, pscatter, passthrough_sharding, indices.state().next_channel_id,
      index_passthrough_dims.output_dims,
      operands[0].state().collective_ops_creator,
      operands[0].state().module->AddEmbeddedComputation(
          scatter->to_apply()->Clone()));
  all_reduce->set_sharding(hlo_sharding_util::UngroupSharding(output_grouped));
  if (allow_recursive) {
    VLOG(5) << "[Scatter partitioning]: Partitioned as index passthrough";
  }
  return PartitionedHlo(all_reduce, output_shape, operands[0].state())
      .Reshard(output_sharding)
      .hlo();
}

// Partition a Scatter when its sliced in a dimension in the operand that is
// trivially sliced (sliced with slice size of 1).
absl::StatusOr<HloInstruction*> PartitionScatterTrivialSlicedOperandDimensions(
    const HloScatterInstruction* scatter, std::vector<PartitionedHlo> operands,
    PartitionedHlo indices, std::vector<PartitionedHlo> updates,
    const Shape& output_shape, const HloSharding& output_sharding,
    absl::Span<const int64_t> slice_sizes, SpmdPartitioningVisitor* visitor,
    bool allow_recursive) {
  // Perform clean up actions upon exiting function scope.
  absl::InlinedVector<std::function<void()>, 3> clean_ups;
  absl::Cleanup cleaner = [&clean_ups] {
    for (auto& clean_up : clean_ups) {
      clean_up();
    }
  };

  SpmdBuilder* b = visitor->builder();
  const auto& dnums = scatter->scatter_dimension_numbers();
  if (std::optional<std::vector<int64_t>> trivial_slice_dims =
          GatherScatterOperandPartitionedOnTrivialSliceDims(
              operands[0], dnums.scatter_dims_to_operand_dims(), slice_sizes)) {
    // Operand is sharded on trivial slice dims (update slice size 1). We can
    // adjust the indices on each partition by subtracting the offsets. Then
    // we execute a scatter on full updated indices, and out-of-bound accesses
    // will have no effect on the result as guaranteed by the scatter
    // semantics.
    const int64_t num_groups =
        operands[0].sharding().NumTiles(*trivial_slice_dims);
    const int64_t num_tiles = operands[0].sharding().TotalNumTiles();
    const GroupedSharding operand_grouped =
        hlo_sharding_util::GroupShardingOnDims(operands[0].sharding(),
                                               *trivial_slice_dims);
    // See if we can group partially replicated dimensions from the indices
    // otherwise replicate it.
    GroupedSharding indices_grouped = AlignGroupsWith(
        hlo_sharding_util::GroupShardingOnReplicatedDim(
            indices.sharding(), num_groups, num_tiles, indices.num_dimensions(),
            ScatterIndexDimsByPriority(scatter)),
        operand_grouped);
    // See if we can group partially replicated dimensions from the updates
    // otherwise replicate it.
    GroupedSharding update_grouped = AlignGroupsWith(
        hlo_sharding_util::GroupShardingOnReplicatedDim(
            updates[0].sharding(), num_groups, num_tiles,
            updates[0].num_dimensions(),
            ScatterUpdateDimsByPriority(updates[0].base_shape(), operands[0],
                                        scatter, slice_sizes)),
        operand_grouped);
    // For index and update sharding, if one is grouped partially but the
    // other is replicated, pass through the partially grouped sharding to the
    // other one.
    if (!indices_grouped.sharding.IsReplicatedOrSingleDevice() &&
        update_grouped.sharding.IsReplicatedOrSingleDevice()) {
      const HloSharding new_update_sharding =
          hlo_sharding_util::ScatterUpdateShardingFromIndex(indices.sharding(),
                                                            scatter);
      update_grouped = AlignGroupsWith(
          hlo_sharding_util::GroupShardingOnReplicatedDim(
              new_update_sharding, num_groups, num_tiles,
              output_shape.dimensions().size(),
              ScatterUpdateDimsByPriority(updates[0].base_shape(), operands[0],
                                          scatter, slice_sizes)),
          operand_grouped);
    }
    if (indices_grouped.sharding.IsReplicatedOrSingleDevice() &&
        !update_grouped.sharding.IsReplicatedOrSingleDevice()) {
      const HloSharding new_indices_sharding =
          hlo_sharding_util::ScatterIndexShardingFromUpdate(
              updates[0].sharding(), scatter);
      indices_grouped = AlignGroupsWith(
          hlo_sharding_util::GroupShardingOnReplicatedDim(
              new_indices_sharding, num_groups, num_tiles,
              indices.num_dimensions(), ScatterIndexDimsByPriority(scatter)),
          operand_grouped);
    }
    const GroupedSharding& output_grouped = operand_grouped;
    // Reshard indices to its intended sharding before adjusting.
    indices = ReshardScatterIndices(
        indices, operands[0].base_shape(), operands[0].sharding(),
        dnums.scatter_dims_to_operand_dims(),
        hlo_sharding_util::UngroupSharding(indices_grouped), b);
    indices = scatter->indices_are_sorted() ? ClampSorted(operands[0], indices)
                                            : indices;
    HloInstruction* indices_min;
    std::tie(indices_min, std::ignore) =
        IndexBoundsForGatherScatterOperandPartitionedOnTrivialSliceDims(
            operands[0], indices, operands[0].state().partition_id,
            dnums.scatter_dims_to_operand_dims(), *trivial_slice_dims,
            dnums.index_vector_dim(), b);
    auto adjusted_indices = b->AddInstruction(HloInstruction::CreateBinary(
        indices.hlo()->shape(), HloOpcode::kSubtract, indices.hlo(),
        indices_min));
    PartitionedHlo new_indices = indices.CloneWithNewHlo(adjusted_indices);
    std::vector<PartitionedHlo> per_group_operands =
        PerGroupPartitionedHlos(operands, operand_grouped, b, clean_ups);
    std::vector<PartitionedHlo> per_group_updates =
        PerGroupPartitionedHlos(updates, update_grouped, b, clean_ups);
    PartitionedHlo per_group_new_indices = PerGroupPartitionedHlo(
        new_indices, indices_grouped, b, clean_ups,
        /*pad_value=*/
        LiteralUtil::CreateR0(new_indices.base_shape().element_type(), -1));
    auto pshape = MaybeGetTuplePerGroupBaseShape(output_grouped, output_shape);
    ABSL_ASSIGN_OR_RETURN(
        HloInstruction * pscatter,
        PartitionScatter(
            scatter, per_group_operands, per_group_new_indices,
            per_group_updates, pshape,
            HloSharding::Single(scatter->shape(), output_grouped.sharding),
            slice_sizes, visitor, allow_recursive));
    pscatter->set_sharding(HloSharding::Single(
        pscatter->shape(), hlo_sharding_util::UngroupSharding(output_grouped)));
    if (allow_recursive) {
      VLOG(5) << "[Scatter partitioning]: Partitioned as trivially sliced "
                 "operand";
    }
    return PartitionedHlo(pscatter, output_shape, operands[0].state())
        .Reshard(output_sharding)
        .hlo();
  }
  return nullptr;
}

// Returns a full list of partitioning methods used for scatter.
std::vector<std::pair<decltype(PartitionScatter)*, absl::string_view>>
ScatterPartitionMethods() {
  return {{PartitionScatterExplicitBatchDimensions,
           "PartitionScatterExplicitBatchDimensions"},
          {PartitionScatterIndexParallelDimensions,
           "PartitionScatterIndexParallelDimensions"},
          {PartitionScatterOperandPassthroughDimensions,
           "PartitionScatterOperandPassthroughDimensions"},
          {PartitionScatterTrivialSlicedOperandDimensions,
           "PartitionScatterTrivialSlicedOperandDimensions"},
          {PartitionScatterIndexPassthroughDimensions,
           "PartitionScatterIndexPassthroughDimensions"}};
}

// Helper function to get the actual scatter partitioning method
decltype(PartitionScatter)* GetScatterPartitionMethod(
    GatherScatterPartitioningMethod method) {
  switch (method) {
    case GatherScatterPartitioningMethod::kExplicitBatch:
      return PartitionScatterExplicitBatchDimensions;
    case GatherScatterPartitioningMethod::kIndexParallel:
      return PartitionScatterIndexParallelDimensions;
    case GatherScatterPartitioningMethod::kOperandPassthrough:
      return PartitionScatterOperandPassthroughDimensions;
    case GatherScatterPartitioningMethod::kTrivialSlicedOperand:
      return PartitionScatterTrivialSlicedOperandDimensions;
    case GatherScatterPartitioningMethod::kIndexPassthrough:
      return PartitionScatterIndexPassthroughDimensions;
    default:
      return PartitionScatterIndexParallelDimensions;
  }
}

// Estimates the memory and communication for each partitioning methods for
// scatter.
std::pair<int64_t, int64_t> ScatterPartitionMethodCostModel(
    decltype(PartitionScatter)* partition_method,
    const HloScatterInstruction* scatter,
    const std::vector<PartitionedHlo>& operands, const PartitionedHlo& indices,
    const std::vector<PartitionedHlo>& updates, const Shape& output_shape,
    const HloSharding& output_sharding, absl::Span<const int64_t> slice_sizes,
    SpmdPartitioningVisitor* visitor) {
  if (absl::c_any_of(
          visitor->options().preferred_scatter_partition_methods,
          [&](const GatherScatterPartitioningMethod& preferred_method) {
            return GetScatterPartitionMethod(preferred_method) ==
                   partition_method;
          })) {
    // Always prioritize index parallel partitioning, and assume it has zero
    // cost.
    return {0, 0};
  }
  return EvaluatePartitionCost(scatter, partition_method, scatter, operands,
                               indices, updates, output_shape, output_sharding,
                               slice_sizes, visitor,
                               /*allow_recursive=*/false)
      .value();
}

// Returns a full list of partitioning methods for scatter ordered by the
// estimated partitioning cost from low to high.
// TODO(b/245443033): Take recursion of gather/scatter partitioning into
// consideration of the cost model.
std::vector<decltype(PartitionScatter)*> ScatterPartitionMethodsOrderedByCost(
    const HloScatterInstruction* scatter,
    const std::vector<PartitionedHlo>& operands, const PartitionedHlo& indices,
    const std::vector<PartitionedHlo>& updates, const Shape& output_shape,
    const HloSharding& output_sharding, absl::Span<const int64_t> slice_sizes,
    SpmdPartitioningVisitor* visitor) {
  std::vector<decltype(PartitionScatter)*> ordered_partition_methods;
  absl::flat_hash_map<decltype(PartitionScatter)*, std::pair<int64_t, int64_t>>
      partition_method_costs;
  auto scatter_partition_methods = ScatterPartitionMethods();
  for (auto [partition_method, method_name] : scatter_partition_methods) {
    auto [memory_cost, communication_cost] = ScatterPartitionMethodCostModel(
        partition_method, scatter, operands, indices, updates, output_shape,
        output_sharding, slice_sizes, visitor);

    VLOG(5) << method_name << " has memory cost of " << memory_cost
            << " bytes and communication cost of " << communication_cost
            << " bytes";
    partition_method_costs.emplace(
        partition_method, std::make_pair(memory_cost, communication_cost));
    ordered_partition_methods.push_back(partition_method);
  }
  absl::c_stable_sort(
      ordered_partition_methods,
      [&](decltype(PartitionScatter)* lhs, decltype(PartitionScatter)* rhs) {
        return partition_method_costs[lhs] < partition_method_costs[rhs];
      });
  VLOG(5) << "Scatter partitioning methods(ordered by cost):";
  for (auto partition_method : ordered_partition_methods) {
    VLOG(5) << "  "
            << absl::c_find_if(scatter_partition_methods,
                               [&](const std::pair<decltype(PartitionScatter)*,
                                                   absl::string_view>& p) {
                                 return p.first == partition_method;
                               })
                   ->second;
  }
  return ordered_partition_methods;
}

// Clears `indices_are_sorted` when uneven padding on unsigned scatter indices
// injects maximal unsigned sentinels ahead of valid local indices.
bool IndicesStaySorted(const HloScatterInstruction* s, const Shape& sh) {
  const Shape& orig = s->scatter_indices()->shape();
  for (int64_t i = 0; i < orig.dimensions().size(); ++i) {
    if (sh.dimensions(i) > 0 && orig.dimensions(i) % sh.dimensions(i) != 0) {
      const HloInstruction* op = s->scatter_operands()[0];
      const auto& d = s->scatter_dimension_numbers();
      return s->indices_are_sorted() &&
             (ShapeUtil::ElementIsSigned(orig) ||
              (sh.element_type() == S64 &&
               IndicesNeedWidenToS64(
                   orig.element_type(), op->shape(),
                   op->sharding_or_default(HloSharding::Replicate()),
                   d.scatter_dims_to_operand_dims())));
    }
  }
  return s->indices_are_sorted();
}

absl::StatusOr<HloInstruction*> PartitionScatter(
    const HloScatterInstruction* scatter, std::vector<PartitionedHlo> operands,
    PartitionedHlo indices, std::vector<PartitionedHlo> updates,
    const Shape& output_shape, const HloSharding& output_sharding,
    absl::Span<const int64_t> slice_sizes, SpmdPartitioningVisitor* visitor,
    bool allow_recursive) {
  HloInstruction* partitioned_scatter;
  if (allow_recursive) {
    for (auto partition_method : ScatterPartitionMethodsOrderedByCost(
             scatter, operands, indices, updates, output_shape, output_sharding,
             slice_sizes, visitor)) {
      ABSL_ASSIGN_OR_RETURN(partitioned_scatter,
                       partition_method(scatter, operands, indices, updates,
                                        output_shape, output_sharding,
                                        slice_sizes, visitor, allow_recursive));
      if (partitioned_scatter) {
        return partitioned_scatter;
      }
    }
  }
  std::vector<HloInstruction*> operand_hlos, update_hlos;
  absl::c_transform(operands, std::back_inserter(operand_hlos),
                    [](PartitionedHlo phlo) { return phlo.Replicate().hlo(); });
  absl::c_transform(updates, std::back_inserter(update_hlos),
                    [](PartitionedHlo phlo) { return phlo.Replicate().hlo(); });
  HloInstruction* new_scatter =
      visitor->builder()->AddInstruction(HloInstruction::CreateScatter(
          MaybeMakeTupleShape(operand_hlos), operand_hlos,
          indices.Replicate().hlo(), update_hlos,
          operands[0].state().module->AddEmbeddedComputation(
              scatter->to_apply()->Clone()),
          scatter->scatter_dimension_numbers(),
          IndicesStaySorted(scatter, indices.base_shape()),
          scatter->unique_indices()));
  new_scatter->set_frontend_attributes(scatter->frontend_attributes());
  new_scatter->set_sharding(
      HloSharding::Replicate().NormalizeTupleSharding(new_scatter->shape()));
  new_scatter =
      PartitionedHlo(new_scatter, new_scatter->shape(), operands[0].state())
          .Reshard(output_sharding)
          .hlo();
  return new_scatter;
}

}  // namespace

absl::Status SpmdPartitioningVisitor::HandleScatterWithoutConflicts(
    HloInstruction* hlo) {
  auto scatter = Cast<HloScatterInstruction>(hlo);
  const ScatterDimensionNumbers& dnums = scatter->scatter_dimension_numbers();

  PartitionedHlo indices = GetPartitionedHlo(scatter->scatter_indices());
  std::vector<PartitionedHlo> operands, updates;
  operands.reserve(scatter->scatter_operands().size());
  updates.reserve(scatter->scatter_updates().size());
  absl::c_transform(
      scatter->scatter_operands(), std::back_inserter(operands),
      [this](HloInstruction* hlo) { return GetPartitionedHlo(hlo); });
  absl::c_transform(
      scatter->scatter_updates(), std::back_inserter(updates),
      [this](HloInstruction* hlo) { return GetPartitionedHlo(hlo); });

  for (PartitionedHlo& update : updates) {
    if (absl::c_any_of(operands, [&](const PartitionedHlo& operand) {
          return update.hlo() == operand.hlo();
        })) {
      update = MakeACopyAndReturnItsPartitionedHlo(update, builder());
    }
  }

  if (absl::c_any_of(operands,
                     [&](const PartitionedHlo& operand) {
                       return indices.hlo() == operand.hlo();
                     }) ||
      absl::c_any_of(updates, [&](const PartitionedHlo& update) {
        return indices.hlo() == update.hlo();
      })) {
    indices = MakeACopyAndReturnItsPartitionedHlo(indices, builder());
  }

  // Reshard indices with -1 padding, which will have no effect on the result as
  // guaranteed by the scatter semantics.
  if (IndicesNeedWidenToS64(indices.base_shape().element_type(),
                            operands[0].base_shape(), operands[0].sharding(),
                            dnums.scatter_dims_to_operand_dims())) {
    indices = WidenIndicesToS64(indices, builder());
  }
  HloSharding indices_sharding = indices.sharding();
  for (int64_t i = 0; i < indices.num_dimensions(); ++i) {
    if (indices.base_shape().dimensions(i) !=
        indices_sharding.dimension(i) * indices.hlo()->shape().dimensions(i)) {
      indices = indices.Replicate().Reshard(
          indices_sharding,
          /*pad_value=*/LiteralUtil::CreateR0(
              indices.base_shape().element_type(), -1));
      break;
    }
  }

  SpmdBuilder* b = builder();

  std::vector<int64_t> partitioned_inserted_window_dims;
  for (int64_t dim : dnums.inserted_window_dims()) {
    if (operands[0].sharding().dimension(dim) > 1) {
      // TODO(b/496605332). inserted_window_dims may not be in
      // scatter_dims_to_operand_dims.
      CHECK(absl::c_linear_search(dnums.scatter_dims_to_operand_dims(), dim));
      partitioned_inserted_window_dims.push_back(dim);
    }
  }
  if (!partitioned_inserted_window_dims.empty()) {
    indices = scatter->indices_are_sorted() ? ClampSorted(operands[0], indices)
                                            : indices;
    HloInstruction* indices_min;
    std::tie(indices_min, std::ignore) =
        IndexBoundsForGatherScatterOperandPartitionedOnTrivialSliceDims(
            operands[0], indices, operands[0].state().partition_id,
            dnums.scatter_dims_to_operand_dims(),
            partitioned_inserted_window_dims, dnums.index_vector_dim(), b);
    HloInstruction* adjusted_indices =
        b->AddInstruction(HloInstruction::CreateBinary(
            indices.hlo()->shape(), HloOpcode::kSubtract, indices.hlo(),
            indices_min));
    indices = indices.CloneWithNewHlo(adjusted_indices);
  }

  // Shardy treats every batch dimension outside `scatter_indices_batching_dims`
  // as an implicit batching reduction dimension, including iota indices.
  const hlo_sharding_util::GatherScatterDims index_passthrough_dims =
      hlo_sharding_util::GetGatherConnectedDimsAcrossIndicesAndOutput(
          indices.num_dimensions(), dnums.index_vector_dim(),
          updates[0].num_dimensions(), dnums.update_window_dims(),
          dnums.scatter_indices_batching_dims());

  HloInstruction* select_operand = nullptr;
  if (indices.sharding().NumTiles(index_passthrough_dims.indices_dims) != 1 ||
      updates[0].sharding().NumTiles(index_passthrough_dims.output_dims) != 1) {
    select_operand = SelectOperandForScatterIndexPassthroughDimensions(
        scatter, indices, operands[0], index_passthrough_dims.indices_dims, b);
    if (!select_operand) {
      return absl::InternalError(
          "Failed to find a reduction identity for sharded scatter implicit "
          "batching dimensions. This indicates a mismatch between Shardy "
          "sharding rules and the GSPMD partitioner.");
    }
  }

  if (select_operand) {
    operands[0] = operands[0].CloneWithNewHlo(select_operand);
  }

  std::vector<HloInstruction*> operand_hlos, update_hlos;
  absl::c_transform(operands, std::back_inserter(operand_hlos),
                    [](PartitionedHlo phlo) { return phlo.hlo(); });
  absl::c_transform(updates, std::back_inserter(update_hlos),
                    [](PartitionedHlo phlo) { return phlo.hlo(); });

  HloInstruction* pscatter = b->AddInstruction(HloInstruction::CreateScatter(
      MaybeMakeTupleShape(operand_hlos), operand_hlos, indices.hlo(),
      update_hlos,
      operands[0].state().module->AddEmbeddedComputation(
          scatter->to_apply()->Clone()),
      dnums, IndicesStaySorted(scatter, indices.hlo()->shape()),
      scatter->unique_indices()));
  pscatter->set_frontend_attributes(scatter->frontend_attributes());
  pscatter->set_sharding(HloSharding::Single(
      pscatter->shape(), hlo->sharding().IsTuple()
                             ? hlo->sharding().tuple_elements()[0]
                             : hlo->sharding()));

  HloInstruction* result = pscatter;
  if (select_operand) {
    result = operands[0].state().partitioner->AllReduceAlongShardingDims(
        b, result, indices.sharding(), indices.state().next_channel_id,
        index_passthrough_dims.indices_dims,
        operands[0].state().collective_ops_creator,
        operands[0].state().module->AddEmbeddedComputation(
            scatter->to_apply()->Clone()));
  }

  SetPartitionedHlo(hlo, result);
  return absl::OkStatus();
}

absl::Status SpmdPartitioningVisitor::HandleScatter(HloInstruction* hlo) {
  if (hlo->sharding().IsSingleDevice()) {
    return DefaultAction(hlo);
  }

  if (!options_.need_resolve_conflicts) {
    return HandleScatterWithoutConflicts(hlo);
  }

  const auto scatter = Cast<HloScatterInstruction>(hlo);
  // Check all operands have the same shapes and shardings, and all updates have
  // the same shapes and shardings, and live with this assumption during scatter
  // partitioning.
  std::vector<PartitionedHlo> operands, updates;
  absl::c_transform(
      scatter->scatter_operands(), std::back_inserter(operands),
      [this](HloInstruction* hlo) { return GetPartitionedHlo(hlo); });
  if (!absl::c_all_of(operands, [&](const PartitionedHlo& operand) {
        return operand.sharding() == operands[0].sharding() &&
               operand.base_shape() == operands[0].base_shape();
      })) {
    std::vector<HloSharding> shardings;
    absl::c_transform(operands, std::back_inserter(shardings),
                      [](const PartitionedHlo& instruction) {
                        return instruction.sharding();
                      });
    HloSharding common_sharding =
        hlo_sharding_util::FindCommonSharding(shardings);
    absl::c_for_each(operands, [&](PartitionedHlo& operand) {
      operand = operand.Reshard(common_sharding);
    });
  }
  absl::c_transform(
      scatter->scatter_updates(), std::back_inserter(updates),
      [this](HloInstruction* hlo) { return GetPartitionedHlo(hlo); });
  for (PartitionedHlo& update : updates) {
    if (absl::c_any_of(operands, [&](const PartitionedHlo& operand) {
          return update.hlo() == operand.hlo();
        })) {
      update = MakeACopyAndReturnItsPartitionedHlo(update, builder());
    }
  }
  if (!absl::c_all_of(updates, [&](const PartitionedHlo& update) {
        return update.sharding() == updates[0].sharding() &&
               update.base_shape() == updates[0].base_shape();
      })) {
    std::vector<HloSharding> shardings;
    absl::c_transform(updates, std::back_inserter(shardings),
                      [](const PartitionedHlo& instruction) {
                        return instruction.sharding();
                      });
    HloSharding common_sharding =
        hlo_sharding_util::FindCommonSharding(shardings);
    absl::c_for_each(operands, [&](PartitionedHlo& operand) {
      operand = operand.Reshard(common_sharding);
    });
  }
  CHECK_EQ(operands.size(), updates.size());
  CHECK_EQ(operands.size() * 2,
           scatter->to_apply()->parameter_instructions().size());
  HloInstruction* scatter_reduction_root =
      scatter->to_apply()->root_instruction();
  CHECK_EQ(operands.size(),
           scatter_reduction_root->shape().IsTuple()
               ? scatter_reduction_root->shape().tuple_shapes().size()
               : 1);
  auto indices = GetPartitionedHlo(scatter->scatter_indices());
  if (absl::c_any_of(operands,
                     [&](const PartitionedHlo& operand) {
                       return indices.hlo() == operand.hlo();
                     }) ||
      absl::c_any_of(updates, [&](const PartitionedHlo& update) {
        return indices.hlo() == update.hlo();
      })) {
    indices = MakeACopyAndReturnItsPartitionedHlo(indices, builder());
  }
  if (IndicesNeedWidenToS64(indices.base_shape().element_type(),
                            operands[0].base_shape(), operands[0].sharding(),
                            scatter->scatter_dimension_numbers()
                                .scatter_dims_to_operand_dims())) {
    indices = WidenIndicesToS64(indices, builder());
  }
  auto indices_sharding = indices.sharding();
  // Reshard indices with -1 padding, which will have no effect on the result as
  // guaranteed by the scatter semantics.
  for (auto i = 0; i != indices.num_dimensions(); ++i) {
    if (indices.base_shape().dimensions(i) !=
        indices_sharding.dimension(i) * indices.hlo()->shape().dimensions(i)) {
      // Reshard only when we know that some dimension is padded.
      indices = indices.Replicate().Reshard(
          indices_sharding,
          /*pad_value=*/LiteralUtil::CreateR0(
              indices.base_shape().element_type(), -1));
      break;
    }
  }
  std::vector<int64_t> slice_sizes = hlo_sharding_util::GetScatterSliceSize(
      operands[0].base_shape(), updates[0].base_shape(),
      scatter->scatter_dimension_numbers());

  ABSL_ASSIGN_OR_RETURN(
      HloInstruction * pscatter,
      PartitionScatter(scatter, operands, indices, updates, scatter->shape(),
                       scatter->sharding(), slice_sizes, this));
  if (!pscatter) {
    return DefaultAction(hlo);
  }
  SetPartitionedHlo(scatter, pscatter);
  return absl::OkStatus();
}

}  // namespace spmd
}  // namespace xla
