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

#include "xla/hlo/utils/hlo_sharding_util.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iterator>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/types/span.h"
#include "xla/array.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/ir/mesh_and_axis.h"
#include "xla/hlo/ir/named_sharding.h"
#include "xla/hlo/ir/tile_assignment.h"
#include "xla/hlo/utils/hlo_container_util.h"
#include "xla/layout.h"
#include "xla/literal_util.h"
#include "xla/protobuf_util.h"
#include "xla/service/call_graph.h"
#include "xla/service/dot_as_convolution_util.h"
#include "xla/service/gather_scatter_utils.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace hlo_sharding_util {

// Apply the formatting steps to get a shardable shape.
HloInstruction* FormatShape(HloInstruction* data,
                            absl::Span<const FormattingStep> formatting_steps,
                            HloComputation* computation,
                            const OpMetadata* absl_nullable metadata) {
  for (const FormattingStep& step : formatting_steps) {
    switch (step.formatting_opcode) {
      case HloOpcode::kBitcast:
      case HloOpcode::kCopy: {
        data = computation->AddInstruction(HloInstruction::CreateUnary(
            step.output_shape, step.formatting_opcode, data));
        break;
      }
      case HloOpcode::kReshape: {
        data = computation->AddInstruction(
            HloInstruction::CreateReshape(step.output_shape, data));
        break;
      }
      case HloOpcode::kPad: {
        PaddingConfig padding_config;
        for (int64_t i = 0; i < step.output_shape.dimensions().size(); ++i) {
          auto padding_config_dim = padding_config.add_dimensions();
          padding_config_dim->set_edge_padding_low(0);
          padding_config_dim->set_interior_padding(0);
          padding_config_dim->set_edge_padding_high(
              step.output_shape.dimensions(i) - data->shape().dimensions(i));
        }
        HloInstruction* padding =
            step.padding_value
                ? step.padding_value
                : computation->AddInstruction(HloInstruction::CreateConstant(
                      LiteralUtil::Zero(step.output_shape.element_type())));
        data = computation->AddInstruction(HloInstruction::CreatePad(
            step.output_shape, data, padding, padding_config));
        break;
      }
      case HloOpcode::kTranspose: {
        CHECK(step.xpose_permutation.has_value());
        data = computation->AddInstruction(HloInstruction::CreateTranspose(
            step.output_shape, data, *step.xpose_permutation));
        break;
      }
      default:
        LOG(FATAL) << "Unsupported formatting step";
    }
    if (metadata != nullptr) {
      data->set_metadata(*metadata);
    }
  }
  return data;
}

HloInstruction* ReverseFormatShape(
    HloInstruction* data, absl::Span<const FormattingStep> formatting_steps,
    HloComputation* computation, const OpMetadata* absl_nullable metadata) {
  for (int64_t i = formatting_steps.size() - 1; i >= 0; --i) {
    const FormattingStep& step = formatting_steps[i];
    const Shape& previous_shape =
        step.reverse_input_shape ? *step.reverse_input_shape : step.input_shape;
    switch (step.formatting_opcode) {
      case HloOpcode::kBitcast:
      case HloOpcode::kCopy: {
        data = computation->AddInstruction(HloInstruction::CreateUnary(
            previous_shape, step.formatting_opcode, data));
        break;
      }
      case HloOpcode::kReshape: {
        data = computation->AddInstruction(
            HloInstruction::CreateReshape(previous_shape, data));
        break;
      }
      case HloOpcode::kPad: {
        std::vector<int64_t> start_indices(previous_shape.dimensions().size(),
                                           0);
        std::vector<int64_t> strides(previous_shape.dimensions().size(), 1);
        data = computation->AddInstruction(
            HloInstruction::CreateSlice(previous_shape, data, start_indices,
                                        previous_shape.dimensions(), strides));
        break;
      }
      case HloOpcode::kTranspose: {
        CHECK(step.xpose_permutation.has_value());
        std::vector<int64_t> reverse_permutation;
        reverse_permutation.reserve(step.xpose_permutation->size());
        for (int64_t i = 0; i < step.xpose_permutation->size(); ++i) {
          reverse_permutation.push_back(
              absl::c_find(*step.xpose_permutation, i) -
              step.xpose_permutation->begin());
        }
        data = computation->AddInstruction(HloInstruction::CreateTranspose(
            previous_shape, data, reverse_permutation));
        break;
      }
      default:
        LOG(FATAL) << "Unsupported formatting step";
    }
    if (metadata != nullptr) {
      data->set_metadata(*metadata);
    }
  }
  return data;
}

void GatherScatterDims::append(const GatherScatterDims& other) {
  operand_dims.insert(operand_dims.end(), other.operand_dims.begin(),
                      other.operand_dims.end());
  indices_dims.insert(indices_dims.end(), other.indices_dims.begin(),
                      other.indices_dims.end());
  output_dims.insert(output_dims.end(), other.output_dims.begin(),
                     other.output_dims.end());
}

void GatherScatterDims::FillOutputDimsWithIndicesDims(
    int64_t index_vector_dim, absl::Span<const int64_t> offset_or_window_dims) {
  int64_t max_indices_dim =
      *std::max_element(indices_dims.begin(), indices_dims.end());
  absl::flat_hash_map<int64_t, int64_t> indices_dim_to_output_dim;
  for (int64_t indices_dim = 0, output_dim = 0; indices_dim <= max_indices_dim;
       indices_dim++, output_dim++) {
    if (indices_dim == index_vector_dim) {
      indices_dim++;
    }
    while (absl::c_linear_search(offset_or_window_dims, output_dim)) {
      output_dim++;
    }
    indices_dim_to_output_dim[indices_dim] = output_dim;
  }

  CHECK(output_dims.empty());
  output_dims.reserve(indices_dims.size());
  for (int64_t indices_dim : indices_dims) {
    CHECK_NE(indices_dim, index_vector_dim);
    output_dims.push_back(indices_dim_to_output_dim[indices_dim]);
  }
}

namespace {

bool VerifyDimensionAxesAlignment(const NamedSharding& sub_named_sharding,
                                  const NamedSharding& named_sharding) {
  const Mesh& sub_mesh = sub_named_sharding.mesh();
  const Mesh& mesh = named_sharding.mesh();

  for (int64_t i = 0; i < named_sharding.num_dimensions(); ++i) {
    if (!named_sharding.dim_sharding(i).IsPrefixOf(
            sub_named_sharding.dim_sharding(i), mesh, sub_mesh)) {
      return false;
    }
  }
  return true;
}

bool VerifySubTilingDataContainment(const Shape& potential_sharded_shape,
                                    const NamedSharding& potential_subsharding,
                                    const NamedSharding& sharding) {
  // Verify that the data in each tile of the sub-sharding is a subset of the
  // data in the corresponding tile of the sharding.
  for (int64_t i = 0; i < potential_sharded_shape.dimensions().size(); ++i) {
    int64_t shape_dim = potential_sharded_shape.dimensions(i);
    int64_t sub_shards = i < potential_subsharding.num_dimensions()
                             ? potential_subsharding.dimension(i)
                             : 1;
    int64_t shards = i < sharding.num_dimensions() ? sharding.dimension(i) : 1;
    if (sub_shards == shards) {
      continue;
    }
    // Ensures that sub_shards is a multiple of shards.
    int64_t ratio = sub_shards / shards;
    int64_t sub_shard_size = CeilOfRatio(shape_dim, sub_shards);
    int64_t shard_size = CeilOfRatio(shape_dim, shards);

    // If the sub-shards align perfectly with the shards (i.e. no uneven
    // splitting issues), we can skip the detailed element-wise check.
    if (sub_shards % shards == 0 && shard_size == ratio * sub_shard_size) {
      continue;
    }

    for (int64_t j = 0; j < sub_shards; ++j) {
      int64_t sub_start = j * sub_shard_size;
      int64_t sub_end = std::min(shape_dim, (j + 1) * sub_shard_size);
      // Skip sub-shards that are entirely within the padding region.
      if (sub_start >= sub_end) {
        continue;
      }

      // Identify which larger shard this sub-shard belongs to.
      int64_t shard_index = j / ratio;
      int64_t shard_start = shard_index * shard_size;
      int64_t shard_end = std::min(shape_dim, (shard_index + 1) * shard_size);

      // Verify that the sub-shard is strictly contained within the bounds of
      // the parent shard.
      if (sub_start < shard_start || sub_end > shard_end) {
        return false;
      }
    }
  }
  return true;
}

bool IsSubTilingOrEqualNamedSharding(const Shape& potential_sharded_shape,
                                     const NamedSharding& potential_subsharding,
                                     const NamedSharding& sharding) {
  if (sharding.IsReplicatedOrSingleDevice()) {
    return true;
  }
  if (potential_subsharding.IsReplicatedOrSingleDevice()) {
    return false;
  }

  const Mesh& sub_mesh = potential_subsharding.mesh();
  const Mesh& mesh = sharding.mesh();

  if (!potential_subsharding.manual_axes().empty() ||
      !sharding.manual_axes().empty()) {
    return false;
  }
  if (!sub_mesh.DeviceAssignmentEquals(mesh)) {
    return IsSubTilingOrEqualSharding(
        potential_sharded_shape,
        HloSharding::V3ToV2Sharding(potential_subsharding),
        HloSharding::V3ToV2Sharding(sharding));
  }

  CHECK_EQ(potential_subsharding.num_dimensions(), sharding.num_dimensions());

  // We implicitly treat the remaining dimensions as unsharded.
  CHECK_LE(potential_subsharding.num_dimensions(),
           potential_sharded_shape.dimensions().size());

  return VerifyDimensionAxesAlignment(potential_subsharding, sharding) &&
         VerifySubTilingDataContainment(potential_sharded_shape,
                                        potential_subsharding, sharding);
}

}  // namespace

bool IsSubTilingOrEqualSharding(const Shape& potential_sharded_shape,
                                const HloSharding& raw_potential_subsharding,
                                const HloSharding& raw_sharding) {
  if (raw_potential_subsharding.UseNamedShardingLeaf() &&
      raw_sharding.UseNamedShardingLeaf()) {
    return IsSubTilingOrEqualNamedSharding(
        potential_sharded_shape, raw_potential_subsharding.named_sharding(),
        raw_sharding.named_sharding());
  }

  HloSharding potential_subsharding =
      raw_potential_subsharding.UseNamedShardingLeaf()
          ? HloSharding::V3ToV2Sharding(
                raw_potential_subsharding.named_sharding())
          : raw_potential_subsharding;
  HloSharding sharding =
      raw_sharding.UseNamedShardingLeaf()
          ? HloSharding::V3ToV2Sharding(raw_sharding.named_sharding())
          : raw_sharding;

  // Some early exit cases.
  // If any manual sharding return false.
  if (potential_subsharding.IsManual() || sharding.IsManual()) {
    return false;
  }
  // If the tile we are comparing with is maximal, then we are guaranteed to be
  // equal or contained in it.
  if (sharding.IsReplicatedOrSingleDevice()) {
    return true;
  }
  // If the subsharding tile is maximal and the sharding we are comparing with
  // is not then it can't be contained.
  if (potential_subsharding.IsReplicatedOrSingleDevice()) {
    return false;
  }
  const int32_t tiled_data_rank = potential_subsharding.TiledDataRank();
  // Different tiled ranks can't be compared (something is wrong, are the
  // shardings for different shapes?)
  if (tiled_data_rank != sharding.TiledDataRank() ||
      tiled_data_rank != potential_sharded_shape.dimensions().size()) {
    return false;
  }

  DimensionVector potential_base_tile(tiled_data_rank);
  DimensionVector base_tile(tiled_data_rank);
  bool shortcut = true;
  int64_t diff_dim_counter = 0;
  DimensionVector reshape_dims(potential_subsharding.dimensions().begin(),
                               potential_subsharding.dimensions().end());
  for (int64_t i = 0; i < tiled_data_rank; ++i) {
    const auto shape_i = potential_sharded_shape.dimensions(i);
    const auto p_tile_dim_i = potential_subsharding.dimension(i);
    const auto s_tile_dim_i = sharding.dimension(i);
    if (p_tile_dim_i < s_tile_dim_i) {
      return false;
    }
    potential_base_tile[i] = CeilOfRatio(shape_i, p_tile_dim_i);
    base_tile[i] = CeilOfRatio(shape_i, s_tile_dim_i);

    if (s_tile_dim_i != 1 &&
        (p_tile_dim_i % s_tile_dim_i != 0 ||
         base_tile[i] % potential_base_tile[i] != 0 ||
         shape_i <= (p_tile_dim_i - 1) * potential_base_tile[i] ||
         shape_i <= (s_tile_dim_i - 1) * base_tile[i])) {
      // The comment below explains this condition.
      shortcut = false;
    }
    if (shortcut && p_tile_dim_i != s_tile_dim_i) {
      reshape_dims[i + diff_dim_counter] = s_tile_dim_i;
      reshape_dims.insert(reshape_dims.begin() + i + diff_dim_counter + 1,
                          p_tile_dim_i / s_tile_dim_i);
      diff_dim_counter++;
    }
  }

  if (shortcut) {
    // In the shortcut, we ensure that (1) p_tile_dim_i is divisible by
    // s_tile_dim_i, (2) base_tile[i] is divisible by potential_base_tile[i],
    // and (3) all devices have raw data of the tensor (a counterexample is that
    // a device may only have paddings). We can use this shortcut to quickly
    // make the decision.
    //
    // s_tile_dim_i == 1 means that it is replicated along dimension i with
    // `sharding`, which is compatible with the shortcut.
    //
    // We cannot extend the shortcut if the condition fails. An example is
    // listed below. Given potential_sharded_shape = [1, 1, 1, ..., 1], the raw
    // data of the tensor is only on the first tile. Thus, we only need to focus
    // on the first tile in the two input shardings.
    if (!sharding.HasPartialReplication()) {
      return potential_subsharding == sharding;
    }

    std::vector<int> perm(reshape_dims.size());
    absl::c_iota(perm, 0);
    for (int64_t i = 0; i < tiled_data_rank; ++i) {
      if (potential_subsharding.dimension(i) != sharding.dimension(i)) {
        auto element = perm[i + 1];
        perm.erase(perm.begin() + i + 1);
        perm.push_back(element);
      }
    }

    auto reshaped_ta = potential_subsharding.tile_assignment()
                           .Reshape(reshape_dims)
                           .Transpose(perm)
                           .Reshape(sharding.dimensions());
    return HloSharding::PartialTile(reshaped_ta).tile_assignment() ==
           sharding.tile_assignment();
  }

  // Use one contiguous storage to reduce allocation overhead.
  auto storage =
      std::make_unique<int32_t[]>(sharding.num_devices() * tiled_data_rank);
  int32_t* storage_cursor = storage.get();
  // Need a map here, because the MPMD partitioner sharding annotations can have
  // non contiguous partition numbers.
  absl::flat_hash_map<int32_t, int32_t*> sharding_offsets;
  sharding_offsets.reserve(sharding.num_devices());
  auto get_sharding_offsets = [&](int64_t device) -> absl::Span<int32_t> {
    auto it = sharding_offsets.find(device);
    if (it == sharding_offsets.end()) {
      bool emplaced;
      std::tie(it, emplaced) = sharding_offsets.emplace(device, storage_cursor);
      DCHECK(emplaced);
      storage_cursor += tiled_data_rank;
    }
    return absl::MakeSpan(it->second, tiled_data_rank);
  };
  // Collect the start offsets for each tile for the sharding we are evaluating
  // against.
  sharding.EachTile([&](absl::Span<const int64_t> indices, int64_t device) {
    auto indices_per_device = get_sharding_offsets(device);
    for (int64_t i = 0; i < tiled_data_rank; ++i) {
      indices_per_device[i] = base_tile[i] * indices[i];
    }
  });
  // Compare the start offsets and the end offset of the tiles for each device.
  auto& potential_ta = potential_subsharding.tile_assignment().array();
  absl::Status ok_if_no_violation = potential_ta.EachStatus(
      [&](absl::Span<const int64_t> indices, int64_t device) -> absl::Status {
        auto sharding_offset = get_sharding_offsets(device);
        for (int j = 0; j < tiled_data_rank; ++j) {
          const int32_t subsharding_offset_j =
              potential_base_tile[j] * indices[j];
          // The subsharding contains data outside of the tile we are comparing
          // against.
          if (subsharding_offset_j < sharding_offset[j]) {
            return Internal("");
          }
          // Skip last tile. It can never go beyond the limit as the shape is
          // the same for both shardings and sometimes there's padding making
          // one of the two limits bigger than the other, but it shouldn't be
          // counted.
          if (subsharding_offset_j + potential_base_tile[j] <=
                  potential_sharded_shape.dimensions(j) &&
              subsharding_offset_j + potential_base_tile[j] >
                  sharding_offset[j] + base_tile[j]) {
            return Internal("");
          }
        }
        return absl::OkStatus();
      });
  return ok_if_no_violation.ok();
}

static bool IsLeafShardingMoreSpecific(const HloSharding& lhs,
                                       const HloSharding& rhs) {
  DCHECK(!lhs.IsTuple());
  DCHECK(!rhs.IsTuple());
  // Manual sharding is more specific than tile maximal sharding.
  if (lhs.IsManualLeaf() && rhs.IsReplicatedOrSingleDeviceLeaf()) {
    return true;
  }
  if (lhs.IsManualLeaf() || rhs.IsManualLeaf() || lhs.IsUnreducedLeaf() ||
      rhs.IsUnreducedLeaf() || lhs.IsUnknownLeaf() || rhs.IsUnknownLeaf()) {
    return false;
  }
  if (!rhs.IsReplicatedOrSingleDeviceLeaf()) {
    return lhs.NumTiles() > rhs.NumTiles();
  }
  // If we are not replicated then only tiled (not tile maximal) shardings
  // can improve us.
  // If we are replicated then any non-replicated sharding can improve us.
  return !(rhs.IsReplicatedLeaf() ? lhs.IsReplicatedLeaf()
                                  : lhs.IsReplicatedOrSingleDeviceLeaf());
}

bool IsShardingMoreSpecific(const HloSharding& lhs, const HloSharding& rhs) {
  CHECK_EQ(lhs.IsTuple(), rhs.IsTuple()) << lhs << " <> " << rhs;
  if (lhs.IsTuple()) {
    // For tuples we consider lhs to have a better sharding if none of the
    // elements are worse and at least one element is better then in rhs
    // sharding.
    const auto& lhs_shardings = lhs.tuple_elements();
    const auto& rhs_shardings = rhs.tuple_elements();
    CHECK_EQ(lhs_shardings.size(), rhs_shardings.size());
    bool is_better = false;
    for (int64_t i = 0; i < lhs_shardings.size(); ++i) {
      if (IsShardingMoreSpecific(rhs_shardings[i], lhs_shardings[i])) {
        return false;
      }
      if (IsShardingMoreSpecific(lhs_shardings[i], rhs_shardings[i])) {
        is_better = true;
      }
    }
    return is_better;
  }
  return IsLeafShardingMoreSpecific(lhs, rhs);
}

bool MergeSharding(const HloSharding& to_merge, HloSharding* dst,
                   bool may_combine_partial_sharding) {
  if (to_merge.IsTuple()) {
    CHECK(dst->IsTuple());
    bool changed = false;
    for (int64_t i = 0; i < to_merge.tuple_elements().size(); ++i) {
      changed |=
          MergeSharding(to_merge.tuple_elements()[i], &dst->tuple_elements()[i],
                        may_combine_partial_sharding);
    }
    return changed;
  }

  if (may_combine_partial_sharding && to_merge.HasPartialReplication() &&
      dst->HasPartialReplication() &&
      to_merge.num_devices() == dst->num_devices() &&
      MergeShardingIfCompatible(
          to_merge,
          /*minimum_tiles=*/std::max(to_merge.NumTiles(), dst->NumTiles()) + 1,
          dst)) {
    return true;
  }

  return IsLeafShardingMoreSpecific(*dst, to_merge);
}

bool MergeShardingIfCompatible(const HloSharding& to_merge, HloSharding* dst) {
  return MergeShardingIfCompatible(to_merge,
                                   /*minimum_tiles=*/dst->NumTiles() + 1, dst);
}

namespace {

std::vector<OpMetadata> MergeMetadata(std::vector<OpMetadata> dst,
                                      absl::Span<const OpMetadata> src) {
  dst.reserve(dst.size() + src.size());
  const absl::flat_hash_set<OpMetadata,
                            protobuf_util::ProtobufHashBySerializationFunctor,
                            protobuf_util::HaveSameSerializationFunctor>
      metadata_set(dst.begin(), dst.end());
  absl::c_copy_if(src, std::back_inserter(dst),
                  [&metadata_set](const OpMetadata& data) {
                    return !metadata_set.contains(data);
                  });
  return dst;
}

std::vector<AxisRef> GetUsedAxes(const NamedSharding& sharding,
                                 int64_t exclude_dim,
                                 absl::Span<const AxisRef> common_used_axes) {
  std::vector<AxisRef> axes(common_used_axes.begin(), common_used_axes.end());
  for (int64_t i = 0; i < sharding.dim_shardings().size(); ++i) {
    if (i == exclude_dim) {
      continue;
    }
    axes.insert(axes.end(), sharding.dim_shardings()[i].axes().begin(),
                sharding.dim_shardings()[i].axes().end());
  }
  SortAndMergeAxes(axes, sharding.mesh());
  return axes;
}

// Returns the merged axes if compatible, otherwise std::nullopt.
std::optional<std::vector<AxisRef>> MergeDimensionAxes(
    const NamedSharding::DimensionSharding& src_ds,
    const NamedSharding::DimensionSharding& dst_ds,
    std::vector<AxisRef> used_axes_dst, const Mesh& mesh) {
  // Check if dst extends src.
  if (src_ds.IsPrefixOf(dst_ds, mesh, mesh)) {
    return std::vector<AxisRef>(dst_ds.axes().begin(), dst_ds.axes().end());
  }

  // Check if src strictly extends dst.
  if (dst_ds.IsPrefixOf(src_ds, mesh, mesh)) {
    std::vector<AxisRef> src_axes(src_ds.axes().begin(), src_ds.axes().end());
    bool truncated = TruncateAxesByRemovingOverlaps(src_axes, used_axes_dst);

    bool equals_dst = false;
    if (src_axes.size() == dst_ds.axes().size()) {
      if (src_axes.empty()) {
        equals_dst = true;
      } else if (src_axes.back() == dst_ds.axes().back()) {
        equals_dst = true;
      }
    }

    // If src was truncated down to dst, the shardings are incompatible since
    // src's additional sharding axes conflict with the ones already used in
    // dst.
    if (equals_dst && truncated) {
      return std::nullopt;
    }
    return std::move(src_axes);
  }

  return std::nullopt;
}

bool MergeNamedShardingIfCompatible(const NamedSharding& src,
                                    NamedSharding* dst) {
  if (src.num_dimensions() != dst->num_dimensions()) {
    return false;
  }

  if (src.manual_axes() != dst->manual_axes() ||
      src.unreduced_axes() != dst->unreduced_axes()) {
    return false;
  }

  int64_t rank = src.dim_shardings().size();
  std::vector<NamedSharding::DimensionSharding> new_dim_shardings(rank);

  std::vector<AxisRef> shared_fixed_axes;
  shared_fixed_axes.reserve(dst->manual_axes().size() +
                            dst->unreduced_axes().size() +
                            dst->replicated_axes().size());
  shared_fixed_axes.insert(shared_fixed_axes.end(), dst->manual_axes().begin(),
                           dst->manual_axes().end());
  shared_fixed_axes.insert(shared_fixed_axes.end(),
                           dst->unreduced_axes().begin(),
                           dst->unreduced_axes().end());
  shared_fixed_axes.insert(shared_fixed_axes.end(),
                           dst->replicated_axes().begin(),
                           dst->replicated_axes().end());

  // For each dimension, we want to find a compatible sharding that is as
  // specific as possible (uses more axes). We do this by checking if the
  // axes used in one sharding can extend the axes used in the other,
  // without conflicting with axes used in other dimensions.
  for (int64_t i = 0; i < rank; ++i) {
    std::optional<std::vector<AxisRef>> merged_axes = MergeDimensionAxes(
        src.dim_shardings()[i], dst->dim_shardings()[i],
        GetUsedAxes(*dst, i, shared_fixed_axes), dst->mesh());

    if (!merged_axes) {
      return false;
    }

    bool is_closed = dst->dim_shardings()[i].is_closed();

    new_dim_shardings[i] =
        NamedSharding::DimensionSharding(std::move(*merged_axes), is_closed);
  }

  std::vector<OpMetadata> merged_metadata =
      MergeMetadata(std::move(dst->mutable_metadata()), src.metadata());

  *dst =
      NamedSharding(dst->mesh(), new_dim_shardings,
                    std::vector<AxisRef>(dst->replicated_axes().begin(),
                                         dst->replicated_axes().end()),
                    src.unreduced_axes(), src.manual_axes(), merged_metadata);
  return true;
}

}  // namespace

bool MergeShardingIfCompatible(const HloSharding& to_merge_input,
                               int64_t minimum_tiles, HloSharding* dst) {
  CHECK(!to_merge_input.IsTuple() && !to_merge_input.IsManual() &&
        !dst->IsTuple() && !dst->IsManual());
  if (to_merge_input.IsReplicatedOrSingleDevice()) {
    return false;
  }
  if (dst->IsReplicatedOrSingleDevice()) {
    *dst = to_merge_input;
    return true;
  }

  if (to_merge_input.UseNamedShardingLeaf() && dst->UseNamedShardingLeaf() &&
      to_merge_input.named_sharding().mesh().DeviceAssignmentEquals(
          dst->named_sharding().mesh())) {
    NamedSharding dst_named = dst->named_sharding();
    if (MergeNamedShardingIfCompatible(to_merge_input.named_sharding(),
                                       &dst_named)) {
      *dst = HloSharding(dst_named);
      return true;
    }
    return false;
  }

  HloSharding to_merge =
      to_merge_input.UseNamedShardingLeaf()
          ? HloSharding::V3ToV2Sharding(to_merge_input.named_sharding())
          : to_merge_input;

  if (dst->UseNamedShardingLeaf()) {
    *dst = HloSharding::V3ToV2Sharding(dst->named_sharding());
  }

  if (!dst->HasPartialReplication()) {
    return false;
  }
  if (dst->TiledDataRank() != to_merge.TiledDataRank()) {
    return false;
  }

  const int64_t to_merge_man_dim = to_merge.SubgroupManualDim();
  const int64_t dst_man_dim = dst->SubgroupManualDim();
  if ((to_merge_man_dim >= 0) != (dst_man_dim >= 0)) {
    return false;
  }

  // Combine the tile dimension sizes from dst and to_merge.
  DimensionVector perm_merge(dst->num_dimensions(), -1);
  DimensionVector perm_dst(dst->num_dimensions(), -1);
  int64_t perm_merge_counter = 0;
  int64_t perm_dst_counter = 0;
  DimensionVector merge_old_tile_dim, dst_old_tile_dim;
  DimensionVector merge_new_tile_dim, dst_new_tile_dim;
  DimensionVector merge_new_tile_index, dst_new_tile_index;
  DimensionVector merged_tile_dims;
  merged_tile_dims.reserve(dst->num_dimensions());
  int64_t num_merge_groups = 1;
  int64_t num_dst_groups = 1;
  for (int64_t i = 0; i < to_merge.TiledDataRank(); ++i) {
    int64_t merge_dim = to_merge.dimension(i);
    int64_t dst_dim = dst->dimension(i);
    num_merge_groups *= merge_dim;
    num_dst_groups *= dst_dim;
    if (dst_dim == merge_dim) {
      merge_old_tile_dim.push_back(merge_dim);
      perm_merge[i] = perm_merge_counter++;
      dst_old_tile_dim.push_back(dst_dim);
      perm_dst[i] = perm_dst_counter++;
      merged_tile_dims.push_back(dst_dim);
    } else if (dst_dim == 1) {
      merge_old_tile_dim.push_back(merge_dim);
      perm_merge[i] = perm_merge_counter++;
      dst_new_tile_dim.push_back(merge_dim);
      dst_new_tile_index.push_back(i);
      merged_tile_dims.push_back(merge_dim);
    } else if (merge_dim == 1) {
      merge_new_tile_dim.push_back(dst_dim);
      merge_new_tile_index.push_back(i);
      dst_old_tile_dim.push_back(dst_dim);
      perm_dst[i] = perm_dst_counter++;
      merged_tile_dims.push_back(dst_dim);
    } else {
      return false;
    }
  }

  const int64_t num_devices = to_merge.num_devices();
  const int64_t new_num_tiles = Product(merged_tile_dims);
  if (num_devices % new_num_tiles != 0 || new_num_tiles < minimum_tiles) {
    return false;
  }
  int64_t replication;

  if (to_merge_man_dim >= 0) {
    int64_t man_group_size = to_merge.dimension(to_merge_man_dim);
    if (man_group_size != dst->dimension(dst_man_dim)) {
      return false;
    }
    merge_old_tile_dim.push_back(man_group_size);
    dst_old_tile_dim.push_back(man_group_size);
    perm_merge[to_merge.TiledDataRank()] = perm_merge_counter++;
    perm_dst[to_merge.TiledDataRank()] = perm_dst_counter++;

    merged_tile_dims.push_back(man_group_size);
    num_merge_groups *= man_group_size;
    num_dst_groups *= man_group_size;
    if (num_devices % (new_num_tiles * man_group_size) != 0) {
      return false;
    }
    replication = num_devices / (new_num_tiles * man_group_size);
  } else {
    replication = num_devices / new_num_tiles;
  }

  if (replication > 1) {
    merged_tile_dims.push_back(replication);
  }

  std::optional<TileAssignment> compatible_tile_assignment;
  // We use two methods to find compatible_tile_assignment. The comparisons are
  // listed below.
  // 1. In terms of compilation speed, the first method is usually faster than
  // the second one, especially when the number of devices is large.
  // 2. The first method is friendly to the iota tile assignment. If to_merge or
  // dst has iota tile assignment, the resultant sharding also has iota tile
  // assignment. The second method always generates v1 sharding.
  // 3. The first method can handle the common cases. However, it fails on
  // corner cases, such as the arbitrary device order. Conversely, the second
  // method can handle all cases. Above all, we initially try the first method,
  // and proceed with the second one if the first one fails.

  {
    // In the first method, we use reshape and transpose to generate the
    // compatible tile assignments for the input sharding. Reshape: decompose
    // the input sharding along the replicated dimension. Transpose: assign the
    // decomposed dimensions to the new tiled dimensions.
    auto get_compatible_tile_assignment =
        [&](const HloSharding& sharding, const DimensionVector& old_tile_dims,
            DimensionVector& new_tile_dims, DimensionVector& new_tile_indices,
            DimensionVector& perm,
            const int64_t perm_counter) -> std::vector<TileAssignment> {
      if (!sharding.HasPartialReplication() ||
          sharding.dimension(sharding.SubgroupReplicationDim()) ==
              replication) {
        return {sharding.tile_assignment()};
      }
      if (replication == 1) {
        perm.pop_back();
      } else {
        new_tile_dims.push_back(replication);
        new_tile_indices.push_back(dst->num_dimensions() - 1);
      }

      std::vector<TileAssignment> result;
      DimensionVector iota(new_tile_dims.size());
      absl::c_iota(iota, 0);
      do {
        std::vector<int> local_perm(perm.begin(), perm.end());
        int64_t local_perm_counter = perm_counter;
        DimensionVector reshape_dims(old_tile_dims.begin(),
                                     old_tile_dims.end());
        reshape_dims.reserve(old_tile_dims.size() + new_tile_dims.size());
        for (auto i : iota) {
          reshape_dims.push_back(new_tile_dims[i]);
          local_perm[new_tile_indices[i]] = local_perm_counter++;
        }
        result.push_back(sharding.tile_assignment()
                             .Reshape(reshape_dims)
                             .Transpose(local_perm));
      } while (absl::c_next_permutation(iota));
      return result;
    };

    auto merge_compatible_tile_assignment = get_compatible_tile_assignment(
        to_merge, merge_old_tile_dim, merge_new_tile_dim, merge_new_tile_index,
        perm_merge, perm_merge_counter);
    auto dst_compatible_tile_assignment = get_compatible_tile_assignment(
        *dst, dst_old_tile_dim, dst_new_tile_dim, dst_new_tile_index, perm_dst,
        perm_dst_counter);

    // Find the intersection of merge_compatible_tile_assignment and
    // dst_compatible_tile_assignment, such that the resultant tile assignment
    // is compatible to both to_merge and dst.
    for (const auto& ta1 : dst_compatible_tile_assignment) {
      for (const auto& ta2 : merge_compatible_tile_assignment) {
        if (ta1 == ta2) {
          // Try to get the tile assignment in the iota format
          compatible_tile_assignment = ta1.iota() ? ta1 : ta2;
        }
      }
    }
  }

  // If the first method fails, try the second method, which handles the element
  // in the new tile assignment one by one.
  if (!compatible_tile_assignment.has_value()) {
    Array<int64_t> new_tile_array(merged_tile_dims);
    // Maps from replication group ID to sorted members.
    std::vector<absl::btree_set<int64_t>> merge_group_members(num_merge_groups);
    std::vector<absl::btree_set<int64_t>> dst_group_members(num_dst_groups);
    const int64_t merge_group_size = num_devices / num_merge_groups;
    const int64_t dst_group_size = num_devices / num_dst_groups;
    const auto* merge_begin = to_merge.tile_assignment().array().begin();
    const auto* dst_begin = dst->tile_assignment().array().begin();
    for (int64_t i = 0; i < num_merge_groups; ++i) {
      merge_group_members[i] =
          absl::btree_set<int64_t>{merge_begin + i * merge_group_size,
                                   merge_begin + (i + 1) * merge_group_size};
    }
    for (int64_t i = 0; i < num_dst_groups; ++i) {
      dst_group_members[i] = absl::btree_set<int64_t>{
          dst_begin + i * dst_group_size, dst_begin + (i + 1) * dst_group_size};
    }

    auto get_group_index = [&](absl::Span<const int64_t> tile_indices,
                               const HloSharding& sharding,
                               int64_t manual_dim) {
      int64_t group_id = 0;
      for (int64_t i = 0; i < to_merge.TiledDataRank(); ++i) {
        group_id *= sharding.dimension(i);
        group_id += tile_indices[i];
      }
      if (manual_dim >= 0) {
        group_id *= sharding.dimension(manual_dim);
        group_id += tile_indices[manual_dim];
      }
      return group_id;
    };
    // Try to find the intersection of to_merge and dst replication groups, in
    // order to determine the merged tile assignment.
    absl::Status compatible =
        new_tile_array.EachStatus([&](absl::Span<const int64_t> indices,
                                      int64_t* device) -> absl::Status {
          DimensionVector to_merge_index(to_merge.num_dimensions());
          DimensionVector dst_index(dst->num_dimensions());
          for (int64_t i = 0; i < to_merge.TiledDataRank(); ++i) {
            if (to_merge.dimension(i) == 1) {
              to_merge_index[i] = 0;
            } else {
              to_merge_index[i] = indices[i];
            }
            if (dst->dimension(i) == 1) {
              dst_index[i] = 0;
            } else {
              dst_index[i] = indices[i];
            }
          }
          if (to_merge_man_dim >= 0) {
            to_merge_index[to_merge_man_dim] =
                indices[to_merge.TiledDataRank()];
            dst_index[dst_man_dim] = indices[to_merge.TiledDataRank()];
          }
          if (to_merge.HasPartialReplication()) {
            to_merge_index[to_merge.SubgroupReplicationDim()] = indices.back();
          }
          dst_index[dst->SubgroupReplicationDim()] = indices.back();

          int64_t to_merge_group_id =
              get_group_index(to_merge_index, to_merge, to_merge_man_dim);
          int64_t dst_group_id = get_group_index(dst_index, *dst, dst_man_dim);
          auto& gm1 = merge_group_members[to_merge_group_id];
          auto& gm2 = dst_group_members[dst_group_id];

          // Find the smallest element in the intersection of gm1 and gm2.
          auto it1 = gm1.begin();
          auto it2 = gm2.begin();
          while (it1 != gm1.end() && it2 != gm2.end()) {
            if (*it1 == *it2) {
              *device = *it1;
              gm1.erase(it1);
              gm2.erase(it2);
              return absl::OkStatus();
            }
            if (*it1 < *it2) {
              it1++;
            } else {
              it2++;
            }
          }
          return InvalidArgument("Not compatible");
        });
    if (!compatible.ok()) {
      return false;
    }
    compatible_tile_assignment =
        TileAssignment(std::make_shared<const Array<int64_t>>(new_tile_array));
  }

  std::vector<OpMetadata> merged_metadata =
      MergeMetadata(std::move(dst->metadata()), to_merge.metadata());
  std::vector<OpSharding::Type> subgroup_types;
  if (to_merge_man_dim >= 0) {
    subgroup_types.push_back(OpSharding::MANUAL);
  }
  if (replication > 1) {
    subgroup_types.push_back(OpSharding::REPLICATED);
  }
  *dst = HloSharding::Subgroup(compatible_tile_assignment.value(),
                               subgroup_types, merged_metadata);
  return true;
}

HloSharding FindCommonSharding(absl::Span<const HloSharding> shardings,
                               std::optional<HloSharding> default_sharding) {
  CHECK(!shardings.empty());
  bool all_compatible = true;
  HloSharding common_sharding = shardings[0];
  for (int i = 1; i != shardings.size(); ++i) {
    if (common_sharding != shardings[i] &&
        !MergeShardingIfCompatible(shardings[i], common_sharding.NumTiles(),
                                   &common_sharding)) {
      all_compatible = false;
      break;
    }
  }
  if (all_compatible) {
    return common_sharding;
  }
  // TODO(tongfei): instead of return the first sharding in case not all
  // shardings are compatible, we should find a sharding that's compatible with
  // the most number of shardings instead.
  return default_sharding.has_value() ? default_sharding.value() : shardings[0];
}

HloSharding MoveAndMergeShardingTiles(const HloSharding& sharding,
                                      int64_t source_dim, int64_t target_dim) {
  CHECK(sharding.IsTiled());
  CHECK_NE(source_dim, target_dim);
  CHECK_GE(source_dim, 0);
  CHECK_GE(target_dim, 0);
  CHECK_LT(source_dim, sharding.TiledDataRank());
  CHECK_LT(target_dim, sharding.TiledDataRank());

  if (sharding.UseNamedShardingLeaf()) {
    const NamedSharding& named_sharding = sharding.named_sharding();
    std::vector<NamedSharding::DimensionSharding> new_dim_shardings(
        named_sharding.dim_shardings().begin(),
        named_sharding.dim_shardings().end());

    new_dim_shardings[target_dim].Append(new_dim_shardings[source_dim],
                                         named_sharding.mesh());
    new_dim_shardings[source_dim] = NamedSharding::DimensionSharding();

    return HloSharding(NamedSharding(
        named_sharding.mesh(), std::move(new_dim_shardings),
        named_sharding.replicated_axes(), named_sharding.unreduced_axes(),
        named_sharding.manual_axes(), named_sharding.metadata()));
  }

  // There are 3 steps to move and merge the sharding tiles. Given the sharding
  // with tile assignment [a, b, c, d, e], source_dim = 1, target_dim = 3, the
  // steps are:
  // 1. Reshape the tile assignment to [a, b, c, d, 1, e] by inserting a 1 after
  // the target_dim.
  // 2. Transpose the tile assignment to [a, 1, c, d, b, e] by swapping the
  // source_dim and inserted dim of size 1.
  // 3. Reshape the tile assignment to [a, 1, c, db, e] by merging the
  // target_dim and the swapped source_dim.

  // Step 1. Adding a dummy dim of size 1 after the target_dim.
  std::vector<int64_t> ta_dims_1(sharding.dimensions().begin(),
                                 sharding.dimensions().end());
  ta_dims_1.insert(ta_dims_1.begin() + target_dim + 1, 1);
  TileAssignment new_tile_assignment =
      sharding.tile_assignment().Reshape(ta_dims_1);

  // Step 2. Transpose the tile assignment to swap the source_dim and the
  // inserted dim of size 1.
  std::vector<int> permutation(new_tile_assignment.num_dimensions());
  absl::c_iota(permutation, 0);
  std::swap(permutation[target_dim + 1],
            permutation[source_dim + (source_dim < target_dim ? 0 : 1)]);
  new_tile_assignment = new_tile_assignment.Transpose(permutation);

  // Step 3. Reshape the tile assignment to merge the target_dim and the swapped
  // source_dim.
  std::vector<int64_t> ta_dims_2(new_tile_assignment.dimensions().begin(),
                                 new_tile_assignment.dimensions().end());
  ta_dims_2[target_dim] *= ta_dims_2[target_dim + 1];
  ta_dims_2.erase(ta_dims_2.begin() + target_dim + 1);
  new_tile_assignment = new_tile_assignment.Reshape(ta_dims_2);

  if (sharding.ReplicateOnLastTileDim()) {
    return HloSharding::PartialTile(new_tile_assignment, sharding.metadata());
  }
  return HloSharding::Subgroup(new_tile_assignment, sharding.subgroup_types(),
                               sharding.metadata());
}

HloSharding TransposeSharding(const HloSharding& sharding,
                              absl::Span<const int64_t> dimensions) {
  if (sharding.IsReplicatedOrSingleDevice() || sharding.IsManual()) {
    return sharding;
  }

  if (sharding.UseNamedShardingLeaf()) {
    // For NamedSharding, subgroup dimensions (e.g., for replication) are
    // handled separately from data dimensions. The `dimensions` parameter here
    // only permutes data dimensions, so its size must match the tensor rank.
    // This differs from the tile-based HloSharding format, where subgroup
    // dimensions are part of the tile assignment.
    CHECK_EQ(sharding.num_dimensions(), dimensions.size());

    std::vector<NamedSharding::DimensionSharding> transposed_dim_shardings(
        sharding.num_dimensions());
    for (int64_t i = 0; i < dimensions.size(); ++i) {
      transposed_dim_shardings[i] =
          sharding.named_sharding().dim_sharding(dimensions[i]);
    }
    return HloSharding(NamedSharding(
        sharding.named_sharding().mesh(), transposed_dim_shardings,
        sharding.named_sharding().replicated_axes(),
        sharding.named_sharding().unreduced_axes(),
        sharding.named_sharding().manual_axes(),
        sharding.named_sharding().metadata()));
  }

  std::vector<int> perm_dimensions(dimensions.begin(), dimensions.end());
  // Add subgroup dims if missing.
  if (sharding.TiledDataRank() == dimensions.size()) {
    for (int64_t i = sharding.TiledDataRank(); i < sharding.num_dimensions();
         ++i) {
      perm_dimensions.push_back(i);
    }
  } else {
    CHECK_EQ(sharding.num_dimensions(), dimensions.size());
  }
  auto tile_assignment = sharding.tile_assignment().Transpose(perm_dimensions);
  if (!sharding.ReplicateOnLastTileDim()) {
    std::vector<OpSharding::Type> subgroup_types;
    for (int64_t i = sharding.TiledDataRank(); i < perm_dimensions.size();
         ++i) {
      int64_t src_i = perm_dimensions[i] - sharding.TiledDataRank();
      subgroup_types.push_back(sharding.subgroup_types()[src_i]);
    }
    return HloSharding::Subgroup(tile_assignment, subgroup_types,
                                 sharding.metadata());
  }
  return HloSharding::PartialTile(tile_assignment, sharding.metadata());
}

namespace {

std::optional<HloSharding> ReshapeShardingImpl(
    const Shape& source_shape, const Shape& target_shape,
    const HloSharding& source_sharding,
    std::vector<int64_t>* source_dims_to_replicate = nullptr) {
  // NamedSharding is not supported. There are various behavioral differences
  // between Tiled and potential NamedSharding implementations. See b/485792142
  // for details.
  // Instead of doing sharding conversions here, we convert at call site to
  // avoid multiple conversions.
  CHECK(!source_sharding.UseNamedShardingLeaf());

  if (source_dims_to_replicate != nullptr) {
    source_dims_to_replicate->clear();
  }

  if (source_sharding.IsReplicatedOrSingleDevice() ||
      source_sharding.IsManual()) {
    return source_sharding;
  }

  // In case of a tiled sharding, the reshaped sharding will be valid if the
  // reshape is composed from the following operations:
  // * Adding or removing dimensions with size 1.
  // * Merging consecutive dimensions where only the most major is sharded.
  // * Splitting a dimension to consecutive dimensions.
  // * Any reshaping of unsharded dimensions.
  //
  // Merge and split can happen consecutively on the same dimension, e.g.,
  // f32[1024,256] to f32[128,2048] can be considered that 1024 gets split into
  // 128 and 8, but 8 then gets merged with 256. We use stacks to make
  // supporting such cases easy.
  //
  // If transpose is needed between source and target shapes, we use the GCD of
  // (target_shape_dim, sharding_dim) if source_shape_dim % sharding_dim == 0.
  // For example, given the source_shape f32[6,4], target_shape f32[4,6] and
  // sharding {devices=[6,1]<=[6]}, the output sharding is {devices=[2,1,3]<=[6]
  // last_tile_dim_replicate}.

  int64_t source_rank = source_shape.dimensions().size();
  int64_t target_rank = target_shape.dimensions().size();
  int64_t source_index = -1;
  int64_t target_index = -1;

  int64_t source_size;
  int64_t target_size;
  int64_t source_tile_dim;
  DimensionVector target_tile_dims(target_rank, 1);
  std::vector<int64_t> local_source_dims_to_replicate;

  auto advance_source = [&]() {
    source_index++;
    if (source_index == source_rank) {
      return false;
    }
    source_size = source_shape.dimensions()[source_index];
    source_tile_dim = source_sharding.dimension(source_index);
    return true;
  };
  auto advance_target = [&]() {
    target_index++;
    if (target_index == target_rank) {
      return false;
    }
    target_size = target_shape.dimensions()[target_index];
    return true;
  };

  advance_source();
  advance_target();
  while (source_index < source_rank && target_index < target_rank) {
    int64_t source_dims_product = 1;
    while (source_tile_dim == 1) {
      source_dims_product *= source_size;
      if (!advance_source()) {
        break;
      }
    }
    while (source_dims_product != 1 && source_dims_product % target_size == 0) {
      source_dims_product /= target_size;
      if (!advance_target()) {
        break;
      }
    }
    if (source_index == source_rank || target_index == target_rank ||
        source_dims_product != 1) {
      break;
    }

    if (source_size == target_size) {
      if (target_size != target_shape.dimensions()[target_index] &&
          source_size % source_tile_dim != 0) {
        target_tile_dims[target_index] *=
            std::gcd(source_size, source_tile_dim);
        break;
      }
      target_tile_dims[target_index] *= source_tile_dim;
      advance_source();
      advance_target();
    } else if (target_size == 1) {
      advance_target();
    } else if (source_size == 1) {
      if (source_tile_dim > 1) {
        local_source_dims_to_replicate.push_back(source_index);
      }
      advance_source();
    } else if (source_size % source_tile_dim != 0) {
      // TODO(zixuanjiang): Although we can propagate gcd(source_size,
      // source_tile_dim), we return std::nullopt since the current partitioner
      // reply on that to create halo exchange. Revisit it later.
      return std::nullopt;
    } else {
      int64_t gcd = std::gcd(source_tile_dim, target_size);
      if (gcd == 1) {
        break;
      }

      source_size /= gcd;
      source_tile_dim /= gcd;
      target_size /= gcd;
      target_tile_dims[target_index] *= gcd;
    }
  }

  if (Product(target_tile_dims) == 1) {
    return std::nullopt;
  }

  // If there is a source dimension satisfying (1) size is 1, (2) partition > 1,
  // and (3) there is no corresponding target dimension, we replicate the source
  // sharding along this dimension since the source sharding cannot be
  // propagated along this dimension.
  const HloSharding sharding = PartiallyReplicateTiledShardingOnDims(
      source_sharding, local_source_dims_to_replicate);
  if (source_dims_to_replicate != nullptr) {
    *source_dims_to_replicate = std::move(local_source_dims_to_replicate);
  }

  for (int64_t i = sharding.TiledDataRank(); i < sharding.num_dimensions();
       ++i) {
    target_tile_dims.push_back(
        i == sharding.SubgroupReplicationDim() ? 1 : sharding.dimension(i));
  }

  auto subgroup_types = sharding.subgroup_types();
  auto partially_replicated =
      std::div(sharding.TotalNumTiles(), Product(target_tile_dims));
  CHECK_EQ(partially_replicated.rem, 0);
  if (partially_replicated.quot > 1) {
    if (sharding.ReplicateOnLastTileDim()) {
      target_tile_dims.back() = partially_replicated.quot;
      subgroup_types.push_back(OpSharding::REPLICATED);
    } else if (absl::c_linear_search(subgroup_types, OpSharding::REPLICATED)) {
      target_tile_dims[sharding.SubgroupReplicationDim() -
                       sharding.TiledDataRank() +
                       target_shape.dimensions().size()] =
          partially_replicated.quot;
    } else {
      target_tile_dims.push_back(partially_replicated.quot);
      subgroup_types.push_back(OpSharding::REPLICATED);
    }
  }

  return HloSharding::Subgroup(
      sharding.tile_assignment().Reshape(target_tile_dims), subgroup_types,
      sharding.metadata());
}

}  // namespace

std::optional<HloSharding> ReshapeSharding(const Shape& source_shape,
                                           const Shape& target_shape,
                                           const HloSharding& source_sharding) {
  return ReshapeShardingImpl(source_shape, target_shape, source_sharding);
}

HloSharding PropagateShardingThroughReshape(const Shape& source_shape,
                                            const Shape& target_shape,
                                            const HloSharding& sharding) {
  // NamedSharding is not supported. There are various behavioral differences
  // between Tiled and potential NamedSharding implementations. See b/485792142
  // for details.
  // Instead of doing sharding conversions here, we convert at call site to
  // avoid multiple conversions.
  CHECK(!sharding.UseNamedShardingLeaf());

  if (sharding.IsReplicatedOrSingleDevice() || sharding.IsManual()) {
    return sharding;
  }
  if (sharding.IsManualSubgroup()) {
    auto group =
        GroupShardingOnDims(sharding, {sharding.SubgroupManualDim()}, true);
    HloSharding inner_reshaped = PropagateShardingThroughReshape(
        source_shape, target_shape, group.sharding);
    group.sharding = std::move(inner_reshaped);
    group.data_rank = target_shape.dimensions().size();
    group.group_dims[0] +=
        target_shape.dimensions().size() - source_shape.dimensions().size();
    return UngroupSharding(group);
  }
  // Find intervals of consecutive dimensions that could use ReshapeSharding().
  // then merge the results. We start with the longest interval (whole shape),
  // and if it fails, we find a sub-interval of it or a disjoint interval.
  HloSharding result = HloSharding::Replicate();
  int64_t start_dim = 0;
  while (start_dim < source_shape.dimensions().size()) {
    bool found_compatible = false;
    // For each start_dim, try to use all dims after it. If that fails, reduce
    // the range.
    for (int64_t end_dim = source_shape.dimensions().size();
         end_dim > start_dim; --end_dim) {
      DimensionVector grouped_tiling_dims(source_shape.dimensions().size(), 1);
      for (int64_t i = start_dim; i < end_dim; ++i) {
        grouped_tiling_dims[i] = sharding.dimension(i);
      }
      HloSharding grouped_sharding =
          HloSharding::Tile(TileAssignment(grouped_tiling_dims));
      std::vector<int64_t> replicated_dims;
      if (auto reshaped = ReshapeShardingImpl(
              source_shape, target_shape, grouped_sharding, &replicated_dims)) {
        // Place dimensions replicated inside ReshapeSharding after the kept
        // dimensions of [start_dim, end_dim) to match reshaped's tile order.
        std::vector<int> perm;
        perm.reserve(sharding.num_dimensions());
        for (int64_t i = start_dim; i < end_dim; i++) {
          if (!absl::c_linear_search(replicated_dims, i)) {
            perm.push_back(i);
          }
        }
        absl::c_copy(replicated_dims, std::back_inserter(perm));
        for (int64_t i = 0; i < start_dim; i++) {
          perm.push_back(i);
        }
        for (int64_t i = end_dim; i < sharding.num_dimensions(); i++) {
          perm.push_back(i);
        }

        DimensionVector reshape_dims(reshaped->dimensions().begin(),
                                     reshaped->dimensions().end());
        CHECK_EQ(sharding.num_devices() % Product(reshape_dims), 0);
        int64_t num_replicated_dims =
            sharding.num_devices() / Product(reshape_dims);
        const int64_t diff =
            reshape_dims.size() - target_shape.dimensions().size();
        CHECK(diff == 0 || diff == 1);
        if (diff == 0) {
          reshape_dims.push_back(num_replicated_dims);
        } else {
          reshape_dims.back() *= num_replicated_dims;
        }
        HloSharding ungrouped_sharding = HloSharding::PartialTile(
            sharding.tile_assignment().Transpose(perm).Reshape(reshape_dims));
        if (MergeShardingIfCompatible(ungrouped_sharding, &result)) {
          // If the current interval works, we can skip all dimensions within
          // or before it in future intervals, since they have been considered
          // already. Set start_dim to end_dim to start with the next disjoint
          // interval.
          start_dim = end_dim;
          found_compatible = true;
          break;
        }
      }
    }
    if (!found_compatible) {
      // All sub-intervals with the current start_dim failed. Try the next
      // start_dim.
      start_dim += 1;
    }
  }
  result.metadata() = sharding.metadata();
  return result;
}

HloSharding ReverseSharding(const HloSharding& sharding,
                            absl::Span<const int64_t> dimensions) {
  if (sharding.IsReplicatedOrSingleDevice() || dimensions.empty()) {
    return sharding;
  }

  // Supporting reverse operation on NamedSharding would require reversing
  // mesh's device assignment, creating multiple meshes. Instead it's better to
  // convert to tile-based sharding.
  HloSharding tile_based_sharding =
      sharding.UseNamedShardingLeaf()
          ? HloSharding::V3ToV2Sharding(sharding.named_sharding())
          : sharding;

  Array<int64_t> new_tile_assignment(tile_based_sharding.dimensions());
  new_tile_assignment.Each(
      [&](absl::Span<const int64_t> indices, int64_t* device) {
        std::vector<int64_t> original_indices(indices.begin(), indices.end());
        for (int64_t d : dimensions) {
          original_indices[d] =
              new_tile_assignment.dim(d) - 1 - original_indices[d];
        }
        *device = tile_based_sharding.tile_assignment()(original_indices);
      });
  return tile_based_sharding.ReplicateOnLastTileDim()
             ? HloSharding::PartialTile(new_tile_assignment,
                                        tile_based_sharding.metadata())
             : HloSharding::Subgroup(new_tile_assignment,
                                     tile_based_sharding.subgroup_types(),
                                     tile_based_sharding.metadata());
}

HloSharding PropagateShardingAlongDimsAndReplicateOthers(
    const HloSharding& source_sharding, absl::Span<const int64_t> source_dims,
    absl::Span<const int64_t> target_dims, int64_t target_shape_rank) {
  CHECK_EQ(source_dims.size(), target_dims.size());
  if (source_sharding.IsReplicatedOrSingleDevice() ||
      source_sharding.IsManual()) {
    return source_sharding;
  }

  if (source_sharding.UseNamedShardingLeaf()) {
    std::vector<NamedSharding::DimensionSharding> target_dim_shardings(
        target_shape_rank);
    for (int i = 0; i < source_dims.size(); ++i) {
      target_dim_shardings[target_dims[i]] =
          source_sharding.named_sharding().dim_shardings()[source_dims[i]];
    }

    return HloSharding(NamedSharding(
        source_sharding.named_sharding().mesh(), target_dim_shardings,
        source_sharding.named_sharding().replicated_axes(),
        source_sharding.named_sharding().unreduced_axes(),
        source_sharding.named_sharding().manual_axes(),
        source_sharding.named_sharding().metadata()));
  }

  HloSharding replicate_other_dims =
      PartiallyReplicateTiledShardingOnAllDimsExcept(source_sharding,
                                                     source_dims);
  if (replicate_other_dims.IsReplicatedOrSingleDevice()) {
    return replicate_other_dims;
  }

  std::vector<int64_t> argsort_source_dims = ArgSort(source_dims);
  std::vector<int64_t> argsort_target_dims = ArgSort(target_dims);
  if (argsort_source_dims != argsort_target_dims) {
    std::vector<int64_t> perm;
    perm.reserve(replicate_other_dims.num_dimensions());
    for (int64_t i = 0; i < source_dims.size(); ++i) {
      perm.push_back(source_dims[argsort_target_dims[i]]);
    }
    for (int64_t non_source_dim = 0, i = source_dims.size();
         i < replicate_other_dims.num_dimensions(); ++i) {
      while (absl::c_linear_search(source_dims, non_source_dim)) {
        non_source_dim++;
      }
      perm.push_back(non_source_dim++);
    }
    replicate_other_dims = TransposeSharding(replicate_other_dims, perm);
  }

  std::vector<int64_t> target_tile_dims(target_shape_rank, 1);
  for (int i = 0; i < source_dims.size(); ++i) {
    target_tile_dims[target_dims[i]] =
        source_sharding.dimension(source_dims[i]);
  }
  for (int64_t i = replicate_other_dims.TiledDataRank();
       i < replicate_other_dims.num_dimensions(); ++i) {
    target_tile_dims.push_back(replicate_other_dims.dimension(i));
  }

  auto target_tile_assignment =
      replicate_other_dims.tile_assignment().Reshape(target_tile_dims);
  return replicate_other_dims.ReplicateOnLastTileDim()
             ? HloSharding::PartialTile(target_tile_assignment,
                                        replicate_other_dims.metadata())
             : HloSharding::Subgroup(target_tile_assignment,
                                     replicate_other_dims.subgroup_types(),
                                     replicate_other_dims.metadata());
}

HloSharding GatherOutputShardingFromIndex(const HloSharding& index_sharding,
                                          const HloInstruction* hlo) {
  CHECK(hlo->opcode() == HloOpcode::kGather);
  if (index_sharding.IsReplicatedOrSingleDevice() ||
      index_sharding.IsManual()) {
    return index_sharding;
  }

  const GatherDimensionNumbers& dnums = hlo->gather_dimension_numbers();
  const GatherScatterDims indices_output_dims =
      GetGatherConnectedDimsAcrossIndicesAndOutput(
          hlo->operand(1)->shape().dimensions().size(),
          dnums.index_vector_dim(), hlo->shape().dimensions().size(),
          dnums.offset_dims());
  return PropagateShardingAlongDimsAndReplicateOthers(
      index_sharding, indices_output_dims.indices_dims,
      indices_output_dims.output_dims, hlo->shape().dimensions().size());
}

HloSharding GatherIndexShardingFromOutput(const HloSharding& output_sharding,
                                          const HloInstruction* hlo) {
  CHECK(hlo->opcode() == HloOpcode::kGather);
  if (output_sharding.IsReplicatedOrSingleDevice() ||
      output_sharding.IsManual()) {
    return output_sharding;
  }

  const GatherDimensionNumbers& dnums = hlo->gather_dimension_numbers();
  const GatherScatterDims indices_output_dims =
      GetGatherConnectedDimsAcrossIndicesAndOutput(
          hlo->operand(1)->shape().dimensions().size(),
          dnums.index_vector_dim(), hlo->shape().dimensions().size(),
          dnums.offset_dims());
  return PropagateShardingAlongDimsAndReplicateOthers(
      output_sharding, indices_output_dims.output_dims,
      indices_output_dims.indices_dims,
      hlo->operand(1)->shape().dimensions().size());
}

HloSharding ScatterIndexShardingFromUpdate(
    const HloSharding& update_sharding, const HloScatterInstruction* scatter) {
  if (update_sharding.IsReplicatedOrSingleDevice() ||
      update_sharding.IsManual()) {
    return update_sharding;
  }

  const ScatterDimensionNumbers& dnums = scatter->scatter_dimension_numbers();
  const GatherScatterDims indices_update_dims =
      GetGatherConnectedDimsAcrossIndicesAndOutput(
          scatter->scatter_indices()->shape().dimensions().size(),
          dnums.index_vector_dim(),
          scatter->scatter_updates()[0]->shape().dimensions().size(),
          dnums.update_window_dims());
  return PropagateShardingAlongDimsAndReplicateOthers(
      update_sharding, indices_update_dims.output_dims,
      indices_update_dims.indices_dims,
      scatter->scatter_indices()->shape().dimensions().size());
}

HloSharding ScatterUpdateShardingFromIndex(
    const HloSharding& index_sharding, const HloScatterInstruction* scatter) {
  if (index_sharding.IsReplicatedOrSingleDevice() ||
      index_sharding.IsManual()) {
    return index_sharding;
  }

  const ScatterDimensionNumbers& dnums = scatter->scatter_dimension_numbers();
  const GatherScatterDims indices_update_dims =
      GetGatherConnectedDimsAcrossIndicesAndOutput(
          scatter->scatter_indices()->shape().dimensions().size(),
          dnums.index_vector_dim(),
          scatter->scatter_updates()[0]->shape().dimensions().size(),
          dnums.update_window_dims());
  return PropagateShardingAlongDimsAndReplicateOthers(
      index_sharding, indices_update_dims.indices_dims,
      indices_update_dims.output_dims,
      scatter->scatter_updates()[0]->shape().dimensions().size());
}

namespace {

GatherScatterDims GetGatherScatterOperandPassthroughDims(
    const Shape& operand_shape,
    absl::Span<const int64_t> collapsed_or_inserted_dims,
    absl::Span<const int64_t> operand_batching_dims,
    absl::Span<const int64_t> offset_or_window_dims,
    absl::Span<const int64_t> slice_size) {
  GatherScatterDims result;
  CHECK(absl::c_is_sorted(offset_or_window_dims));

  int64_t collapsed_or_batching = 0;
  for (int64_t i = 0; i < operand_shape.dimensions().size(); ++i) {
    if (IsCollapsedOrBatchingDim(collapsed_or_inserted_dims,
                                 operand_batching_dims, i)) {
      collapsed_or_batching++;
      continue;
    }
    if (slice_size[i] != operand_shape.dimensions(i)) {
      continue;
    }
    result.operand_dims.push_back(i);
    result.output_dims.push_back(
        offset_or_window_dims[i - collapsed_or_batching]);
  }

  return result;
}

// If partitioning in the operand only happens in dimensions in passthrough
// dimensions (offset dimensions in the gather output (or scatter update) that
// have the same size as the operand), returns the corresponding output (or
// update) sharding by passing through the input sharding.
std::optional<HloSharding> PassthroughOperandToGatherOutputOrScatterUpdate(
    const Shape& operand_shape, const HloSharding& operand_sharding,
    const int64_t output_or_update_rank,
    absl::Span<const int64_t> collapsed_or_inserted_dims,
    absl::Span<const int64_t> operand_batching_dims,
    absl::Span<const int64_t> offset_or_window_dims,
    absl::Span<const int64_t> slice_size) {
  if (operand_sharding.IsReplicatedOrSingleDevice() ||
      operand_sharding.IsManual()) {
    return std::nullopt;
  }

  GatherScatterDims operand_passthrough_dims =
      GetGatherScatterOperandPassthroughDims(
          operand_shape, collapsed_or_inserted_dims, operand_batching_dims,
          offset_or_window_dims, slice_size);
  HloSharding result = PropagateShardingAlongDimsAndReplicateOthers(
      operand_sharding, operand_passthrough_dims.operand_dims,
      operand_passthrough_dims.output_dims, output_or_update_rank);
  if (result.IsReplicatedOrSingleDevice()) {
    return std::nullopt;
  }
  return result;
}

// Inverse of PassthroughOperandToGatherOutputOrScatterUpdate.
std::optional<HloSharding> PassthroughGatherOutputOrScatterUpdateToOperand(
    const Shape& operand_shape, const HloSharding& output_or_update_sharding,
    absl::Span<const int64_t> collapsed_or_inserted_dims,
    absl::Span<const int64_t> operand_batching_dims,
    absl::Span<const int64_t> offset_or_window_dims,
    absl::Span<const int64_t> slice_size) {
  if (output_or_update_sharding.IsReplicatedOrSingleDevice() ||
      output_or_update_sharding.IsManual()) {
    return output_or_update_sharding;
  }

  GatherScatterDims operand_passthrough_dims =
      GetGatherScatterOperandPassthroughDims(
          operand_shape, collapsed_or_inserted_dims, operand_batching_dims,
          offset_or_window_dims, slice_size);
  HloSharding result = PropagateShardingAlongDimsAndReplicateOthers(
      output_or_update_sharding, operand_passthrough_dims.output_dims,
      operand_passthrough_dims.operand_dims, operand_shape.dimensions().size());
  if (result.IsReplicatedOrSingleDevice()) {
    return std::nullopt;
  }
  return result;
}

std::optional<HloSharding> GatherOperandShardingFromOutputParallelDimensions(
    const HloSharding& output_sharding, const HloInstruction& gather,
    const CallGraph& call_graph) {
  if (output_sharding.IsReplicatedOrSingleDevice() ||
      output_sharding.IsManual()) {
    return output_sharding;
  }

  GatherScatterDims parallel_dims;

  const GatherDimensionNumbers& dnums = gather.gather_dimension_numbers();
  if (!dnums.operand_batching_dims().empty()) {
    parallel_dims.operand_dims.assign(dnums.operand_batching_dims().begin(),
                                      dnums.operand_batching_dims().end());
    parallel_dims.indices_dims.assign(
        dnums.start_indices_batching_dims().begin(),
        dnums.start_indices_batching_dims().end());
    parallel_dims.FillOutputDimsWithIndicesDims(dnums.index_vector_dim(),
                                                dnums.offset_dims());
  }
  if (std::optional<GatherScatterDims> implicit_parallel_dims =
          GetGatherParallelBatchDims(gather, call_graph)) {
    parallel_dims.append(*implicit_parallel_dims);
  }

  if (parallel_dims.operand_dims.empty()) {
    return std::nullopt;
  }

  return PropagateShardingAlongDimsAndReplicateOthers(
      output_sharding, parallel_dims.output_dims, parallel_dims.operand_dims,
      gather.operand(0)->shape().dimensions().size());
}

}  // namespace

std::optional<HloSharding>
GatherOutputShardingFromOperandOperandPassthroughDimensions(
    const HloSharding& operand_sharding, const HloInstruction& hlo) {
  return GatherOutputShardingFromOperandOperandPassthroughDimensions(
      hlo.operand(0)->shape(), operand_sharding, hlo, hlo.gather_slice_sizes());
}

std::optional<HloSharding>
GatherOutputShardingFromOperandOperandPassthroughDimensions(
    const Shape& operand_shape, const HloSharding& operand_sharding,
    const HloInstruction& hlo, absl::Span<const int64_t> slice_sizes) {
  const auto& dnums = hlo.gather_dimension_numbers();
  return PassthroughOperandToGatherOutputOrScatterUpdate(
      operand_shape, operand_sharding, hlo.shape().dimensions().size(),
      dnums.collapsed_slice_dims(), dnums.operand_batching_dims(),
      dnums.offset_dims(), slice_sizes);
}

std::optional<HloSharding> GatherOperandShardingFromOutput(
    const HloSharding& output_sharding, const HloInstruction& hlo,
    const CallGraph& call_graph) {
  const auto& dnums = hlo.gather_dimension_numbers();
  // Prioritize parallel sharding first as this is how it is in
  // spmd_partitioner.
  std::optional<HloSharding> parallel_sharding =
      GatherOperandShardingFromOutputParallelDimensions(output_sharding, hlo,
                                                        call_graph);
  std::optional<HloSharding> passthrough_sharding =
      PassthroughGatherOutputOrScatterUpdateToOperand(
          hlo.operand(0)->shape(), output_sharding,
          dnums.collapsed_slice_dims(), dnums.operand_batching_dims(),
          dnums.offset_dims(), hlo.gather_slice_sizes());
  // Try to merge the two shardings or return the one that is present if only
  // one of the two is.
  if (!passthrough_sharding) {
    return parallel_sharding;
  }
  if (!parallel_sharding) {
    return passthrough_sharding;
  }
  if (MergeSharding(*parallel_sharding, &*passthrough_sharding,
                    /*may_combine_partial_sharding=*/true)) {
    return passthrough_sharding;
  }
  if (MergeSharding(*passthrough_sharding, &*parallel_sharding,
                    /*may_combine_partial_sharding=*/true)) {
    return parallel_sharding;
  }
  return parallel_sharding;
}

std::vector<int64_t> GetScatterSliceSize(const Shape& operand_shape,
                                         const Shape& update_shape,
                                         const ScatterDimensionNumbers& dnums) {
  std::vector<int64_t> slice_size(operand_shape.dimensions().size(), 1);
  int64_t num_update_window_dims = 0;
  for (int64_t i = 0; i < operand_shape.dimensions().size(); ++i) {
    if (IsCollapsedOrBatchingDim(dnums.inserted_window_dims(),
                                 dnums.input_batching_dims(), i)) {
      continue;
    }
    slice_size[i] = update_shape.dimensions(
        dnums.update_window_dims(num_update_window_dims++));
  }
  CHECK_EQ(num_update_window_dims, dnums.update_window_dims_size());
  return slice_size;
}

std::optional<HloSharding> ScatterOutputShardingFromUpdate(
    const HloSharding& update_sharding, const HloScatterInstruction& scatter) {
  const auto& dnums = scatter.scatter_dimension_numbers();
  std::vector<int64_t> slice_size =
      GetScatterSliceSize(scatter.scatter_operands()[0]->shape(),
                          scatter.scatter_updates()[0]->shape(), dnums);
  return PassthroughGatherOutputOrScatterUpdateToOperand(
      scatter.scatter_operands()[0]->shape(), update_sharding,
      dnums.inserted_window_dims(), dnums.input_batching_dims(),
      dnums.update_window_dims(), slice_size);
}

std::optional<HloSharding> ScatterUpdateShardingFromOutput(
    const HloSharding& per_output_sharding,
    const HloScatterInstruction& scatter, const CallGraph& call_graph) {
  // Prioritize parallel sharding first as this is how it is in
  // spmd_partitioner.
  std::optional<HloSharding> parallel_sharding =
      ScatterUpdateShardingFromOutputParallelDimensions(per_output_sharding,
                                                        scatter, call_graph);
  std::optional<HloSharding> passthrough_sharding =
      ScatterUpdateShardingFromOutputOperandPassthroughDimensions(
          per_output_sharding, scatter);
  // Try to merge the two shardings or return the one that is present if only
  // one of the two is.
  if (!passthrough_sharding) {
    return parallel_sharding;
  }
  if (!parallel_sharding) {
    return passthrough_sharding;
  }
  if (MergeSharding(*parallel_sharding, &*passthrough_sharding,
                    /*may_combine_partial_sharding=*/true)) {
    return passthrough_sharding;
  }
  if (MergeSharding(*passthrough_sharding, &*parallel_sharding,
                    /*may_combine_partial_sharding=*/true)) {
    return parallel_sharding;
  }
  return parallel_sharding;
}

std::optional<HloSharding>
ScatterUpdateShardingFromOutputOperandPassthroughDimensions(
    const HloSharding& output_sharding, const HloInstruction& hlo) {
  const HloScatterInstruction* scatter = DynCast<HloScatterInstruction>(&hlo);
  CHECK(scatter);
  const Shape& operand_shape = scatter->scatter_operands()[0]->shape();
  const Shape& update_shape = scatter->scatter_updates()[0]->shape();
  const Shape& output_shape = operand_shape;
  return ScatterUpdateShardingFromOutputOperandPassthroughDimensions(
      output_shape, output_sharding, *scatter,
      GetScatterSliceSize(operand_shape, update_shape,
                          scatter->scatter_dimension_numbers()));
}

std::optional<HloSharding>
ScatterUpdateShardingFromOutputOperandPassthroughDimensions(
    const Shape& output_shape, const HloSharding& output_sharding,
    const HloInstruction& hlo, absl::Span<const int64_t> slice_sizes) {
  const HloScatterInstruction* scatter = DynCast<HloScatterInstruction>(&hlo);
  CHECK(scatter);
  const auto& dnums = scatter->scatter_dimension_numbers();
  return PassthroughOperandToGatherOutputOrScatterUpdate(
      output_shape, output_sharding,
      scatter->scatter_updates()[0]->shape().dimensions().size(),
      dnums.inserted_window_dims(), dnums.input_batching_dims(),
      dnums.update_window_dims(), slice_sizes);
}

std::optional<HloSharding> ScatterUpdateShardingFromOutputParallelDimensions(
    const HloSharding& output_sharding, const HloScatterInstruction& scatter,
    const CallGraph& call_graph) {
  if (output_sharding.IsReplicatedOrSingleDevice() ||
      output_sharding.IsManual()) {
    return output_sharding;
  }

  GatherScatterDims parallel_dims;

  const ScatterDimensionNumbers& dnums = scatter.scatter_dimension_numbers();
  if (!dnums.input_batching_dims().empty()) {
    parallel_dims.operand_dims.assign(dnums.input_batching_dims().begin(),
                                      dnums.input_batching_dims().end());
    parallel_dims.indices_dims.assign(
        dnums.scatter_indices_batching_dims().begin(),
        dnums.scatter_indices_batching_dims().end());
    parallel_dims.FillOutputDimsWithIndicesDims(dnums.index_vector_dim(),
                                                dnums.update_window_dims());
  }
  if (std::optional<GatherScatterDims> implicit_parallel_dims =
          GetScatterParallelBatchDims(scatter, call_graph)) {
    parallel_dims.append(*implicit_parallel_dims);
  }

  if (parallel_dims.operand_dims.empty()) {
    return std::nullopt;
  }

  return PropagateShardingAlongDimsAndReplicateOthers(
      output_sharding, parallel_dims.operand_dims, parallel_dims.output_dims,
      scatter.scatter_updates()[0]->shape().dimensions().size());
}

HloSharding PartiallyReplicateTiledShardingOnDims(
    const HloSharding& sharding, absl::Span<const int64_t> dims_to_replicate) {
  if (sharding.IsReplicatedOrSingleDevice() || sharding.IsManual()) {
    return sharding;
  }

  if (sharding.UseNamedShardingLeaf()) {
    std::vector<NamedSharding::DimensionSharding> dim_shardings(
        sharding.named_sharding().dim_shardings().begin(),
        sharding.named_sharding().dim_shardings().end());
    for (int64_t dim : dims_to_replicate) {
      CHECK_LT(dim, dim_shardings.size())
          << "Dimension " << dim << " is out of bounds for number dimensions "
          << dim_shardings.size();
      dim_shardings[dim] = NamedSharding::DimensionSharding(
          /*axes=*/{}, /*is_closed=*/dim_shardings[dim].is_closed());
    }
    return HloSharding(NamedSharding(
        sharding.named_sharding().mesh(), dim_shardings,
        sharding.named_sharding().replicated_axes(),
        sharding.named_sharding().unreduced_axes(),
        sharding.named_sharding().manual_axes(), sharding.metadata()));
  }

  int64_t group_count = 1;
  for (int64_t dim : dims_to_replicate) {
    CHECK_LT(dim, sharding.TiledDataRank())
        << "Dimension " << dim << " is out of bounds for number dimensions "
        << sharding.TiledDataRank();
    group_count *= sharding.dimension(dim);
  }
  if (group_count == 1) {
    return sharding;
  }
  if (group_count == sharding.NumTiles() && sharding.subgroup_types().empty()) {
    return HloSharding::Replicate(sharding.metadata());
  }
  DimensionVector dim_permutation(sharding.TiledDataRank());
  absl::c_iota(dim_permutation, 0);
  absl::c_stable_sort(dim_permutation, [&](const int64_t a, const int64_t b) {
    return absl::c_linear_search(dims_to_replicate, a) <
           absl::c_linear_search(dims_to_replicate, b);
  });
  auto new_tile =
      TransposeSharding(sharding, dim_permutation).tile_assignment();
  DimensionVector new_tile_shape(sharding.dimensions().begin(),
                                 sharding.dimensions().end());
  for (int64_t dim : dims_to_replicate) {
    new_tile_shape[dim] = 1;
  }
  if (sharding.ReplicateOnLastTileDim()) {
    new_tile_shape.back() *= group_count;
    new_tile = new_tile.Reshape(new_tile_shape);
    return HloSharding::PartialTile(new_tile, sharding.metadata());
  }
  new_tile_shape.insert(new_tile_shape.begin() + sharding.TiledDataRank(),
                        group_count);
  new_tile = new_tile.Reshape(new_tile_shape);
  std::vector<OpSharding::Type> subgroup_types;
  subgroup_types.push_back(OpSharding::REPLICATED);
  for (OpSharding::Type type : sharding.subgroup_types()) {
    subgroup_types.push_back(type);
  }
  return HloSharding::Subgroup(new_tile, subgroup_types, sharding.metadata());
}

HloSharding PartiallyReplicateTiledShardingOnAllDimsExcept(
    const HloSharding& sharding, absl::Span<const int64_t> dims_to_keep) {
  if (sharding.IsReplicatedOrSingleDevice() || sharding.IsManual()) {
    return sharding;
  }
  DimensionVector dims_to_replicate(sharding.TiledDataRank());
  absl::c_iota(dims_to_replicate, 0);

  dims_to_replicate.erase(
      std::remove_if(
          dims_to_replicate.begin(), dims_to_replicate.end(),
          [&](int64_t i) { return absl::c_linear_search(dims_to_keep, i); }),
      dims_to_replicate.end());
  return PartiallyReplicateTiledShardingOnDims(sharding, dims_to_replicate);
}

HloSharding ReplicateAllDataDims(const HloSharding& sharding,
                                 int64_t data_rank) {
  if (sharding.UseNamedShardingLeaf()) {
    std::vector<NamedSharding::DimensionSharding> dim_shardings(
        data_rank >= 0 ? data_rank : sharding.num_dimensions());
    return HloSharding(NamedSharding(
        sharding.named_sharding().mesh(), dim_shardings,
        sharding.named_sharding().replicated_axes(),
        sharding.named_sharding().unreduced_axes(),
        sharding.named_sharding().manual_axes(), sharding.metadata()));
  }

  if (sharding.IsManual()) {
    return sharding;
  }
  if (sharding.subgroup_types().empty()) {
    return HloSharding::Replicate(sharding.metadata());
  }
  HloSharding result =
      PartiallyReplicateTiledShardingOnAllDimsExcept(sharding, {});
  if (data_rank >= 0 && data_rank != result.TiledDataRank() &&
      !result.IsReplicatedOrSingleDevice()) {
    DimensionVector new_tile_shape(data_rank, 1);
    for (int64_t i = result.TiledDataRank(); i < result.num_dimensions(); ++i) {
      new_tile_shape.push_back(result.dimension(i));
    }
    auto tile = result.tile_assignment().Reshape(new_tile_shape);
    result = HloSharding::Subgroup(tile, result.subgroup_types());
  }
  return result;
}

HloSharding RemoveShapeDimensions(const HloSharding& sharding,
                                  absl::Span<const int64_t> dims_to_remove) {
  if (sharding.IsReplicatedOrSingleDevice() || dims_to_remove.empty()) {
    return sharding;
  }

  if (sharding.UseNamedShardingLeaf()) {
    // For NamedSharding, subgroup dimensions (e.g., for replication) are
    // handled separately from data dimensions. The `dimensions` parameter here
    // only permutes data dimensions, so its size must match the tensor rank.
    // This differs from the tile-based HloSharding format, where subgroup
    // dimensions are part of the tile assignment.
    DCHECK(
        std::all_of(dims_to_remove.begin(), dims_to_remove.end(),
                    [&](int64_t i) { return i < sharding.num_dimensions(); }));

    std::vector<NamedSharding::DimensionSharding> new_dim_shardings;
    new_dim_shardings.reserve(sharding.num_dimensions() -
                              dims_to_remove.size());
    for (int64_t i = 0; i < sharding.num_dimensions(); ++i) {
      if (absl::c_linear_search(dims_to_remove, i)) {
        CHECK_EQ(sharding.dimension(i), 1);
      } else {
        new_dim_shardings.push_back(
            sharding.named_sharding().dim_shardings()[i]);
      }
    }

    return HloSharding(NamedSharding(
        sharding.named_sharding().mesh(), new_dim_shardings,
        sharding.named_sharding().replicated_axes(),
        sharding.named_sharding().unreduced_axes(),
        sharding.named_sharding().manual_axes(), sharding.metadata()));
  }

  DimensionVector new_tile_shape;
  new_tile_shape.reserve(sharding.num_dimensions() - dims_to_remove.size());
  for (int64_t i = 0; i < sharding.num_dimensions(); ++i) {
    if (absl::c_linear_search(dims_to_remove, i)) {
      CHECK_EQ(sharding.dimension(i), 1);
    } else {
      new_tile_shape.push_back(sharding.dimension(i));
    }
  }
  auto new_tile = sharding.tile_assignment().Reshape(new_tile_shape);
  return sharding.ReplicateOnLastTileDim()
             ? HloSharding::PartialTile(new_tile, sharding.metadata())
             : HloSharding::Subgroup(new_tile, sharding.subgroup_types(),
                                     sharding.metadata());
}

HloSharding AddShapeDimensions(const HloSharding& sharding,
                               int64_t insertion_index, int64_t num_dims) {
  if (!sharding.IsTiled() || num_dims == 0) {
    return sharding;
  }

  CHECK_GE(insertion_index, 0);
  CHECK_LE(insertion_index, sharding.TiledDataRank());

  if (sharding.UseNamedShardingLeaf()) {
    absl::Span<const NamedSharding::DimensionSharding> dim_shardings =
        sharding.named_sharding().dim_shardings();
    std::vector<NamedSharding::DimensionSharding> new_dim_shardings;
    new_dim_shardings.reserve(dim_shardings.size() + num_dims);
    new_dim_shardings.insert(new_dim_shardings.end(), dim_shardings.begin(),
                             dim_shardings.begin() + insertion_index);
    new_dim_shardings.insert(new_dim_shardings.end(), num_dims,
                             NamedSharding::DimensionSharding());
    new_dim_shardings.insert(new_dim_shardings.end(),
                             dim_shardings.begin() + insertion_index,
                             dim_shardings.end());

    return HloSharding(NamedSharding(
        sharding.named_sharding().mesh(), new_dim_shardings,
        sharding.named_sharding().replicated_axes(),
        sharding.named_sharding().unreduced_axes(),
        sharding.named_sharding().manual_axes(), sharding.metadata()));
  }

  absl::Span<const int64_t> dims = sharding.dimensions();
  DimensionVector new_tile_shape;
  new_tile_shape.reserve(dims.size() + num_dims);
  new_tile_shape.insert(new_tile_shape.end(), dims.begin(),
                        dims.begin() + insertion_index);
  new_tile_shape.insert(new_tile_shape.end(), num_dims, 1);
  new_tile_shape.insert(new_tile_shape.end(), dims.begin() + insertion_index,
                        dims.end());

  TileAssignment new_tile = sharding.tile_assignment().Reshape(new_tile_shape);
  return sharding.ReplicateOnLastTileDim()
             ? HloSharding::PartialTile(new_tile, sharding.metadata())
             : HloSharding::Subgroup(new_tile, sharding.subgroup_types(),
                                     sharding.metadata());
}

std::optional<HloSharding> TransposeShardingWithCollapsedDims(
    const HloSharding& source, absl::Span<int64_t const> src_to_tgt,
    absl::Span<int64_t const> tgt_to_src) {
  if (source.IsReplicatedOrSingleDevice() || source.IsManual()) {
    return source;
  }

  if (source.UseNamedShardingLeaf()) {
    // For NamedSharding, subgroup dimensions (e.g., for replication) are
    // handled separately from data dimensions. The `dimensions` parameter here
    // only permutes data dimensions, so its size must match the tensor rank.
    // This differs from the tile-based HloSharding format, where subgroup
    // dimensions are part of the tile assignment.
    CHECK_EQ(source.num_dimensions(), src_to_tgt.size());

    for (int64_t i = 0; i < src_to_tgt.size(); ++i) {
      if (src_to_tgt[i] < 0 && source.dimension(i) > 1) {
        return std::nullopt;
      }
    }

    std::vector<NamedSharding::DimensionSharding> new_dim_shardings(
        tgt_to_src.size());
    for (int64_t i = 0; i < tgt_to_src.size(); ++i) {
      if (tgt_to_src[i] >= 0) {
        new_dim_shardings[i] =
            source.named_sharding().dim_sharding(tgt_to_src[i]);
      }
    }

    return HloSharding(NamedSharding(
        source.named_sharding().mesh(), new_dim_shardings,
        source.named_sharding().replicated_axes(),
        source.named_sharding().unreduced_axes(),
        source.named_sharding().manual_axes(), source.metadata()));
  }

  if (src_to_tgt.size() < source.num_dimensions()) {
    // Add missing subgroup dims.
    DimensionVector new_src_to_tgt(src_to_tgt.begin(), src_to_tgt.end());
    DimensionVector new_tgt_to_src(tgt_to_src.begin(), tgt_to_src.end());
    for (int64_t i = 0; i < source.num_dimensions() - src_to_tgt.size(); ++i) {
      new_src_to_tgt.push_back(tgt_to_src.size() + i);
      new_tgt_to_src.push_back(src_to_tgt.size() + i);
    }
    return TransposeShardingWithCollapsedDims(source, new_src_to_tgt,
                                              new_tgt_to_src);
  }
  DimensionVector tgt_dims_skipping_new(tgt_to_src.size(), -1);
  int64_t skipped_tgt_dims = 0;
  int64_t src_non_subgroup_dims =
      src_to_tgt.size() - source.subgroup_types().size();
  int64_t tgt_non_subgroup_dims =
      tgt_to_src.size() - source.subgroup_types().size();
  for (int64_t i = 0; i < tgt_to_src.size(); ++i) {
    if (tgt_to_src[i] < 0) {
      CHECK_LT(i, tgt_non_subgroup_dims)
          << "Sharding transpose should not remove subgroup dims.";
      skipped_tgt_dims++;
    } else {
      tgt_dims_skipping_new[i] = i - skipped_tgt_dims;
    }
  }
  int64_t skipped_src_dims = absl::c_count(src_to_tgt, -1);
  DimensionVector perm(src_to_tgt.size());
  for (int64_t i = 0; i < src_non_subgroup_dims; ++i) {
    if (src_to_tgt[i] < 0) {
      if (source.dimension(i) > 1) {
        return std::nullopt;
      }
      perm[src_non_subgroup_dims - skipped_src_dims] = i;
      skipped_src_dims--;
    } else {
      perm[tgt_dims_skipping_new[src_to_tgt[i]]] = i;
    }
  }
  skipped_src_dims = absl::c_count(src_to_tgt, -1);
  for (int64_t i = src_non_subgroup_dims; i < src_to_tgt.size(); ++i) {
    CHECK_GE(src_to_tgt[i], tgt_non_subgroup_dims)
        << "Sharding transpose should not move subgroup dims before data dims.";
    perm[src_to_tgt[i] - skipped_tgt_dims + skipped_src_dims] = i;
  }
  auto tgt_sharding = TransposeSharding(source, perm);
  DimensionVector tgt_tiles(tgt_to_src.size(), 1);
  for (int64_t i = 0; i < tgt_tiles.size(); ++i) {
    if (tgt_to_src[i] >= 0) {
      int64_t dim = tgt_dims_skipping_new[i];
      if (i >= tgt_non_subgroup_dims) {
        dim += skipped_src_dims;
      }
      tgt_tiles[i] = tgt_sharding.dimension(dim);
    }
  }
  auto reshape_tiles = tgt_sharding.tile_assignment().Reshape(tgt_tiles);
  return source.ReplicateOnLastTileDim()
             ? HloSharding::PartialTile(reshape_tiles, source.metadata())
             : HloSharding::Subgroup(reshape_tiles, source.subgroup_types(),
                                     source.metadata());
}

std::optional<int64_t> GetDimensionForIota(const HloInstruction* maybe_iota,
                                           const CallGraph& call_graph) {
  if (auto* iota = DynCast<HloIotaInstruction>(maybe_iota)) {
    return iota->iota_dimension();
  }

  if (maybe_iota->shape().element_type() != S32) {
    return std::nullopt;
  }
  if (maybe_iota->IsConstant()) {
    std::vector<bool> is_iota_dim(maybe_iota->shape().dimensions().size(),
                                  true);
    maybe_iota->literal().EachCell<int32_t>(
        [&](absl::Span<const int64_t> indices, int32_t val) {
          for (int64_t i = 0; i < indices.size(); ++i) {
            if (val != indices[i]) {
              is_iota_dim[i] = false;
            }
          }
        });
    for (int64_t i = 0; i < is_iota_dim.size(); ++i) {
      if (is_iota_dim[i] && maybe_iota->shape().dimensions(i) > 1) {
        return i;
      }
    }
    return std::nullopt;
  }

  if (maybe_iota->opcode() == HloOpcode::kBroadcast) {
    auto operand_dim = GetDimensionForIota(maybe_iota->operand(0), call_graph);
    if (operand_dim) {
      return maybe_iota->dimensions(*operand_dim);
    }
    return std::nullopt;
  }

  // Returns the iota dimension if maybe_iota is of the following pattern:
  //
  //                                                     Parameter
  //        Op       Iota                                   |
  //         |        |                               +-----+-----+
  //         +--------+                               |           |
  //             |                                   GTE         GTE(to_match)
  //           Tuple                                  |           |
  //             |     while_body/call_computation    .           |
  //           While ------------------------------>  .           |
  //                                                  .           |
  //                                                  |           |
  //                                                  +-----+-----+
  //                                                        |
  //                                                      Tuple
  //
  if (maybe_iota->opcode() == HloOpcode::kGetTupleElement &&
      maybe_iota->operand(0)->opcode() == HloOpcode::kParameter) {
    // If it traces back to the argument from a non-entry computation,
    // check if the argument in the caller's computation could be a iota.
    const HloComputation* called_computation = maybe_iota->parent();
    if (!called_computation->IsEntryComputation()) {
      const HloInstruction* gte = maybe_iota;
      const int64_t gte_index = gte->tuple_index();
      std::vector<HloInstruction*> callers =
          call_graph.GetComputationCallers(called_computation);
      // TODO(b/260601110): If the graph isn't flat, bail. We can do better and
      // trace through all the incoming paths, but it's not clear this is
      // necessary.
      if (callers.size() != 1) {
        return std::nullopt;
      }
      // FlattenCallGraph pass should have ensured that this call site is
      // associated with an unique computation.
      HloInstruction* caller = callers[0];
      // Support tracing only caller that's either a conditional or while
      // (other types of non-entry computations are not partitioned).
      // TODO(b/260601110): Support kCall here. This actually requires a bit of
      // refactoring, since we need the `maybe_iota->opcode() ==
      // HloOpcode::kParameter` case, not GTE)
      if (caller->opcode() == HloOpcode::kWhile &&
          caller->operand(0)->opcode() == HloOpcode::kTuple) {
        // Check tuple parameter of the while body is invariant at tuple index
        // position across 0th and remaining iterations.
        HloInstruction* while_root = called_computation->root_instruction();
        if (while_root->opcode() == HloOpcode::kTuple &&
            while_root->operand(gte_index) == gte) {
          return GetDimensionForIota(caller->operand(0)->operand(gte_index),
                                     call_graph);
        }
      }
      if (caller->opcode() == HloOpcode::kConditional) {
        int64_t cond_comp_idx =
            absl::c_find(caller->branch_computations(), called_computation) -
            caller->branch_computations().begin();
        CHECK(cond_comp_idx < caller->branch_computations().size());
        const HloInstruction* branch_comp_arg =
            caller->operand(cond_comp_idx + 1);
        CHECK(branch_comp_arg->shape().IsTuple());
        return GetDimensionForIota(branch_comp_arg->operand(gte_index),
                                   call_graph);
      }
    }
    return std::nullopt;
  }

  return std::nullopt;
}

std::optional<GatherScatterDims> GetGatherScatterBatchParallelDims(
    const HloInstruction* operand, const HloInstruction* indices,
    absl::Span<const int64_t> slice_sizes, int64_t index_vector_dim,
    absl::Span<const int64_t> index_map,
    absl::Span<const int64_t> indices_batching_dims,
    absl::Span<const int64_t> offset_or_window_dims,
    const CallGraph& call_graph) {
  // Try to identify if there's a dimension in the indices that is monotonically
  // increasing with a Iota across a certain dimension. This would mean that the
  // access in the relative dimension indexed by this index in the operand is
  // parallelizable and that we can shard the operand (and the index/output)
  // across such dimension.
  // For example the pattern:
  //   %iota.1 = iota()
  //   %indices = concatenate(..., %iota.1, ...)
  //   ... = gather(..., %indices)
  // is common for tf.reverse_sequence and would match this case.
  std::vector<int64_t> index_parallel_in_dim(index_map.size(), -1);

  // looks through any copies to find the concatenate.
  auto findConcatenate = [&](const HloInstruction* indices) {
    const HloInstruction* orig_indices = indices;
    while (indices->opcode() == HloOpcode::kCopy) {
      indices = indices->operand(0);
    }
    if (indices->opcode() == HloOpcode::kConcatenate) {
      return indices;
    }
    return orig_indices;
  };
  indices = findConcatenate(indices);

  // Handle cases where we concatenate pieces of the indices one at a time.
  if (indices->opcode() == HloOpcode::kConcatenate &&
      indices->concatenate_dimension() == index_vector_dim) {
    int concatenated_dims = 0;
    for (const HloInstruction* op : indices->operands()) {
      const int64_t num_indices_from_element =
          op->shape().dimensions().size() > index_vector_dim
              ? op->shape().dimensions(index_vector_dim)
              : 1;
      if (std::optional<int64_t> maybe_iota_dim =
              GetDimensionForIota(op, call_graph)) {
        if (*maybe_iota_dim != index_vector_dim) {
          for (int j = 0; j < num_indices_from_element; ++j) {
            index_parallel_in_dim[concatenated_dims + j] = *maybe_iota_dim;
          }
        }
      }
      concatenated_dims += num_indices_from_element;
    }
  } else if (std::optional<int64_t> maybe_iota_dim =
                 GetDimensionForIota(indices, call_graph)) {
    if (*maybe_iota_dim != index_vector_dim) {
      // This is a case of a single iota with index_dim being out of bounds.
      const int64_t num_indices_from_element =
          indices->shape().dimensions().size() > index_vector_dim
              ? indices->shape().dimensions(index_vector_dim)
              : 1;
      index_parallel_in_dim.assign(num_indices_from_element, *maybe_iota_dim);
    }
  }

  GatherScatterDims result;
  // Map the parallelizable dimension from the iota to the dimensions of the
  // output and the operand. These dimensions are interconnected, but between
  // operands and index they could have different spots in the shape because the
  // position of the index dimension in the operand is determined by index_map.
  for (int64_t i = 0; i < index_parallel_in_dim.size(); ++i) {
    int64_t indices_parallel_dim = index_parallel_in_dim[i];
    int64_t operand_parallel_dim = index_map[i];
    if (indices_parallel_dim == -1) {
      continue;
    }
    if (absl::c_linear_search(result.indices_dims, indices_parallel_dim)) {
      return std::nullopt;
    }
    // Considered parallel if (1) the slice size is 1 over the operand, (2) it
    // is not explicit batching dimension, and (3) the dimension size is the
    // same in the operand and the indices.
    if (slice_sizes[operand_parallel_dim] == 1 &&
        !absl::c_linear_search(indices_batching_dims, indices_parallel_dim)) {
      if (operand->shape().dimensions(operand_parallel_dim) !=
          indices->shape().dimensions(indices_parallel_dim)) {
        return std::nullopt;
      }
      result.indices_dims.push_back(indices_parallel_dim);
      result.operand_dims.push_back(operand_parallel_dim);
    }
  }

  if (result.indices_dims.empty()) {
    return std::nullopt;
  }

  result.FillOutputDimsWithIndicesDims(index_vector_dim, offset_or_window_dims);
  return result;
}

std::optional<GatherScatterDims> GetGatherParallelBatchDims(
    const HloInstruction& hlo, const CallGraph& call_graph) {
  CHECK(DynCast<HloGatherInstruction>(&hlo));
  const HloInstruction* operand = hlo.operand(0);
  const HloInstruction* indices = hlo.operand(1);
  absl::Span<const int64_t> slice_sizes = hlo.gather_slice_sizes();
  const auto& dnums = hlo.gather_dimension_numbers();
  return GetGatherScatterBatchParallelDims(
      operand, indices, slice_sizes, dnums.index_vector_dim(),
      dnums.start_index_map(), dnums.start_indices_batching_dims(),
      dnums.offset_dims(), call_graph);
}

std::optional<GatherScatterDims> GetScatterParallelBatchDims(
    const HloInstruction& hlo, const CallGraph& call_graph) {
  const HloScatterInstruction* scatter = DynCast<HloScatterInstruction>(&hlo);
  CHECK(scatter);
  const HloInstruction* operand = scatter->scatter_operands()[0];
  const HloInstruction* indices = scatter->scatter_indices();
  const auto& dnums = hlo.scatter_dimension_numbers();
  std::vector<int64_t> slice_sizes =
      GetScatterSliceSize(scatter->scatter_operands()[0]->shape(),
                          scatter->scatter_updates()[0]->shape(), dnums);
  return GetGatherScatterBatchParallelDims(
      operand, indices, slice_sizes, dnums.index_vector_dim(),
      dnums.scatter_dims_to_operand_dims(),
      dnums.scatter_indices_batching_dims(), dnums.update_window_dims(),
      call_graph);
}

GatherScatterDims GetGatherOperandPassthroughDims(
    const HloInstruction& hlo, absl::Span<const int64_t> slice_sizes) {
  const auto& dnums = hlo.gather_dimension_numbers();
  return GetGatherScatterOperandPassthroughDims(
      hlo.operand(0)->shape(), dnums.collapsed_slice_dims(),
      dnums.operand_batching_dims(), dnums.offset_dims(), slice_sizes);
}

GatherScatterDims GetScatterOperandPassthroughDims(
    const HloInstruction& hlo, absl::Span<const int64_t> slice_sizes) {
  const auto& dnums = hlo.scatter_dimension_numbers();
  return GetGatherScatterOperandPassthroughDims(
      hlo.operand(0)->shape(), dnums.inserted_window_dims(),
      dnums.input_batching_dims(), dnums.update_window_dims(), slice_sizes);
}

GatherScatterDims GetGatherConnectedDimsAcrossIndicesAndOutput(
    int64_t indices_rank, int64_t index_vector_dim, int64_t output_rank,
    absl::Span<const int64_t> offset_dims,
    absl::Span<const int64_t> excluded_indices_dims) {
  GatherScatterDims result;
  for (int64_t output_dim = 0, indices_dim = 0; output_dim < output_rank;
       ++output_dim) {
    if (absl::c_linear_search(offset_dims, output_dim)) {
      continue;
    }
    if (indices_dim == index_vector_dim) {
      indices_dim++;
    }
    CHECK_LT(indices_dim, indices_rank);
    if (!absl::c_linear_search(excluded_indices_dims, indices_dim)) {
      result.indices_dims.push_back(indices_dim);
      result.output_dims.push_back(output_dim);
    }
    ++indices_dim;
  }
  return result;
}

GatherScatterDims GetGatherScatterIndexPassThroughDims(
    const HloInstruction& hlo, const CallGraph& call_graph) {
  if (const auto* gather = DynCast<HloGatherInstruction>(&hlo)) {
    const GatherDimensionNumbers& dnums = gather->gather_dimension_numbers();
    DimensionVector excluded_indices_dims{
        dnums.start_indices_batching_dims().begin(),
        dnums.start_indices_batching_dims().end()};
    if (std::optional<GatherScatterDims> implicit_batch_dims =
            GetGatherParallelBatchDims(hlo, call_graph)) {
      absl::c_copy(implicit_batch_dims->indices_dims,
                   std::back_inserter(excluded_indices_dims));
    }
    return GetGatherConnectedDimsAcrossIndicesAndOutput(
        gather->operand(1)->shape().dimensions().size(),
        dnums.index_vector_dim(), hlo.shape().dimensions().size(),
        dnums.offset_dims(), excluded_indices_dims);
  }

  if (const auto* scatter = DynCast<HloScatterInstruction>(&hlo)) {
    const ScatterDimensionNumbers& dnums = scatter->scatter_dimension_numbers();
    DimensionVector excluded_indices_dims{
        dnums.scatter_indices_batching_dims().begin(),
        dnums.scatter_indices_batching_dims().end()};
    if (std::optional<GatherScatterDims> implicit_batch_dims =
            GetScatterParallelBatchDims(hlo, call_graph)) {
      absl::c_copy(implicit_batch_dims->indices_dims,
                   std::back_inserter(excluded_indices_dims));
    }
    return GetGatherConnectedDimsAcrossIndicesAndOutput(
        scatter->scatter_indices()->shape().dimensions().size(),
        dnums.index_vector_dim(),
        scatter->scatter_updates()[0]->shape().dimensions().size(),
        dnums.update_window_dims(), excluded_indices_dims);
  }

  LOG(FATAL) << "Expected gather or scatter, got " << hlo.ToString();
}

HloSharding InferGatherScatterParallelShardingFromOperandSharding(
    const HloSharding& operand_sharding, const Shape& shape,
    absl::Span<const int64_t> output_aligned_operand_parallel_dims,
    absl::Span<const int64_t> output_parallel_dims) {
  return PropagateShardingAlongDimsAndReplicateOthers(
      operand_sharding, output_aligned_operand_parallel_dims,
      output_parallel_dims, shape.dimensions().size());
}

std::string GroupedSharding::ToString() const {
  auto result =
      absl::StrCat("group dims: ", absl::StrJoin(group_dims, ","), "\n");
  absl::StrAppend(
      &result, "group dim sizes: ", absl::StrJoin(group_dim_sizes, ","), "\n");
  absl::StrAppend(&result, "data rank: ", data_rank, "\n");
  absl::StrAppend(&result, "subgroup manual: ", subgroup_manual, "\n");
  absl::StrAppend(&result, "inner sharding: ", sharding.ToString(), "\n");
  absl::StrAppend(&result, "device groups:", "\n", device_groups.ToString(),
                  "\n");
  return result;
}

GroupedSharding GroupShardingOnAllDimsExcept(
    const HloSharding& input_sharding, absl::Span<const int64_t> non_group_dims,
    bool subgroup_manual) {
  HloSharding sharding =
      input_sharding.UseNamedShardingLeaf()
          ? HloSharding::V3ToV2Sharding(input_sharding.named_sharding())
          : input_sharding;

  std::vector<int64_t> group_dims(sharding.num_dimensions());
  absl::c_iota(group_dims, 0);

  std::erase_if(group_dims, [&](int64_t i) {
    return absl::c_linear_search(non_group_dims, i);
  });
  return GroupShardingOnDims(sharding, group_dims, subgroup_manual);
}

GroupedSharding GroupShardingOnDims(const HloSharding& sharding,
                                    absl::Span<const int64_t> group_dims,
                                    bool subgroup_manual) {
  std::vector<int64_t> group_dim_shards(group_dims.size(), 1);
  return GroupShardingOnDims(sharding, group_dims, group_dim_shards,
                             subgroup_manual);
}

GroupedSharding GroupShardingOnDims(const HloSharding& input_sharding,
                                    absl::Span<const int64_t> group_dims,
                                    absl::Span<const int64_t> group_dim_shards,
                                    bool subgroup_manual) {
  HloSharding sharding =
      input_sharding.UseNamedShardingLeaf()
          ? HloSharding::V3ToV2Sharding(input_sharding.named_sharding())
          : input_sharding;

  CHECK(!sharding.IsReplicatedOrSingleDevice());

  // The first item of the pair is the group_dim_size. The second item is the
  // group_dim_shard.
  std::vector<std::pair<int64_t, int64_t>> decomposed_tiling_dims(
      sharding.num_dimensions());
  for (int64_t i = 0; i < decomposed_tiling_dims.size(); ++i) {
    // Set default values for group_dim_size and group_dim_shard.
    decomposed_tiling_dims[i] = std::make_pair(1, sharding.dimension(i));
  }

  DimensionVector group_dim_sizes(group_dims.size());
  for (int64_t i = 0; i < group_dims.size(); ++i) {
    CHECK_EQ(sharding.dimension(group_dims[i]) % group_dim_shards[i], 0);
    group_dim_sizes[i] =
        sharding.dimension(group_dims[i]) / group_dim_shards[i];

    decomposed_tiling_dims[group_dims[i]].first = group_dim_sizes[i];
    decomposed_tiling_dims[group_dims[i]].second = group_dim_shards[i];
  }

  DimensionVector grouped_tiling_dims(decomposed_tiling_dims.size());
  for (int64_t i = 0; i < decomposed_tiling_dims.size(); ++i) {
    grouped_tiling_dims[i] = decomposed_tiling_dims[i].second;
  }

  DimensionVector sorted_group_dims(group_dims.size());
  std::partial_sort_copy(group_dims.begin(), group_dims.end(),
                         sorted_group_dims.begin(), sorted_group_dims.end());

  absl::flat_hash_map<int64_t, int64_t> group_dim_to_index(group_dims.size());
  DimensionVector reshape_dimensions(grouped_tiling_dims.begin(),
                                     grouped_tiling_dims.end());
  reshape_dimensions.reserve(decomposed_tiling_dims.size() + group_dims.size());
  for (int64_t i = 0; i < sorted_group_dims.size(); ++i) {
    int64_t index = sorted_group_dims[i] + i;
    group_dim_to_index[sorted_group_dims[i]] = index;
    reshape_dimensions.insert(
        reshape_dimensions.begin() + index,
        decomposed_tiling_dims[sorted_group_dims[i]].first);
  }

  std::vector<int> perm(reshape_dimensions.size());
  absl::c_iota(perm, 0);
  for (int64_t i = 0; i < group_dims.size(); ++i) {
    const int64_t index = group_dim_to_index[group_dims[i]];
    std::erase(perm, index);
    perm.insert(perm.begin() + i, index);
  }

  auto grouped_tile_assignment =
      sharding.tile_assignment().Reshape(reshape_dimensions).Transpose(perm);

  const int64_t num_device_groups = Product(group_dim_sizes);
  const int64_t num_devices = sharding.num_devices();
  CHECK_EQ(num_devices % num_device_groups, 0);
  const int64_t device_group_size = num_devices / num_device_groups;

  DeviceGroupTileAssignment device_groups = DeviceGroupTileAssignment(
      grouped_tile_assignment.Reshape({num_device_groups, device_group_size}));

  auto grouped =
      GroupedSharding(std::move(device_groups),
                      DimensionVector(group_dims.begin(), group_dims.end()),
                      std::move(group_dim_sizes), sharding.num_dimensions(),
                      HloSharding::Replicate(), subgroup_manual);
  if (sharding.ReplicateOnLastTileDim()) {
    grouped.data_rank--;
  }
  if (sharding.IsManualSubgroup()) {
    grouped.data_rank -= sharding.subgroup_types().size();
  }
  if (Product(grouped_tiling_dims) == 1 ||
      (sharding.ReplicateOnLastTileDim() &&
       Product(grouped_tiling_dims) == grouped_tiling_dims.back())) {
    return grouped;
  }
  if (sharding.IsManualSubgroup()) {
    int64_t subgroup_size = sharding.subgroup_types().size();
    int64_t rank = sharding.num_dimensions() - subgroup_size;
    int num_dims_erase = 0;
    for (int i = 0; i < subgroup_size; i++) {
      if (sharding.subgroup_types()[i] == OpSharding::MANUAL) {
        grouped_tiling_dims.erase(grouped_tiling_dims.begin() + i + rank -
                                  num_dims_erase);
        num_dims_erase++;
      }
    }
  }
  if (sharding.ReplicateOnLastTileDim() && grouped_tiling_dims.back() == 1) {
    grouped_tiling_dims.pop_back();
  }
  TileAssignment grouped_tiling(grouped_tiling_dims);
  grouped.sharding =
      sharding.ReplicateOnLastTileDim() &&
              grouped_tiling_dims.size() == sharding.num_dimensions()
          ? HloSharding::PartialTile(grouped_tiling, sharding.metadata())
          : HloSharding::Tile(grouped_tiling, sharding.metadata());
  return grouped;
}

namespace {

std::vector<int64_t> PrimeFactorization(int64_t num) {
  std::vector<int64_t> prime_factors;
  while (num % 2 == 0) {
    prime_factors.push_back(2);
    num /= 2;
  }
  for (int64_t i = 3; i <= sqrt(num); i += 2) {
    while (num % i == 0) {
      prime_factors.push_back(i);
      num /= i;
    }
  }
  return prime_factors;
}

}  // namespace

GroupedSharding GroupShardingOnReplicatedDim(
    const HloSharding& input_sharding, int64_t num_groups, int64_t num_tiles,
    int64_t data_rank, absl::Span<const int64_t> replicable_dims) {
  HloSharding sharding =
      input_sharding.UseNamedShardingLeaf()
          ? HloSharding::V3ToV2Sharding(input_sharding.named_sharding())
          : input_sharding;

  // 1. Try group sharding on partially replicated dim.
  if (sharding.ReplicateOnLastTileDim() &&
      sharding.dimensions().back() % num_groups == 0) {
    absl::InlinedVector<int64_t, 1> group_dim_shards = {
        sharding.dimensions().back() / num_groups};
    return GroupShardingOnDims(sharding, {sharding.num_dimensions() - 1},
                               group_dim_shards);
  }

  // 2. Try borrow dimensions from replicable_dims in order, and group sharding.
  if (sharding.IsTiled()) {
    const int64_t reps_on_last_tile_dim =
        sharding.ReplicateOnLastTileDim() ? sharding.dimensions().back() : 1;

    const int64_t max_replicable_dimensions =
        absl::c_accumulate(replicable_dims, reps_on_last_tile_dim,
                           [&](int64_t product, int64_t dim) {
                             return product * sharding.dimension(dim);
                           });

    if (max_replicable_dimensions % num_groups == 0 &&
        num_groups % reps_on_last_tile_dim == 0) {
      auto tile_assignment = [&]() -> std::optional<TileAssignment> {
        int dimensions_to_borrow = num_groups / reps_on_last_tile_dim;
        DimensionVector tile_dims(sharding.dimensions().begin(),
                                  sharding.dimensions().end());
        if (!sharding.ReplicateOnLastTileDim()) {
          tile_dims.push_back(1);
        }
        for (auto replicable_dim : replicable_dims) {
          for (auto factor :
               PrimeFactorization(sharding.dimension(replicable_dim))) {
            if (dimensions_to_borrow % factor == 0) {
              tile_dims[replicable_dim] /= factor;
              tile_dims.back() *= factor;
              dimensions_to_borrow /= factor;
              if (dimensions_to_borrow == 1) {
                return TileAssignment(tile_dims);
              }
            }
          }
        }
        return std::nullopt;
      }();
      if (tile_assignment.has_value()) {
        HloSharding partial_sharding = HloSharding::PartialTile(
            tile_assignment.value(), sharding.metadata());
        if (!partial_sharding.IsReplicated()) {
          return GroupShardingOnDims(partial_sharding,
                                     {partial_sharding.num_dimensions() - 1});
        }
      }
    }
  }

  // 3. Otherwise return a grouped replicated sharding.
  return GetGroupedReplicatedSharding(num_groups, num_tiles, data_rank);
}

GroupedSharding GetGroupedReplicatedSharding(const int64_t num_groups,
                                             const int64_t num_tiles,
                                             const int64_t data_rank) {
  CHECK_EQ(num_tiles % num_groups, 0);
  const int64_t group_size = num_tiles / num_groups;
  DeviceGroupTileAssignment device_groups(num_groups, group_size);
  return GroupedSharding(std::move(device_groups), {data_rank}, {num_groups},
                         data_rank, HloSharding::Replicate(),
                         /*subgroup_manual=*/false);
}

GroupedSharding GetManualSubgroupSharding(const HloSharding& input_sharding) {
  HloSharding sharding =
      input_sharding.UseNamedShardingLeaf()
          ? HloSharding::V3ToV2Sharding(input_sharding.named_sharding())
          : input_sharding;

  CHECK(sharding.IsManualSubgroup());
  int64_t subgroup_size = sharding.subgroup_types().size();
  int64_t rank = sharding.num_dimensions() - subgroup_size;
  DimensionVector group_dims;
  bool last_tile_dim_replicate = false;

  for (int64_t i = 0; i < subgroup_size; i++) {
    if (sharding.subgroup_types()[i] == OpSharding::MANUAL) {
      group_dims.push_back(rank + i);
    } else if (sharding.subgroup_types()[i] == OpSharding::REPLICATED) {
      last_tile_dim_replicate = true;
    }
  }

  GroupedSharding group_sharding =
      GroupShardingOnDims(sharding, group_dims, /*subgroup_manual=*/true);

  if (last_tile_dim_replicate ||
      group_sharding.sharding.num_dimensions() > rank) {
    group_sharding.sharding = HloSharding::PartialTile(
        group_sharding.sharding.tile_assignment(), sharding.metadata());
  }
  return group_sharding;
}

std::optional<GroupedSharding>
PartialReplicatedGroupShardingWithAssignedDeviceGroups(
    const HloSharding& sharding, int64_t num_shards,
    const DeviceGroupTileAssignment& device_groups) {
  if (!sharding.ReplicateOnLastTileDim() ||
      sharding.dimensions().back() % device_groups.num_groups() != 0) {
    VLOG(5) << "Failed because not partial replicated or not divisible";
    return std::nullopt;
  }
  std::vector<DimensionVector> device_to_index(
      Product(sharding.dimensions()),
      DimensionVector(sharding.num_dimensions()));
  sharding.EachTile(
      [&device_to_index](absl::Span<const int64_t> indices, int64_t device) {
        device_to_index[device].assign(indices.begin(), indices.end());
      });
  DimensionVector grouped_tiling_dims(sharding.dimensions().begin(),
                                      sharding.dimensions().end());
  grouped_tiling_dims.back() /= device_groups.num_groups();
  std::optional<HloSharding> final_sharding;
  const int64_t shard_size_on_replicated_dim =
      sharding.dimensions().back() / num_shards;

  for (int64_t group_idx = 0; group_idx < device_groups.num_groups();
       ++group_idx) {
    HloSharding group_sharding = HloSharding::Replicate();
    Array<int64_t> grouped_tiling(grouped_tiling_dims);
    Array<int64_t> stacked_pos(
        absl::MakeConstSpan(grouped_tiling_dims.data(),
                            grouped_tiling_dims.size() - 1),
        0);
    for (int64_t device_idx = 0;
         device_idx < device_groups.num_devices_per_group(); ++device_idx) {
      VLOG(5) << "Device idx: " << device_idx;
      const int64_t device = device_groups(group_idx, device_idx);
      const auto& indices = device_to_index[device];
      absl::Span<const int64_t> stacked_pos_idx =
          absl::MakeConstSpan(indices.data(), indices.size() - 1);
      int64_t& position = stacked_pos(stacked_pos_idx);
      if (position == num_shards) {
        VLOG(5) << "Fail because stacked position overflow " << position
                << " device_groups " << device_groups.num_groups() << " ["
                << absl::StrJoin(indices, ",") << "]";
        VLOG(5) << "Device: " << device;
        VLOG(5) << "Indices: " << absl::StrJoin(indices, ",");
        VLOG(5) << "Grouped tiling: " << grouped_tiling.ToString();
        return std::nullopt;
      }
      auto stacked_indices = indices;
      stacked_indices.back() = position++;
      grouped_tiling(stacked_indices) = device_idx;
    }
    group_sharding =
        HloSharding::PartialTile(grouped_tiling, sharding.metadata());
    if (!final_sharding) {
      final_sharding = group_sharding;
      continue;
    }
    if (*final_sharding != group_sharding) {
      VLOG(5) << "Fail because final sharding different from group sharding: "
              << final_sharding->ToString() << " vs "
              << group_sharding.ToString();
      return std::nullopt;
    }
  }
  return GroupedSharding(device_groups, {sharding.num_dimensions() - 1},
                         {shard_size_on_replicated_dim},
                         sharding.num_dimensions() - 1, *final_sharding,
                         /*subgroup_manual=*/false);
}

HloSharding UngroupSharding(const GroupedSharding& grouped_sharding) {
  DimensionVector tiling_dims;
  bool partial_sharding = false;
  std::vector<OpSharding::Type> subgroup_types;
  auto grouped_tiling = grouped_sharding.sharding.tile_assignment();
  if (grouped_sharding.sharding.IsReplicatedOrSingleDevice()) {
    tiling_dims = DimensionVector(grouped_sharding.data_rank, 1);
    if (grouped_sharding.device_groups.num_devices_per_group() != 1 ||
        absl::c_linear_search(grouped_sharding.group_dims,
                              tiling_dims.size())) {
      // This is partial sharding.
      tiling_dims.push_back(
          grouped_sharding.device_groups.num_devices_per_group());
      partial_sharding = true;
    }
    grouped_tiling = TileAssignment(tiling_dims);
  }

  // Handles subgroup manual first.
  if (grouped_sharding.subgroup_manual) {
    partial_sharding = grouped_sharding.sharding.ReplicateOnLastTileDim() ||
                       grouped_sharding.sharding.IsReplicated();
    int64_t subgroup_dim_size = grouped_sharding.group_dims.size();
    if (partial_sharding) {
      subgroup_dim_size++;
    }
    subgroup_types = std::vector<OpSharding::Type>(subgroup_dim_size,
                                                   OpSharding::REPLICATED);
    if (!grouped_sharding.sharding.IsReplicatedOrSingleDevice()) {
      tiling_dims.assign(grouped_sharding.sharding.dimensions().begin(),
                         grouped_sharding.sharding.dimensions().end());
    }
    for (int i = 0; i < grouped_sharding.group_dims.size(); i++) {
      subgroup_types[grouped_sharding.group_dims[i] -
                     grouped_sharding.data_rank] = OpSharding::MANUAL;
      tiling_dims.insert(tiling_dims.begin() + grouped_sharding.group_dims[i],
                         1);
    }
  } else if (!grouped_sharding.sharding.IsReplicatedOrSingleDevice()) {
    // Handles tile replicated.
    partial_sharding = grouped_sharding.sharding.ReplicateOnLastTileDim();
    tiling_dims.assign(grouped_sharding.sharding.dimensions().begin(),
                       grouped_sharding.sharding.dimensions().end());
    if (absl::c_linear_search(grouped_sharding.group_dims,
                              tiling_dims.size())) {
      tiling_dims.push_back(1);
      partial_sharding = true;
    }
  }

  DimensionVector group_dim_sizes_and_tiling_dims(
      grouped_sharding.group_dim_sizes.begin(),
      grouped_sharding.group_dim_sizes.end());
  group_dim_sizes_and_tiling_dims.insert(group_dim_sizes_and_tiling_dims.end(),
                                         tiling_dims.begin(),
                                         tiling_dims.end());
  DimensionVector sorted_group_dims(grouped_sharding.group_dims.size());
  std::partial_sort_copy(grouped_sharding.group_dims.begin(),
                         grouped_sharding.group_dims.end(),
                         sorted_group_dims.begin(), sorted_group_dims.end());
  absl::flat_hash_map<int64_t, int64_t> group_dim_to_index(
      grouped_sharding.group_dims.size());
  for (int64_t i = 0; i < sorted_group_dims.size(); ++i) {
    group_dim_to_index[sorted_group_dims[i]] = sorted_group_dims[i] + i;
  }

  std::vector<int> perm(tiling_dims.size() + grouped_sharding.group_dims.size(),
                        -1);
  for (int64_t i = 0; i < grouped_sharding.group_dims.size(); i++) {
    perm[group_dim_to_index[grouped_sharding.group_dims[i]]] = i;
  }
  int64_t j = grouped_sharding.group_dims.size();
  for (int64_t i = 0; i < perm.size(); i++) {
    if (perm[i] == -1) {
      perm[i] = j++;
    }
  }

  CHECK_EQ(grouped_tiling.num_elements(),
           grouped_sharding.device_groups.num_devices_per_group());
  TileAssignment flattened_tile_assignment;
  // If the inner sharding (grouped_tiling) is iota tile, we can just apply the
  // inner sharding's reshape and transpose on the device groups to flatten the
  // device groups. Here is an example.
  // Inner tiling: [2,2]<=T(1,0)
  // Device groups: [2,4]<=[8] = [[0,1,2,3], [4,5,6,7]]
  // 1. Reshape device groups from [2,4] to [2,2,2] -> [[[0,1], [2,3]], [[4,5],
  // [6,7]]]
  // 2. Apply transpose specified by inner sharding: T(0,1,2) -> T(0,2,1) =
  // [[[0,2],[1,3], [[4,6], [5,7]]]
  if (grouped_tiling.iota().has_value()) {
    std::vector<int64_t> reshape_dims(
        grouped_tiling.iota()->reshape_dims().begin(),
        grouped_tiling.iota()->reshape_dims().end());
    std::vector<int> perm(grouped_tiling.iota()->transpose_perm().begin(),
                          grouped_tiling.iota()->transpose_perm().end());
    reshape_dims.insert(reshape_dims.begin(),
                        grouped_sharding.device_groups.num_groups());
    for (int i = 0; i < perm.size(); i++) {
      perm[i] = perm[i] + 1;
    }
    perm.insert(perm.begin(), 0);
    flattened_tile_assignment =
        grouped_sharding.device_groups.Reshape(reshape_dims)
            .Transpose(perm)
            .Reshape(group_dim_sizes_and_tiling_dims);
  } else {
    Array<int64_t> tiling(group_dim_sizes_and_tiling_dims);
    std::vector<int64_t> flattened_device_groups;
    auto device_groups = grouped_sharding.device_groups;
    flattened_device_groups.reserve(device_groups.num_total_devices());

    for (int64_t i = 0; i < device_groups.num_groups(); ++i) {
      // Reorder the device_groups based on the grouped_tiling.array()
      for (int64_t j = 0; j < device_groups.num_devices_per_group(); ++j) {
        flattened_device_groups.push_back(
            device_groups(i, *(grouped_tiling.array().begin() + j)));
      }
    }
    tiling.SetValues(flattened_device_groups);
    flattened_tile_assignment = TileAssignment(
        std::make_shared<const Array<int64_t>>(std::move(tiling)));
  }

  for (int64_t i = 0; i < grouped_sharding.group_dims.size(); ++i) {
    int64_t dim = grouped_sharding.group_dims[i];
    tiling_dims[dim] *= grouped_sharding.group_dim_sizes[i];
  }
  flattened_tile_assignment =
      flattened_tile_assignment.Transpose(perm).Reshape(tiling_dims);
  if (grouped_sharding.subgroup_manual) {
    return HloSharding::Subgroup(flattened_tile_assignment, subgroup_types,
                                 grouped_sharding.sharding.metadata());
  }
  return partial_sharding ? HloSharding::PartialTile(flattened_tile_assignment)
                          : HloSharding::Tile(flattened_tile_assignment);
}

bool DeviceGroupsAreMatch(GroupedSharding& lhs, GroupedSharding& rhs,
                          bool ignore_group_order) {
  if (lhs.device_groups.num_groups() != rhs.device_groups.num_groups()) {
    return false;
  }

  // If both the device groups are in iota format, we can compare the iota
  // representation directly as this is quite fast.
  if (lhs.device_groups.has_iota() && rhs.device_groups.has_iota() &&
      lhs.device_groups == rhs.device_groups) {
    return true;
  }

  bool matching_groups = true;
  std::vector<int64_t> device_to_ref_group(
      lhs.device_groups.num_total_devices());
  for (int64_t g = 0; g < lhs.device_groups.num_groups(); ++g) {
    for (int64_t d = 0; d < lhs.device_groups.num_devices_per_group(); ++d) {
      device_to_ref_group[lhs.device_groups(g, d)] = g;
    }
  }
  auto unique_ref_dev_group = [&](int64_t group) -> int64_t {
    int64_t ref_g = -1;
    for (int64_t device_idx = 0;
         device_idx < rhs.device_groups.num_devices_per_group(); ++device_idx) {
      const int64_t device = rhs.device_groups(group, device_idx);
      if (ref_g == -1) {
        ref_g = device_to_ref_group[device];
      } else if (ref_g != device_to_ref_group[device]) {
        return -1;
      }
    }
    return ref_g;
  };
  for (int64_t g = 0; g < rhs.device_groups.num_groups(); ++g) {
    int64_t ref_g = unique_ref_dev_group(g);
    if (ref_g < 0 || (!ignore_group_order && g != ref_g)) {
      matching_groups = false;
      break;
    }
  }

  return matching_groups;
}

HloSharding SplitShardingDimension(const HloSharding& sharding,
                                   int64_t dimension, int64_t new_dim_size) {
  CHECK_GT(sharding.TiledDataRank(), dimension);
  CHECK_EQ(sharding.dimension(dimension) % new_dim_size, 0)
      << "dim size " << new_dim_size;

  if (sharding.UseNamedShardingLeaf()) {
    const NamedSharding& named_sharding = sharding.named_sharding();
    std::vector<NamedSharding::DimensionSharding> new_dim_shardings(
        named_sharding.dim_shardings().begin(),
        named_sharding.dim_shardings().end());

    std::optional<NamedSharding::DimensionSharding> sliced =
        new_dim_shardings[dimension].Slice(named_sharding.mesh(), new_dim_size);
    CHECK(sliced.has_value()) << "Could not slice dimension " << dimension
                              << " with size " << new_dim_size;

    new_dim_shardings.insert(new_dim_shardings.begin() + dimension, *sliced);

    return HloSharding(NamedSharding(
        named_sharding.mesh(), new_dim_shardings,
        named_sharding.replicated_axes(), named_sharding.unreduced_axes(),
        named_sharding.manual_axes(), named_sharding.metadata()));
  }

  DimensionVector dimensions(sharding.dimensions().begin(),
                             sharding.dimensions().end());
  int64_t current_dimension = dimensions[dimension];
  dimensions.insert(dimensions.begin() + dimension + 1,
                    current_dimension / new_dim_size);
  dimensions[dimension] = new_dim_size;
  auto new_tile_assignment = sharding.tile_assignment().Reshape(dimensions);
  return sharding.ReplicateOnLastTileDim()
             ? HloSharding::PartialTile(new_tile_assignment)
             : HloSharding::Subgroup(new_tile_assignment,
                                     sharding.subgroup_types());
}

HloSharding MergeShardingDimension(const HloSharding& sharding,
                                   int64_t dimension) {
  CHECK_GT(sharding.TiledDataRank(), dimension + 1);
  if (sharding.UseNamedShardingLeaf()) {
    const NamedSharding& named_sharding = sharding.named_sharding();
    std::vector<NamedSharding::DimensionSharding> merged_dim_shardings(
        named_sharding.dim_shardings().begin(),
        named_sharding.dim_shardings().end());

    merged_dim_shardings[dimension].Append(merged_dim_shardings[dimension + 1],
                                           named_sharding.mesh());
    merged_dim_shardings.erase(merged_dim_shardings.begin() + dimension + 1);

    return HloSharding(NamedSharding(
        named_sharding.mesh(), merged_dim_shardings,
        named_sharding.replicated_axes(), named_sharding.unreduced_axes(),
        named_sharding.manual_axes(), named_sharding.metadata()));
  }
  DimensionVector dimensions(sharding.dimensions().begin(),
                             sharding.dimensions().end());
  dimensions[dimension] *= dimensions[dimension + 1];
  dimensions.erase(dimensions.begin() + dimension + 1);
  auto new_tile_assignment = sharding.tile_assignment().Reshape(dimensions);
  return sharding.ReplicateOnLastTileDim()
             ? HloSharding::PartialTile(new_tile_assignment)
             : HloSharding::Subgroup(new_tile_assignment,
                                     sharding.subgroup_types());
}

std::shared_ptr<const HloSharding> CreateTupleSharding(
    const Shape& shape, absl::Span<const HloInstruction* const> elements) {
  bool any_sharding = false;
  bool any_named_sharding = false;
  for (const HloInstruction* element : elements) {
    if (element->has_sharding()) {
      any_sharding = true;
      any_named_sharding |= element->sharding().UseNamedShardingLeaf();
    }
  }
  if (!any_sharding) {
    return nullptr;
  }

  std::vector<HloSharding> sub_shardings;
  sub_shardings.reserve(elements.size());
  for (const HloInstruction* element : elements) {
    if (element->has_sharding()) {
      sub_shardings.push_back(element->sharding());
    } else {
      sub_shardings.push_back(any_named_sharding
                                  ? HloSharding(NamedSharding::Replicate())
                                  : HloSharding::Replicate());
    }
  }
  return std::make_shared<const HloSharding>(
      HloSharding::Tuple(shape, sub_shardings));
}

std::optional<int64_t> GetFirstTargetDimToMoveShardingTiles(
    const Shape& shape, const HloSharding& sharding, int64_t source_dim,
    std::function<bool(int64_t)> can_be_target_dim) {
  if (shape.dimensions().size() < 2 || shape.dimensions(source_dim) == 1) {
    return std::nullopt;
  }
  if (!sharding.IsTiled() || sharding.dimension(source_dim) == 1) {
    return std::nullopt;
  }

  for (int64_t dim = 0; dim < shape.dimensions().size(); ++dim) {
    if (dim == source_dim) {
      continue;
    }
    if (!can_be_target_dim(dim)) {
      continue;
    }
    const int64_t merged_tile_dims =
        sharding.dimension(source_dim) * sharding.dimension(dim);
    if (shape.dimensions(dim) % merged_tile_dims == 0) {
      return dim;
    }
  }

  return std::nullopt;
}

std::optional<HloSharding> GetOutputSharding(
    const HloInstruction* instruction) {
  if (!instruction->has_sharding()) {
    return std::nullopt;
  }
  if (instruction->opcode() == HloOpcode::kOutfeed) {
    // Sometime when the same sharding is applied to both the tuple sharding
    // encoding is a single element sharding.
    if (!instruction->sharding().IsTuple()) {
      return instruction->sharding();
    }
    // Token sharding is always the last one.
    return instruction->sharding().tuple_elements().back();
  }
  return instruction->sharding();
}

Shape UntileShape(const HloSharding& sharding, const Shape& shape) {
  if (!sharding.IsTuple()) {
    return UntileLeafShape(sharding, shape);
  }
  Shape result_shape = shape;
  ShapeUtil::ForEachMutableSubshape(
      &result_shape,
      [&shape, &sharding](Shape* subshape, const ShapeIndex& index) {
        if (!ShapeUtil::IsLeafIndex(shape, index)) {
          return;
        }
        const HloSharding& subshape_sharding =
            sharding.GetSubSharding(shape, index);
        *subshape = UntileLeafShape(subshape_sharding, *subshape);
      });

  return result_shape;
}

Shape UntileLeafShape(const HloSharding& sharding, const Shape& shape) {
  if (!sharding.IsTiled()) {
    return shape;
  }
  if (!shape.IsArray()) {
    return shape;
  }
  Shape result_shape = shape;
  // sharding.TiledDataRank() == i < shape.dimensions_size() is not always true?
  for (int64_t i = 0;
       i < sharding.TiledDataRank() && i < shape.dimensions().size(); ++i) {
    result_shape.set_dimensions(i, shape.dimensions(i) * sharding.dimension(i));
  }
  return result_shape;
}

Shape TileShape(const HloSharding& sharding, const Shape& shape) {
  if (!sharding.IsTuple()) {
    return TileLeafShape(sharding, shape);
  }
  Shape result_shape = shape;
  ShapeUtil::ForEachMutableSubshape(
      &result_shape,
      [&shape, &sharding](Shape* subshape, const ShapeIndex& index) {
        if (!ShapeUtil::IsLeafIndex(shape, index)) {
          return;
        }
        const HloSharding& subshape_sharding =
            sharding.GetSubSharding(shape, index);
        *subshape = TileLeafShape(subshape_sharding, *subshape);
      });

  return result_shape;
}

Shape TileLeafShape(const HloSharding& sharding, const Shape& shape) {
  if (!sharding.IsTiled()) {
    return shape;
  }
  if (!shape.IsArray()) {
    return shape;
  }
  Shape result_shape = shape;
  for (int64_t i = 0;
       i < sharding.TiledDataRank() && i < shape.dimensions().size(); ++i) {
    CHECK_EQ(shape.dimensions(i) % sharding.dimension(i), 0);
    result_shape.set_dimensions(i, shape.dimensions(i) / sharding.dimension(i));
  }
  return result_shape;
}

namespace {
bool EvenlyPartitions(const Shape& shape, const HloSharding& sharding) {
  if (!sharding.IsTiled()) {
    return true;
  }
  if (sharding.IsTuple()) {
    for (int64_t i = 0; i < ShapeUtil::TupleElementCount(shape); ++i) {
      if (!EvenlyPartitions(ShapeUtil::GetTupleElementShape(shape, i),
                            sharding.GetSubSharding(shape, {i}))) {
        return false;
      }
    }
    return true;
  }
  for (int64_t i = 0; i < shape.dimensions().size(); ++i) {
    if (shape.dimensions(i) % sharding.dimension(i) != 0) {
      return false;
    }
  }
  return true;
};
}  // namespace

void ReplicateBoundaryShardingsIfIndivisible(
    HloModule* module, absl::Span<const bool> process_output,
    absl::Span<const bool> process_parameters) {
  auto params = module->entry_computation()->parameter_instructions();
  if (process_parameters.size() == params.size()) {
    for (int64_t i = 0; i < params.size(); ++i) {
      if (params[i]->has_sharding() && process_parameters[i] &&
          !EvenlyPartitions(params[i]->shape(), params[i]->sharding())) {
        params[i]->set_sharding(HloSharding::Replicate());
      }
    }
  } else if (params.size() == 1 && params[0]->shape().IsTuple() &&
             params[0]->has_sharding() &&
             params[0]->shape().tuple_shapes().size() ==
                 process_parameters.size()) {
    HloSharding param_sharding = params[0]->sharding();
    for (int64_t i = 0; i < params[0]->shape().tuple_shapes().size(); ++i) {
      if (process_parameters[i] &&
          !EvenlyPartitions(
              params[0]->shape().tuple_shapes(i),
              params[0]->sharding().GetSubSharding(params[0]->shape(), {i}))) {
        param_sharding.tuple_elements()[i] = HloSharding::Replicate();
      }
    }
    params[0]->set_sharding(std::move(param_sharding));
  }

  HloInstruction* root = module->entry_computation()->root_instruction();
  if (!root->has_sharding()) {
    return;
  }

  if (root->shape().IsTuple()) {
    if (process_output.size() == root->shape().tuple_shapes().size()) {
      // The output shape is a tuple and sharding propagation is allowed for
      // at least one of its elements.
      HloSharding root_sharding = root->sharding();
      for (int64_t i = 0; i < root->shape().tuple_shapes().size(); ++i) {
        if (process_output[i] &&
            !EvenlyPartitions(root->shape().tuple_shapes(i),
                              root_sharding.tuple_elements()[i])) {
          root_sharding.tuple_elements()[i] = HloSharding::Replicate();
        }
      }
      root->set_sharding(std::move(root_sharding));
    }
    return;
  }

  CHECK_EQ(process_output.size(), 1);
  if (process_output.front() &&
      !EvenlyPartitions(root->shape(), root->sharding())) {
    root->set_sharding(HloSharding::Replicate());
  }
}

absl::Status CanonicalizeLayoutAfterShardingPropagation(
    HloModule* module, absl::Span<const bool> update_output_layout,
    absl::Span<const bool> update_parameters_layout) {
  if (!module->layout_canonicalization_callback()) {
    VLOG(4) << "There is no registered layout_canonicalization_callback.";
    return absl::OkStatus();
  }
  ABSL_ASSIGN_OR_RETURN(auto shapes_with_layout,
                   module->layout_canonicalization_callback()(*module));

  if (module->entry_computation_layout().result_layout().LayoutIsSet() &&
      absl::c_any_of(update_output_layout, [](bool v) { return v; })) {
    if (absl::c_all_of(update_output_layout, [](bool v) { return v; })) {
      ABSL_RETURN_IF_ERROR(module->mutable_entry_computation_layout()
                          ->mutable_result_layout()
                          ->CopyLayoutFromShape(shapes_with_layout.second));
    } else {
      Shape result_shape = module->mutable_entry_computation_layout()
                               ->mutable_result_layout()
                               ->shape();
      CHECK_EQ(result_shape.tuple_shapes().size(),
               shapes_with_layout.second.tuple_shapes().size());
      for (int64_t i = 0; i < result_shape.tuple_shapes().size(); ++i) {
        if (update_output_layout[i]) {
          *result_shape.mutable_tuple_shapes(i) =
              shapes_with_layout.second.tuple_shapes(i);
        }
      }
      ABSL_RETURN_IF_ERROR(module->mutable_entry_computation_layout()
                          ->mutable_result_layout()
                          ->CopyLayoutFromShape(result_shape));
    }
  }

  if (absl::c_any_of(update_parameters_layout, [](bool v) { return v; })) {
    for (int64_t i = 0; i < module->entry_computation()->num_parameters();
         ++i) {
      bool update_parameter_layout = update_parameters_layout.size() == 1
                                         ? update_parameters_layout[0]
                                         : update_parameters_layout[i];
      bool parameter_layout_is_set =
          module->entry_computation_layout().parameter_layout(i).LayoutIsSet();
      if (update_parameter_layout && parameter_layout_is_set) {
        ABSL_RETURN_IF_ERROR(module->mutable_entry_computation_layout()
                            ->mutable_parameter_layout(i)
                            ->CopyLayoutFromShape(shapes_with_layout.first[i]));
      }
    }
  }

  return absl::OkStatus();
}

// Returns
// - 1, iff `lhs` is strictly better than `rhs`.
// - 2, iff `rhs` is strictly better than `lhs`.
// - 0 or 3, otherwise.
//
// Notes:
// - We think manual shardings are strictly better than tile maximal shardings.
// - For tuples we consider lhs to have a better sharding if none of the
//   elements are worse and at least one element is better then in rhs
//   sharding.
int MaskTupleShardingStrictlyBetter(const HloSharding& lhs,
                                    const HloSharding& rhs) {
  DCHECK(lhs.IsTuple());
  DCHECK(rhs.IsTuple());
  const auto& lhs_shardings = lhs.tuple_elements();
  const auto& rhs_shardings = rhs.tuple_elements();
  CHECK_EQ(lhs_shardings.size(), rhs_shardings.size());
  int mask = 0;
  for (int64_t i = 0; i < lhs_shardings.size(); ++i) {
    const auto& lhs_shard = lhs_shardings[i];
    const auto& rhs_shard = rhs_shardings[i];
    CHECK_EQ(lhs_shard.IsTuple(), rhs_shard.IsTuple());
    if (lhs_shard.IsTuple()) {
      mask |= MaskTupleShardingStrictlyBetter(lhs_shard, rhs_shard);
    } else {
      if (lhs_shard.IsManualLeaf() &&
          rhs_shard.IsReplicatedOrSingleDeviceLeaf()) {
        mask |= 1;
      }
      if (rhs_shard.IsManualLeaf() &&
          lhs_shard.IsReplicatedOrSingleDeviceLeaf()) {
        mask |= 2;
      }
    }
    if (mask == 3) {
      break;
    }
  }
  return mask;
}

bool IsShardingStrictlyBetter(const HloSharding& lhs, const HloSharding& rhs) {
  CHECK_EQ(lhs.IsTuple(), rhs.IsTuple()) << lhs << " <> " << rhs;
  if (lhs.IsTuple()) {
    return MaskTupleShardingStrictlyBetter(lhs, rhs) == 1;
  }
  return lhs.IsManualLeaf() && rhs.IsReplicatedOrSingleDeviceLeaf();
}

std::optional<HloSharding> ReturnImprovedShardingImpl(
    HloSharding from, const HloSharding* to_improved,
    const Shape& to_improved_shape, bool may_combine_partial_sharding,
    bool allow_aggressive_resharding) {
  // Always allow improve the sharding if it's straightly better.
  if (to_improved != nullptr && IsShardingStrictlyBetter(from, *to_improved)) {
    return from;
  }
  // We don't want to propagate single device, unreduced, or unknown shardings.
  if (from.IsSingleDevice() || from.IsUnreduced() ||
      from.IsUnreducedSubgroup() || from.IsUnknown()) {
    return std::nullopt;
  }
  // Any sharding is better than no sharding.
  if (to_improved == nullptr) {
    return from;
  }
  // We don't want to propagate manual shardings.
  if (from.IsManual()) {
    return std::nullopt;
  }
  int64_t sharding_tiles;
  if (!from.IsTuple()) {
    sharding_tiles = from.NumTiles();
  }
  if (MergeSharding(*to_improved, &from, may_combine_partial_sharding)) {
    // Override existing tiled sharding only when the new sharding is compatible
    // with the existing one. This avoids unexpected resharding when `sharding`
    // just has more tiles than existing sharding but they are not mergeable.
    if (!allow_aggressive_resharding && to_improved_shape.IsArray() &&
        !to_improved->IsReplicatedOrSingleDevice() &&
        from.NumTiles() == sharding_tiles &&
        !IsSubTilingOrEqualSharding(to_improved_shape, from, *to_improved)) {
      VLOG(10) << "Not merging because of different device distribution";
      VLOG(10) << "Instr sharding: " << to_improved->ToString();
      VLOG(10) << "New sharding " << from.ToString();
      return std::nullopt;
    }
    return from;
  }
  return std::nullopt;
}

HloSharding InferDotOperandSharding(
    const HloSharding* dot_sharding, const HloSharding* other_operand_sharding,
    int64_t operand_index,
    const dot_as_convolution_util::DotConvolutionDimsInfo& dnums,
    bool consider_other_operand, bool may_combine_partial_sharding) {
  CHECK(operand_index == 0 || operand_index == 1);
  CHECK(dnums.conv_spatial_dims.empty());

  std::vector<int64_t> output_dims_to_replicate;
  std::vector<int64_t> other_operand_dims_to_replicate;
  for (const auto& dim : operand_index == 0 ? dnums.rhs_non_contracting_dims
                                            : dnums.lhs_non_contracting_dims) {
    output_dims_to_replicate.push_back(dim.output);
    other_operand_dims_to_replicate.push_back(operand_index == 0 ? dim.rhs
                                                                 : dim.lhs);
  }
  // If this dot is interpreted from a conv, then contracting dims may have
  // corresponding spatial dimensions in the output, and this operand's
  // non-contracting dims may have corresponding spatial dims in the other
  // operand.
  for (const auto& dim : dnums.contracting_dims) {
    if (dim.output >= 0) {
      output_dims_to_replicate.push_back(dim.output);
    }
  }
  for (const auto& dim : operand_index == 0 ? dnums.lhs_non_contracting_dims
                                            : dnums.rhs_non_contracting_dims) {
    int64_t other_dim = operand_index == 0 ? dim.rhs : dim.lhs;
    if (other_dim >= 0) {
      other_operand_dims_to_replicate.push_back(other_dim);
    }
  }

  int64_t operand_shape_rank =
      operand_index == 0 ? dnums.lhs_shape_rank : dnums.rhs_shape_rank;
  int64_t other_shape_rank =
      operand_index == 0 ? dnums.rhs_shape_rank : dnums.lhs_shape_rank;

  HloSharding sharding = HloSharding::Replicate();

  if (dot_sharding != nullptr) {
    HloSharding output_other_dims_replicated =
        PartiallyReplicateTiledShardingOnDims(*dot_sharding,
                                              output_dims_to_replicate);

    std::vector<int64_t> output_to_operand_dims(dnums.output_shape_rank, -1);
    std::vector<int64_t> operand_to_output_dims(operand_shape_rank, -1);
    for (const auto& dim : dnums.batch_dims) {
      output_to_operand_dims[dim.output] =
          operand_index == 0 ? dim.lhs : dim.rhs;
      operand_to_output_dims[operand_index == 0 ? dim.lhs : dim.rhs] =
          dim.output;
    }
    for (const auto& dim : operand_index == 0
                               ? dnums.lhs_non_contracting_dims
                               : dnums.rhs_non_contracting_dims) {
      output_to_operand_dims[dim.output] =
          operand_index == 0 ? dim.lhs : dim.rhs;
      operand_to_output_dims[operand_index == 0 ? dim.lhs : dim.rhs] =
          dim.output;
    }
    sharding = std::move(*TransposeShardingWithCollapsedDims(
        output_other_dims_replicated, output_to_operand_dims,
        operand_to_output_dims));
  }

  if (consider_other_operand && other_operand_sharding != nullptr &&
      !other_operand_sharding->IsSingleDevice()) {
    auto other_operand_dims_replicated = PartiallyReplicateTiledShardingOnDims(
        *other_operand_sharding, other_operand_dims_to_replicate);

    std::vector<int64_t> other_to_operand_dims(other_shape_rank, -1);
    std::vector<int64_t> operand_to_other_dims(operand_shape_rank, -1);
    for (const auto& dim : dnums.batch_dims) {
      other_to_operand_dims[operand_index == 0 ? dim.rhs : dim.lhs] =
          operand_index == 0 ? dim.lhs : dim.rhs;
      operand_to_other_dims[operand_index == 0 ? dim.lhs : dim.rhs] =
          operand_index == 0 ? dim.rhs : dim.lhs;
    }
    for (const auto& dim : dnums.contracting_dims) {
      other_to_operand_dims[operand_index == 0 ? dim.rhs : dim.lhs] =
          operand_index == 0 ? dim.lhs : dim.rhs;
      operand_to_other_dims[operand_index == 0 ? dim.lhs : dim.rhs] =
          operand_index == 0 ? dim.rhs : dim.lhs;
    }
    HloSharding sharding_from_other = *TransposeShardingWithCollapsedDims(
        other_operand_dims_replicated, other_to_operand_dims,
        operand_to_other_dims);
    if (MergeSharding(sharding, &sharding_from_other,
                      may_combine_partial_sharding)) {
      sharding = std::move(sharding_from_other);
    }
  }

  return sharding;
}

HloSharding InferDotOperandSharding(
    const HloInstruction* dot, int64_t operand_index,
    const dot_as_convolution_util::DotConvolutionDimsInfo& dnums,
    bool consider_other_operand, bool may_combine_partial_sharding) {
  CHECK(dot->opcode() == HloOpcode::kDot ||
        dot->opcode() == HloOpcode::kConvolution);

  const HloInstruction* other_operand = dot->operand(1 - operand_index);
  return InferDotOperandSharding(
      dot->has_sharding() ? &dot->sharding() : nullptr,
      other_operand->has_sharding() ? &other_operand->sharding() : nullptr,
      operand_index, dnums, consider_other_operand,
      may_combine_partial_sharding);
}

std::vector<std::vector<int64_t>>
DeviceGroupTileAssignment::flattened_device_groups() const {
  std::vector<std::vector<int64_t>> result;
  result.reserve(num_groups());
  for (auto it = array().begin(); it != array().end();
       it += num_devices_per_group()) {
    result.emplace_back(it, it + num_devices_per_group());
  }
  return result;
}

void ConvertV2ToV1Sharding(OpSharding& sharding) {
  if (sharding.type() != OpSharding::OTHER ||
      sharding.iota_reshape_dims().empty()) {
    return;
  }

  // V2 Sharding uses iota_reshape_dims and iota_transpose_perm, while V1
  // Sharding uses tile_assignment_devices.
  absl::c_copy(
      ToArray(sharding.iota_reshape_dims(), sharding.iota_transpose_perm(),
              sharding.tile_assignment_dimensions()),
      tsl::protobuf::RepeatedFieldBackInserter(
          sharding.mutable_tile_assignment_devices()));
  sharding.clear_iota_reshape_dims();
  sharding.clear_iota_transpose_perm();
}

}  // namespace hlo_sharding_util
}  // namespace xla
