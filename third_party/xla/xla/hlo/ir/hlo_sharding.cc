/* Copyright 2017 The OpenXLA Authors.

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

#include "xla/hlo/ir/hlo_sharding.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/optimization.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "third_party/highway/hwy/contrib/sort/order.h"
#include "third_party/highway/hwy/contrib/sort/vqsort.h"
#include "xla/array.h"
#include "xla/hlo/ir/hlo_op_metadata.h"
#include "xla/hlo/ir/mesh_and_axis.h"
#include "xla/hlo/ir/named_sharding.h"
#include "xla/overflow_util.h"
#include "xla/printer.h"
#include "xla/shape.h"
#include "xla/shape_tree.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/tsl/platform/errors.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

using absl::StrCat;

// Helper to group minor dimensions totaling a given group size while preserving
// V2 format. Returns true if such grouping is successful, otherwise returns
// false and will need to fallback to V1 sharding.
bool GroupMinorIotaDimsSorted(absl::Span<const int64_t> dims,
                              absl::Span<const int> perm, int64_t group_size,
                              absl::InlinedVector<int64_t, 6>& new_dims,
                              absl::InlinedVector<int, 6>& new_perm) {
  DCHECK_GT(group_size, 1);
  int grouped_dims = 0;
  std::optional<std::pair<int, int64_t>> split_dim_and_size;
  for (int i = perm.size() - 1; i >= 0; --i) {
    const int dim = perm[i];
    const int64_t dim_size = dims[dim];
    if (dim_size <= group_size) {
      if (group_size % dim_size != 0) {
        return false;
      }
      group_size /= dim_size;
      ++grouped_dims;
    } else {
      if (dim_size % group_size != 0) {
        return false;
      }
      split_dim_and_size.emplace(dim, dim_size / group_size);
      ++grouped_dims;
      group_size = 1;
      break;
    }
  }
  if (!split_dim_and_size.has_value()) {
    new_dims.assign(dims.begin(), dims.end());
    new_perm.assign(perm.begin(), perm.end());
    std::stable_sort(new_perm.end() - grouped_dims, new_perm.end());
    return true;
  }
  new_dims.resize(dims.size() + 1);
  new_perm.resize(perm.size() + 1);
  const int split_i = split_dim_and_size->first;
  for (int i = 0; i < split_i; ++i) {
    new_dims[i] = dims[i];
  }
  new_dims[split_i] = split_dim_and_size->second;
  new_dims[split_i + 1] = dims[split_i] / split_dim_and_size->second;
  for (int i = split_i + 2; i < new_perm.size(); ++i) {
    new_dims[i] = dims[i - 1];
  }
  int perm_split = 0;
  for (int i = 0; i < perm.size(); ++i) {
    const int perm_dim = perm[i];
    new_perm[i] = perm_dim <= split_i ? perm_dim : (perm_dim + 1);
    if (perm_dim == split_i) {
      perm_split = i;
      break;
    }
  }
  new_perm[perm_split + 1] = new_perm[perm_split] + 1;
  for (int i = perm_split + 2; i < new_perm.size(); ++i) {
    const int perm_dim = perm[i - 1];
    new_perm[i] = perm_dim <= split_i ? perm_dim : (perm_dim + 1);
  }
  std::stable_sort(new_perm.end() - grouped_dims, new_perm.end());
  return true;
}

// Advances the specified set of indexes and returns true if we haven't
// wrapped around (i.e. result isn't {0, 0, ...}).
bool NextIndex(absl::InlinedVector<int64_t, 6>* index,
               absl::Span<const int64_t> limit) {
  DCHECK_LE(index->size(), limit.size());
  for (int64_t i = index->size() - 1; i >= 0; --i) {
    ++(*index)[i];
    if ((*index)[i] < limit[i]) {
      return true;
    }
    (*index)[i] = 0;
  }
  return false;
}

std::vector<AxisRef> GetOrderedAxisRefs(const NamedSharding& sharding) {
  absl::flat_hash_map<int64_t, std::vector<int64_t>> axis_index_to_pre_sizes;
  const Mesh& mesh = sharding.mesh();
  for (int64_t i = 0; i < mesh.axis_sizes().size(); ++i) {
    axis_index_to_pre_sizes[i].push_back(1);
    axis_index_to_pre_sizes[i].push_back(mesh.axis_sizes()[i]);
  }

  auto collect_axis_ref = [&](const AxisRef& axis_ref) {
    if (axis_ref.sub_axis_info().has_value()) {
      axis_index_to_pre_sizes[axis_ref.mesh_axis_index()].push_back(
          axis_ref.sub_axis_info()->pre_size);
      axis_index_to_pre_sizes[axis_ref.mesh_axis_index()].push_back(
          axis_ref.sub_axis_info()->next_pre_size());
    }
  };

  for (const NamedSharding::DimensionSharding& dim_sharding :
       sharding.dim_shardings()) {
    for (const AxisRef& axis_ref : dim_sharding.axes()) {
      collect_axis_ref(axis_ref);
    }
  }
  for (const AxisRef& axis_ref : sharding.replicated_axes()) {
    collect_axis_ref(axis_ref);
  }
  for (const AxisRef& axis_ref : sharding.unreduced_axes()) {
    collect_axis_ref(axis_ref);
  }
  for (const AxisRef& axis_ref : sharding.manual_axes()) {
    collect_axis_ref(axis_ref);
  }

  std::vector<AxisRef> axis_refs;
  axis_refs.reserve(mesh.axis_sizes().size());
  for (int64_t i = 0; i < mesh.axis_sizes().size(); ++i) {
    std::vector<int64_t>& pre_sizes = axis_index_to_pre_sizes[i];
    if (pre_sizes.size() == 2) {
      // Full axis
      axis_refs.emplace_back(i);
      continue;
    }
    absl::c_sort(pre_sizes);
    pre_sizes.erase(std::unique(pre_sizes.begin(), pre_sizes.end()),
                    pre_sizes.end());
    for (int64_t j = 0; j < pre_sizes.size() - 1; ++j) {
      int64_t pre_size = pre_sizes[j];
      int64_t size = pre_sizes[j + 1] / pre_size;
      axis_refs.push_back(AxisRef(i, {pre_size, size}));
    }
  }
  return axis_refs;
}

absl::StatusOr<int64_t> ValidatePositiveTileDimensions(
    absl::Span<const int64_t> dims) {
  int64_t product = 1;
  for (int64_t dim : dims) {
    if (dim <= 0) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Tile assignment dimensions must be positive, got %d", dim));
    }
    auto [next, overflow] = OverflowSafeMultiply(product, dim);
    if (overflow) {
      return absl::InvalidArgumentError(
          "Product of tile assignment dimensions overflows int64_t");
    }
    product = next;
  }
  return product;
}

absl::Status ValidateExplicitDeviceIds(absl::Span<const int64_t> devices) {
  const int64_t count = static_cast<int64_t>(devices.size());
  std::vector<bool> seen_dense(count, false);
  absl::flat_hash_set<int64_t> seen_sparse;
  for (int64_t device : devices) {
    if (device < 0) {
      return absl::InvalidArgumentError(
          absl::StrFormat("device %d is negative in tile assignment", device));
    }
    if (device < count) {
      if (seen_dense[device]) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "device %d is not unique in tile assignment", device));
      }
      seen_dense[device] = true;
    } else if (!seen_sparse.insert(device).second) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "device %d is not unique in tile assignment", device));
    }
  }
  return absl::OkStatus();
}

absl::Status ValidateTiledAssignment(const TileAssignment& tile_assignment) {
  ABSL_ASSIGN_OR_RETURN(const int64_t product, ValidatePositiveTileDimensions(
                                              tile_assignment.dimensions()));
  if (tile_assignment.num_elements() != product) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Tile assignment element count (%d) does not match dimensions product "
        "(%d)",
        tile_assignment.num_elements(), product));
  }
  if (tile_assignment.iota().has_value()) {
    return absl::OkStatus();
  }
  const Array<int64_t>& array = tile_assignment.array();
  return ValidateExplicitDeviceIds(
      absl::MakeConstSpan(array.data(), array.num_elements()));
}

absl::StatusOr<OpSharding::Type> ValidateSubgroupTypeInt(int raw_type) {
  if (!OpSharding::Type_IsValid(raw_type)) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Invalid subgroup sharding type: %d", raw_type));
  }
  const OpSharding::Type type = static_cast<OpSharding::Type>(raw_type);
  switch (type) {
    case OpSharding::REPLICATED:
    case OpSharding::MANUAL:
    case OpSharding::UNREDUCED:
    case OpSharding::MAXIMAL:
      return type;
    case OpSharding::TUPLE:
    case OpSharding::OTHER:
    case OpSharding::UNKNOWN:
    default:
      return absl::InvalidArgumentError(
          absl::StrFormat("Unsupported subgroup sharding type: %s",
                          OpSharding::Type_Name(type)));
  }
}

absl::Status ValidateSubgroupTypes(
    int64_t num_tile_dims, absl::Span<const OpSharding::Type> subgroup_types) {
  if (static_cast<int64_t>(subgroup_types.size()) > num_tile_dims) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "last_tile_dims has %d entries, but the tile assignment only has %d "
        "dimensions.",
        subgroup_types.size(), num_tile_dims));
  }
  for (OpSharding::Type type : subgroup_types) {
    ABSL_RETURN_IF_ERROR(ValidateSubgroupTypeInt(static_cast<int>(type)).status());
  }
  return absl::OkStatus();
}

// Maximum total number of tile assignment elements that a single
// `HloSharding::FromProto` call may materialize from iota (V2) tile assignments
// into explicit (V1) arrays. Iota tile assignments describe arbitrarily many
// devices in a few bytes, so materializing them is the only way a small proto
// can trigger a large allocation. Canonical shardings produced by
// `HloSharding::ToProto` do not need this; it only applies to iota tile
// assignments whose replicated or subgroup dimensions do not align with the
// iota reshape dimensions.
constexpr int64_t kMaxFromProtoIotaMaterializationElements = int64_t{1} << 16;

// Charges the materialization of `tile_assignment` into an explicit array
// against `iota_materialization_budget`, if it is an iota tile assignment.
// A null budget means unlimited.
absl::Status ChargeIotaMaterialization(const TileAssignment& tile_assignment,
                                       int64_t* iota_materialization_budget) {
  if (iota_materialization_budget == nullptr ||
      !tile_assignment.iota().has_value()) {
    return absl::OkStatus();
  }
  const int64_t num_elements = tile_assignment.num_elements();
  if (num_elements > *iota_materialization_budget) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Iota tile assignment %s with %d elements is too large to materialize "
        "(remaining budget: %d elements); use explicit tile_assignment_devices "
        "instead",
        tile_assignment.ToString(), num_elements,
        *iota_materialization_budget));
  }
  *iota_materialization_budget -= num_elements;
  return absl::OkStatus();
}

}  // namespace

HloSharding HloSharding::SingleDevice(int64_t device_id,
                                      absl::Span<const OpMetadata> metadata) {
  return HloSharding(device_id, metadata);
}

absl::StatusOr<HloSharding> HloSharding::TryTile(
    TileAssignment tile_assignment, absl::Span<const OpMetadata> metadata) {
  ABSL_RETURN_IF_ERROR(ValidateTiledAssignment(tile_assignment));
  return HloSharding(std::move(tile_assignment),
                     /*replicate_on_last_tile_dim=*/false, metadata);
}

HloSharding HloSharding::Tile(TileAssignment tile_assignment,
                              absl::Span<const OpMetadata> metadata) {
  absl::StatusOr<HloSharding> sharding =
      TryTile(std::move(tile_assignment), metadata);
  CHECK_OK(sharding);
  return *std::move(sharding);
}

absl::StatusOr<HloSharding> HloSharding::TryIotaTile(
    absl::Span<const int64_t> tile_assignment_dims,
    absl::Span<const OpMetadata> metadata) {
  ABSL_RETURN_IF_ERROR(
      ValidatePositiveTileDimensions(tile_assignment_dims).status());
  ABSL_ASSIGN_OR_RETURN(IotaTileAssignment iota,
                   IotaTileAssignment::TryCreate(tile_assignment_dims));
  return HloSharding(TileAssignment(std::move(iota)),
                     /*replicate_on_last_tile_dim=*/false, metadata);
}

HloSharding HloSharding::IotaTile(
    absl::Span<const int64_t> tile_assignment_dims,
    absl::Span<const OpMetadata> metadata) {
  absl::StatusOr<HloSharding> sharding =
      TryIotaTile(tile_assignment_dims, metadata);
  CHECK_OK(sharding);
  return *std::move(sharding);
}

absl::StatusOr<HloSharding> HloSharding::TryIotaTile(
    absl::Span<const int64_t> tile_assignment_dims,
    absl::Span<const int64_t> reshape_dims,
    absl::Span<const int> transpose_perm,
    absl::Span<const OpMetadata> metadata) {
  ABSL_RETURN_IF_ERROR(
      ValidatePositiveTileDimensions(tile_assignment_dims).status());
  ABSL_ASSIGN_OR_RETURN(IotaTileAssignment iota,
                   IotaTileAssignment::TryCreate(tile_assignment_dims,
                                                 reshape_dims, transpose_perm));
  return HloSharding(TileAssignment(std::move(iota)),
                     /*replicate_on_last_tile_dim=*/false, metadata);
}

HloSharding HloSharding::IotaTile(
    absl::Span<const int64_t> tile_assignment_dims,
    absl::Span<const int64_t> reshape_dims,
    absl::Span<const int> transpose_perm,
    absl::Span<const OpMetadata> metadata) {
  absl::StatusOr<HloSharding> sharding =
      TryIotaTile(tile_assignment_dims, reshape_dims, transpose_perm, metadata);
  CHECK_OK(sharding);
  return *std::move(sharding);
}

absl::StatusOr<HloSharding> HloSharding::TryPartialTile(
    const TileAssignment& tile_assignment_last_dim_replicate,
    absl::Span<const OpMetadata> metadata) {
  return TryPartialTileImpl(tile_assignment_last_dim_replicate, metadata,
                            /*iota_materialization_budget=*/nullptr);
}

absl::StatusOr<HloSharding> HloSharding::TryPartialTileImpl(
    const TileAssignment& tile_assignment_last_dim_replicate,
    absl::Span<const OpMetadata> metadata,
    int64_t* iota_materialization_budget) {
  if (tile_assignment_last_dim_replicate.num_dimensions() == 0) {
    return absl::InvalidArgumentError(
        "PartialTile tile assignment must have at least one dimension");
  }
  ABSL_RETURN_IF_ERROR(ValidateTiledAssignment(tile_assignment_last_dim_replicate));
  const int64_t num_elements =
      tile_assignment_last_dim_replicate.num_elements();
  if (tile_assignment_last_dim_replicate.num_dimensions() == 1 ||
      tile_assignment_last_dim_replicate.dimensions().back() == num_elements) {
    return Replicate(metadata);
  }
  if (tile_assignment_last_dim_replicate.dimensions().back() == 1) {
    absl::Span<const int64_t> new_tile_dims =
        tile_assignment_last_dim_replicate.dimensions();
    new_tile_dims.remove_suffix(1);
    return HloSharding(
        tile_assignment_last_dim_replicate.Reshape(new_tile_dims),
        /*replicate_on_last_tile_dim=*/false, metadata);
  }
  const int64_t group_size =
      tile_assignment_last_dim_replicate.dimensions().back();
  if (tile_assignment_last_dim_replicate.iota_.has_value()) {
    // Iota tile assignments are always sorted in the minor dimension.
    // Additionally if the minor most dimension is the combination multiple
    // dimensions in the transposed iota, these dimensions can be folded into
    // one.
    const IotaTileAssignment& iota = *tile_assignment_last_dim_replicate.iota_;
    if (iota.reshape_dims()[iota.transpose_perm().back()] == group_size) {
      return HloSharding(tile_assignment_last_dim_replicate,
                         /*replicate_on_last_tile_dim=*/true, metadata);
    }
    absl::InlinedVector<int64_t, 6> new_reshape_dims;
    absl::InlinedVector<int, 6> new_transpose_perm;
    if (GroupMinorIotaDimsSorted(iota.reshape_dims(), iota.transpose_perm(),
                                 group_size, new_reshape_dims,
                                 new_transpose_perm)) {
      return HloSharding(
          TileAssignment(iota.dims(), new_reshape_dims, new_transpose_perm),
          /*replicate_on_last_tile_dim=*/true, metadata);
    }
  }

  ABSL_RETURN_IF_ERROR(ChargeIotaMaterialization(tile_assignment_last_dim_replicate,
                                            iota_materialization_budget));
  std::shared_ptr<Array<int64_t>> sorted_tile =
      tile_assignment_last_dim_replicate.shared_array_clone();
  int64_t* sorted_tile_data = sorted_tile->data();
  int64_t* sorted_tile_data_end = sorted_tile_data + num_elements;
  while (sorted_tile_data < sorted_tile_data_end) {
    hwy::VQSort(sorted_tile_data, group_size, hwy::SortAscending{});
    sorted_tile_data += group_size;
  }
  DCHECK_EQ(sorted_tile_data, sorted_tile_data_end);

  return HloSharding(TileAssignment(std::move(sorted_tile)),
                     /*replicate_on_last_tile_dim=*/true, metadata);
}

HloSharding HloSharding::PartialTile(
    const TileAssignment& tile_assignment_last_dim_replicate,
    absl::Span<const OpMetadata> metadata) {
  absl::StatusOr<HloSharding> sharding =
      TryPartialTile(tile_assignment_last_dim_replicate, metadata);
  CHECK_OK(sharding);
  return *std::move(sharding);
}

absl::StatusOr<HloSharding> HloSharding::TrySubgroup(
    const TileAssignment& tile_assignment,
    absl::Span<const OpSharding::Type> subgroup_types,
    absl::Span<const OpMetadata> metadata) {
  return TrySubgroupImpl(tile_assignment, subgroup_types, metadata,
                         /*iota_materialization_budget=*/nullptr);
}

absl::StatusOr<HloSharding> HloSharding::TrySubgroupImpl(
    const TileAssignment& tile_assignment,
    absl::Span<const OpSharding::Type> subgroup_types,
    absl::Span<const OpMetadata> metadata,
    int64_t* iota_materialization_budget) {
  ABSL_RETURN_IF_ERROR(ValidateTiledAssignment(tile_assignment));
  ABSL_RETURN_IF_ERROR(
      ValidateSubgroupTypes(tile_assignment.num_dimensions(), subgroup_types));
  if (subgroup_types.empty()) {
    return HloSharding(tile_assignment,
                       /*replicate_on_last_tile_dim=*/false, metadata);
  }
  // If there is only one type of subgrouping and there is no tiling on data
  // dimensions, it can be canonicalized to a simple manual/replicated/unreduced
  // sharding.
  if (absl::c_all_of(
          subgroup_types,
          [&](const OpSharding::Type t) { return t == subgroup_types[0]; }) &&
      Product(tile_assignment.dimensions().subspan(
          0, tile_assignment.num_dimensions() - subgroup_types.size())) == 1) {
    if (subgroup_types[0] == OpSharding::MANUAL) {
      return Manual(metadata);
    }
    if (subgroup_types[0] == OpSharding::REPLICATED) {
      return Replicate(metadata);
    }
    if (subgroup_types[0] == OpSharding::UNREDUCED) {
      return Unreduced(metadata);
    }
  }
  // Normalize the subgroups to simplify two cases:
  //   - Remove trivial dims of size 1.
  //   - Merge dims of the same type.
  //   - Sort types.
  int64_t data_dims = tile_assignment.num_dimensions() - subgroup_types.size();
  absl::InlinedVector<int, 6> perm(data_dims);
  absl::c_iota(perm, 0);
  static_assert(sizeof(std::vector<int>) >=
                sizeof(absl::InlinedVector<int, 2>));
  std::array<absl::InlinedVector<int, 2>, OpSharding::Type_ARRAYSIZE>
      type_to_dims;
  int subgroup_count = 0;
  bool needs_merging = false;
  absl::InlinedVector<int, 4> removed_dims;
  for (int64_t i = 0; i < subgroup_types.size(); ++i) {
    if (tile_assignment.dim(i + data_dims) == 1) {
      removed_dims.push_back(i + data_dims);
      needs_merging = true;
      continue;
    }
    auto& dims = type_to_dims[subgroup_types[i]];
    if (!dims.empty()) {
      needs_merging = true;
    } else {
      ++subgroup_count;
    }
    dims.push_back(i + data_dims);
  }
  needs_merging |= subgroup_count > 1;
  // Make sure the replicate dims are at the end so that we can leverage
  // PartialTile() to sort the elements.
  auto create_sharding = [iota_materialization_budget](
                             const TileAssignment& tiles,
                             absl::Span<const OpSharding::Type> types,
                             absl::Span<const OpMetadata> metadata)
      -> absl::StatusOr<HloSharding> {
    if (types.size() == 1 && types.back() == OpSharding::REPLICATED) {
      // Normalize to partial tile.
      return TryPartialTileImpl(tiles, metadata, iota_materialization_budget);
    }
    if (types.size() == 1 && types.back() == OpSharding::MANUAL &&
        tiles.num_elements() == tiles.dimensions().back()) {
      // Normalize to manual.
      return Manual(metadata);
    }
    if (!types.empty() && types.back() == OpSharding::REPLICATED) {
      // If the last type is REPLICATED, we first create a partially replicated
      // sharding without other subgroups so that the elements are sorted. Then
      // we fix the subgroup types.
      ABSL_ASSIGN_OR_RETURN(
          HloSharding sharding,
          TryPartialTileImpl(tiles, metadata, iota_materialization_budget));
      sharding.replicate_on_last_tile_dim_ = false;
      sharding.subgroup_types_.assign(types.begin(), types.end());
      return sharding;
    }
    return HloSharding(tiles, types, metadata);
  };
  if (needs_merging) {
    absl::Span<const int64_t> data_tile_shape =
        tile_assignment.dimensions().subspan(0, data_dims);
    absl::InlinedVector<int64_t, 6> merged_shape(data_tile_shape.begin(),
                                                 data_tile_shape.end());
    std::vector<OpSharding::Type> merged_types;
    static constexpr std::array<OpSharding::Type, OpSharding::Type_ARRAYSIZE>
        kOrderedTypes = {OpSharding::MAXIMAL,   OpSharding::TUPLE,
                         OpSharding::OTHER,     OpSharding::MANUAL,
                         OpSharding::UNREDUCED, OpSharding::REPLICATED,
                         OpSharding::UNKNOWN};
    static_assert(kOrderedTypes[0] == 1 && kOrderedTypes[1] == 2 &&
                  kOrderedTypes[2] == 3 && kOrderedTypes[3] == 4 &&
                  kOrderedTypes[4] == 6 && kOrderedTypes[5] == 0 &&
                  kOrderedTypes[6] == 5);
    for (OpSharding::Type type : kOrderedTypes) {
      auto& dims = type_to_dims[type];
      if (dims.empty()) {
        continue;
      }
      int64_t dim_size = 1;
      for (int64_t dim : dims) {
        perm.push_back(dim);
        dim_size *= tile_assignment.dim(dim);
      }
      merged_shape.push_back(dim_size);
      merged_types.push_back(type);
    }
    // Move the removed size-1 dims to the end so that `perm` is a full
    // permutation of the tile assignment dimensions.
    absl::c_copy(removed_dims, std::back_inserter(perm));
    auto merge_tile_assignment = [&]() -> absl::StatusOr<TileAssignment> {
      if (tile_assignment.iota_.has_value()) {
        std::optional<IotaTileAssignment> transposed_iota =
            tile_assignment.iota_->Transpose(perm);
        if (transposed_iota.has_value()) {
          return TileAssignment(merged_shape, transposed_iota->reshape_dims(),
                                transposed_iota->transpose_perm());
        }
      }
      ABSL_RETURN_IF_ERROR(ChargeIotaMaterialization(tile_assignment,
                                                iota_materialization_budget));
      std::shared_ptr<Array<int64_t>> new_tiles =
          tile_assignment.shared_array_clone();
      new_tiles->TransposeDimensions(perm);
      new_tiles->Reshape(merged_shape);
      return TileAssignment(std::move(new_tiles));
    };
    ABSL_ASSIGN_OR_RETURN(TileAssignment new_tile_assignment,
                     merge_tile_assignment());

    return create_sharding(new_tile_assignment, merged_types, metadata);
  }
  return create_sharding(tile_assignment, subgroup_types, metadata);
}

HloSharding HloSharding::Subgroup(
    const TileAssignment& tile_assignment,
    absl::Span<const OpSharding::Type> subgroup_types,
    absl::Span<const OpMetadata> metadata) {
  absl::StatusOr<HloSharding> sharding =
      TrySubgroup(tile_assignment, subgroup_types, metadata);
  CHECK_OK(sharding);
  return *std::move(sharding);
}

HloSharding::HloSharding(const HloSharding& other)
    : tile_assignment_(other.tile_assignment_),
      tuple_elements_(other.tuple_elements_),
      metadata_(other.metadata_),
      subgroup_types_(other.subgroup_types_),
      replicated_(other.replicated_),
      single_device_(other.single_device_),
      tuple_(other.tuple_),
      manual_(other.manual_),
      unknown_(other.unknown_),
      unreduced_(other.unreduced_),
      replicate_on_last_tile_dim_(other.replicate_on_last_tile_dim_),
      shard_group_(other.shard_group_),
      reduction_op_(other.reduction_op_),
      named_sharding_(other.named_sharding_ ? std::make_unique<NamedSharding>(
                                                  *other.named_sharding_)
                                            : nullptr) {}

HloSharding& HloSharding::operator=(const HloSharding& other) {
  if (this == &other) {
    return *this;
  }
  tile_assignment_ = other.tile_assignment_;
  tuple_elements_ = other.tuple_elements_;
  metadata_ = other.metadata_;
  subgroup_types_ = other.subgroup_types_;
  replicated_ = other.replicated_;
  single_device_ = other.single_device_;
  tuple_ = other.tuple_;
  manual_ = other.manual_;
  unknown_ = other.unknown_;
  unreduced_ = other.unreduced_;
  replicate_on_last_tile_dim_ = other.replicate_on_last_tile_dim_;
  shard_group_ = other.shard_group_;
  reduction_op_ = other.reduction_op_;
  named_sharding_ =
      other.named_sharding_
          ? std::make_unique<NamedSharding>(*other.named_sharding_)
          : nullptr;
  return *this;
}

HloSharding HloSharding::Tuple(const ShapeTree<HloSharding>& sub_shardings) {
  std::vector<HloSharding> flattened_list;
  flattened_list.reserve(sub_shardings.leaf_count());
  for (const auto& index_to_sharding : sub_shardings.leaves()) {
    flattened_list.push_back(index_to_sharding.second);
  }
  if (flattened_list.empty()) {
    // Empty tuple sharding ends up having no leaves, but we want to allow
    // empty tuple HLO instruction results to have sharding, so we fetch the
    // root ({}) sharding value from the ShapeTree.
    // A ShapeTree created with ShapeTree<HloSharding>(shape, init) will have
    // init as value at its root.
    flattened_list.push_back(sub_shardings.element(ShapeIndex({})));
  }
  return HloSharding(std::move(flattened_list));
}

HloSharding HloSharding::Tuple(const Shape& tuple_shape,
                               absl::Span<const HloSharding> shardings) {
  CHECK(tuple_shape.IsTuple()) << ShapeUtil::HumanString(tuple_shape);
  for (const HloSharding& sharding : shardings) {
    CHECK(!sharding.IsTuple())
        << sharding.ToString()
        << ", tuple shape = " << ShapeUtil::HumanString(tuple_shape);
  }
  std::vector<HloSharding> flattened_list(shardings.begin(), shardings.end());
  if (!flattened_list.empty()) {
    CHECK_EQ(flattened_list.size(), RequiredLeaves(tuple_shape))
        << "Flat list has " << flattened_list.size() << ", required "
        << RequiredLeaves(tuple_shape);
  }
  return HloSharding(std::move(flattened_list));
}

HloSharding HloSharding::SingleTuple(const Shape& tuple_shape,
                                     const HloSharding& sharding) {
  CHECK(tuple_shape.IsTuple()) << ShapeUtil::HumanString(tuple_shape);
  CHECK(!sharding.IsTuple()) << sharding.ToString();
  int64_t leaf_count = RequiredLeaves(tuple_shape);
  std::vector<HloSharding> flattened_list(leaf_count, sharding);
  return HloSharding(std::move(flattened_list));
}

HloSharding HloSharding::Single(const Shape& shape,
                                const HloSharding& sharding) {
  return shape.IsTuple() ? SingleTuple(shape, sharding) : sharding;
}

void HloSharding::Print(Printer* printer, bool include_metadata) const {
  if (IsTuple()) {
    CHECK(metadata_.empty());
    if (ABSL_PREDICT_FALSE(tuple_elements_.empty())) {
      printer->Append("{}");
      return;
    }
    printer->Append("{");
    tuple_elements_[0].Print(printer, include_metadata);
    for (size_t i = 1; i < tuple_elements_.size(); ++i) {
      if (i % 5 == 0) {
        AppendCat(printer, ", /*index=", i, "*/");
      } else {
        printer->Append(", ");
      }
      tuple_elements_[i].Print(printer, include_metadata);
    }
    printer->Append("}");
    return;
  }

  if (UseNamedShardingLeaf()) {
    printer->Append(named_sharding_->ToString(include_metadata));
    return;
  }

  auto print_metadata = [&] {
    if (!include_metadata) {
      return;
    }
    bool need_reduction =
        !UseNamedShardingLeaf() &&
        (unreduced_ || reduction_op_ != ReductionOp::kSum ||
         absl::c_linear_search(subgroup_types_, OpSharding::UNREDUCED));
    if (metadata_.empty() && !need_reduction) {
      return;
    }
    printer->Append(" metadata={");
    int64_t total_count = metadata_.size() + (need_reduction ? 1 : 0);
    auto print_one = [&](const OpMetadata& md, bool is_single) {
      if (is_single) {
        printer->Append(OpMetadataToString(md));
      } else {
        AppendCat(printer, "{", OpMetadataToString(md), "}");
      }
    };
    bool is_single = (total_count == 1);
    if (!metadata_.empty()) {
      print_one(metadata_.front(), is_single);
      for (size_t i = 1; i < metadata_.size(); ++i) {
        printer->Append(", ");
        print_one(metadata_[i], is_single);
      }
      if (need_reduction) {
        printer->Append(", ");
      }
    }
    if (need_reduction) {
      OpMetadata reduction_metadata;
      reduction_metadata.set_op_type("sdy::reduction_op");
      if (reduction_op_ == ReductionOp::kMax) {
        reduction_metadata.set_op_name("MAX");
      } else if (reduction_op_ == ReductionOp::kMin) {
        reduction_metadata.set_op_name("MIN");
      } else {
        reduction_metadata.set_op_name("SUM");
      }
      print_one(reduction_metadata, is_single);
    }
    printer->Append("}");
  };
  auto print_shard_group = [&] {
    std::string shard_group_str = shard_group_.ToString();
    if (!shard_group_str.empty()) {
      AppendCat(printer, " ", shard_group_str);
    }
  };

  if (replicated_) {
    printer->Append("{replicated");
    print_shard_group();
    print_metadata();
    printer->Append("}");
    return;
  }

  if (manual_) {
    printer->Append("{manual");
    print_shard_group();
    print_metadata();
    printer->Append("}");
    return;
  }

  if (unknown_) {
    printer->Append("{unknown");
    print_shard_group();
    print_metadata();
    printer->Append("}");
    return;
  }

  if (unreduced_) {
    printer->Append("{unreduced");
    print_shard_group();
    print_metadata();
    printer->Append("}");
    return;
  }

  if (single_device_) {
    AppendCat(printer, "{maximal device=",
              static_cast<int64_t>(*tile_assignment_.array().begin()));
    print_shard_group();
    print_metadata();
    printer->Append("}");
    return;
  }

  auto print_last_tile_dims = [&] {
    if (!subgroup_types_.empty()) {
      auto op_sharding_type_to_string = [](OpSharding::Type type) {
        switch (type) {
          case OpSharding::MANUAL:
            return "manual";
          case OpSharding::MAXIMAL:
            return "maximal";
          case OpSharding::REPLICATED:
            return "replicated";
          case OpSharding::UNREDUCED:
            return "unreduced";
          default:
            return "error_type.";
        }
      };
      printer->Append(" last_tile_dims={");
      AppendJoin(printer, subgroup_types_, ", ",
                 [&](Printer* printer, OpSharding::Type sharding_type) {
                   printer->Append(op_sharding_type_to_string(sharding_type));
                 });
      printer->Append("}");
    }
  };

  printer->Append("{");
  tile_assignment_.Print(printer);
  if (replicate_on_last_tile_dim_) {
    printer->Append(" last_tile_dim_replicate");
  }
  print_last_tile_dims();
  print_shard_group();
  print_metadata();
  printer->Append("}");
}

std::string HloSharding::ToString(bool include_metadata) const {
  StringPrinter printer;
  Print(&printer, include_metadata);
  return std::move(printer).ToString();
}

bool HloSharding::UsesDevice(int64_t device) const {
  if (IsTuple()) {
    return absl::c_any_of(tuple_elements_, [&](const HloSharding& s) {
      return s.UsesDevice(device);
    });
  }

  if (IsReplicatedLeaf() || IsManualLeaf()) {
    return true;
  }

  if (std::optional<int64_t> unique_device = UniqueDevice()) {
    return unique_device == device;
  }

  return device >= 0 && device < num_devices();
}

std::vector<int64_t> HloSharding::TileIndexForDevice(int64_t device) const {
  CHECK(!replicated_);
  CHECK(!single_device_);
  CHECK(!IsManual());
  CHECK(!IsUnknown());
  CHECK(!IsTuple());

  if (UseNamedShardingLeaf()) {
    return V3ToV2Sharding(*named_sharding_).TileIndexForDevice(device);
  }

  std::vector<int64_t> index = tile_assignment_.index_for(device);
  index.resize(TiledDataRank());
  return index;
}

std::vector<int64_t> HloSharding::TileOffsetForDevice(const Shape& shape,
                                                      int64_t device) const {
  CHECK(!IsTuple());
  CHECK(!IsManual());
  CHECK(!IsUnknown());

  if (replicated_ || single_device_) {
    return std::vector<int64_t>(shape.dimensions().size(), 0);
  }
  CHECK_EQ(shape.dimensions().size(), TiledDataRank());
  std::vector<int64_t> index = TileIndexForDevice(device);
  for (int64_t i = 0; i < index.size(); ++i) {
    const int64_t shape_dim = shape.dimensions(i);
    index[i] =
        std::min(index[i] * CeilOfRatio(shape_dim, dimension(i)), shape_dim);
  }
  return index;
}

std::vector<int64_t> HloSharding::TileLimitForDevice(const Shape& shape,
                                                     int64_t device) const {
  CHECK(!IsTuple());
  CHECK(!IsManual());
  CHECK(!IsUnknown());

  if (replicated_ || single_device_) {
    return std::vector<int64_t>(shape.dimensions().begin(),
                                shape.dimensions().end());
  }

  CHECK_EQ(shape.dimensions().size(), TiledDataRank());
  std::vector<int64_t> index = TileIndexForDevice(device);
  for (int64_t i = 0; i < index.size(); ++i) {
    const int64_t shape_dim = shape.dimensions(i);
    index[i] = std::min((index[i] + 1) * CeilOfRatio(shape_dim, dimension(i)),
                        shape_dim);
  }
  return index;
}

void HloSharding::EachTile(
    absl::FunctionRef<void(absl::Span<const int64_t>, int64_t)> f) const {
  if (UseNamedShardingLeaf()) {
    V3ToV2Sharding(*named_sharding_).EachTile(f);
    return;
  }
  return tile_assignment_.Each(f);
}

absl::Status HloSharding::EachTile(
    absl::Span<const int64_t> dims,
    absl::FunctionRef<void(int64_t, absl::Span<const int64_t>,
                           absl::Span<const int64_t>)>
        f) const {
  CHECK(!IsTuple());
  CHECK(!IsManual());
  CHECK(!IsUnknown());
  CHECK(!replicated_);
  CHECK(!single_device_);

  // At the high-level, sharding_dims[i] describes the number of ways the shape
  // is partitioned along i-th dimension. Note that sharding_dims[i] with i >=
  // dims.size() encodes other information such as subgroups to express partial
  // replication/sharding and other semantics.  They do not participate in
  // determining the tile origin and shape.
  const absl::Span<const int64_t> sharding_dims = dimensions();

  if (dims.size() != TiledDataRank()) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Shape rank is not same as tile rank: %d vs %d",
                        dims.size(), TiledDataRank()));
  }

  if (UseNamedShardingLeaf()) {
    return V3ToV2Sharding(*named_sharding_).EachTile(dims, f);
  }

  absl::InlinedVector<int64_t, 6> tile_dims;
  tile_dims.reserve(dims.size());
  for (int64_t i = 0; i < dims.size(); ++i) {
    tile_dims.push_back(CeilOfRatio(dims[i], sharding_dims[i]));
  }

  const int64_t replication_dim = SubgroupReplicationDim();
  int64_t num_replicas;
  if (replication_dim == -1) {
    num_replicas = 1;
  } else {
    num_replicas = sharding_dims[replication_dim];
  }

  // Enumerate over all indices of tiles. For instance, if sharding_dims is [3,
  // 2], iterate over [[0, 0], [0, 1], [1, 0], [1, 1], [2, 0], [2, 1]]. If
  // sharding_dims includes replication, we only enumerate over the sharding
  // portion, and copy the same indices multiple times.
  absl::InlinedVector<int64_t, 6> unique_tile_index(dims.size());
  absl::InlinedVector<int64_t, 6> tile_offset(dims.size());
  absl::InlinedVector<int64_t, 6> tile_limit(dims.size());
  int64_t flat_tile_index = 0;
  const int64_t* flat_tile_assignment = tile_assignment().array().data();
  const int64_t device_count = num_devices();
  do {
    for (int64_t i = 0; i < dims.size(); ++i) {
      tile_offset[i] = std::min(tile_dims[i] * unique_tile_index[i], dims[i]);
      tile_limit[i] =
          std::min(tile_dims[i] * (unique_tile_index[i] + 1), dims[i]);
    }
    for (int64_t i = 0; i < num_replicas; ++i) {
      CHECK_LT(flat_tile_index, device_count);
      const int64_t device_id = flat_tile_assignment[flat_tile_index];
      if (device_id < 0 || device_id >= device_count) {
        return absl::InvalidArgumentError(
            absl::StrFormat("Out of range device id in device_assignment: %d; "
                            "valid range: [0, %d)",
                            device_id, device_count));
      }
      f(device_id, tile_offset, tile_limit);
      ++flat_tile_index;
    }
  } while (NextIndex(&unique_tile_index, sharding_dims));
  return absl::OkStatus();
}

int64_t HloSharding::RequiredLeaves(const Shape& shape) {
  // Empty tuples (with arbitrary nesting) have no leaf nodes as far as
  // ShapeUtil and ShapeTree are concerned, but they do have a single
  // tuple_elements_ entry since we want to allow empty tuple results to
  // have sharding.
  const int64_t leaf_count = ShapeUtil::GetLeafCount(shape);
  return (leaf_count == 0) ? 1 : leaf_count;
}

absl::Status HloSharding::CheckLeafCount(const Shape& shape) const {
  int64_t leaf_count = ShapeUtil::GetLeafCount(shape);
  if (leaf_count == 0 && tuple_elements_.size() == 1) {
    // Allow (but don't require) empty tuples to have a single sharding
    return absl::OkStatus();
  }
  TF_RET_CHECK(leaf_count == tuple_elements_.size())
      << "Shape " << ShapeUtil::HumanString(shape) << " has " << leaf_count
      << " leaf nodes while this sharding has " << tuple_elements_.size();
  return absl::OkStatus();
}

absl::StatusOr<ShapeTree<HloSharding>> HloSharding::AsShapeTree(
    const Shape& shape) const {
  if (IsTuple()) {
    ShapeTree<HloSharding> result(shape, HloSharding::Replicate());
    ABSL_RETURN_IF_ERROR(CheckLeafCount(shape));
    auto it = tuple_elements_.begin();
    for (auto& index_to_sharding : result.leaves()) {
      index_to_sharding.second = *it++;
    }
    return result;
  }
  return ShapeTree<HloSharding>(shape, *this);
}

absl::StatusOr<HloSharding> HloSharding::GetTupleSharding(
    const Shape& shape) const {
  if (IsTuple()) {
    ABSL_RETURN_IF_ERROR(CheckLeafCount(shape));
    return *this;
  }
  return SingleTuple(shape, *this);
}

HloSharding HloSharding::NormalizeTupleSharding(const Shape& shape) const {
  if (shape.IsTuple() && !IsTuple()) {
    return HloSharding::SingleTuple(shape, *this);
  }
  return *this;
}

std::optional<int64_t> HloSharding::UniqueDevice() const {
  if (IsTuple()) {
    if (tuple_elements_.empty()) {
      return std::nullopt;
    }
    std::optional<int64_t> unique_device;
    for (const HloSharding& tuple_sharding : tuple_elements_) {
      std::optional<int64_t> device = tuple_sharding.UniqueDevice();
      if (!device.has_value() ||
          (unique_device.has_value() && *device != *unique_device)) {
        return std::nullopt;
      }
      unique_device = device;
    }
    return unique_device;
  }

  if (IsSingleDeviceLeaf()) {
    return static_cast<int64_t>(
        *TileAgnosticDeviceAssignment().array().begin());
  }
  return std::nullopt;
}

int64_t HloSharding::GetUniqueDevice() const {
  std::optional<int64_t> device = UniqueDevice();
  CHECK(device.has_value())
      << "Sharding does not have a unique device: " << *this;
  return *device;
}

absl::Status HloSharding::ValidateTuple(
    const Shape& shape, std::optional<int64_t> num_devices) const {
  if (!shape.IsTuple()) {
    return absl::InvalidArgumentError(
        "Sharding is tuple-shaped but validation shape is not.");
  }
  ABSL_RETURN_IF_ERROR(CheckLeafCount(shape));
  if (ShapeUtil::GetLeafCount(shape) == 0 && tuple_elements_.empty()) {
    // Empty tuples are allowed to not have sharding
    return absl::OkStatus();
  }

  // Now we've validated the number of tuple elements, it's safe to request a
  // shape tree.
  ShapeTree<HloSharding> shape_tree = GetAsShapeTree(shape);
  for (const auto& index_to_sharding : shape_tree.leaves()) {
    absl::Status status = index_to_sharding.second.ValidateNonTuple(
        ShapeUtil::GetSubshape(shape, index_to_sharding.first), num_devices);
    if (!status.ok()) {
      tsl::errors::AppendToMessage(
          &status, StrCat("Note: While validating sharding tuple element ",
                          index_to_sharding.first.ToString(), " which is ",
                          index_to_sharding.second.ToString()));
      return status;
    }
  }
  return absl::OkStatus();
}

absl::Status HloSharding::Validate(const Shape& shape,
                                   std::optional<int64_t> num_devices) const {
  if (shape.IsToken()) {
    return absl::OkStatus();
  }
  absl::Status status = IsTuple() ? ValidateTuple(shape, num_devices)
                                  : ValidateNonTuple(shape, num_devices);
  if (!status.ok()) {
    tsl::errors::AppendToMessage(
        &status, StrCat("Note: While validating sharding ", ToString(),
                        " against shape ", ShapeUtil::HumanString(shape)));
  }
  return status;
}

namespace {
absl::Status DeviceInRange(int64_t device, std::optional<int64_t> num_devices) {
  if (device < 0) {
    return absl::InvalidArgumentError(
        absl::StrFormat("device %d is negative in tile assignment", device));
  }
  if (num_devices.has_value() && device >= *num_devices) {
    return absl::InvalidArgumentError(
        absl::StrFormat("device %d >= num_devices (%d) in tile assignment",
                        device, *num_devices));
  }
  return absl::OkStatus();
}
}  // namespace

absl::Status HloSharding::ValidateNonTuple(
    const Shape& shape, std::optional<int64_t> num_devices) const {
  if (IsTuple()) {
    return absl::InvalidArgumentError(
        "Nested tuple sharding is not supported (tuple element is itself a "
        "tuple).");
  }
  if (shape.IsTuple()) {
    return absl::InvalidArgumentError(
        "Validation shape is a tuple but sharding is not.");
  }
  if (IsReplicatedLeaf() || IsManualLeaf() || IsUnreducedLeaf() ||
      IsUnknownLeaf()) {
    return absl::OkStatus();
  }

  if (IsSingleDeviceLeaf()) {
    CHECK(!TileAgnosticDeviceAssignment().iota_);
    if (TileAgnosticDeviceAssignment().array().num_elements() != 1) {
      return absl::InvalidArgumentError(
          "SingleDevice sharding must have a single device assignment.");
    }
    return DeviceInRange(TileAgnosticDeviceAssignment().first(), num_devices);
  }

  // The correct constructor has to be used to create single-device shardings.
  if (TileAgnosticDeviceAssignment().num_elements() == 1) {
    return absl::InvalidArgumentError(
        "Tile assignment only contains a single device. If a replicated "
        "sharding was intended, use HloSharding::Replicated(). If a device "
        "placement was intended, use HloSharding::SingleDevice()");
  }

  // The tile assignment tensor must have the same rank as the tiled data rank.
  if (shape.dimensions().size() != TiledDataRank()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Number of tile assignment dimensions (excluding subgroups) is "
        "different than the input rank. sharding=",
        ToString(), ", input_shape=", ShapeUtil::HumanString(shape)));
  }

  if (UseNamedShardingLeaf()) {
    if (num_devices.has_value() && this->num_devices() != *num_devices) {
      return absl::InvalidArgumentError(
          absl::StrFormat("sharding should have %d devices but has %d",
                          *num_devices, this->num_devices()));
    }
    return absl::OkStatus();
  }

  if (tile_assignment_.iota_.has_value()) {
    if (num_devices.has_value() &&
        tile_assignment_.iota_->num_elements() != *num_devices) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "tile_assignment should have %d devices but has %d", *num_devices,
          tile_assignment_.iota_->num_elements()));
    }
    return absl::OkStatus();
  }

  // Tile assignment nonnegativity and device ID uniqueness are enforced at
  // construction; only deferred num_devices bounds remain to check here.
  if (num_devices.has_value()) {
    const Array<int64_t>& array = tile_assignment_.array();
    for (int64_t device :
         absl::MakeConstSpan(array.data(), array.num_elements())) {
      if (device >= *num_devices) {
        return absl::InvalidArgumentError(
            absl::StrFormat("device %d >= num_devices (%d) in tile assignment",
                            device, *num_devices));
      }
    }
    if (array.num_elements() != *num_devices) {
      return absl::InvalidArgumentError(
          absl::StrFormat("tile_assignment should have %d devices but has %d",
                          *num_devices, array.num_elements()));
    }
  }

  return absl::OkStatus();
}

const TileAssignment& HloSharding::TileAgnosticDeviceAssignment() const {
  // Returns device assignment regardless of sharding tiling.
  //  - named_sharding_->device_assignment() only contains the information of
  //    the mesh without information of how axes are used.
  //  - tile_assignment_ keeps the information of mesh and how axes are used.
  //
  // For example, a NamedSharding [mesh= ['a'=2, 'b'=2] {'a'}, {}] and
  // HloSharding [2,1,2]<=4 last_tile_dim_replicate would have the same
  // underlying device order as: {{0, 1}, {2, 3}}.
  if (UseNamedShardingLeaf()) {
    return named_sharding_->device_assignment();
  }
  return tile_assignment_;
}

/*static*/ absl::StatusOr<HloSharding> HloSharding::FromProto(
    const OpSharding& proto) {
  int64_t iota_materialization_budget =
      kMaxFromProtoIotaMaterializationElements;
  return FromProtoWithBudget(proto, &iota_materialization_budget);
}

/*static*/ absl::StatusOr<HloSharding> HloSharding::FromProtoWithBudget(
    const OpSharding& proto, int64_t* iota_materialization_budget) {
  if (proto.has_named_sharding()) {
    ABSL_ASSIGN_OR_RETURN(NamedSharding named_sharding,
                     NamedSharding::FromProto(proto.named_sharding()));
    return HloSharding(std::move(named_sharding));
  }

  const bool has_reduction_op = absl::c_any_of(
      proto.metadata(),
      [](const OpMetadata& md) { return md.op_type() == "sdy::reduction_op"; });

  if (!has_reduction_op) {
    return FromProtoInternal(proto, iota_materialization_budget);
  }

  std::vector<OpMetadata> metadata;
  metadata.reserve(proto.metadata_size());

  ReductionOp reduction_op = ReductionOp::kSum;
  for (const OpMetadata& md : proto.metadata()) {
    if (md.op_type() == "sdy::reduction_op") {
      if (md.op_name() == "MAX") {
        reduction_op = ReductionOp::kMax;
      } else if (md.op_name() == "MIN") {
        reduction_op = ReductionOp::kMin;
      }
    } else {
      metadata.push_back(md);
    }
  }

  OpSharding proto_clone = proto;
  proto_clone.clear_metadata();
  for (const OpMetadata& md : metadata) {
    *proto_clone.add_metadata() = md;
  }

  ABSL_ASSIGN_OR_RETURN(HloSharding sharding,
                   FromProtoInternal(proto_clone, iota_materialization_budget));
  sharding.set_reduction_op(reduction_op);
  return sharding;
}

/*static*/ absl::StatusOr<HloSharding> HloSharding::FromProtoInternal(
    const OpSharding& proto, int64_t* iota_materialization_budget) {
  if (proto.has_named_sharding()) {
    ABSL_ASSIGN_OR_RETURN(NamedSharding named_sharding,
                     NamedSharding::FromProto(proto.named_sharding()));
    return HloSharding(std::move(named_sharding));
  }

  std::vector<OpMetadata> metadata(proto.metadata().begin(),
                                   proto.metadata().end());
  std::vector<OpSharding::Type> subgroup_types;
  subgroup_types.reserve(proto.last_tile_dims_size());
  for (const int type : proto.last_tile_dims()) {
    ABSL_ASSIGN_OR_RETURN(OpSharding::Type sharding_type,
                     ValidateSubgroupTypeInt(type));
    subgroup_types.push_back(sharding_type);
  }
  if (proto.type() == OpSharding::TUPLE) {
    TF_RET_CHECK(metadata.empty())
        << "Tuple sharding is expected to have no metadata.";
    std::vector<HloSharding> tuple_shardings;
    tuple_shardings.reserve(proto.tuple_shardings().size());
    for (const OpSharding& tuple_sharding_proto : proto.tuple_shardings()) {
      if (!tuple_sharding_proto.has_named_sharding() &&
          tuple_sharding_proto.type() == OpSharding::TUPLE) {
        return absl::InvalidArgumentError(
            "Nested tuple shardings are not supported.");
      }
      ABSL_ASSIGN_OR_RETURN(HloSharding sharding,
                       FromProtoWithBudget(tuple_sharding_proto,
                                           iota_materialization_budget));
      tuple_shardings.push_back(std::move(sharding));
    }
    return std::move(
        HloSharding(std::move(tuple_shardings)).SetShardGroupFromProto(proto));
  }
  if (proto.type() == OpSharding::REPLICATED) {
    return std::move(Replicate(metadata).SetShardGroupFromProto(proto));
  }
  if (proto.type() == OpSharding::MANUAL) {
    return std::move(Manual(metadata).SetShardGroupFromProto(proto));
  }
  if (proto.type() == OpSharding::UNREDUCED) {
    return std::move(Unreduced(metadata).SetShardGroupFromProto(proto));
  }
  if (proto.type() == OpSharding::UNKNOWN) {
    return std::move(Unknown(metadata).SetShardGroupFromProto(proto));
  }
  if (proto.type() == OpSharding::MAXIMAL) {
    TF_RET_CHECK(proto.tile_assignment_devices().size() == 1)
        << "Maximal sharding is expected to have single device assignment, but "
        << proto.tile_assignment_devices().size() << " has provided.";
    return std::move(HloSharding(proto.tile_assignment_devices(0), metadata)
                         .SetShardGroupFromProto(proto));
  }

  TF_RET_CHECK(proto.type() == OpSharding::OTHER);
  const bool use_iota_tile_assignments = !proto.iota_reshape_dims().empty();
  if (use_iota_tile_assignments) {
    TF_RET_CHECK(proto.tile_assignment_devices().empty());
    TF_RET_CHECK(proto.iota_reshape_dims().size() ==
                 proto.iota_transpose_perm().size());
  } else {
    TF_RET_CHECK(!proto.tile_assignment_devices().empty());
  }

  // If there is only one device, returns replicated sharding after validating
  // the tile assignment payload.
  if (use_iota_tile_assignments &&
      absl::c_all_of(proto.iota_reshape_dims(),
                     [](int64_t d) { return d == 1; })) {
    ABSL_RETURN_IF_ERROR(IotaTileAssignment::TryCreate(
                        proto.tile_assignment_dimensions(),
                        proto.iota_reshape_dims(), proto.iota_transpose_perm())
                        .status());
    return std::move(Replicate(metadata).SetShardGroupFromProto(proto));
  }
  if (!use_iota_tile_assignments &&
      proto.tile_assignment_devices().size() == 1) {
    ABSL_RETURN_IF_ERROR(ValidateExplicitDeviceIds(proto.tile_assignment_devices()));
    ABSL_ASSIGN_OR_RETURN(
        const int64_t dims_product,
        ValidatePositiveTileDimensions(proto.tile_assignment_dimensions()));
    TF_RET_CHECK(dims_product == 1);
    return std::move(Replicate(metadata).SetShardGroupFromProto(proto));
  }

  TF_RET_CHECK(!proto.tile_assignment_dimensions().empty());
  ABSL_ASSIGN_OR_RETURN(
      const int64_t product_of_dimensions,
      ValidatePositiveTileDimensions(proto.tile_assignment_dimensions()));

  TileAssignment tile_assignment;
  if (use_iota_tile_assignments) {
    ABSL_ASSIGN_OR_RETURN(
        IotaTileAssignment iota,
        IotaTileAssignment::TryCreate(proto.tile_assignment_dimensions(),
                                      proto.iota_reshape_dims(),
                                      proto.iota_transpose_perm()));
    tile_assignment = TileAssignment(std::move(iota));
  } else {
    TF_RET_CHECK(product_of_dimensions ==
                 proto.tile_assignment_devices().size());
    auto tiles =
        std::make_shared<Array<int64_t>>(proto.tile_assignment_dimensions());
    absl::c_copy(proto.tile_assignment_devices(), tiles->begin());
    tile_assignment = TileAssignment(std::move(tiles));
  }

  if (!subgroup_types.empty()) {
    TF_RET_CHECK(!proto.replicate_on_last_tile_dim());
    ABSL_ASSIGN_OR_RETURN(HloSharding sharding,
                     TrySubgroupImpl(tile_assignment, subgroup_types, metadata,
                                     iota_materialization_budget));
    return std::move(sharding.SetShardGroupFromProto(proto));
  }
  if (proto.replicate_on_last_tile_dim()) {
    ABSL_ASSIGN_OR_RETURN(HloSharding sharding,
                     TryPartialTileImpl(tile_assignment, metadata,
                                        iota_materialization_budget));
    return std::move(sharding.SetShardGroupFromProto(proto));
  }
  ABSL_ASSIGN_OR_RETURN(HloSharding sharding,
                   TryTile(std::move(tile_assignment), metadata));
  return std::move(sharding.SetShardGroupFromProto(proto));
}

OpSharding HloSharding::ToProto() const {
  OpSharding result;

  if (IsTuple()) {
    CHECK(metadata_.empty());
    for (const HloSharding& element : tuple_elements_) {
      *result.add_tuple_shardings() = element.ToProto();
    }
    result.set_type(OpSharding::TUPLE);
    return result;
  }

  if (UseNamedShardingLeaf()) {
    *result.mutable_named_sharding() = named_sharding_->ToProto();
    return result;
  }

  result.mutable_metadata()->Reserve(metadata_.size() + 1);
  for (const OpMetadata& metadata : metadata_) {
    *result.add_metadata() = metadata;
  }
  if (!UseNamedShardingLeaf() &&
      (unreduced_ || reduction_op_ != ReductionOp::kSum ||
       absl::c_linear_search(subgroup_types_, OpSharding::UNREDUCED))) {
    OpMetadata reduction_metadata;
    reduction_metadata.set_op_type("sdy::reduction_op");
    if (reduction_op_ == ReductionOp::kMax) {
      reduction_metadata.set_op_name("MAX");
    } else if (reduction_op_ == ReductionOp::kMin) {
      reduction_metadata.set_op_name("MIN");
    } else {
      reduction_metadata.set_op_name("SUM");
    }
    *result.add_metadata() = reduction_metadata;
  }

  if (tile_assignment_.iota_.has_value()) {
    result.mutable_iota_reshape_dims()->Reserve(
        tile_assignment_.iota_->reshape_dims().size());
    absl::c_copy(tile_assignment_.iota_->reshape_dims(),
                 tsl::protobuf::RepeatedFieldBackInserter(
                     result.mutable_iota_reshape_dims()));
    result.mutable_iota_transpose_perm()->Reserve(
        tile_assignment_.iota_->transpose_perm().size());
    absl::c_copy(tile_assignment_.iota_->transpose_perm(),
                 tsl::protobuf::RepeatedFieldBackInserter(
                     result.mutable_iota_transpose_perm()));
  } else {
    result.mutable_tile_assignment_devices()->Reserve(
        tile_assignment_.num_elements());
    absl::c_copy(tile_assignment_.array(),
                 tsl::protobuf::RepeatedFieldBackInserter(
                     result.mutable_tile_assignment_devices()));
  }

  if (IsReplicated()) {
    result.set_type(OpSharding::REPLICATED);
  } else if (IsSingleDevice()) {
    result.set_type(OpSharding::MAXIMAL);
  } else if (IsManual()) {
    result.set_type(OpSharding::MANUAL);
  } else if (IsUnreduced()) {
    result.set_type(OpSharding::UNREDUCED);
  } else if (IsUnknown()) {
    result.set_type(OpSharding::UNKNOWN);
  } else {
    result.set_type(OpSharding::OTHER);
    result.set_replicate_on_last_tile_dim(ReplicateOnLastTileDim());
    for (OpSharding::Type type : subgroup_types_) {
      result.add_last_tile_dims(type);
    }
    result.mutable_tile_assignment_dimensions()->Reserve(num_dimensions());
    absl::c_copy(dimensions(),
                 tsl::protobuf::RepeatedFieldBackInserter(
                     result.mutable_tile_assignment_dimensions()));
  }

  if (IsShardGroup()) {
    result.set_is_shard_group(true);
    result.set_shard_group_id(shard_group_.shard_group_id);
    if (shard_group_.shard_as) {
      result.set_shard_group_type(OpSharding::AS);
    } else {
      result.set_shard_group_type(OpSharding::LIKE);
    }
  }
  return result;
}

/*static*/ HloSharding HloSharding::ToV3Sharding(const HloSharding& sharding) {
  if (sharding.IsTuple()) {
    std::vector<HloSharding> v3_elements;
    v3_elements.reserve(sharding.tuple_elements().size());
    for (const HloSharding& element : sharding.tuple_elements()) {
      v3_elements.push_back(ToV3Sharding(element));
    }
    return HloSharding::FlatTuple(std::move(v3_elements));
  }
  return HloSharding(ToNamedSharding(sharding));
}

/*static*/ NamedSharding HloSharding::ToNamedSharding(
    const HloSharding& sharding) {
  CHECK(!sharding.IsTuple());
  CHECK(!sharding.IsUnknown());
  CHECK(!sharding.IsManual());
  CHECK(!sharding.IsUnreduced());
  if (sharding.UseNamedShardingLeaf()) {
    return sharding.named_sharding();
  }
  if (sharding.IsReplicated()) {
    return NamedSharding::Replicate(sharding.metadata());
  }
  if (sharding.IsSingleDevice()) {
    return NamedSharding::SingleDevice(sharding.tile_assignment().first(),
                                       sharding.metadata());
  }

  // Tiled sharding.
  const TileAssignment& tile_assignment = sharding.tile_assignment();
  std::optional<AnalyzeTileAssignmentResult> result =
      AnalyzeTileAssignment(tile_assignment);

  std::vector<int64_t> local_mesh;
  std::vector<SubDimInfo> sub_dims;

  if (result.has_value()) {
    local_mesh = std::move(result->local_mesh);
    sub_dims = std::move(result->sub_dims);
  } else {
    local_mesh.assign(tile_assignment.dimensions().begin(),
                      tile_assignment.dimensions().end());
    sub_dims.reserve(tile_assignment.num_dimensions());
    for (int64_t i = 0; i < tile_assignment.num_dimensions(); ++i) {
      sub_dims.push_back(SubDimInfo{
          /* .tile_dim_index = */ i,
          /* .tile_sub_dim_index = */ 0,
          /* .reshape_dim_index = */ i,  // Fake reshape dim index
          /* .size = */ tile_assignment.dim(i),
      });
    }
  }

  // Construct Mesh.
  std::vector<std::string> axes_names;
  axes_names.reserve(local_mesh.size());
  for (int64_t i = 0; i < local_mesh.size(); ++i) {
    axes_names.push_back(absl::StrCat("axis_", i));
  }
  std::vector<absl::string_view> axes_names_views(axes_names.begin(),
                                                  axes_names.end());

  // If we successfully factorized the iota tile assignment, the resulting
  // mesh is guaranteed to be an iota mesh (0, 1, ..., N-1) corresponding
  // to the linearized order of the reshape dimensions (permuted).
  Mesh mesh = (result.has_value() && result->iota.has_value())
                  ? Mesh(local_mesh, axes_names_views)
                  : Mesh(tile_assignment.array(), axes_names_views);

  const int64_t rank = sharding.TiledDataRank();
  const int64_t total_dims = tile_assignment.num_dimensions();

  // Map from logical dimension to list of local axis indices (minor-to-major).
  std::vector<std::vector<int64_t>> dim_to_local_axes(total_dims);

  for (size_t local_axis_index = 0; local_axis_index < sub_dims.size();
       ++local_axis_index) {
    const SubDimInfo& sub_dim_info = sub_dims[local_axis_index];
    std::vector<int64_t>& axes = dim_to_local_axes[sub_dim_info.tile_dim_index];
    if (sub_dim_info.tile_sub_dim_index >= axes.size()) {
      axes.resize(sub_dim_info.tile_sub_dim_index + 1);
    }
    axes[sub_dim_info.tile_sub_dim_index] = local_axis_index;
  }

  std::vector<AxisRef> manual_axes;
  std::vector<AxisRef> unreduced_axes;
  std::vector<AxisRef> replicated_axes;

  // Classify subgroup axes based on the sharding type.
  for (size_t local_axis_index = 0; local_axis_index < sub_dims.size();
       ++local_axis_index) {
    const SubDimInfo& sub_dim_info = sub_dims[local_axis_index];
    if (sub_dim_info.tile_dim_index >= rank) {
      int64_t subgroup_idx = sub_dim_info.tile_dim_index - rank;
      OpSharding::Type type;
      if (sharding.ReplicateOnLastTileDim()) {
        CHECK_EQ(subgroup_idx, 0);
        type = OpSharding::REPLICATED;
      } else {
        type = sharding.subgroup_types()[subgroup_idx];
      }

      if (type == OpSharding::MANUAL) {
        manual_axes.emplace_back(local_axis_index);
      } else if (type == OpSharding::UNREDUCED) {
        unreduced_axes.emplace_back(local_axis_index);
      } else if (type != OpSharding::REPLICATED) {
        // No need to add explicitly replicated axes; we assume they are
        // implicitly replicated.
        LOG(FATAL) << "Unsupported subgroup type: "
                   << OpSharding::Type_Name(type);
      }
    }
  }

  // Construct dimension shardings, ensuring axes are ordered major-to-minor.
  std::vector<NamedSharding::DimensionSharding> dim_shardings;
  dim_shardings.reserve(rank);
  for (int64_t i = 0; i < rank; ++i) {
    const std::vector<int64_t>& axes = dim_to_local_axes[i];
    std::vector<AxisRef> axis_refs;
    axis_refs.reserve(axes.size());
    for (auto it = axes.rbegin(); it != axes.rend(); ++it) {
      axis_refs.emplace_back(*it);
    }
    dim_shardings.emplace_back(axis_refs, /*is_closed=*/true);
  }

  return NamedSharding(mesh, dim_shardings, replicated_axes, unreduced_axes,
                       manual_axes, sharding.metadata(),
                       sharding.reduction_op());
}

/*static*/ HloSharding HloSharding::V3ToV2Sharding(
    const NamedSharding& sharding) {
  // TODO(b/477900810): Remove sharding conversions.
  HloSharding res = [&]() {
    const Mesh& mesh = sharding.mesh();
    absl::Span<const OpMetadata> metadata = sharding.metadata();
    if (sharding.IsReplicated()) {
      return HloSharding::Replicate(metadata);
    }
    if (sharding.IsSingleDevice()) {
      return HloSharding::SingleDevice(mesh.device_assignment()(0), metadata);
    }

    std::vector<int64_t> tile_assignment_dims;
    tile_assignment_dims.reserve(sharding.dim_shardings().size());
    absl::flat_hash_map<AxisRef, int64_t> axis_ref_to_sharded_pos;
    int64_t sharded_pos = 0;
    for (const NamedSharding::DimensionSharding& dim_sharding :
         sharding.dim_shardings()) {
      tile_assignment_dims.push_back(dim_sharding.getShardedSize(mesh));
      for (const AxisRef& axis_ref : dim_sharding.axes()) {
        axis_ref_to_sharded_pos[axis_ref] = sharded_pos++;
      }
    }

    std::vector<OpSharding::Type> types;
    auto add_subgroup_axes = [&](absl::Span<const AxisRef> axes,
                                 OpSharding::Type type) {
      if (axes.empty()) {
        return;
      }
      types.push_back(type);
      int64_t& dim = tile_assignment_dims.emplace_back(1);
      for (const AxisRef& axis_ref : axes) {
        dim *= axis_ref.size(mesh);
        axis_ref_to_sharded_pos[axis_ref] = sharded_pos++;
      }
    };
    add_subgroup_axes(sharding.manual_axes(), OpSharding::MANUAL);
    add_subgroup_axes(sharding.unreduced_axes(), OpSharding::UNREDUCED);

    std::vector<AxisRef> mesh_axis_refs = GetOrderedAxisRefs(sharding);
    std::vector<int64_t> reshape_dims;
    reshape_dims.reserve(mesh_axis_refs.size());
    std::vector<int> transpose_perm(mesh_axis_refs.size());

    int64_t total_replicated_size = 1;
    int64_t replicated_pos = sharded_pos;
    for (int64_t i = 0; i < mesh_axis_refs.size(); ++i) {
      const AxisRef& axis_ref = mesh_axis_refs[i];
      reshape_dims.push_back(axis_ref.size(mesh));

      auto sharded_pos_it = axis_ref_to_sharded_pos.find(axis_ref);
      if (sharded_pos_it == axis_ref_to_sharded_pos.end()) {
        CHECK_LT(replicated_pos, static_cast<int64_t>(transpose_perm.size()));
        transpose_perm[replicated_pos++] = i;
        total_replicated_size *= axis_ref.size(mesh);
      } else {
        CHECK_LT(sharded_pos_it->second,
                 static_cast<int64_t>(transpose_perm.size()));
        transpose_perm[sharded_pos_it->second] = i;
      }
    }

    if (total_replicated_size > 1) {
      tile_assignment_dims.push_back(total_replicated_size);
      types.push_back(OpSharding::REPLICATED);
    }

    if (mesh.device_assignment().iota().has_value() &&
        mesh.device_assignment().iota()->reshape_dims().size() == 1) {
      // Simple iota case
      return HloSharding::Subgroup(
          TileAssignment(tile_assignment_dims, reshape_dims, transpose_perm),
          types, metadata);
    }

    TileAssignment tile_assignment = mesh.device_assignment()
                                         .Reshape(reshape_dims)
                                         .Transpose(transpose_perm)
                                         .Reshape(tile_assignment_dims);
    return HloSharding::Subgroup(tile_assignment, types, metadata);
  }();
  res.set_reduction_op(sharding.reduction_op());
  return res;
}

/*static*/ HloSharding HloSharding::V3ToV2Sharding(
    const HloSharding& sharding) {
  if (sharding.IsTuple()) {
    std::vector<HloSharding> elements;
    elements.reserve(sharding.tuple_elements().size());
    for (const HloSharding& element : sharding.tuple_elements()) {
      elements.push_back(V3ToV2Sharding(element));
    }
    return HloSharding::FlatTuple(std::move(elements));
  }
  if (sharding.UseNamedShardingLeaf()) {
    return V3ToV2Sharding(sharding.named_sharding());
  }
  return sharding;
}

Shape HloSharding::TileShape(const Shape& shape) const {
  if (!IsTiled()) {
    return shape;
  }
  CHECK(!IsTuple());
  CHECK(shape.IsArray());
  CHECK_EQ(shape.dimensions().size(), TiledDataRank());
  Shape result_shape = shape;
  for (int64_t i = 0; i < TiledDataRank(); ++i) {
    result_shape.set_dimensions(
        i, CeilOfRatio<int64_t>(shape.dimensions(i), dimension(i)));
  }
  return result_shape;
}

Shape HloSharding::TileShape(const Shape& shape, int64_t device) const {
  if (!IsTiled()) {
    return shape;
  }
  CHECK(!IsTuple());
  CHECK(shape.IsArray());
  CHECK_EQ(shape.dimensions().size(), TiledDataRank());

  std::vector<int64_t> index = TileIndexForDevice(device);
  Shape result_shape = shape;
  for (int64_t i = 0; i < index.size(); ++i) {
    const int64_t shape_dim = shape.dimensions(i);
    int64_t offset =
        std::min(index[i] * CeilOfRatio(shape_dim, dimension(i)), shape_dim);
    int64_t limit = std::min(
        (index[i] + 1) * CeilOfRatio(shape_dim, dimension(i)), shape_dim);
    result_shape.set_dimensions(i, limit - offset);
  }
  return result_shape;
}

int64_t HloSharding::TotalNumTiles() const {
  CHECK(!IsTuple());

  if (IsReplicatedOrSingleDeviceLeaf()) {
    return 1;
  }
  CHECK(!IsManualLeaf());
  CHECK(!IsUnknownLeaf());
  CHECK(!IsUnreducedLeaf());

  return num_devices();
}

int64_t HloSharding::NumTiles() const {
  if (IsReplicatedOrSingleDeviceLeaf()) {
    return 1;
  }
  CHECK(!IsManualLeaf() && !IsUnknownLeaf() && !IsUnreducedLeaf());
  if (UseNamedShardingLeaf()) {
    return Product(dimensions());
  }
  return Product(dimensions().subspan(0, TiledDataRank()));
}

int64_t HloSharding::NumTiles(absl::Span<const int64_t> dims) const {
  if (IsReplicatedOrSingleDevice()) {
    return 1;
  }
  CHECK(!IsManual());
  CHECK(UseNamedShardingLeaf() || !HasPartialReplication() ||
        !absl::c_linear_search(dims, SubgroupReplicationDim()));
  int64_t num_tiles = 1;
  for (int64_t d : dims) {
    CHECK(d < num_dimensions());
    num_tiles *= dimension(d);
  }
  return num_tiles;
}

int64_t HloSharding::ReplicationFactor() const {
  if (UseNamedShardingLeaf()) {
    int64_t sharded_dims_product =
        absl::c_accumulate(dimensions(), 1LL, std::multiplies<int64_t>());
    return HasPartialReplication() ? num_devices() / sharded_dims_product : 1;
  }
  return HasPartialReplication() ? dimension(SubgroupReplicationDim()) : 1;
}

HloSharding HloSharding::GetSubSharding(const Shape& shape,
                                        const ShapeIndex& index) const {
  CHECK(IsTuple());
  int64_t sharding_index = 0;
  const Shape* sub_shape = &shape;
  for (int64_t idx : index) {
    for (int64_t i = 0; i < idx; ++i) {
      sharding_index += ShapeUtil::GetLeafCount(sub_shape->tuple_shapes(i));
    }
    sub_shape = &sub_shape->tuple_shapes(idx);
  }
  if (sub_shape->IsTuple()) {
    const int64_t leaf_count = ShapeUtil::GetLeafCountTuple(*sub_shape);
    CHECK_LE(sharding_index + leaf_count,
             static_cast<int64_t>(tuple_elements_.size()));
    return HloSharding::Tuple(*sub_shape,
                              absl::MakeConstSpan(tuple_elements_)
                                  .subspan(sharding_index, leaf_count));
  }
  return tuple_elements_[sharding_index];
}

std::optional<HloSharding> HloSharding::ExtractSingleSharding() const {
  if (!IsTuple()) {
    return *this;
  }
  if (tuple_elements_.empty()) {
    return std::nullopt;
  }
  const bool all_equal =
      absl::c_all_of(tuple_elements_, [this](const HloSharding& sharding) {
        return sharding == tuple_elements_.front();
      });
  if (!all_equal) {
    return std::nullopt;
  }
  return tuple_elements_.front();
}

HloSharding HloSharding::WithMetadata(absl::Span<const OpMetadata> metadata,
                                      bool overwrite) const {
  auto assign_metadata = [&](HloSharding& sharding) {
    if (sharding.metadata_.empty() || overwrite) {
      sharding.metadata_.assign(metadata.begin(), metadata.end());
    }
  };

  HloSharding sharding = *this;
  if (sharding.IsTuple()) {
    for (HloSharding& sub_sharding : sharding.tuple_elements()) {
      assign_metadata(sub_sharding);
    }
  } else {
    assign_metadata(sharding);
  }
  return sharding;
}

HloSharding HloSharding::WithoutMetadata() const {
  HloSharding sharding = *this;
  sharding.metadata_.clear();
  for (HloSharding& sub_sharding : sharding.tuple_elements()) {
    sub_sharding.metadata_.clear();
  }
  return sharding;
}

std::ostream& operator<<(std::ostream& out, const HloSharding& sharding) {
  out << sharding.ToString();
  return out;
}

}  // namespace xla
