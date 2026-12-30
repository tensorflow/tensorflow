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

#include "xla/service/spmd/halo_shard_aligner.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/btree_map.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/hash/hash.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/comparison_util.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/ir/named_sharding.h"
#include "xla/hlo/ir/tile_assignment.h"
#include "xla/hlo/transforms/simplifiers/hlo_dce.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/service/dot_as_convolution_util.h"
#include "xla/service/spmd/custom_call_handler.h"
#include "xla/service/spmd/spmd_partitioner_util.h"
#include "xla/shape.h"
#include "xla/shape_tree.h"
#include "xla/shape_util.h"
#include "xla/util.h"
#include "xla/window_util.h"
#include "xla/xla_data.pb.h"

namespace xla::spmd {
namespace {

// =============================================================================
// Alignment heuristics
// =============================================================================
//
// When a dimension of size `D` sharded across `P` partitions crosses the
// `S` <-> `S + 1` uniform shard-size boundary (`ceil(D / P)`), shard `k` shifts
// by `k` elements relative to the coarser layout, forcing an `O(P)`-wide
// collective-permute instead of an `O(halo)` neighbor exchange. Aligning the
// smaller side up to `S * P + 1` (shard size `S + 1`) eliminates that drift at
// the cost of `+1` element per local shard along the aligned axis.

// Minimum partition count `P` along a tiled axis to consider for alignment.
// At `P < 4`, `MaxHaloShift(P)` is <= 1 and cross-shard drift (`P - 1`) is
// small enough that uniform resharding is already narrow compared to padding.
constexpr int64_t kMinAlignedPartitions = 4;

// Minimum local shard size `S` to align up to `S + 1`. Caps per-axis memory
// and elementwise overhead `(S + 1) / S` at <= 12.5% and avoids padding tiny
// sharded dimensions (e.g. small channel or index axes).
constexpr int64_t kMinAlignedShardSize = 8;

// Maximum number of weight-sorted `(axis, low_shard)` candidates to evaluate
// via speculative `BuildPlan` trials, bounding compile time on large modules
// while easily covering the few spatial grid dimensions of stencil workloads.
constexpr int64_t kMaxCandidates = 32;

// Maximum `while`-loop nesting depth to descend into (covers outer time-step
// plus inner sub-step loops without unbounded recursion).
constexpr int64_t kMaxWhileDepth = 2;

// Maximum number of body fixed-point shrinking iterations across all `while`
// loops within a single `BuildPlan` invocation.
constexpr int64_t kMaxWhileTrialBudget = 64;

// Per-level weighting multipliers for `while` condition and body transitions so
// recurring loop-interior savings outweigh one-time loop entry/exit resizes.
constexpr int64_t kWhileCondWeightFactor = 4;
constexpr int64_t kWhileBodyWeightFactor = 16;

// Maximum halo shift for both candidate discovery and near-boundary alignment
// along an axis of `num_shards` (`P`) partitions:
//   1. Candidate filter (`shift <= (P - 1) / 2`): an unaligned `S <-> S + 1`
//      crossing drifts by up to `P - 1` elements across shards, so capping
//      `shift` at `(P - 1) / 2` filters out large non-halo crops/pads and
//      ensures the aligned `O(shift)` exchange is strictly under half the
//      unaligned drift.
//   2. Near-boundary window (`dim_size > S * P - (P - 1) / 2`): aligns only
//      dimensions within one halo width below `S * P`, adding at most
//      `(P - 1) / 2 + 1` trailing padding elements so half-empty arrays that
//      merely share shard size `S` are not over-padded and the final active
//      shard stays well-populated for `FitsPaddedHalo`.
int64_t MaxHaloShift(int64_t num_shards) { return (num_shards - 1) / 2; }

// =============================================================================
// Device-axis identification and alignment targets
// =============================================================================
//
// Instructions with different ranks or sharding layouts can share the same
// physical device axis (e.g. a 1D `[8]` broadcast operand partially replicated
// on Y and a 2D `[8, 8]` grid). We identify each tiled axis by its ordered
// device fiber (`AxisKey`: the sequence of device IDs along that dimension at
// index 0 of all other tile dimensions) and intern distinct fibers into dense
// `AxisId`s (`0..N-1`) via `AxisKeyCache`.
using AxisKey = std::vector<int64_t>;
using AxisId = int32_t;
constexpr AxisId kInvalidAxisId = -1;

// Maps loop-carried tuple element indices to their aligned element shapes.
using AlignedTupleElements = absl::btree_map<int64_t, Shape>;

// Requests aligning near-boundary dimensions along physical device axis `axis`
// whose uniform shard size is `low_shard` (`S`) up to `S * P + 1` (`S + 1`).
struct ShardTarget {
  AxisId axis = kInvalidAxisId;
  int64_t low_shard = 0;

  bool operator==(const ShardTarget&) const = default;

  template <typename H>
  friend H AbslHashValue(H h, const ShardTarget& target) {
    return H::combine(std::move(h), target.axis, target.low_shard);
  }
};

// Small set of `ShardTarget`s (size 1 during each speculative trial, and at
// most `kMaxCandidates` in the final joint plan). Backed by an inline vector
// to avoid heap allocation and hashing in the hot
// `AlignedShape`/`CrossesTarget` lookups.
class ShardTargetSet {
 public:
  ShardTargetSet() = default;
  ShardTargetSet(std::initializer_list<ShardTarget> targets) {
    for (const ShardTarget& target : targets) {
      Insert(target);
    }
  }

  bool Contains(AxisId axis, int64_t low_shard) const {
    return absl::c_linear_search(targets_, ShardTarget{axis, low_shard});
  }

  void Insert(ShardTarget target) {
    if (!Contains(target.axis, target.low_shard)) {
      targets_.push_back(target);
    }
  }

  bool empty() const { return targets_.empty(); }
  size_t size() const { return targets_.size(); }

 private:
  absl::InlinedVector<ShardTarget, 4> targets_;
};

using ParsedHaloCall = std::variant<SpmdWrapConfig, SpmdMultiSliceConfig>;

bool IsSupportedTiledSharding(const HloSharding& sharding) {
  return !sharding.IsTuple() && sharding.IsTiled() &&
         !sharding.HasNonReplicatedSubgroup();
}

bool IsSupportedLeafSharding(const HloSharding& sharding) {
  return !sharding.IsTuple() && (sharding.IsReplicatedOrSingleDevice() ||
                                 IsSupportedTiledSharding(sharding));
}

bool IsStaticArray(const Shape& shape) {
  return shape.IsArrayExcludingBuffer() && !shape.is_dynamic() &&
         !ShapeUtil::IsZeroElementArray(shape);
}

// Returns whether `operand` is a static array carrying the same sharding as
// `user`.
bool HasMatchingShardedStaticArray(const HloInstruction* operand,
                                   const HloInstruction* user) {
  return IsStaticArray(operand->shape()) && operand->has_sharding() &&
         user->has_sharding() && operand->sharding() == user->sharding();
}

bool HasMatchingStaticInput(const HloInstruction* hlo) {
  return IsStaticArray(hlo->shape()) &&
         HasMatchingShardedStaticArray(hlo->operand(0), hlo);
}

bool HasScalarStartIndices(const HloInstruction* dus, int64_t rank) {
  return dus->operand_count() == 2 + rank &&
         (rank == 0 || ShapeUtil::IsScalar(dus->operand(2)->shape()));
}

// Returns the constant scalar start index if it fits in `int64_t` and lies in
// `[0, max_start]`.
std::optional<int64_t> TryGetInBoundsStartIndex(const HloInstruction* hlo,
                                                int64_t max_start) {
  if (!hlo->IsConstant() || !ShapeUtil::IsScalar(hlo->shape()) ||
      hlo->shape().element_type() == U64) {
    return std::nullopt;
  }
  const std::optional<int64_t> value = hlo->literal().GetIntegralAsS64({});
  if (!value || *value < 0 || *value > max_start) {
    return std::nullopt;
  }
  return value;
}

// Returns whether `dus` matches the communication-free
// `dus(p, slice(q, starts), starts)` form handled locally by
// `SpmdPartitioningVisitor::ProcessUpdatePieceExtractOperand`.
bool IsLocallyAlignedSliceUpdate(const HloInstruction* dus,
                                 const HloInstruction* slice) {
  if (dus->opcode() != HloOpcode::kDynamicUpdateSlice ||
      dus->operand_count() < 2 || dus->operand(1) != slice ||
      slice->opcode() != HloOpcode::kSlice || !dus->has_sharding() ||
      !slice->has_sharding() || slice->sharding() != dus->sharding() ||
      !IsSupportedTiledSharding(dus->sharding())) {
    return false;
  }
  const HloInstruction* base = dus->operand(0);
  const HloInstruction* source = slice->operand(0);
  const int64_t rank = dus->shape().dimensions().size();
  if (!HasScalarStartIndices(dus, rank) ||
      !HasMatchingShardedStaticArray(base, dus) ||
      !HasMatchingShardedStaticArray(source, dus)) {
    return false;
  }
  for (int64_t d = 0; d < rank; ++d) {
    if (slice->slice_strides(d) != 1 || !dus->operand(2 + d)->IsConstant()) {
      return false;
    }
    if (ShardCountAtDim(dus->sharding(), d) <= 1) {
      continue;
    }
    const int64_t orig_base = base->shape().dimensions(d);
    if (source->shape().dimensions(d) != orig_base) {
      return false;
    }
    const std::optional<int64_t> dus_start = TryGetInBoundsStartIndex(
        dus->operand(2 + d), orig_base - slice->shape().dimensions(d));
    if (!dus_start || slice->slice_starts(d) != *dus_start) {
      return false;
    }
  }
  return true;
}

bool AllUsersAreLocallyAlignedSliceUpdates(const HloInstruction* slice) {
  return !slice->IsRoot() && !slice->users().empty() &&
         absl::c_all_of(slice->users(), [&](const HloInstruction* user) {
           return IsLocallyAlignedSliceUpdate(user, slice);
         });
}

bool IsAlignableElementwise(const HloInstruction* hlo) {
  return HloInstruction::IsOpElementwise(hlo->opcode()) &&
         hlo->IsElementwise() && !hlo->HasSideEffect();
}

// Matches `target` on full-width `dynamic-update-slice` dimensions and keeps
// `update_cur` on narrower dimensions.
std::vector<int64_t> MakeAlignedUpdateShape(
    absl::Span<const int64_t> orig_update, absl::Span<const int64_t> orig_base,
    absl::Span<const int64_t> update_cur, absl::Span<const int64_t> target) {
  std::vector<int64_t> update_target = SpanToVector(update_cur);
  for (int64_t d = 0; d < static_cast<int64_t>(target.size()); ++d) {
    if (orig_update[d] == orig_base[d]) {
      update_target[d] = target[d];
    }
  }
  return update_target;
}

// Replaces `base`'s dimensions with `dims`, preserving type and layout.
Shape WithDimensions(Shape base, absl::Span<const int64_t> dims) {
  for (int64_t d = 0; d < static_cast<int64_t>(dims.size()); ++d) {
    base.set_dimensions(d, dims[d]);
  }
  return base;
}

bool IsValidShapeWithDims(const Shape& base, absl::Span<const int64_t> dims) {
  return ShapeUtil::ValidateShapeWithOptionalLayout(WithDimensions(base, dims))
      .ok();
}

bool CanResizeTo(const Shape& shape, absl::Span<const int64_t> target_dims) {
  return target_dims == shape.dimensions() ||
         IsValidShapeWithDims(shape, target_dims);
}

bool CanBuildValidMask(const Shape& shape) {
  return ShapeUtil::ValidateShapeWithOptionalLayout(
             ShapeUtil::ChangeElementType(shape, GetOffsetType(shape)))
      .ok();
}

HloInstruction* AddDerived(HloComputation* comp, const HloInstruction* origin,
                           std::unique_ptr<HloInstruction> created) {
  HloInstruction* added = comp->AddInstruction(std::move(created));
  origin->SetupDerivedInstruction(added);
  return added;
}

HloInstruction* AddReplicatedScalar(HloComputation* comp, Literal scalar) {
  HloInstruction* constant =
      comp->AddInstruction(HloInstruction::CreateConstant(std::move(scalar)));
  constant->set_sharding(HloSharding::Replicate());
  return constant;
}

HloInstruction* CreatePrefixSlice(HloComputation* comp, HloInstruction* input,
                                  const Shape& target) {
  const int64_t rank = target.dimensions().size();
  return comp->AddInstruction(HloInstruction::CreateSlice(
      target, input, std::vector<int64_t>(rank, 0),
      SpanToVector(target.dimensions()), std::vector<int64_t>(rank, 1)));
}

HloInstruction* CreateRightPad(HloComputation* comp, HloInstruction* input,
                               const Shape& target) {
  const int64_t rank = target.dimensions().size();
  PaddingConfig padding_config = MakeNoPaddingConfig(rank);
  for (int64_t d = 0; d < rank; ++d) {
    padding_config.mutable_dimensions(d)->set_edge_padding_high(
        target.dimensions(d) - input->shape().dimensions(d));
  }
  HloInstruction* zero =
      AddReplicatedScalar(comp, LiteralUtil::Zero(target.element_type()));
  return comp->AddInstruction(
      HloInstruction::CreatePad(target, input, zero, padding_config));
}

bool AllDimsEqualExcept(absl::Span<const int64_t> lhs,
                        absl::Span<const int64_t> rhs, int64_t excluded_dim) {
  for (int64_t d = 0; d < static_cast<int64_t>(lhs.size()); ++d) {
    if (d != excluded_dim && lhs[d] != rhs[d]) {
      return false;
    }
  }
  return true;
}

// Returns whether every dimension index in `dims` is in bounds and has equal
// extent in `lhs` and `rhs`.
bool AreDimsEqual(absl::Span<const int64_t> lhs, absl::Span<const int64_t> rhs,
                  absl::Span<const int64_t> dims) {
  return absl::c_all_of(dims, [&](int64_t d) {
    return d >= 0 && d < static_cast<int64_t>(lhs.size()) &&
           d < static_cast<int64_t>(rhs.size()) && lhs[d] == rhs[d];
  });
}

// Returns whether every user of `hlo` is a control-dependency-free
// `get-tuple-element`.
bool AllUsersAreAlignableGtes(const HloInstruction* hlo) {
  return absl::c_all_of(hlo->users(), [](const HloInstruction* user) {
    return user->opcode() == HloOpcode::kGetTupleElement &&
           !user->HasControlDependencies();
  });
}

// Returns whether every user of `hlo` is a control-dependency-free
// `get-tuple-element` whose sharding equals `expected_sharding`.
bool AllUsersAreAlignableGtesWithSharding(
    const HloInstruction* hlo, const HloSharding& expected_sharding) {
  return absl::c_all_of(hlo->users(), [&](const HloInstruction* user) {
    return user->opcode() == HloOpcode::kGetTupleElement &&
           !user->HasControlDependencies() && user->has_sharding() &&
           user->sharding() == expected_sharding;
  });
}

// Returns whether `orig_in` across `shard_size`-wide shards fits in
// `num_shards` with enough elements on the last participating shard for both
// halo widths.
bool FitsPaddedHalo(int64_t orig_in, int64_t shard_size, int64_t num_shards,
                    int64_t left, int64_t right) {
  const int64_t participating = CeilOfRatio(orig_in, shard_size);
  return participating <= num_shards &&
         orig_in - (participating - 1) * shard_size >= std::max(left, right);
}

Shape MakeUniformTupleShape(const Shape& tuple_shape, const Shape& element) {
  return ShapeUtil::MakeTupleShape(
      std::vector<Shape>(tuple_shape.tuple_shapes().size(), element));
}

// Validates aligner-specific invariants for unary halo custom calls (no side
// effects, unconstrained layout, uniform tiled sharding, static non-empty array
// shapes, and identical layouts/memory spaces across tuple elements).
bool IsAlignableUnaryHaloCall(const HloInstruction* hlo, bool expect_tuple) {
  if (hlo->HasSideEffect() ||
      Cast<HloCustomCallInstruction>(hlo)->layout_constrained() ||
      hlo->operand_count() != 1 || !hlo->has_sharding() ||
      !hlo->operand(0)->has_sharding() ||
      !IsStaticArray(hlo->operand(0)->shape()) ||
      !IsSupportedTiledSharding(hlo->operand(0)->sharding())) {
    return false;
  }
  const HloSharding& in_sharding = hlo->operand(0)->sharding();
  if (expect_tuple) {
    if (!hlo->shape().IsTuple() || hlo->shape().tuple_shapes().empty() ||
        !hlo->sharding().IsTuple() ||
        hlo->sharding().tuple_elements().size() !=
            hlo->shape().tuple_shapes().size() ||
        !absl::c_all_of(
            hlo->sharding().tuple_elements(),
            [&](const HloSharding& s) { return s == in_sharding; })) {
      return false;
    }
    const Shape& first = hlo->shape().tuple_shapes(0);
    return IsStaticArray(first) &&
           absl::c_all_of(hlo->shape().tuple_shapes(), [&](const Shape& elem) {
             return ShapeUtil::Equal(elem, first);
           });
  }
  return hlo->sharding() == in_sharding && IsStaticArray(hlo->shape());
}

// Parses a supported SPMD halo custom call (`Wrap`, `MultiRotate`, or
// `MultiSlice`) via the shared `custom_call_handler` parsers and verifies the
// additional invariants required by `HaloShardAligner`.
std::optional<ParsedHaloCall> ParseAlignableHaloCall(
    const HloInstruction* hlo) {
  const absl::string_view target = hlo->custom_call_target();
  const bool is_wrap = target == kSPMDOpWrap;
  const bool is_multi_rotate = target == kSPMDOpMultiRotate;
  const bool is_multi_slice = target == kSPMDOpMultiSlice;
  if (!is_wrap && !is_multi_rotate && !is_multi_slice) {
    return std::nullopt;
  }
  if (!IsAlignableUnaryHaloCall(hlo, /*expect_tuple=*/!is_wrap)) {
    return std::nullopt;
  }
  const Shape& in_shape = hlo->operand(0)->shape();
  if (is_multi_slice) {
    absl::StatusOr<SpmdMultiSliceConfig> config =
        ParseSpmdMultiSliceConfig(hlo);
    if (!config.ok()) {
      return std::nullopt;
    }
    const Shape& out_shape = hlo->shape().tuple_shapes(0);
    const int64_t dim = config->dimension;
    const int64_t in_dim = in_shape.dimensions(dim);
    const int64_t out_dim = out_shape.dimensions(dim);
    const int64_t start = config->start_indices[dim];
    if (!AllDimsEqualExcept(in_shape.dimensions(), out_shape.dimensions(),
                            dim) ||
        config->amount > in_dim - start - out_dim) {
      return std::nullopt;
    }
    for (int64_t d = 0; d < in_shape.dimensions().size(); ++d) {
      if (config->strides[d] != 1 ||
          (d != dim && (config->start_indices[d] != 0 ||
                        config->limit_indices[d] != in_shape.dimensions(d)))) {
        return std::nullopt;
      }
    }
    return *std::move(config);
  }
  absl::StatusOr<SpmdWrapConfig> config = is_multi_rotate
                                              ? ParseSpmdMultiRotateConfig(hlo)
                                              : ParseSpmdWrapConfig(hlo);
  // Refuse to align calls that already carry an explicit padded `input_size`.
  if (!config.ok() || config->input_size.has_value()) {
    return std::nullopt;
  }
  const int64_t in_dim = in_shape.dimensions(config->dimension);
  if (config->left_amount > in_dim || config->right_amount > in_dim) {
    return std::nullopt;
  }
  return *std::move(config);
}

// Builds a boolean mask along `dim` that is true for indices in `[low, high)`.
HloInstruction* BuildValidMask(HloComputation* comp, const Shape& shape,
                               const HloInstruction* origin, int64_t dim,
                               int64_t low, int64_t high) {
  const PrimitiveType index_type = GetOffsetType(shape);
  const Shape index_shape = ShapeUtil::ChangeElementType(shape, index_type);
  const Shape predicate_shape = ShapeUtil::ChangeElementType(shape, PRED);
  HloInstruction* iota =
      AddDerived(comp, origin, HloInstruction::CreateIota(index_shape, dim));
  auto compare_bound = [&](int64_t value, Comparison::Direction direction) {
    HloInstruction* bound =
        AddReplicatedScalar(comp, LiteralUtil::CreateR0(index_type, value));
    HloInstruction* broadcast = AddDerived(
        comp, origin, HloInstruction::CreateBroadcast(index_shape, bound, {}));
    return AddDerived(comp, origin,
                      HloInstruction::CreateCompare(predicate_shape, iota,
                                                    broadcast, direction));
  };
  HloInstruction* high_ok = compare_bound(high, Comparison::Direction::kLt);
  if (low <= 0) {
    return high_ok;
  }
  HloInstruction* low_ok = compare_bound(low, Comparison::Direction::kGe);
  return AddDerived(comp, origin,
                    HloInstruction::CreateBinary(
                        predicate_shape, HloOpcode::kAnd, low_ok, high_ok));
}

HloInstruction* AndValidMask(HloComputation* comp, const Shape& shape,
                             const HloInstruction* origin, HloInstruction* mask,
                             int64_t dim, int64_t low, int64_t high) {
  HloInstruction* dim_mask =
      BuildValidMask(comp, shape, origin, dim, low, high);
  return mask == nullptr ? dim_mask
                         : AddDerived(comp, origin,
                                      HloInstruction::CreateBinary(
                                          dim_mask->shape(), HloOpcode::kAnd,
                                          mask, dim_mask));
}

// Interns ordered device fibers along tiled dimensions into dense `AxisId`s
// and caches per-`HloSharding` lookup results using a non-materializing
// structural hash (avoiding `AbslHashValue(HloSharding)`, which materializes
// and hashes the full `P`-device `TileAssignment::array()` on every lookup).
class AxisKeyCache {
 public:
  // Returns the interned ID of the ordered device fiber along `dim`, or
  // `kInvalidAxisId` if `dim` is not a supported tiled axis of at least
  // `kMinAlignedPartitions` shards.
  AxisId GetAxis(const HloSharding& sharding, int64_t dim) {
    if (dim < 0 || !IsSupportedTiledSharding(sharding)) {
      return kInvalidAxisId;
    }
    auto [it, inserted] = cache_.try_emplace(sharding);
    if (inserted) {
      HloSharding v2 =
          sharding.UseNamedShardingLeaf()
              ? HloSharding::V3ToV2Sharding(sharding.named_sharding())
              : sharding;
      const int64_t rank = v2.TiledDataRank();
      it->second.assign(rank, kInvalidAxisId);
      std::vector<int64_t> indices(v2.tile_assignment().num_dimensions(), 0);
      for (int64_t d = 0; d < rank; ++d) {
        const int64_t num_shards = v2.dimension(d);
        if (num_shards < kMinAlignedPartitions) {
          continue;
        }
        AxisKey fiber(num_shards);
        for (int64_t k = 0; k < num_shards; ++k) {
          indices[d] = k;
          fiber[k] = v2.tile_assignment()(indices);
        }
        indices[d] = 0;
        auto [intern_it, intern_inserted] =
            interner_.try_emplace(fiber, static_cast<AxisId>(fibers_.size()));
        if (intern_inserted) {
          fibers_.push_back(std::move(fiber));
        }
        it->second[d] = intern_it->second;
      }
    }
    return dim < static_cast<int64_t>(it->second.size()) ? it->second[dim]
                                                         : kInvalidAxisId;
  }

  int64_t NumShards(AxisId id) const {
    return static_cast<int64_t>(fibers_[id].size());
  }

  const AxisKey& Fiber(AxisId id) const { return fibers_[id]; }

 private:
  struct FastTiledShardingHash {
    static size_t HashTile(const TileAssignment& tile) {
      if (const std::optional<IotaTileAssignment>& iota = tile.iota()) {
        return absl::HashOf(true, iota->dims(), iota->reshape_dims(),
                            iota->transpose_perm());
      }
      return absl::HashOf(false, tile.array());
    }

    size_t operator()(const HloSharding& s) const {
      if (s.UseNamedShardingLeaf()) {
        const NamedSharding& ns = s.named_sharding();
        size_t h = absl::HashOf(true, HashTile(ns.mesh().device_assignment()),
                                ns.dim_shardings().size(), ns.unreduced_axes(),
                                ns.manual_axes());
        for (const NamedSharding::DimensionSharding& ds : ns.dim_shardings()) {
          h = absl::HashOf(h, ds.axes(), ds.is_closed());
        }
        return h;
      }
      return absl::HashOf(false, HashTile(s.tile_assignment()),
                          s.ReplicateOnLastTileDim(), s.subgroup_types());
    }
  };

  struct FastTiledShardingEq {
    static bool SameTileRep(const TileAssignment& a, const TileAssignment& b) {
      if (a.iota().has_value() != b.iota().has_value()) {
        return false;
      }
      return a.iota().has_value() ? (*a.iota() == *b.iota())
                                  : (a.array() == b.array());
    }

    bool operator()(const HloSharding& a, const HloSharding& b) const {
      if (a.UseNamedShardingLeaf() != b.UseNamedShardingLeaf()) {
        return false;
      }
      if (a.UseNamedShardingLeaf()) {
        const NamedSharding& na = a.named_sharding();
        const NamedSharding& nb = b.named_sharding();
        return SameTileRep(na.mesh().device_assignment(),
                           nb.mesh().device_assignment()) &&
               na.dim_shardings() == nb.dim_shardings() &&
               na.unreduced_axes() == nb.unreduced_axes() &&
               na.manual_axes() == nb.manual_axes();
      }
      return a.ReplicateOnLastTileDim() == b.ReplicateOnLastTileDim() &&
             a.subgroup_types() == b.subgroup_types() &&
             SameTileRep(a.tile_assignment(), b.tile_assignment());
    }
  };

  absl::flat_hash_map<AxisKey, AxisId> interner_;
  std::vector<AxisKey> fibers_;
  absl::flat_hash_map<HloSharding, std::vector<AxisId>, FastTiledShardingHash,
                      FastTiledShardingEq>
      cache_;
};

struct DotOperandDims {
  std::vector<int64_t> lhs;
  std::vector<int64_t> rhs;
};

// Maps aligned output dimensions of `dot` back to its LHS and RHS operands,
// leaving contracting and unaligned dimensions at their original sizes.
std::optional<DotOperandDims> TryComputeDotOperandDims(
    const HloInstruction* hlo, const Shape& target, AxisKeyCache& axes) {
  const auto* dot = Cast<HloDotInstruction>(hlo);
  if (hlo->operand_count() != 2 || !hlo->has_sharding() ||
      dot->sparsity_config().has_lhs() || dot->sparsity_config().has_rhs() ||
      dot->block_scaling_config().has_lhs() ||
      dot->block_scaling_config().has_rhs()) {
    return std::nullopt;
  }
  const HloInstruction* lhs = hlo->operand(0);
  const HloInstruction* rhs = hlo->operand(1);
  if (!IsStaticArray(lhs->shape()) || !IsStaticArray(rhs->shape()) ||
      !lhs->has_sharding() || !rhs->has_sharding() ||
      !IsSupportedLeafSharding(lhs->sharding()) ||
      !IsSupportedLeafSharding(rhs->sharding())) {
    return std::nullopt;
  }
  const DotDimensionNumbers& dnums = dot->dot_dimension_numbers();
  if (dnums.lhs_batch_dimensions_size() != dnums.rhs_batch_dimensions_size() ||
      dnums.lhs_contracting_dimensions_size() !=
          dnums.rhs_contracting_dimensions_size()) {
    return std::nullopt;
  }
  const dot_as_convolution_util::DotConvolutionDimsInfo dims_info =
      dot_as_convolution_util::ParseDotGeneralFromDot(hlo);
  if (static_cast<int64_t>(dims_info.batch_dims.size() +
                           dims_info.lhs_non_contracting_dims.size() +
                           dims_info.rhs_non_contracting_dims.size()) !=
      target.dimensions().size()) {
    return std::nullopt;
  }

  DotOperandDims result{SpanToVector(lhs->shape().dimensions()),
                        SpanToVector(rhs->shape().dimensions())};
  auto map_dim = [&](const HloInstruction* operand, std::vector<int64_t>& dims,
                     int64_t op_dim, int64_t out_dim) {
    if (op_dim < 0 || op_dim >= static_cast<int64_t>(dims.size())) {
      return false;
    }
    const AxisId op_axis = axes.GetAxis(operand->sharding(), op_dim);
    const AxisId out_axis = axes.GetAxis(hlo->sharding(), out_dim);
    if (op_axis == kInvalidAxisId || op_axis != out_axis) {
      return false;
    }
    dims[op_dim] = target.dimensions(out_dim);
    return true;
  };
  for (const auto& dim : dims_info.batch_dims) {
    if (target.dimensions(dim.output) > hlo->shape().dimensions(dim.output) &&
        (!map_dim(lhs, result.lhs, dim.lhs, dim.output) ||
         !map_dim(rhs, result.rhs, dim.rhs, dim.output))) {
      return std::nullopt;
    }
  }
  for (const auto& dim : dims_info.lhs_non_contracting_dims) {
    if (target.dimensions(dim.output) > hlo->shape().dimensions(dim.output) &&
        !map_dim(lhs, result.lhs, dim.lhs, dim.output)) {
      return std::nullopt;
    }
  }
  for (const auto& dim : dims_info.rhs_non_contracting_dims) {
    if (target.dimensions(dim.output) > hlo->shape().dimensions(dim.output) &&
        !map_dim(rhs, result.rhs, dim.rhs, dim.output)) {
      return std::nullopt;
    }
  }
  if (!CanResizeTo(lhs->shape(), result.lhs) ||
      !CanResizeTo(rhs->shape(), result.rhs)) {
    return std::nullopt;
  }
  return result;
}

// Eliminates near-boundary `S_lo` / `S_lo + 1` shard-size transitions across
// `slice`, `pad`, `dynamic-update-slice`, `_SPMDInternalOp_Wrap`,
// `_SPMDInternalOp_MultiRotate`, and `_SPMDInternalOp_MultiSlice` (propagating
// aligned widths through supported array, concatenation, halo ops, and
// single-caller tuple-state `while` loops) in four phases:
//   1. Scan (`ScanComputation`): collect candidate `(axis, low_shard)` targets
//      where halo ops cross `S_lo <-> S_lo + 1`, weighted by loop depth.
//   2. Speculative evaluation (`BuildPlan` per candidate): simulate alignment
//      (including `while` body fixed-point shrinking) without mutating IR and
//      accept targets with `net_saved_weight > 0`, skipping adjacent
//      `S_lo +/- 1` targets on the same axis.
//   3. Joint verification: if multiple targets are accepted, rebuild one joint
//      `Plan` over all accepted targets to confirm net savings stay positive.
//   4. Single-pass rewrite (`RewriteComputation` + `HloDCE`): materialize
//      aligned instructions in post-order while keeping entry parameter and
//      root shapes unchanged.
class HaloShardAlignerImpl {
 public:
  HaloShardAlignerImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads,
      const HaloShardAligner::Options& options)
      : module_(module),
        execution_threads_(execution_threads),
        options_(options) {}

  absl::StatusOr<bool> Run() {
    HloComputation* entry = module_->entry_computation();
    if (entry == nullptr ||
        (!execution_threads_.empty() &&
         !execution_threads_.contains(entry->execution_thread()))) {
      return false;
    }
    absl::flat_hash_map<ShardTarget, int64_t> candidate_weights;
    ScanComputation(entry, /*weight=*/1, /*depth=*/0, candidate_weights);
    if (candidate_weights.empty()) {
      return false;
    }

    std::vector<std::pair<ShardTarget, int64_t>> sorted_candidates(
        candidate_weights.begin(), candidate_weights.end());
    absl::c_sort(sorted_candidates, [&](const auto& a, const auto& b) {
      return std::tie(b.second, a.first.low_shard, axes_.Fiber(a.first.axis)) <
             std::tie(a.second, b.first.low_shard, axes_.Fiber(b.first.axis));
    });
    if (static_cast<int64_t>(sorted_candidates.size()) > kMaxCandidates) {
      sorted_candidates.resize(kMaxCandidates);
    }

    ShardTargetSet accepted;
    std::optional<Plan> single_plan;
    for (const auto& [target, unused_weight] : sorted_candidates) {
      // `AlignedShape` strictly maps shard size `S` to `S + 1` (`S * P + 1`),
      // so targets on the same axis can chain only at `S - 1` or `S + 1` (both
      // directions matter because `sorted_candidates` is weight-ordered).
      // Targets >= 2 apart touch disjoint shard sizes and are jointly verified
      // by `BuildPlan(entry, accepted)` below.
      if (accepted.Contains(target.axis, target.low_shard - 1) ||
          accepted.Contains(target.axis, target.low_shard + 1)) {
        continue;
      }
      Plan plan = BuildPlan(entry, {target});
      if (plan.net_saved_weight > 0) {
        if (accepted.empty()) {
          single_plan = std::move(plan);
        } else {
          single_plan.reset();
        }
        accepted.Insert(target);
      }
    }
    if (accepted.empty()) {
      return false;
    }

    Plan final_plan =
        single_plan ? *std::move(single_plan) : BuildPlan(entry, accepted);
    if (final_plan.net_saved_weight <= 0 ||
        (final_plan.entries.empty() && final_plan.aligned_whiles.empty())) {
      return false;
    }

    VLOG(1) << "HaloShardAligner: applying " << accepted.size()
            << " target(s), net_saved_weight=" << final_plan.net_saved_weight
            << ", entries=" << final_plan.entries.size()
            << ", while_loops=" << final_plan.aligned_whiles.size();
    RewriteState state(entry, final_plan);
    ABSL_RETURN_IF_ERROR(RewriteComputation(entry, /*parent_while=*/nullptr, state));
    HloInstruction* entry_root = entry->root_instruction();
    if (state.aligned.contains(entry_root)) {
      HloInstruction* unaligned = state.GetUnaligned(entry_root);
      unaligned->CopyOriginalValue(entry_root);
      entry->set_root_instruction(unaligned);
    }
    ABSL_RETURN_IF_ERROR(HloDCE().Run(module_, execution_threads_).status());
    return true;
  }

 private:
  // Planned rewrite action for a single HLO instruction.
  struct Entry {
    enum Kind {
      // Output array is rewritten to an aligned shape (`shape`).
      kArray,
      // Uniform tuple custom call (`MultiRotate`/`MultiSlice`) whose elements
      // are rewritten to `shape`.
      kTuple,
      // Output keeps its original shape, but consumes an aligned operand
      // directly (avoiding an unaligning boundary slice).
      kSameShape,
    };
    Kind kind = kArray;
    // Target output shape, or tuple element shape for `kTuple`.
    Shape shape;
    // Required operand dimensions when the rewritten op needs an explicit
    // resize (e.g. `broadcast`, `wrap`, or `multi-slice`).
    std::vector<int64_t> input_dims;
    // For `kSlice`: true when the aligned slice extends past the operand's
    // current extent and must be lowered to a negative-low `pad`.
    bool slice_needs_pad = false;
    // For `kDynamicUpdateSlice`: true when the op is lowered to a shifted
    // `pad` + `select` instead of staying a `dynamic-update-slice`.
    bool lower_dus_to_pad_select = false;
  };

  // Result of speculative planning over a set of `ShardTarget`s.
  struct Plan {
    const Entry* Find(const HloInstruction* hlo) const {
      auto it = entries.find(hlo);
      return it != entries.end() ? &it->second : nullptr;
    }
    const Entry* FindArray(const HloInstruction* hlo) const {
      const Entry* entry = Find(hlo);
      return (entry != nullptr && entry->kind == Entry::kArray) ? entry
                                                                : nullptr;
    }
    absl::Span<const int64_t> CurrentDims(const HloInstruction* hlo) const {
      const Entry* entry = FindArray(hlo);
      return entry != nullptr ? entry->shape.dimensions()
                              : hlo->shape().dimensions();
    }
    bool Set(const HloInstruction* hlo, Entry::Kind kind, Shape shape,
             std::vector<int64_t> input_dims = {}, bool slice_needs_pad = false,
             bool lower_dus_to_pad_select = false) {
      entries.emplace(hlo, Entry{kind, std::move(shape), std::move(input_dims),
                                 slice_needs_pad, lower_dus_to_pad_select});
      return true;
    }

    ShardTargetSet targets;
    absl::flat_hash_map<const HloInstruction*, Entry> entries;
    absl::flat_hash_map<const HloInstruction*, AlignedTupleElements>
        aligned_whiles;
    // Net `S_lo <-> S_lo + 1` crossing reduction (eliminated crossings minus
    // newly introduced boundary crossings); strictly positive means profitable.
    int64_t net_saved_weight = 0;
  };

  // Working state during `BuildPlan`. Because `RewriteState` caches and reuses
  // each unaligning prefix-slice (per `hlo`) and boundary resize (per
  // `(hlo, target_dims)`) within a computation, `counted_unalign` and
  // `counted_align` ensure each inserted boundary conversion is counted against
  // `plan.net_saved_weight` at most once per computation.
  struct PlanState {
    Plan plan;
    absl::flat_hash_set<const HloInstruction*> counted_unalign;
    absl::flat_hash_set<std::pair<const HloInstruction*, std::vector<int64_t>>>
        counted_align;
    int64_t weight = 1;
  };

  // Working state during `RewriteComputation`, mapping original instructions to
  // their aligned replacements and caching boundary conversions so shared
  // operands are resized at most once per distinct target shape.
  struct RewriteState {
    RewriteState(HloComputation* comp, const Plan& plan)
        : comp(comp), plan(plan) {}

    HloInstruction* CurrentValue(HloInstruction* hlo) const {
      auto it = aligned.find(hlo);
      return it != aligned.end() ? it->second : hlo;
    }

    // Returns `hlo` at its original (unaligned) shape, inserting and caching a
    // prefix slice if `hlo` was rewritten to an aligned shape.
    HloInstruction* GetUnaligned(HloInstruction* hlo) {
      auto aligned_it = aligned.find(hlo);
      if (aligned_it == aligned.end()) {
        return hlo;
      }
      auto [cache_it, inserted] = unaligned_cache.try_emplace(hlo, nullptr);
      if (inserted) {
        cache_it->second =
            CreatePrefixSlice(comp, aligned_it->second, hlo->shape());
        hlo->SetupDerivedInstruction(cache_it->second);
      }
      return cache_it->second;
    }

    // Returns `hlo` resized to `target_dims` (preserving `hlo`'s own layout
    // and memory space) via either a prefix slice (shrink-only) or high-edge
    // zero pad, caching per `(hlo, target_dims)`.
    HloInstruction* GetWithShape(HloInstruction* hlo,
                                 absl::Span<const int64_t> target_dims) {
      if (target_dims == hlo->shape().dimensions()) {
        return GetUnaligned(hlo);
      }
      HloInstruction* base = CurrentValue(hlo);
      if (base->shape().dimensions() == target_dims) {
        return base;
      }
      auto [cache_it, inserted] =
          resize_cache.try_emplace({hlo, SpanToVector(target_dims)}, nullptr);
      if (!inserted) {
        return cache_it->second;
      }
      const Shape target = WithDimensions(hlo->shape(), target_dims);
      const int64_t rank = target.dimensions().size();
      bool shrink_only = true;
      for (int64_t d = 0; d < rank; ++d) {
        shrink_only &= base->shape().dimensions(d) >= target_dims[d];
      }
      if (shrink_only) {
        cache_it->second = CreatePrefixSlice(comp, base, target);
      } else {
        cache_it->second = CreateRightPad(comp, base, target);
      }
      hlo->SetupDerivedInstruction(cache_it->second);
      return cache_it->second;
    }

    HloComputation* comp;
    const Plan& plan;
    absl::flat_hash_map<const HloInstruction*, HloInstruction*> aligned;
    absl::flat_hash_map<const HloInstruction*, HloInstruction*> unaligned_cache;
    absl::flat_hash_map<std::pair<const HloInstruction*, std::vector<int64_t>>,
                        HloInstruction*>
        resize_cache;
  };

  bool IsSplatConstant(const HloInstruction* hlo) {
    auto [it, inserted] = splat_cache_.try_emplace(hlo, false);
    if (inserted) {
      it->second = hlo->literal().IsAllFirst();
    }
    return it->second;
  }

  // Returns whether changing dimension `dim` between `size_a` and `size_b`
  // crosses a target `S_lo <-> S_lo + 1` shard-size boundary.
  bool CrossesTarget(const HloSharding& sharding, int64_t dim, int64_t size_a,
                     int64_t size_b, const ShardTargetSet& targets) {
    const AxisId axis = axes_.GetAxis(sharding, dim);
    if (axis == kInvalidAxisId) {
      return false;
    }
    const int64_t num_shards = axes_.NumShards(axis);
    const int64_t shard_a = CeilOfRatio(size_a, num_shards);
    const int64_t shard_b = CeilOfRatio(size_b, num_shards);
    return std::abs(shard_a - shard_b) == 1 &&
           targets.Contains(axis, std::min(shard_a, shard_b));
  }

  int64_t CountCrossings(const HloSharding& sharding,
                         absl::Span<const int64_t> from_dims,
                         absl::Span<const int64_t> to_dims,
                         const ShardTargetSet& targets) {
    int64_t count = 0;
    for (int64_t d = 0; d < static_cast<int64_t>(to_dims.size()); ++d) {
      count += CrossesTarget(sharding, d, from_dims[d], to_dims[d], targets);
    }
    return count;
  }

  const std::vector<HloInstruction*>& GetPostOrder(HloComputation* comp) {
    auto [it, inserted] = post_orders_.try_emplace(comp);
    if (inserted) {
      it->second = std::make_unique<std::vector<HloInstruction*>>(
          comp->MakeInstructionPostOrder());
    }
    return *it->second;
  }

  static const AlignedTupleElements* FindAlignedWhile(
      const Plan& plan, const HloInstruction* while_op) {
    if (while_op == nullptr) {
      return nullptr;
    }
    auto it = plan.aligned_whiles.find(while_op);
    return it != plan.aligned_whiles.end() ? &it->second : nullptr;
  }

  // Merges a converged `while`-body scratch plan into `dst`, keeping boundary
  // deduplication sets computation-local.
  static void MergePlanState(PlanState sub, PlanState& dst) {
    dst.plan.entries.reserve(dst.plan.entries.size() + sub.plan.entries.size());
    dst.plan.entries.merge(sub.plan.entries);
    dst.plan.aligned_whiles.reserve(dst.plan.aligned_whiles.size() +
                                    sub.plan.aligned_whiles.size());
    dst.plan.aligned_whiles.merge(sub.plan.aligned_whiles);
    dst.plan.net_saved_weight += sub.plan.net_saved_weight;
  }

  static HloInstruction* RebuildWhileTuple(
      HloComputation* comp, HloInstruction* old_tuple,
      const AlignedTupleElements& aligned_elems, RewriteState& state) {
    std::vector<HloInstruction*> operands;
    operands.reserve(old_tuple->operand_count());
    for (int64_t i = 0; i < old_tuple->operand_count(); ++i) {
      if (auto it = aligned_elems.find(i); it != aligned_elems.end()) {
        operands.push_back(state.GetWithShape(old_tuple->mutable_operand(i),
                                              it->second.dimensions()));
      } else {
        operands.push_back(state.GetUnaligned(old_tuple->mutable_operand(i)));
      }
    }
    return AddDerived(comp, old_tuple, HloInstruction::CreateTuple(operands));
  }

  // Returns whether `while_op` is a single-caller tuple-state loop whose init,
  // body root, and parameter/result projections can be aligned in place.
  bool IsAlignableWhile(const HloInstruction* while_op, int64_t depth) const {
    if (depth >= kMaxWhileDepth || while_op->opcode() != HloOpcode::kWhile ||
        !while_op->shape().IsTuple() || while_op->IsRoot() ||
        while_op->HasControlDependencies() || !while_op->has_sharding() ||
        !while_op->sharding().IsTuple() ||
        !AllUsersAreAlignableGtes(while_op)) {
      return false;
    }
    const HloComputation* cond = while_op->while_condition();
    const HloComputation* body = while_op->while_body();
    if (cond == body ||
        !HloInstruction::IsThreadIncluded(cond->execution_thread(),
                                          execution_threads_) ||
        !HloInstruction::IsThreadIncluded(body->execution_thread(),
                                          execution_threads_) ||
        cond->caller_instruction_count() != 1 ||
        body->caller_instruction_count() != 1) {
      return false;
    }
    const HloInstruction* init = while_op->operand(0);
    const HloInstruction* body_root = body->root_instruction();
    const HloInstruction* cond_param = cond->parameter_instruction(0);
    const HloInstruction* body_param = body->parameter_instruction(0);
    return init->opcode() == HloOpcode::kTuple && init->user_count() == 1 &&
           !init->IsRoot() && !init->HasControlDependencies() &&
           init->has_sharding() && body_root->opcode() == HloOpcode::kTuple &&
           body_root->user_count() == 0 &&
           !body_root->HasControlDependencies() && body_root->has_sharding() &&
           !cond_param->HasControlDependencies() &&
           !body_param->HasControlDependencies() &&
           AllUsersAreAlignableGtes(cond_param) &&
           AllUsersAreAlignableGtes(body_param);
  }

  void RecordTransition(const HloSharding& sharding, int64_t dim,
                        int64_t orig_in, int64_t orig_out, int64_t current_in,
                        int64_t current_out, int64_t weight, Plan& plan) {
    const bool was =
        CrossesTarget(sharding, dim, orig_in, orig_out, plan.targets);
    const bool now =
        CrossesTarget(sharding, dim, current_in, current_out, plan.targets);
    plan.net_saved_weight +=
        weight * (static_cast<int64_t>(was) - static_cast<int64_t>(now));
  }

  void RecordDimTransitions(const HloSharding& sharding,
                            absl::Span<const int64_t> orig_in,
                            absl::Span<const int64_t> orig_out,
                            absl::Span<const int64_t> current_in,
                            absl::Span<const int64_t> current_out,
                            int64_t weight, Plan& plan) {
    for (int64_t d = 0; d < static_cast<int64_t>(orig_out.size()); ++d) {
      RecordTransition(sharding, d, orig_in[d], orig_out[d], current_in[d],
                       current_out[d], weight, plan);
    }
  }

  void RecordCandidate(const HloSharding& sharding, int64_t dim, int64_t in_dim,
                       int64_t out_dim, int64_t shift, int64_t weight,
                       absl::flat_hash_map<ShardTarget, int64_t>& candidates) {
    const AxisId axis = axes_.GetAxis(sharding, dim);
    if (axis == kInvalidAxisId) {
      return;
    }
    const int64_t num_shards = axes_.NumShards(axis);
    const int64_t in_shard = CeilOfRatio(in_dim, num_shards);
    const int64_t out_shard = CeilOfRatio(out_dim, num_shards);
    const int64_t low_shard = std::min(in_shard, out_shard);
    if (std::max(in_shard, out_shard) != low_shard + 1 ||
        low_shard < kMinAlignedShardSize || shift > MaxHaloShift(num_shards) ||
        low_shard > (std::numeric_limits<int64_t>::max() - 1) / num_shards) {
      return;
    }
    candidates[{axis, low_shard}] += weight;
  }

  // Records the one-time cost of unaligning `hlo` back to its original shape
  // when consumed by an unaligned instruction or computation root.
  void RecordUnalign(const HloInstruction* hlo, PlanState& state) {
    const Entry* entry = state.plan.FindArray(hlo);
    if (entry != nullptr && state.counted_unalign.insert(hlo).second) {
      state.plan.net_saved_weight -=
          state.weight *
          CountCrossings(hlo->sharding(), hlo->shape().dimensions(),
                         entry->shape.dimensions(), state.plan.targets);
    }
  }

  // Records the one-time cost of resizing `hlo` from its current planned shape
  // to `target_dims` (mirroring `RewriteState::GetWithShape`, including
  // delegating original-shape resizes to `RecordUnalign`).
  void RecordAlign(const HloInstruction* hlo,
                   absl::Span<const int64_t> target_dims, PlanState& state) {
    if (target_dims == hlo->shape().dimensions()) {
      RecordUnalign(hlo, state);
      return;
    }
    const absl::Span<const int64_t> current = state.plan.CurrentDims(hlo);
    if (current != target_dims &&
        state.counted_align.insert({hlo, SpanToVector(target_dims)}).second) {
      state.plan.net_saved_weight -=
          state.weight * CountCrossings(hlo->sharding(), current, target_dims,
                                        state.plan.targets);
    }
  }

  void RecordUnalignedOperands(const HloInstruction* hlo, PlanState& state) {
    for (const HloInstruction* operand : hlo->operands()) {
      RecordUnalign(operand, state);
    }
  }

  void RecordTupleOperandAlignments(const HloInstruction* tuple,
                                    const AlignedTupleElements& aligned,
                                    PlanState& state) {
    for (int64_t i = 0; i < tuple->operand_count(); ++i) {
      if (auto it = aligned.find(i); it != aligned.end()) {
        RecordAlign(tuple->operand(i), it->second.dimensions(), state);
      } else {
        RecordUnalign(tuple->operand(i), state);
      }
    }
  }

  // Returns `shape` with every near-boundary dimension matching `targets`
  // aligned up to `S * P + 1`, or `shape` unchanged if no dimension qualifies
  // or the resulting shape fails layout validation.
  Shape AlignedShape(const Shape& shape, const HloSharding& sharding,
                     const ShardTargetSet& targets) {
    Shape out = shape;
    if (!IsStaticArray(shape)) {
      return out;
    }
    for (int64_t d = 0; d < shape.dimensions().size(); ++d) {
      const AxisId axis = axes_.GetAxis(sharding, d);
      if (axis == kInvalidAxisId) {
        continue;
      }
      const int64_t num_shards = axes_.NumShards(axis);
      const int64_t dim_size = shape.dimensions(d);
      const int64_t shard_size = CeilOfRatio(dim_size, num_shards);
      if (targets.Contains(axis, shard_size) &&
          dim_size > shard_size * num_shards - MaxHaloShift(num_shards)) {
        out.set_dimensions(d, shard_size * num_shards + 1);
      }
    }
    if (out.dimensions() != shape.dimensions() &&
        !ShapeUtil::ValidateShapeWithOptionalLayout(out).ok()) {
      return shape;
    }
    return out;
  }

  void ScanComputation(HloComputation* comp, int64_t weight, int64_t depth,
                       absl::flat_hash_map<ShardTarget, int64_t>& candidates) {
    for (HloInstruction* hlo : GetPostOrder(comp)) {
      if (IsAlignableWhile(hlo, depth)) {
        ScanComputation(hlo->while_condition(), weight * kWhileCondWeightFactor,
                        depth + 1, candidates);
        ScanComputation(hlo->while_body(), weight * kWhileBodyWeightFactor,
                        depth + 1, candidates);
        continue;
      }
      if (!hlo->has_sharding()) {
        continue;
      }
      if (hlo->opcode() == HloOpcode::kSlice && HasMatchingStaticInput(hlo)) {
        if (AllUsersAreLocallyAlignedSliceUpdates(hlo)) {
          continue;
        }
        const Shape& in_shape = hlo->operand(0)->shape();
        for (int64_t d = 0; d < hlo->shape().dimensions().size(); ++d) {
          if (hlo->slice_strides(d) == 1) {
            const int64_t shift =
                std::max(hlo->slice_starts(d),
                         in_shape.dimensions(d) - hlo->slice_limits(d));
            RecordCandidate(hlo->sharding(), d, in_shape.dimensions(d),
                            hlo->shape().dimensions(d), shift, weight,
                            candidates);
          }
        }
      } else if (hlo->opcode() == HloOpcode::kPad &&
                 HasMatchingStaticInput(hlo)) {
        const Shape& in_shape = hlo->operand(0)->shape();
        for (int64_t d = 0; d < hlo->shape().dimensions().size(); ++d) {
          const auto& padding_dim = hlo->padding_config().dimensions(d);
          constexpr int64_t kMin = std::numeric_limits<int64_t>::min();
          if (padding_dim.interior_padding() == 0 &&
              padding_dim.edge_padding_low() != kMin &&
              padding_dim.edge_padding_high() != kMin) {
            const int64_t shift =
                std::max(std::abs(padding_dim.edge_padding_low()),
                         std::abs(padding_dim.edge_padding_high()));
            RecordCandidate(hlo->sharding(), d, in_shape.dimensions(d),
                            hlo->shape().dimensions(d), shift, weight,
                            candidates);
          }
        }
      } else if (hlo->opcode() == HloOpcode::kDynamicUpdateSlice &&
                 HasMatchingStaticInput(hlo)) {
        const HloInstruction* base = hlo->operand(0);
        const int64_t rank = base->shape().dimensions().size();
        if (!HasScalarStartIndices(hlo, rank)) {
          continue;
        }
        const HloInstruction* update = hlo->operand(1);
        if (!HasMatchingShardedStaticArray(update, hlo) ||
            IsLocallyAlignedSliceUpdate(hlo, update)) {
          continue;
        }
        for (int64_t d = 0; d < rank; ++d) {
          const int64_t orig_base = base->shape().dimensions(d);
          const int64_t orig_update = update->shape().dimensions(d);
          const int64_t slack = orig_base - orig_update;
          const std::optional<int64_t> start =
              TryGetInBoundsStartIndex(hlo->operand(2 + d), slack);
          if (!start) {
            continue;
          }
          const int64_t shift = std::max(*start, slack - *start);
          RecordCandidate(hlo->sharding(), d, orig_update, orig_base, shift,
                          weight, candidates);
        }
      } else if (hlo->opcode() == HloOpcode::kCustomCall) {
        std::optional<ParsedHaloCall> parsed = ParseAlignableHaloCall(hlo);
        if (!parsed) {
          continue;
        }
        const ParsedHaloCall& call =
            parsed_calls_.emplace(hlo, *std::move(parsed)).first->second;
        if (const auto* wrap = std::get_if<SpmdWrapConfig>(&call);
            wrap != nullptr && !wrap->bufferize.has_value()) {
          RecordCandidate(hlo->sharding(), wrap->dimension,
                          hlo->operand(0)->shape().dimensions(wrap->dimension),
                          hlo->shape().dimensions(wrap->dimension),
                          std::max(wrap->left_amount, wrap->right_amount),
                          weight, candidates);
        } else if (const auto* multi_slice =
                       std::get_if<SpmdMultiSliceConfig>(&call)) {
          const int64_t slice_dim = multi_slice->dimension;
          const int64_t in_dim = hlo->operand(0)->shape().dimensions(slice_dim);
          const int64_t out_dim =
              hlo->shape().tuple_shapes(0).dimensions(slice_dim);
          const int64_t start = multi_slice->start_indices[slice_dim];
          // Slice `i = 0` drops the most elements on the right.
          RecordCandidate(
              hlo->operand(0)->sharding(), slice_dim, in_dim, out_dim,
              std::max(start + multi_slice->amount, in_dim - (start + out_dim)),
              weight, candidates);
        }
      }
    }
  }

  bool TryPlanBroadcast(const HloInstruction* hlo, const Shape& target,
                        PlanState& state) {
    const HloInstruction* input = hlo->operand(0);
    if (!IsStaticArray(input->shape()) || !input->has_sharding()) {
      return false;
    }
    std::vector<int64_t> input_dims = SpanToVector(input->shape().dimensions());
    for (int64_t k = 0; k < static_cast<int64_t>(hlo->dimensions().size());
         ++k) {
      const int64_t out_dim = hlo->dimensions(k);
      if (target.dimensions(out_dim) <= hlo->shape().dimensions(out_dim)) {
        continue;
      }
      if (!IsSupportedLeafSharding(input->sharding()) ||
          (input->sharding().IsTiled() &&
           k >= input->sharding().TiledDataRank()) ||
          (ShardCountAtDim(input->sharding(), k) != 1 &&
           AlignedShape(input->shape(), input->sharding(), state.plan.targets)
                   .dimensions(k) != target.dimensions(out_dim))) {
        return false;
      }
      input_dims[k] = target.dimensions(out_dim);
    }
    if (!CanResizeTo(input->shape(), input_dims)) {
      return false;
    }
    RecordAlign(input, input_dims, state);
    return state.plan.Set(hlo, Entry::kArray, target, std::move(input_dims));
  }

  bool TryPlanElementwise(const HloInstruction* hlo, const Shape& target,
                          PlanState& state) {
    for (const HloInstruction* operand : hlo->operands()) {
      if (ShapeUtil::IsScalar(operand->shape())) {
        if (!operand->has_sharding() || !IsStaticArray(operand->shape())) {
          return false;
        }
        continue;
      }
      // `BuildPlan` only validates `hlo`'s own shape; re-check operand
      // sharding/dimensions and layout validity (needed when operand element
      // types differ from `target`, e.g. `convert` or `compare`).
      if (!HasMatchingShardedStaticArray(operand, hlo) ||
          operand->shape().dimensions() != hlo->shape().dimensions() ||
          !CanResizeTo(operand->shape(), target.dimensions())) {
        return false;
      }
    }
    for (const HloInstruction* operand : hlo->operands()) {
      if (!ShapeUtil::IsScalar(operand->shape())) {
        RecordAlign(operand, target.dimensions(), state);
      }
    }
    return state.plan.Set(hlo, Entry::kArray, target);
  }

  // Returns true when leaving `slice` unaligned keeps all of its DUS users on
  // `SpmdPartitioner`'s communication-free local slice-update path.
  bool PreservesLocalSliceUpdate(const HloInstruction* slice,
                                 const ShardTargetSet& targets) {
    return AllUsersAreLocallyAlignedSliceUpdates(slice) &&
           absl::c_all_of(slice->users(), [&](const HloInstruction* user) {
             return AlignedShape(user->shape(), user->sharding(), targets)
                        .dimensions() == user->shape().dimensions();
           });
  }

  bool TryPlanSlice(const HloInstruction* hlo, const Shape& target,
                    bool wants_align, PlanState& state) {
    if (!HasMatchingStaticInput(hlo)) {
      return false;
    }
    const HloInstruction* input = hlo->operand(0);
    const absl::Span<const int64_t> in_current = state.plan.CurrentDims(input);
    if (in_current == input->shape().dimensions() &&
        PreservesLocalSliceUpdate(hlo, state.plan.targets)) {
      return false;
    }
    bool needs_pad = false;
    bool can_pad_input = true;
    bool all_unit_stride = true;
    std::vector<int64_t> padded_input_dims = SpanToVector(in_current);
    for (int64_t d = 0; d < hlo->shape().dimensions().size(); ++d) {
      all_unit_stride &= hlo->slice_strides(d) == 1;
      if (target.dimensions(d) <= hlo->shape().dimensions(d)) {
        continue;
      }
      if (hlo->slice_strides(d) != 1 ||
          hlo->slice_starts(d) >
              std::numeric_limits<int64_t>::max() - target.dimensions(d)) {
        return false;
      }
      const int64_t required_input =
          hlo->slice_starts(d) + target.dimensions(d);
      if (required_input > in_current[d]) {
        needs_pad = true;
        padded_input_dims[d] = required_input;
        const int64_t num_shards = ShardCountAtDim(hlo->sharding(), d);
        if (num_shards > 1 && CeilOfRatio(required_input, num_shards) !=
                                  CeilOfRatio(in_current[d], num_shards)) {
          can_pad_input = false;
        }
      }
    }
    if (needs_pad && can_pad_input &&
        !CanResizeTo(input->shape(), padded_input_dims)) {
      can_pad_input = false;
    }
    if (needs_pad && !can_pad_input && !all_unit_stride) {
      return false;
    }
    RecordDimTransitions(hlo->sharding(), input->shape().dimensions(),
                         hlo->shape().dimensions(), in_current,
                         target.dimensions(), state.weight, state.plan);
    if (needs_pad && can_pad_input) {
      return state.plan.Set(
          hlo, wants_align ? Entry::kArray : Entry::kSameShape, target,
          std::move(padded_input_dims), /*slice_needs_pad=*/false);
    }
    return state.plan.Set(hlo, wants_align ? Entry::kArray : Entry::kSameShape,
                          target, {}, needs_pad);
  }

  bool TryPlanPad(const HloInstruction* hlo, const Shape& target,
                  bool wants_align, PlanState& state) {
    if (!HasMatchingStaticInput(hlo) ||
        hlo->operand(0)->shape().element_type() != target.element_type() ||
        hlo->operand(1)->shape().element_type() != target.element_type()) {
      return false;
    }
    const HloInstruction* input = hlo->operand(0);
    const absl::Span<const int64_t> in_current = state.plan.CurrentDims(input);
    bool needs_mask = false;
    for (int64_t d = 0; d < hlo->shape().dimensions().size(); ++d) {
      if ((in_current[d] > input->shape().dimensions(d) ||
           target.dimensions(d) > hlo->shape().dimensions(d)) &&
          hlo->padding_config().dimensions(d).interior_padding() != 0) {
        return false;
      }
      // Positive high edge padding exposes any trailing alignment garbage in
      // `input`; `RewritePad` masks those slots with the pad value.
      needs_mask |= in_current[d] > input->shape().dimensions(d) &&
                    hlo->padding_config().dimensions(d).edge_padding_high() > 0;
    }
    if (needs_mask &&
        !CanBuildValidMask(WithDimensions(input->shape(), in_current))) {
      return false;
    }
    RecordDimTransitions(hlo->sharding(), input->shape().dimensions(),
                         hlo->shape().dimensions(), in_current,
                         target.dimensions(), state.weight, state.plan);
    return state.plan.Set(hlo, wants_align ? Entry::kArray : Entry::kSameShape,
                          target);
  }

  bool TryPlanWrapOrRotate(const HloInstruction* hlo,
                           const SpmdWrapConfig& spec, const Shape& target,
                           bool wants_align, PlanState& state) {
    const bool is_multi_rotate = spec.bufferize.has_value();
    const HloInstruction* input = hlo->operand(0);
    const absl::Span<const int64_t> in_current = state.plan.CurrentDims(input);
    if (is_multi_rotate &&
        (hlo->IsRoot() ||
         !AllUsersAreAlignableGtesWithSharding(hlo, input->sharding()) ||
         in_current == input->shape().dimensions())) {
      return false;
    }
    const int64_t halo_dim = spec.dimension;
    const int64_t num_shards = ShardCountAtDim(input->sharding(), halo_dim);
    if (num_shards <= 1) {
      return false;
    }
    const int64_t orig_in = input->shape().dimensions(halo_dim);
    const bool input_aligned = in_current[halo_dim] > orig_in;
    if (input_aligned) {
      const int64_t in_shard = CeilOfRatio(in_current[halo_dim], num_shards);
      if (!FitsPaddedHalo(orig_in, in_shard, num_shards, spec.left_amount,
                          spec.right_amount)) {
        return false;
      }
      if (!is_multi_rotate) {
        const int64_t out_shard =
            CeilOfRatio(target.dimensions(halo_dim), num_shards);
        if (in_shard != out_shard ||
            CeilOfRatio(hlo->shape().dimensions(halo_dim), out_shard) >
                CeilOfRatio(orig_in, in_shard)) {
          return false;
        }
      }
    } else if (!is_multi_rotate && target.dimensions(halo_dim) >
                                       hlo->shape().dimensions(halo_dim)) {
      return false;
    }
    if (is_multi_rotate) {
      return state.plan.Set(
          hlo, Entry::kTuple,
          WithDimensions(hlo->shape().tuple_shapes(0), in_current));
    }
    std::vector<int64_t> input_dims = SpanToVector(target.dimensions());
    input_dims[halo_dim] = in_current[halo_dim];
    if (!CanResizeTo(input->shape(), input_dims)) {
      return false;
    }
    RecordAlign(input, input_dims, state);
    if (input_aligned &&
        CrossesTarget(hlo->sharding(), halo_dim, orig_in,
                      hlo->shape().dimensions(halo_dim), state.plan.targets)) {
      state.plan.net_saved_weight += state.weight;
    }
    return state.plan.Set(hlo, wants_align ? Entry::kArray : Entry::kSameShape,
                          target, std::move(input_dims));
  }

  bool TryPlanMultiSlice(const HloInstruction* hlo,
                         const SpmdMultiSliceConfig& multi_slice,
                         PlanState& state) {
    const HloInstruction* input = hlo->operand(0);
    if (hlo->IsRoot() ||
        !AllUsersAreAlignableGtesWithSharding(hlo, input->sharding())) {
      return false;
    }
    const Shape& out_orig = hlo->shape().tuple_shapes(0);
    const Shape out_target =
        AlignedShape(out_orig, input->sharding(), state.plan.targets);
    if (out_target.dimensions() == out_orig.dimensions()) {
      return false;
    }
    const absl::Span<const int64_t> in_current = state.plan.CurrentDims(input);
    const int64_t slice_dim = multi_slice.dimension;
    const int64_t num_shards = ShardCountAtDim(input->sharding(), slice_dim);
    const int64_t out_shard =
        CeilOfRatio(out_target.dimensions(slice_dim), num_shards);
    const int64_t start = multi_slice.start_indices[slice_dim];
    const int64_t max_i64 = std::numeric_limits<int64_t>::max();
    // Keep `from_right = start + amount <= out_shard` after alignment so
    // `HandleCustomCallSPMDInternal_MultiSlice` stays within adjacent shards.
    if (num_shards <= 1 ||
        CeilOfRatio(in_current[slice_dim], num_shards) != out_shard ||
        start > out_shard || multi_slice.amount > out_shard - start ||
        start > max_i64 - out_target.dimensions(slice_dim)) {
      return false;
    }
    const int64_t new_limit = start + out_target.dimensions(slice_dim);
    if (new_limit > max_i64 - multi_slice.amount) {
      return false;
    }
    const int64_t needed_in =
        std::max(in_current[slice_dim], new_limit + multi_slice.amount);
    if (CeilOfRatio(needed_in, num_shards) != out_shard ||
        new_limit < (CeilOfRatio(needed_in, out_shard) - 1) * out_shard) {
      return false;
    }
    std::vector<int64_t> input_dims = SpanToVector(out_target.dimensions());
    input_dims[slice_dim] = needed_in;
    if (!CanResizeTo(input->shape(), input_dims)) {
      return false;
    }
    RecordAlign(input, input_dims, state);
    if (CrossesTarget(input->sharding(), slice_dim,
                      input->shape().dimensions(slice_dim),
                      out_orig.dimensions(slice_dim), state.plan.targets)) {
      state.plan.net_saved_weight += state.weight;
    }
    return state.plan.Set(hlo, Entry::kTuple, out_target,
                          std::move(input_dims));
  }

  // Propagates aligned widths across non-concat dimensions and, along
  // `concat_dim`, carries trailing padding on the final operand when the
  // concatenated shard width stays aligned (trimming any excess via prefix
  // slice in `RewriteConcatenate`).
  bool TryPlanConcatenate(const HloInstruction* hlo, const Shape& target,
                          bool wants_align, PlanState& state) {
    const int64_t concat_dim = hlo->concatenate_dimension();
    const int64_t num_operands = hlo->operand_count();
    DCHECK_GE(num_operands, 1);
    const HloInstruction* last = hlo->operand(num_operands - 1);
    for (int64_t i = 0; i < num_operands; ++i) {
      const HloInstruction* operand = hlo->operand(i);
      if (!HasMatchingShardedStaticArray(operand, hlo)) {
        return false;
      }
      if (i + 1 < num_operands && state.plan.CurrentDims(operand)[concat_dim] !=
                                      operand->shape().dimensions(concat_dim)) {
        return false;
      }
    }
    const int64_t last_orig_dim = last->shape().dimensions(concat_dim);
    const int64_t last_cur_dim = state.plan.CurrentDims(last)[concat_dim];
    const int64_t orig_out_dim = hlo->shape().dimensions(concat_dim);
    const int64_t target_out_dim = target.dimensions(concat_dim);
    const bool concat_dim_changed =
        target_out_dim > orig_out_dim || last_cur_dim != last_orig_dim;
    if (concat_dim_changed) {
      const int64_t prefix_dim = orig_out_dim - last_orig_dim;
      if (!IsSupportedLeafSharding(hlo->sharding()) ||
          prefix_dim > std::numeric_limits<int64_t>::max() - last_cur_dim) {
        return false;
      }
      const int64_t num_shards = ShardCountAtDim(hlo->sharding(), concat_dim);
      if (num_shards <= 1) {
        return false;
      }
      const int64_t total_dim = prefix_dim + last_cur_dim;
      const int64_t target_shard = CeilOfRatio(target_out_dim, num_shards);
      if (total_dim < target_out_dim ||
          CeilOfRatio(total_dim, num_shards) != target_shard ||
          CeilOfRatio(last_cur_dim, num_shards) != target_shard) {
        return false;
      }
      if (total_dim > target_out_dim) {
        std::vector<int64_t> concat_dims = SpanToVector(target.dimensions());
        concat_dims[concat_dim] = total_dim;
        if (!CanResizeTo(target, concat_dims)) {
          return false;
        }
      }
    }
    for (int64_t i = 0; i < num_operands; ++i) {
      const HloInstruction* operand = hlo->operand(i);
      std::vector<int64_t> operand_target = SpanToVector(target.dimensions());
      operand_target[concat_dim] =
          i + 1 == num_operands ? last_cur_dim
                                : operand->shape().dimensions(concat_dim);
      if (!CanResizeTo(operand->shape(), operand_target)) {
        return false;
      }
    }
    for (int64_t i = 0; i < num_operands; ++i) {
      const HloInstruction* operand = hlo->operand(i);
      std::vector<int64_t> operand_target = SpanToVector(target.dimensions());
      operand_target[concat_dim] =
          i + 1 == num_operands ? last_cur_dim
                                : operand->shape().dimensions(concat_dim);
      RecordAlign(operand, operand_target, state);
    }
    if (concat_dim_changed) {
      RecordTransition(hlo->sharding(), concat_dim, last_orig_dim, orig_out_dim,
                       last_cur_dim, target_out_dim, state.weight, state.plan);
    }
    return state.plan.Set(hlo, wants_align ? Entry::kArray : Entry::kSameShape,
                          target);
  }

  // Shape and masking plan for rewriting a `dynamic-update-slice` in place.
  struct DusPlan {
    // Target dimensions for the update operand: matches the target output on
    // full-width dimensions, keeps the current aligned update width on widened
    // narrow dimensions that fit in `dus_dims`, and falls back to the original
    // update width otherwise.
    std::vector<int64_t> update_dims;
    // Dimensions at which the `dynamic-update-slice` executes. Equals the
    // target shape unless a widened narrow update overflows it within the same
    // shard width, where `dus_dims[d] = start + update_dims[d]` and
    // `needs_base_pad` is true.
    std::vector<int64_t> dus_dims;
    // Per-dimension in-bounds constant start index for each narrow dimension
    // that remains widened in `update_dims`; `std::nullopt` otherwise.
    std::vector<std::optional<int64_t>> widened_starts;
    // True when `dus_dims` exceeds the target shape along at least one
    // dimension, requiring a temporary right-pad of `base` before the DUS and
    // a prefix-slice back to the target shape afterward.
    bool needs_base_pad = false;
    // True when any widened narrow dimension has trailing padding inside the
    // original base extent (`start + orig_update < orig_base`), requiring a
    // post-DUS `select` to restore overwritten `base` elements.
    bool needs_post_mask = false;
  };

  // Computes update and destination dimensions for rewriting a
  // `dynamic-update-slice` in place, temporarily right-padding `base` within
  // the same shard width if a widened update would otherwise overflow `target`.
  static DusPlan PlanDynamicUpdateSlice(const HloInstruction* hlo,
                                        const Shape& target,
                                        absl::Span<const int64_t> update_cur) {
    const HloInstruction* base = hlo->operand(0);
    const HloInstruction* update = hlo->operand(1);
    const int64_t rank = target.dimensions().size();
    DusPlan plan;
    plan.update_dims = MakeAlignedUpdateShape(update->shape().dimensions(),
                                              base->shape().dimensions(),
                                              update_cur, target.dimensions());
    plan.dus_dims = SpanToVector(target.dimensions());
    plan.widened_starts.resize(rank);
    std::vector<int64_t> padded_dims;
    for (int64_t d = 0; d < rank; ++d) {
      const int64_t orig_base = base->shape().dimensions(d);
      const int64_t orig_update = update->shape().dimensions(d);
      const int64_t target_dim = target.dimensions(d);
      if (orig_update >= orig_base || update_cur[d] <= orig_update) {
        continue;
      }
      const std::optional<int64_t> start = TryGetInBoundsStartIndex(
          hlo->operand(2 + d), orig_base - orig_update);
      DCHECK(start.has_value());
      if (update_cur[d] <= target_dim && *start <= target_dim - update_cur[d]) {
        plan.widened_starts[d] = *start;
        continue;
      }
      const int64_t num_shards = ShardCountAtDim(hlo->sharding(), d);
      if (*start <= std::numeric_limits<int64_t>::max() - update_cur[d] &&
          (num_shards <= 1 || CeilOfRatio(*start + update_cur[d], num_shards) ==
                                  CeilOfRatio(target_dim, num_shards))) {
        plan.dus_dims[d] = *start + update_cur[d];
        plan.widened_starts[d] = *start;
        plan.needs_base_pad = true;
        padded_dims.push_back(d);
      } else {
        plan.update_dims[d] = orig_update;
      }
    }
    if (plan.needs_base_pad && !CanResizeTo(target, plan.dus_dims)) {
      plan.needs_base_pad = false;
      plan.dus_dims = SpanToVector(target.dimensions());
      for (int64_t d : padded_dims) {
        plan.update_dims[d] = update->shape().dimensions(d);
        plan.widened_starts[d].reset();
      }
    }
    for (int64_t d = 0; d < rank; ++d) {
      if (plan.widened_starts[d].has_value() &&
          *plan.widened_starts[d] + update->shape().dimensions(d) <
              base->shape().dimensions(d)) {
        plan.needs_post_mask = true;
        break;
      }
    }
    return plan;
  }

  // Returns whether `update` reaches a `slice` or `_SPMDInternalOp_MultiSlice`
  // leaf through elementwise ops and copies whose sharded start indices and
  // post-alignment source shard widths match `dus` at `target`.
  bool HasAlignedSliceUpdateLeaf(const HloInstruction* dus,
                                 const HloInstruction* update,
                                 const Shape& target, const Plan& plan) const {
    const int64_t rank = target.dimensions().size();
    std::vector<int64_t> dus_starts(rank, 0);
    for (int64_t d = 0; d < rank; ++d) {
      if (ShardCountAtDim(dus->sharding(), d) <= 1) {
        continue;
      }
      const int64_t slack =
          dus->shape().dimensions(d) - update->shape().dimensions(d);
      if (slack == 0) {
        dus_starts[d] = 0;
        continue;
      }
      const std::optional<int64_t> start =
          TryGetInBoundsStartIndex(dus->operand(2 + d), slack);
      if (!start) {
        return false;
      }
      dus_starts[d] = *start;
    }

    auto leaf_matches = [&](const HloInstruction* source,
                            absl::Span<const int64_t> source_dims,
                            absl::Span<const int64_t> slice_starts,
                            absl::Span<const int64_t> slice_strides) {
      if (!source->has_sharding() || source->sharding() != dus->sharding() ||
          static_cast<int64_t>(source_dims.size()) != rank) {
        return false;
      }
      for (int64_t d = 0; d < rank; ++d) {
        if (slice_strides[d] != 1) {
          return false;
        }
        const int64_t num_shards = ShardCountAtDim(dus->sharding(), d);
        if (num_shards <= 1) {
          continue;
        }
        if (source_dims[d] <= 0 || target.dimensions(d) <= 0 ||
            slice_starts[d] != dus_starts[d] ||
            CeilOfRatio(source_dims[d], num_shards) !=
                CeilOfRatio(target.dimensions(d), num_shards)) {
          return false;
        }
      }
      return true;
    };

    std::vector<const HloInstruction*> stack = {update};
    absl::flat_hash_set<const HloInstruction*> visited;
    while (!stack.empty()) {
      const HloInstruction* node = stack.back();
      stack.pop_back();
      if (!visited.insert(node).second) {
        continue;
      }
      if (node->opcode() == HloOpcode::kSlice) {
        const Entry* slice_entry = plan.Find(node);
        if (slice_entry != nullptr && slice_entry->slice_needs_pad) {
          continue;
        }
        const HloInstruction* source = node->operand(0);
        const absl::Span<const int64_t> source_dims =
            slice_entry == nullptr ? source->shape().dimensions()
            : !slice_entry->input_dims.empty()
                ? absl::MakeConstSpan(slice_entry->input_dims)
                : plan.CurrentDims(source);
        if (leaf_matches(source, source_dims, node->slice_starts(),
                         node->slice_strides())) {
          return true;
        }
        continue;
      }
      if (node->opcode() == HloOpcode::kGetTupleElement) {
        const HloInstruction* tuple = node->operand(0);
        auto it = parsed_calls_.find(tuple);
        if (it == parsed_calls_.end()) {
          continue;
        }
        const auto* multi_slice =
            std::get_if<SpmdMultiSliceConfig>(&it->second);
        if (multi_slice == nullptr) {
          continue;
        }
        const HloInstruction* source = tuple->operand(0);
        const Entry* multi_slice_entry = plan.Find(tuple);
        const absl::Span<const int64_t> source_dims =
            (multi_slice_entry != nullptr &&
             !multi_slice_entry->input_dims.empty())
                ? absl::MakeConstSpan(multi_slice_entry->input_dims)
                : source->shape().dimensions();
        std::vector<int64_t> starts = multi_slice->start_indices;
        starts[multi_slice->dimension] += node->tuple_index();
        if (leaf_matches(source, source_dims, starts, multi_slice->strides)) {
          return true;
        }
        continue;
      }
      if ((node->opcode() == HloOpcode::kCopy ||
           IsAlignableElementwise(node)) &&
          node->operand_count() > 0) {
        const absl::Span<const int64_t> node_dims = plan.CurrentDims(node);
        for (const HloInstruction* operand : node->operands()) {
          if (ShapeUtil::SameDimensions(operand->shape(), node->shape()) &&
              plan.CurrentDims(operand) == node_dims &&
              operand->has_sharding() &&
              operand->sharding() == dus->sharding()) {
            stack.push_back(operand);
          }
        }
      }
    }
    return false;
  }

  // Plans `dynamic-update-slice` alignment. Full-width updates and updates
  // backed by an aligned slice leaf keep the DUS in place; other updates
  // aligned along narrower dimensions require in-bounds constant start indices
  // so `RewriteDusAsPadSelect` can mask out trailing padding via a shifted
  // `pad` + `select`.
  bool TryPlanDynamicUpdateSlice(const HloInstruction* hlo, const Shape& target,
                                 bool wants_align, PlanState& state) {
    if (!HasMatchingStaticInput(hlo)) {
      return false;
    }
    const HloInstruction* base = hlo->operand(0);
    const int64_t rank = base->shape().dimensions().size();
    if (!HasScalarStartIndices(hlo, rank)) {
      return false;
    }
    const HloInstruction* update = hlo->operand(1);
    if (!IsStaticArray(update->shape()) || !update->has_sharding()) {
      return false;
    }
    const bool is_local_slice_update = IsLocallyAlignedSliceUpdate(hlo, update);
    const absl::Span<const int64_t> base_cur = state.plan.CurrentDims(base);
    const absl::Span<const int64_t> update_cur = state.plan.CurrentDims(update);
    bool any_widened_narrow = false;
    for (int64_t d = 0; d < rank; ++d) {
      const int64_t orig_base = base->shape().dimensions(d);
      const int64_t orig_update = update->shape().dimensions(d);
      const int64_t target_dim = target.dimensions(d);
      if (base_cur[d] > target_dim ||
          (orig_update == orig_base && update_cur[d] > target_dim)) {
        return false;
      }
      const bool base_aligned = target_dim > orig_base;
      const bool update_aligned = update_cur[d] > orig_update;
      if (orig_update < orig_base && (update_aligned || base_aligned)) {
        any_widened_narrow |= update_aligned;
        if (!TryGetInBoundsStartIndex(hlo->operand(2 + d),
                                      orig_base - orig_update)) {
          return false;
        }
      }
    }
    const bool same_sharding = update->sharding() == hlo->sharding();
    if (!same_sharding) {
      // Allow any supported leaf sharding when no masking is needed and every
      // aligned dimension is replicated on `update` or matches the output
      // device axis.
      if (any_widened_narrow || !wants_align ||
          !IsSupportedLeafSharding(update->sharding())) {
        return false;
      }
      for (int64_t d = 0; d < rank; ++d) {
        if (target.dimensions(d) > base->shape().dimensions(d) &&
            ShardCountAtDim(update->sharding(), d) != 1) {
          const AxisId update_axis = axes_.GetAxis(update->sharding(), d);
          const AxisId out_axis = axes_.GetAxis(hlo->sharding(), d);
          if (update_axis == kInvalidAxisId || update_axis != out_axis) {
            return false;
          }
        }
      }
    }
    std::vector<int64_t> update_target = MakeAlignedUpdateShape(
        update->shape().dimensions(), base->shape().dimensions(), update_cur,
        target.dimensions());
    const bool lower_dus_to_pad_select =
        any_widened_narrow &&
        !HasAlignedSliceUpdateLeaf(hlo, update, target, state.plan);
    if (any_widened_narrow) {
      if (lower_dus_to_pad_select) {
        if (!CanBuildValidMask(target)) {
          return false;
        }
        for (int64_t d = 0; d < rank; ++d) {
          const int64_t orig_base = base->shape().dimensions(d);
          const int64_t orig_update = update->shape().dimensions(d);
          if (orig_update < orig_base && update_cur[d] <= orig_update &&
              (ShardCountAtDim(hlo->sharding(), d) > 1 ||
               !hlo->operand(2 + d)->has_sharding() ||
               !TryGetInBoundsStartIndex(hlo->operand(2 + d),
                                         orig_base - orig_update))) {
            return false;
          }
        }
      } else {
        DusPlan dus_plan = PlanDynamicUpdateSlice(hlo, target, update_cur);
        update_target = std::move(dus_plan.update_dims);
        if (dus_plan.needs_post_mask && !CanBuildValidMask(target)) {
          return false;
        }
      }
    }
    if (absl::MakeConstSpan(update_target) != update_cur &&
        !CanResizeTo(update->shape(), update_target)) {
      return false;
    }
    RecordAlign(base, target.dimensions(), state);
    RecordAlign(update, update_target, state);
    for (int64_t d = 0; d < rank; ++d) {
      const int64_t orig_base = base->shape().dimensions(d);
      const int64_t orig_update = update->shape().dimensions(d);
      if (orig_update >= orig_base ||
          (is_local_slice_update && target.dimensions(d) == orig_base)) {
        continue;
      }
      if (same_sharding ||
          (axes_.GetAxis(update->sharding(), d) != kInvalidAxisId &&
           axes_.GetAxis(update->sharding(), d) ==
               axes_.GetAxis(hlo->sharding(), d))) {
        RecordTransition(hlo->sharding(), d, orig_update, orig_base,
                         update_target[d], target.dimensions(d), state.weight,
                         state.plan);
      }
    }
    return state.plan.Set(hlo, wants_align ? Entry::kArray : Entry::kSameShape,
                          target, {},
                          /*slice_needs_pad=*/false,
                          /*lower_dus_to_pad_select=*/lower_dus_to_pad_select);
  }

  // Plans a `reshape` that only inserts or removes unsharded size-1 dimensions,
  // mapping aligned non-unit output dimensions onto matching input axes.
  bool TryPlanReshape(const HloInstruction* hlo, const Shape& target,
                      PlanState& state) {
    const HloInstruction* input = hlo->operand(0);
    if (!IsStaticArray(input->shape()) || !input->has_sharding() ||
        !hlo->has_sharding() || !IsSupportedTiledSharding(input->sharding()) ||
        !IsSupportedTiledSharding(hlo->sharding())) {
      return false;
    }
    auto collect_non_unit_dims = [](const Shape& shape,
                                    const HloSharding& sharding,
                                    std::vector<int64_t>& dims) {
      if (sharding.TiledDataRank() != shape.dimensions().size()) {
        return false;
      }
      for (int64_t d = 0; d < shape.dimensions().size(); ++d) {
        if (shape.dimensions(d) == 1) {
          if (ShardCountAtDim(sharding, d) != 1) {
            return false;
          }
          continue;
        }
        dims.push_back(d);
      }
      return true;
    };
    std::vector<int64_t> in_non_unit;
    std::vector<int64_t> out_non_unit;
    if (!collect_non_unit_dims(input->shape(), input->sharding(),
                               in_non_unit) ||
        !collect_non_unit_dims(hlo->shape(), hlo->sharding(), out_non_unit) ||
        in_non_unit.size() != out_non_unit.size()) {
      return false;
    }
    std::vector<int64_t> input_dims = SpanToVector(input->shape().dimensions());
    for (int64_t k = 0; k < static_cast<int64_t>(out_non_unit.size()); ++k) {
      const int64_t in_d = in_non_unit[k];
      const int64_t out_d = out_non_unit[k];
      if (input->shape().dimensions(in_d) != hlo->shape().dimensions(out_d)) {
        return false;
      }
      if (target.dimensions(out_d) > hlo->shape().dimensions(out_d)) {
        const AxisId in_axis = axes_.GetAxis(input->sharding(), in_d);
        const AxisId out_axis = axes_.GetAxis(hlo->sharding(), out_d);
        if (in_axis == kInvalidAxisId || in_axis != out_axis) {
          return false;
        }
        input_dims[in_d] = target.dimensions(out_d);
      }
    }
    if (!CanResizeTo(input->shape(), input_dims)) {
      return false;
    }
    RecordAlign(input, input_dims, state);
    return state.plan.Set(hlo, Entry::kArray, target, std::move(input_dims));
  }

  // Plans a `reduce-window` whose aligned dimensions all have trivial,
  // non-reversed 1x1 windows.
  bool TryPlanReduceWindow(const HloInstruction* hlo, const Shape& target,
                           PlanState& state) {
    if (hlo->HasSideEffect() || hlo->operand_count() != 2 ||
        !HasMatchingStaticInput(hlo) ||
        !ShapeUtil::IsScalar(hlo->operand(1)->shape())) {
      return false;
    }
    const HloInstruction* input = hlo->operand(0);
    const Window& window = hlo->window();
    if (input->shape().dimensions().size() != target.dimensions().size() ||
        window.dimensions_size() != target.dimensions().size()) {
      return false;
    }
    std::vector<int64_t> input_dims = SpanToVector(input->shape().dimensions());
    for (int64_t d = 0; d < target.dimensions().size(); ++d) {
      if (target.dimensions(d) <= hlo->shape().dimensions(d)) {
        continue;
      }
      const WindowDimension& window_dim = window.dimensions(d);
      if (input->shape().dimensions(d) != hlo->shape().dimensions(d) ||
          !window_util::IsTrivialWindowDimension(window_dim) ||
          window_dim.window_reversal()) {
        return false;
      }
      input_dims[d] = target.dimensions(d);
    }
    if (!CanResizeTo(input->shape(), input_dims)) {
      return false;
    }
    RecordAlign(input, input_dims, state);
    return state.plan.Set(hlo, Entry::kArray, target, std::move(input_dims));
  }

  // Plans a `dot` by mapping aligned batch and non-contracting output
  // dimensions back to the corresponding LHS/RHS operand dimensions.
  bool TryPlanDot(const HloInstruction* hlo, const Shape& target,
                  PlanState& state) {
    std::optional<DotOperandDims> dims =
        TryComputeDotOperandDims(hlo, target, axes_);
    if (!dims) {
      return false;
    }
    RecordAlign(hlo->operand(0), dims->lhs, state);
    RecordAlign(hlo->operand(1), dims->rhs, state);
    return state.plan.Set(hlo, Entry::kArray, target);
  }

  bool TryPlanInstruction(const HloInstruction* hlo, const Shape& target,
                          bool is_static_array, bool wants_align,
                          bool any_operand_aligned, PlanState& state) {
    switch (hlo->opcode()) {
      case HloOpcode::kIota:
        return wants_align && state.plan.Set(hlo, Entry::kArray, target);
      case HloOpcode::kConstant:
        return wants_align && IsSplatConstant(hlo) &&
               state.plan.Set(hlo, Entry::kArray, target);
      case HloOpcode::kBroadcast:
        return wants_align && TryPlanBroadcast(hlo, target, state);
      case HloOpcode::kReshape:
        return wants_align && TryPlanReshape(hlo, target, state);
      case HloOpcode::kReverse:
        return wants_align &&
               AreDimsEqual(hlo->shape().dimensions(), target.dimensions(),
                            hlo->dimensions()) &&
               TryPlanElementwise(hlo, target, state);
      case HloOpcode::kReduceWindow:
        return wants_align && TryPlanReduceWindow(hlo, target, state);
      case HloOpcode::kDot:
        return wants_align && TryPlanDot(hlo, target, state);
      case HloOpcode::kConcatenate:
        return is_static_array && (wants_align || any_operand_aligned) &&
               TryPlanConcatenate(hlo, target, wants_align, state);
      case HloOpcode::kSlice:
        return is_static_array && (wants_align || any_operand_aligned) &&
               TryPlanSlice(hlo, target, wants_align, state);
      case HloOpcode::kPad:
        return is_static_array &&
               (wants_align ||
                state.plan.FindArray(hlo->operand(0)) != nullptr) &&
               TryPlanPad(hlo, target, wants_align, state);
      case HloOpcode::kDynamicUpdateSlice:
        return is_static_array &&
               (wants_align ||
                state.plan.FindArray(hlo->operand(0)) != nullptr ||
                state.plan.FindArray(hlo->operand(1)) != nullptr) &&
               TryPlanDynamicUpdateSlice(hlo, target, wants_align, state);
      case HloOpcode::kCustomCall: {
        auto it = parsed_calls_.find(hlo);
        if (it == parsed_calls_.end()) {
          return false;
        }
        if (const auto* wrap = std::get_if<SpmdWrapConfig>(&it->second)) {
          return (wrap->bufferize.has_value() || wants_align ||
                  any_operand_aligned) &&
                 TryPlanWrapOrRotate(hlo, *wrap, target, wants_align, state);
        }
        return TryPlanMultiSlice(
            hlo, std::get<SpmdMultiSliceConfig>(it->second), state);
      }
      default:
        return wants_align &&
               (IsAlignableElementwise(hlo) ||
                hlo->opcode() == HloOpcode::kOptimizationBarrier) &&
               TryPlanElementwise(hlo, target, state);
    }
  }

  // Simulates alignment propagation for `targets` in post-order without
  // mutating IR, accumulating net transition savings in `Plan`.
  Plan BuildPlan(HloComputation* entry, ShardTargetSet targets) {
    PlanState state;
    state.plan.targets = std::move(targets);
    int64_t trial_budget = kMaxWhileTrialBudget;
    PlanComputation(entry, /*parent_while=*/nullptr, /*weight=*/1, /*depth=*/0,
                    trial_budget, state);
    RecordUnalign(entry->root_instruction(), state);
    return std::move(state.plan);
  }

  AlignedTupleElements CollectWhileCandidateElements(
      const HloInstruction* while_op, const Plan& plan) {
    AlignedTupleElements elems;
    const HloInstruction* init = while_op->operand(0);
    const HloInstruction* body_root =
        while_op->while_body()->root_instruction();
    const ShapeTree<HloSharding> sharding_tree =
        while_op->sharding().GetAsShapeTree(while_op->shape());
    for (int64_t i = 0; i < init->operand_count(); ++i) {
      const Shape& elem_shape = while_op->shape().tuple_shapes(i);
      if (!IsStaticArray(elem_shape)) {
        continue;
      }
      const HloSharding& elem_sharding = sharding_tree.element({i});
      if (!body_root->operand(i)->has_sharding() ||
          body_root->operand(i)->sharding() != elem_sharding ||
          !init->operand(i)->has_sharding() ||
          init->operand(i)->sharding() != elem_sharding) {
        continue;
      }
      Shape target = AlignedShape(elem_shape, elem_sharding, plan.targets);
      if (target.dimensions() != elem_shape.dimensions()) {
        elems.emplace(i, std::move(target));
      }
    }
    const HloInstruction* const tuples[] = {
        while_op, while_op->while_condition()->parameter_instruction(0),
        while_op->while_body()->parameter_instruction(0)};
    for (const HloInstruction* tuple : tuples) {
      for (const HloInstruction* user : tuple->users()) {
        const int64_t idx = user->tuple_index();
        if (elems.contains(idx) &&
            (!user->has_sharding() ||
             user->sharding() != sharding_tree.element({idx}))) {
          elems.erase(idx);
        }
      }
    }
    return elems;
  }

  int64_t WhileBoundaryCost(const HloInstruction* while_op,
                            const AlignedTupleElements& elems, int64_t weight,
                            const PlanState& state) {
    int64_t cost = 0;
    const HloInstruction* init = while_op->operand(0);
    absl::flat_hash_set<std::pair<const HloInstruction*, std::vector<int64_t>>>
        seen_align;
    for (const auto& [idx, target_shape] : elems) {
      const HloInstruction* op = init->operand(idx);
      const absl::Span<const int64_t> current = state.plan.CurrentDims(op);
      const absl::Span<const int64_t> target_dims = target_shape.dimensions();
      if (current != target_dims) {
        auto key = std::make_pair(op, SpanToVector(target_dims));
        if (!state.counted_align.contains(key) &&
            seen_align.insert(std::move(key)).second) {
          cost += weight * CountCrossings(op->sharding(), current, target_dims,
                                          state.plan.targets);
        }
      }
    }
    for (const HloInstruction* user : while_op->users()) {
      if (user->user_count() == 0 && !user->IsRoot()) {
        continue;
      }
      if (auto it = elems.find(user->tuple_index()); it != elems.end()) {
        cost += weight *
                CountCrossings(user->sharding(), user->shape().dimensions(),
                               it->second.dimensions(), state.plan.targets);
      }
    }
    return cost;
  }

  void PlanWhileLoop(const HloInstruction* while_op, int64_t weight,
                     int64_t depth, int64_t& trial_budget, PlanState& state) {
    const HloInstruction* init = while_op->operand(0);
    if (trial_budget <= 0) {
      RecordUnalignedOperands(init, state);
      return;
    }
    AlignedTupleElements elems =
        CollectWhileCandidateElements(while_op, state.plan);
    const HloInstruction* body_root =
        while_op->while_body()->root_instruction();
    const int64_t body_weight = weight * kWhileBodyWeightFactor;
    const int64_t cond_weight = weight * kWhileCondWeightFactor;

    // Shrink `elems` until every aligned loop-carried element is natively
    // produced in aligned form by the while body root.
    while (!elems.empty() && trial_budget > 0) {
      --trial_budget;
      PlanState sub;
      sub.plan.targets = state.plan.targets;
      sub.plan.aligned_whiles.emplace(while_op, elems);
      PlanComputation(while_op->while_body(), while_op, body_weight, depth + 1,
                      trial_budget, sub);
      const bool dropped =
          absl::erase_if(elems, [&](const auto& kv) {
            const Entry* body_entry =
                sub.plan.FindArray(body_root->operand(kv.first));
            return body_entry == nullptr ||
                   body_entry->shape.dimensions() != kv.second.dimensions();
          }) > 0;
      if (dropped) {
        continue;
      }
      PlanComputation(while_op->while_condition(), while_op, cond_weight,
                      depth + 1, trial_budget, sub);
      if (options_.require_profitable_while_loops &&
          sub.plan.net_saved_weight -
                  WhileBoundaryCost(while_op, elems, weight, state) <=
              0) {
        RecordUnalignedOperands(init, state);
        return;
      }
      MergePlanState(std::move(sub), state);
      RecordTupleOperandAlignments(init, elems, state);
      return;
    }
    RecordUnalignedOperands(init, state);
  }

  void PlanGetTupleElement(const HloInstruction* hlo, HloComputation* comp,
                           const HloInstruction* parent_while,
                           PlanState& state) {
    const HloInstruction* tuple = hlo->operand(0);
    const int64_t idx = hlo->tuple_index();
    const AlignedTupleElements* while_elems =
        (parent_while != nullptr && tuple == comp->parameter_instruction(0))
            ? FindAlignedWhile(state.plan, parent_while)
            : FindAlignedWhile(state.plan, tuple);
    if (while_elems != nullptr) {
      if (auto it = while_elems->find(idx); it != while_elems->end()) {
        state.plan.Set(hlo, Entry::kArray, it->second);
      }
      return;
    }
    if (const Entry* tuple_entry = state.plan.Find(tuple);
        tuple_entry != nullptr && tuple_entry->kind == Entry::kTuple &&
        tuple->has_sharding() &&
        hlo->sharding() ==
            tuple->sharding().GetSubSharding(tuple->shape(), {idx})) {
      state.plan.Set(hlo, Entry::kArray, tuple_entry->shape);
    }
  }

  void PlanComputation(HloComputation* comp, const HloInstruction* parent_while,
                       int64_t weight, int64_t depth, int64_t& trial_budget,
                       PlanState& state) {
    const int64_t prev_weight = state.weight;
    state.weight = weight;
    const HloInstruction* while_body_root =
        (parent_while != nullptr && comp == parent_while->while_body())
            ? comp->root_instruction()
            : nullptr;

    for (const HloInstruction* hlo : GetPostOrder(comp)) {
      if (hlo->opcode() == HloOpcode::kParameter) {
        continue;
      }
      if (IsAlignableWhile(hlo, depth)) {
        PlanWhileLoop(hlo, weight, depth, trial_budget, state);
        continue;
      }
      if (hlo == while_body_root) {
        if (const AlignedTupleElements* aligned =
                FindAlignedWhile(state.plan, parent_while)) {
          RecordTupleOperandAlignments(hlo, *aligned, state);
          continue;
        }
      }
      if (hlo->opcode() == HloOpcode::kTuple) {
        // Defer recording operand alignments if this tuple solely feeds an
        // alignable while loop that may consume aligned elements directly.
        if (hlo->user_count() == 1 &&
            IsAlignableWhile(hlo->users()[0], depth)) {
          continue;
        }
        RecordUnalignedOperands(hlo, state);
        continue;
      }
      if (!hlo->has_sharding() || hlo->HasControlDependencies()) {
        RecordUnalignedOperands(hlo, state);
        continue;
      }
      if (hlo->opcode() == HloOpcode::kGetTupleElement) {
        PlanGetTupleElement(hlo, comp, parent_while, state);
        continue;
      }
      const bool is_static_array = IsStaticArray(hlo->shape());
      const Shape target =
          is_static_array
              ? AlignedShape(hlo->shape(), hlo->sharding(), state.plan.targets)
              : hlo->shape();
      const bool wants_align =
          is_static_array && target.dimensions() != hlo->shape().dimensions();
      const bool any_operand_aligned =
          absl::c_any_of(hlo->operands(), [&](const HloInstruction* operand) {
            return state.plan.FindArray(operand) != nullptr;
          });
      if (!TryPlanInstruction(hlo, target, is_static_array, wants_align,
                              any_operand_aligned, state)) {
        RecordUnalignedOperands(hlo, state);
      }
    }
    state.weight = prev_weight;
  }

  HloInstruction* RewriteSlice(HloInstruction* hlo, const Entry& entry,
                               RewriteState& state) {
    HloInstruction* input_value =
        entry.input_dims.empty()
            ? state.CurrentValue(hlo->mutable_operand(0))
            : state.GetWithShape(hlo->mutable_operand(0), entry.input_dims);
    const Shape& target = entry.shape;
    const int64_t rank = target.dimensions().size();
    if (entry.slice_needs_pad) {
      PaddingConfig padding_config = MakeNoPaddingConfig(rank);
      for (int64_t d = 0; d < rank; ++d) {
        auto* padding_dim = padding_config.mutable_dimensions(d);
        padding_dim->set_edge_padding_low(-hlo->slice_starts(d));
        padding_dim->set_edge_padding_high(hlo->slice_starts(d) +
                                           target.dimensions(d) -
                                           input_value->shape().dimensions(d));
      }
      HloInstruction* zero = AddReplicatedScalar(
          state.comp, LiteralUtil::Zero(target.element_type()));
      return state.comp->AddInstruction(
          HloInstruction::CreatePad(target, input_value, zero, padding_config));
    }
    std::vector<int64_t> limits = hlo->slice_limits();
    for (int64_t d = 0; d < rank; ++d) {
      if (target.dimensions(d) > hlo->shape().dimensions(d)) {
        limits[d] = hlo->slice_starts(d) + target.dimensions(d);
      }
    }
    return state.comp->AddInstruction(
        HloInstruction::CreateSlice(target, input_value, hlo->slice_starts(),
                                    limits, hlo->slice_strides()));
  }

  HloInstruction* RewritePad(HloInstruction* hlo, const Entry& entry,
                             RewriteState& state) {
    HloInstruction* input = hlo->mutable_operand(0);
    HloInstruction* pad_value = hlo->mutable_operand(1);
    HloInstruction* input_value = state.CurrentValue(input);
    const Shape& target = entry.shape;
    const int64_t rank = target.dimensions().size();
    HloInstruction* valid_mask = nullptr;
    for (int64_t d = 0; d < rank; ++d) {
      if (input_value->shape().dimensions(d) > input->shape().dimensions(d) &&
          hlo->padding_config().dimensions(d).edge_padding_high() > 0) {
        valid_mask =
            AndValidMask(state.comp, input_value->shape(), hlo, valid_mask, d,
                         /*low=*/0, input->shape().dimensions(d));
      }
    }
    if (valid_mask != nullptr) {
      HloInstruction* broadcast = AddDerived(
          state.comp, hlo,
          HloInstruction::CreateBroadcast(input_value->shape(), pad_value, {}));
      input_value = AddDerived(state.comp, hlo,
                               HloInstruction::CreateTernary(
                                   input_value->shape(), HloOpcode::kSelect,
                                   valid_mask, input_value, broadcast));
    }
    PaddingConfig padding_config = hlo->padding_config();
    bool is_identity = true;
    for (int64_t d = 0; d < rank; ++d) {
      auto* padding_dim = padding_config.mutable_dimensions(d);
      if (padding_dim->interior_padding() == 0) {
        padding_dim->set_edge_padding_high(target.dimensions(d) -
                                           input_value->shape().dimensions(d) -
                                           padding_dim->edge_padding_low());
      }
      is_identity &= padding_dim->edge_padding_low() == 0 &&
                     padding_dim->edge_padding_high() == 0 &&
                     padding_dim->interior_padding() == 0;
    }
    return (is_identity && ShapeUtil::Equal(input_value->shape(), target))
               ? input_value
               : state.comp->AddInstruction(HloInstruction::CreatePad(
                     target, input_value, pad_value, padding_config));
  }

  HloInstruction* RewriteCustomCall(HloInstruction* hlo, const Entry& entry,
                                    RewriteState& state) {
    HloInstruction* input = hlo->mutable_operand(0);
    const ParsedHaloCall& parsed = parsed_calls_.at(hlo);
    if (const auto* wrap = std::get_if<SpmdWrapConfig>(&parsed)) {
      const bool is_multi_rotate = wrap->bufferize.has_value();
      HloInstruction* input_value =
          is_multi_rotate ? state.CurrentValue(input)
                          : state.GetWithShape(input, entry.input_dims);
      Shape new_shape = is_multi_rotate
                            ? MakeUniformTupleShape(hlo->shape(), entry.shape)
                            : entry.shape;
      HloInstruction* replacement = state.comp->AddInstruction(
          hlo->CloneWithNewOperands(new_shape, {input_value}));
      const int64_t orig_in = input->shape().dimensions(wrap->dimension);
      if (input_value->shape().dimensions(wrap->dimension) > orig_in) {
        replacement->set_raw_backend_config_string(absl::StrCat(
            "dimension=", wrap->dimension, ",left_amount=", wrap->left_amount,
            ",right_amount=", wrap->right_amount,
            is_multi_rotate ? absl::StrCat(",bufferize=", *wrap->bufferize)
                            : "",
            ",input_size=", orig_in));
      }
      return replacement;
    }
    const auto& multi_slice = std::get<SpmdMultiSliceConfig>(parsed);
    HloInstruction* input_value = state.GetWithShape(input, entry.input_dims);
    std::vector<int64_t> new_limits = SpanToVector(entry.shape.dimensions());
    new_limits[multi_slice.dimension] +=
        multi_slice.start_indices[multi_slice.dimension];
    HloInstruction* replacement =
        state.comp->AddInstruction(hlo->CloneWithNewOperands(
            MakeUniformTupleShape(hlo->shape(), entry.shape), {input_value}));
    replacement->set_raw_backend_config_string(absl::StrCat(
        "dimension=", multi_slice.dimension, ",amount=", multi_slice.amount,
        ",start_indices=[", absl::StrJoin(multi_slice.start_indices, ", "),
        "],limit_indices=[", absl::StrJoin(new_limits, ", "), "],strides=[",
        absl::StrJoin(multi_slice.strides, ", "),
        "],bufferize=", multi_slice.bufferize));
    return replacement;
  }

  HloInstruction* RewriteConcatenate(HloInstruction* hlo, const Entry& entry,
                                     RewriteState& state) {
    const Shape& target = entry.shape;
    const int64_t concat_dim = hlo->concatenate_dimension();
    const int64_t num_operands = hlo->operand_count();
    std::vector<HloInstruction*> operands;
    operands.reserve(num_operands);
    int64_t total_dim = 0;
    for (int64_t i = 0; i < num_operands; ++i) {
      HloInstruction* operand = hlo->mutable_operand(i);
      std::vector<int64_t> operand_target = SpanToVector(target.dimensions());
      const int64_t operand_dim =
          i + 1 == num_operands
              ? state.CurrentValue(operand)->shape().dimensions(concat_dim)
              : operand->shape().dimensions(concat_dim);
      operand_target[concat_dim] = operand_dim;
      total_dim += operand_dim;
      operands.push_back(state.GetWithShape(operand, operand_target));
    }
    Shape concat_shape = target;
    concat_shape.set_dimensions(concat_dim, total_dim);
    std::unique_ptr<HloInstruction> concat_unique =
        HloInstruction::CreateConcatenate(concat_shape, operands, concat_dim);
    if (total_dim > target.dimensions(concat_dim)) {
      HloInstruction* concat =
          AddDerived(state.comp, hlo, std::move(concat_unique));
      return CreatePrefixSlice(state.comp, concat, target);
    }
    return state.comp->AddInstruction(std::move(concat_unique));
  }

  HloInstruction* RewriteDusAsPadSelect(HloInstruction* hlo, const Entry& entry,
                                        RewriteState& state) {
    const Shape& target = entry.shape;
    HloInstruction* base = hlo->mutable_operand(0);
    HloInstruction* update = hlo->mutable_operand(1);
    HloInstruction* base_value = state.GetWithShape(base, target.dimensions());
    const Shape& orig_base = base->shape();
    const Shape& orig_update = update->shape();
    const int64_t rank = target.dimensions().size();
    const absl::Span<const int64_t> update_cur =
        state.CurrentValue(update)->shape().dimensions();
    HloInstruction* update_value = state.GetWithShape(
        update,
        MakeAlignedUpdateShape(orig_update.dimensions(), orig_base.dimensions(),
                               update_cur, target.dimensions()));
    auto needs_mask = [&](int64_t d) {
      return orig_update.dimensions(d) < orig_base.dimensions(d) &&
             update_value->shape().dimensions(d) > orig_update.dimensions(d);
    };
    Shape shifted_shape = update_value->shape();
    PaddingConfig padding_config = MakeNoPaddingConfig(rank);
    bool pad_identity = true;
    std::vector<int64_t> starts(rank, 0);
    for (int64_t d = 0; d < rank; ++d) {
      if (!needs_mask(d)) {
        continue;
      }
      const std::optional<int64_t> start = TryGetInBoundsStartIndex(
          hlo->operand(2 + d),
          orig_base.dimensions(d) - orig_update.dimensions(d));
      DCHECK(start.has_value());
      starts[d] = *start;
      const int64_t high =
          target.dimensions(d) - update_value->shape().dimensions(d) - *start;
      padding_config.mutable_dimensions(d)->set_edge_padding_low(*start);
      padding_config.mutable_dimensions(d)->set_edge_padding_high(high);
      shifted_shape.set_dimensions(d, target.dimensions(d));
      pad_identity &= (*start == 0 && high == 0);
    }
    HloInstruction* shifted = update_value;
    if (!pad_identity) {
      HloInstruction* zero = AddReplicatedScalar(
          state.comp, LiteralUtil::Zero(target.element_type()));
      shifted =
          AddDerived(state.comp, hlo,
                     HloInstruction::CreatePad(shifted_shape, update_value,
                                               zero, padding_config));
    }
    const bool full_region = shifted_shape.dimensions() == target.dimensions();
    HloInstruction* base_region = base_value;
    std::vector<HloInstruction*> ds_starts;
    if (!full_region) {
      const PrimitiveType start_type = hlo->operand(2)->shape().element_type();
      HloInstruction* zero_index =
          AddReplicatedScalar(state.comp, LiteralUtil::Zero(start_type));
      ds_starts.reserve(rank);
      for (int64_t d = 0; d < rank; ++d) {
        ds_starts.push_back(shifted_shape.dimensions(d) == target.dimensions(d)
                                ? zero_index
                                : hlo->mutable_operand(2 + d));
      }
      base_region = AddDerived(state.comp, hlo,
                               HloInstruction::CreateDynamicSlice(
                                   shifted_shape, base_value, ds_starts,
                                   shifted_shape.dimensions()));
    }
    HloInstruction* mask = nullptr;
    for (int64_t d = 0; d < rank; ++d) {
      if (needs_mask(d)) {
        mask = AndValidMask(state.comp, shifted_shape, hlo, mask, d, starts[d],
                            starts[d] + orig_update.dimensions(d));
      }
    }
    HloInstruction* merged =
        state.comp->AddInstruction(HloInstruction::CreateTernary(
            full_region ? target : shifted_shape, HloOpcode::kSelect, mask,
            shifted, base_region));
    if (full_region) {
      return merged;
    }
    hlo->SetupDerivedInstruction(merged);
    return state.comp->AddInstruction(HloInstruction::CreateDynamicUpdateSlice(
        target, base_value, merged, ds_starts));
  }

  HloInstruction* RewriteDynamicUpdateSlice(HloInstruction* hlo,
                                            const Entry& entry,
                                            RewriteState& state) {
    if (entry.lower_dus_to_pad_select) {
      return RewriteDusAsPadSelect(hlo, entry, state);
    }
    const Shape& target = entry.shape;
    HloInstruction* base = hlo->mutable_operand(0);
    HloInstruction* update = hlo->mutable_operand(1);
    HloInstruction* base_value = state.GetWithShape(base, target.dimensions());
    const Shape& orig_base = base->shape();
    const Shape& orig_update = update->shape();
    const int64_t rank = target.dimensions().size();
    const absl::Span<const int64_t> update_cur =
        state.CurrentValue(update)->shape().dimensions();
    DusPlan dus_plan = PlanDynamicUpdateSlice(hlo, target, update_cur);
    HloInstruction* update_value =
        state.GetWithShape(update, dus_plan.update_dims);
    HloInstruction* dus_base = base_value;
    Shape dus_shape = target;
    if (dus_plan.needs_base_pad) {
      dus_shape = WithDimensions(target, dus_plan.dus_dims);
      dus_base = CreateRightPad(state.comp, base_value, dus_shape);
      hlo->SetupDerivedInstruction(dus_base);
    }
    HloInstruction::InstructionVector operands = hlo->mutable_operands();
    HloInstruction* result =
        state.comp->AddInstruction(HloInstruction::CreateDynamicUpdateSlice(
            dus_shape, dus_base, update_value,
            absl::MakeConstSpan(operands).subspan(2)));
    if (dus_plan.needs_base_pad) {
      hlo->SetupDerivedInstruction(result);
      result = CreatePrefixSlice(state.comp, result, target);
    }
    if (dus_plan.needs_post_mask) {
      HloInstruction* mask = nullptr;
      for (int64_t d = 0; d < rank; ++d) {
        const int64_t orig_update_dim = orig_update.dimensions(d);
        if (dus_plan.widened_starts[d].has_value() &&
            *dus_plan.widened_starts[d] + orig_update_dim <
                orig_base.dimensions(d)) {
          mask = AndValidMask(state.comp, target, hlo, mask, d, /*low=*/0,
                              *dus_plan.widened_starts[d] + orig_update_dim);
        }
      }
      if (mask != nullptr) {
        hlo->SetupDerivedInstruction(result);
        result = state.comp->AddInstruction(HloInstruction::CreateTernary(
            target, HloOpcode::kSelect, mask, result, base_value));
      }
    }
    return result;
  }

  HloInstruction* RewriteInstruction(HloInstruction* hlo, const Entry& entry,
                                     RewriteState& state) {
    const Shape& target = entry.shape;
    switch (hlo->opcode()) {
      case HloOpcode::kGetTupleElement:
        return state.comp->AddInstruction(HloInstruction::CreateGetTupleElement(
            state.CurrentValue(hlo->mutable_operand(0)), hlo->tuple_index()));
      case HloOpcode::kIota:
        return state.comp->AddInstruction(HloInstruction::CreateIota(
            target, Cast<HloIotaInstruction>(hlo)->iota_dimension()));
      case HloOpcode::kConstant: {
        Literal scalar(ShapeUtil::MakeScalarShape(target.element_type()));
        scalar.CopyElementFrom(
            hlo->literal(),
            std::vector<int64_t>(hlo->shape().dimensions().size(), 0), {});
        return state.comp->AddInstruction(HloInstruction::CreateBroadcast(
            target, AddReplicatedScalar(state.comp, std::move(scalar)), {}));
      }
      case HloOpcode::kBroadcast:
        return state.comp->AddInstruction(HloInstruction::CreateBroadcast(
            target,
            state.GetWithShape(hlo->mutable_operand(0), entry.input_dims),
            hlo->dimensions()));
      case HloOpcode::kReshape:
        return state.comp->AddInstruction(HloInstruction::CreateReshape(
            target,
            state.GetWithShape(hlo->mutable_operand(0), entry.input_dims)));
      case HloOpcode::kReduceWindow:
        return state.comp->AddInstruction(hlo->CloneWithNewOperands(
            target,
            {state.GetWithShape(hlo->mutable_operand(0), entry.input_dims),
             hlo->mutable_operand(1)}));
      case HloOpcode::kDot: {
        std::optional<DotOperandDims> dims =
            TryComputeDotOperandDims(hlo, target, axes_);
        DCHECK(dims.has_value());
        HloInstruction* lhs =
            state.GetWithShape(hlo->mutable_operand(0), dims->lhs);
        HloInstruction* rhs =
            state.GetWithShape(hlo->mutable_operand(1), dims->rhs);
        return state.comp->AddInstruction(
            hlo->CloneWithNewOperands(target, {lhs, rhs}));
      }
      case HloOpcode::kConcatenate:
        return RewriteConcatenate(hlo, entry, state);
      case HloOpcode::kSlice:
        return RewriteSlice(hlo, entry, state);
      case HloOpcode::kPad:
        return RewritePad(hlo, entry, state);
      case HloOpcode::kDynamicUpdateSlice:
        return RewriteDynamicUpdateSlice(hlo, entry, state);
      case HloOpcode::kCustomCall:
        return RewriteCustomCall(hlo, entry, state);
      default: {
        std::vector<HloInstruction*> operands;
        operands.reserve(hlo->operand_count());
        for (HloInstruction* operand : hlo->mutable_operands()) {
          operands.push_back(
              ShapeUtil::IsScalar(operand->shape())
                  ? operand
                  : state.GetWithShape(operand, target.dimensions()));
        }
        return state.comp->AddInstruction(
            hlo->CloneWithNewOperands(target, operands));
      }
    }
  }

  // Applies `state.plan` in post-order across `comp` and any aligned `while`
  // loops, rewiring unaligned consumers to prefix-sliced original values and
  // leaving dead originals for `HloDCE`.
  absl::Status RewriteComputation(HloComputation* comp,
                                  const HloInstruction* parent_while,
                                  RewriteState& state) {
    if (state.comp == comp) {
      return RewriteComputationBody(comp, parent_while, state);
    }
    RewriteState sub_state(comp, state.plan);
    return RewriteComputationBody(comp, parent_while, sub_state);
  }

  absl::Status RewriteWhileLoop(HloComputation* comp, HloInstruction* while_op,
                                const AlignedTupleElements& aligned,
                                RewriteState& state) {
    HloComputation* cond = while_op->while_condition();
    HloComputation* body = while_op->while_body();
    for (const auto& [idx, new_shape] : aligned) {
      *cond->parameter_instruction(0)->mutable_shape()->mutable_tuple_shapes(
          idx) = new_shape;
      *body->parameter_instruction(0)->mutable_shape()->mutable_tuple_shapes(
          idx) = new_shape;
      *while_op->mutable_shape()->mutable_tuple_shapes(idx) = new_shape;
    }
    ABSL_RETURN_IF_ERROR(RewriteComputation(cond, while_op, state));
    ABSL_RETURN_IF_ERROR(RewriteComputation(body, while_op, state));
    HloInstruction* new_init =
        RebuildWhileTuple(comp, while_op->mutable_operand(0), aligned, state);
    return while_op->ReplaceOperandWithDifferentShape(0, new_init);
  }

  // In-place tuple alignment leaves old `get-tuple-element` projections typed
  // at the original width. Replaces and removes them eagerly instead of relying
  // on `HloDCE`, which retains instructions marked non-DCEable.
  absl::Status RemoveStaleAlignedGtes(
      HloComputation* comp, const AlignedTupleElements* parent_aligned,
      RewriteState& state) {
    std::vector<std::pair<HloInstruction*, HloInstruction*>> stale_gtes;
    for (HloInstruction* gte : GetPostOrder(comp)) {
      if (gte->opcode() != HloOpcode::kGetTupleElement ||
          !state.aligned.contains(gte)) {
        continue;
      }
      const HloInstruction* tuple = gte->operand(0);
      const bool is_aligned_tuple = (parent_aligned != nullptr &&
                                     tuple == comp->parameter_instruction(0)) ||
                                    state.plan.aligned_whiles.contains(tuple);
      if (is_aligned_tuple) {
        stale_gtes.emplace_back(gte, state.GetUnaligned(gte));
      }
    }
    for (const auto& [gte, unaligned] : stale_gtes) {
      state.aligned.erase(gte);
      state.unaligned_cache.erase(gte);
      ABSL_RETURN_IF_ERROR(
          comp->ReplaceInstruction(gte, unaligned, /*preserve_sharding=*/false,
                                   /*relay_control_dependency=*/false,
                                   /*remove_unused_operands=*/false)
              .status());
    }
    return absl::OkStatus();
  }

  absl::Status RewriteComputationBody(HloComputation* comp,
                                      const HloInstruction* parent_while,
                                      RewriteState& state) {
    const Plan& plan = state.plan;
    const AlignedTupleElements* parent_aligned =
        FindAlignedWhile(plan, parent_while);
    const HloInstruction* while_body_root =
        (parent_while != nullptr && comp == parent_while->while_body())
            ? comp->root_instruction()
            : nullptr;

    for (HloInstruction* hlo : GetPostOrder(comp)) {
      if (hlo->opcode() == HloOpcode::kParameter) {
        continue;
      }
      if (const AlignedTupleElements* aligned = FindAlignedWhile(plan, hlo)) {
        ABSL_RETURN_IF_ERROR(RewriteWhileLoop(comp, hlo, *aligned, state));
        continue;
      }
      if (hlo == while_body_root && parent_aligned != nullptr) {
        comp->set_root_instruction(
            RebuildWhileTuple(comp, hlo, *parent_aligned, state),
            /*accept_different_shape=*/true);
        continue;
      }
      if (hlo->opcode() == HloOpcode::kTuple && hlo->user_count() == 1 &&
          plan.aligned_whiles.contains(hlo->users()[0])) {
        continue;
      }
      const Entry* entry = plan.Find(hlo);
      if (entry == nullptr) {
        for (int64_t i = 0; i < hlo->operand_count(); ++i) {
          if (state.aligned.contains(hlo->operand(i))) {
            ABSL_RETURN_IF_ERROR(hlo->ReplaceOperandWith(
                i, state.GetUnaligned(hlo->mutable_operand(i))));
          }
        }
        continue;
      }
      HloInstruction* replacement = RewriteInstruction(hlo, *entry, state);
      const bool is_passthrough_pad =
          hlo->opcode() == HloOpcode::kPad &&
          replacement == state.CurrentValue(hlo->mutable_operand(0));
      if (!is_passthrough_pad) {
        hlo->SetupDerivedInstruction(replacement);
        if (entry->kind == Entry::kSameShape) {
          replacement->CopyOriginalValue(hlo);
        }
      }
      if (entry->kind == Entry::kSameShape) {
        ABSL_RETURN_IF_ERROR(hlo->ReplaceAllUsesWith(replacement));
        if (hlo->IsRoot()) {
          comp->set_root_instruction(replacement);
        }
      } else {
        state.aligned.emplace(hlo, replacement);
      }
    }
    ABSL_RETURN_IF_ERROR(RemoveStaleAlignedGtes(comp, parent_aligned, state));
    post_orders_.erase(comp);
    return absl::OkStatus();
  }

  HloModule* module_;
  const absl::flat_hash_set<absl::string_view>& execution_threads_;
  HaloShardAligner::Options options_;
  // Heap-allocated vectors keep references valid across recursive scans.
  absl::flat_hash_map<const HloComputation*,
                      std::unique_ptr<std::vector<HloInstruction*>>>
      post_orders_;
  absl::flat_hash_map<const HloInstruction*, ParsedHaloCall> parsed_calls_;
  absl::flat_hash_map<const HloInstruction*, bool> splat_cache_;
  AxisKeyCache axes_;
};

}  // namespace

absl::StatusOr<bool> HaloShardAligner::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  return HaloShardAlignerImpl(module, execution_threads, options_).Run();
}

}  // namespace xla::spmd
