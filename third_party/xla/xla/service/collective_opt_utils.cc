/* Copyright 2021 The OpenXLA Authors.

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

#include "xla/service/collective_opt_utils.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/primitive_util.h"
#include "xla/service/collective_ops_utils.h"
#include "xla/service/decision.h"
#include "xla/service/pattern_matcher.h"
#include "xla/shape_util.h"
#include "xla/util.h"

namespace xla {

namespace m = match;

namespace {

// Table lookup is a specific HLO pattern used to retrieve a value from
// a constant array (the "table") using a dynamic index, which is often derived
// from a device's partition-id/replica-id/flattened-id.
// This mechanism allows for flexible, non-arithmetic mappings from a device ID
// to a specific value, such as a memory offset.

// A table lookup consists of:
//  - The "Table": A 1-dimensional constant array (HloOpcode::kConstant)
//    or an HloOpcode::kIota instruction. This array holds the values to
//    be looked up.
//  - The "Lookup": An HloOpcode::kDynamicSlice instruction that extracts
//    an element from the table. The start index for the slice is computed
//    dynamically, often based on a device identifier.

// The compiler can identify this pattern even if it's wrapped by operations
// that don't change the data representation, e.g. kBitcast/kReshape/kCopy.

// Maximum recursion depth for offset expression range/base/value evaluation.
constexpr int kMaxOffsetEvalDepth = 256;

// Returns true if `hlo` is a data-preserving op that does not change element
// type (kReshape, kCopy, or same-element-type, same-element-count kBitcast).
bool IsSameTypeNoop(const HloInstruction* hlo) {
  if (HloPredicateIsOp<HloOpcode::kReshape, HloOpcode::kCopy>(hlo)) {
    return true;
  }
  return hlo->opcode() == HloOpcode::kBitcast && hlo->shape().IsArray() &&
         hlo->operand(0)->shape().IsArray() &&
         ShapeUtil::SameElementType(hlo->shape(), hlo->operand(0)->shape()) &&
         ShapeUtil::ElementsIn(hlo->shape()) ==
             ShapeUtil::ElementsIn(hlo->operand(0)->shape());
}

// Returns true if the given HLO instruction is a scalar (size-1) table lookup.
bool IsTableLookup(const HloInstruction* hlo) {
  while (IsSameTypeNoop(hlo)) {
    hlo = hlo->operand(0);
  }
  return hlo->opcode() == HloOpcode::kDynamicSlice && hlo->shape().IsArray() &&
         hlo->dynamic_slice_sizes().size() == 1 &&
         hlo->dynamic_slice_sizes()[0] == 1 &&
         (hlo->operand(0)->IsConstant() ||
          hlo->operand(0)->opcode() == HloOpcode::kIota) &&
         hlo->operand(0)->shape().dimensions().size() == 1 &&
         (hlo->operand(0)->shape().element_type() == S32 ||
          hlo->operand(0)->shape().element_type() == U32);
}

// Casts a 64-bit two's-complement bit pattern to the value representable by
// `type`, returning nullopt if `type` is non-integral or if an unsigned 64-bit
// value exceeds INT64_MAX.
std::optional<int64_t> CastToIntegralType(uint64_t value, PrimitiveType type) {
  if (!primitive_util::IsIntegralType(type)) {
    return std::nullopt;
  }
  const int shift = 64 - primitive_util::BitWidth(type);
  const uint64_t shifted = value << shift;
  if (primitive_util::IsUnsignedIntegralType(type)) {
    const uint64_t masked = shifted >> shift;
    if (masked > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
      return std::nullopt;
    }
    return static_cast<int64_t>(masked);
  }
  return static_cast<int64_t>(shifted) >> shift;
}

// Returns true if every value of `src_type` is mathematically preserved by
// converting to `dst_type`, regardless of runtime value.
bool IsTypeLosslessIntConvert(PrimitiveType src_type, PrimitiveType dst_type) {
  if (!primitive_util::IsIntegralType(src_type) ||
      !primitive_util::IsIntegralType(dst_type)) {
    return false;
  }
  const int src_bits = primitive_util::BitWidth(src_type);
  const int dst_bits = primitive_util::BitWidth(dst_type);
  const bool src_signed = primitive_util::IsSignedIntegralType(src_type);
  const bool dst_signed = primitive_util::IsSignedIntegralType(dst_type);
  return (src_signed == dst_signed && src_bits <= dst_bits) ||
         (!src_signed && dst_signed && src_bits < dst_bits);
}

// Returns true if every integer in `[range.first, range.second]` is
// representable in `dst_type` without sign/width wraparound.
bool IsRangeRepresentableInType(std::pair<int64_t, int64_t> range,
                                PrimitiveType dst_type) {
  return range.first <= range.second &&
         CastToIntegralType(static_cast<uint64_t>(range.first), dst_type) ==
             range.first &&
         CastToIntegralType(static_cast<uint64_t>(range.second), dst_type) ==
             range.second;
}

std::optional<int64_t> GetScalarInt64Value(const HloInstruction* constant) {
  if (constant == nullptr || constant->opcode() != HloOpcode::kConstant ||
      !ShapeUtil::IsEffectiveScalar(constant->shape())) {
    return std::nullopt;
  }
  return constant->literal().GetFirstInteger();
}

// Returns the entry at `index` of `table`, the constant or iota operand of a
// table lookup. Returns nullopt if `index` is out of bounds of `table`.
std::optional<int64_t> GetTableEntry(const HloInstruction* table,
                                     int64_t index) {
  if (index < 0 || index >= table->shape().dimensions(0)) {
    return std::nullopt;
  }
  if (table->opcode() == HloOpcode::kIota) {
    return CastToIntegralType(static_cast<uint64_t>(index),
                              table->shape().element_type());
  }
  return table->literal().GetIntegralAsS64({index});
}

// Computes an index into a lookup table for a given device
// ID (partition-id/replica-id/flattened-id) recursively.
// This function resolves an index value that may be computed directly from a
// device ID or indirectly through one or more table lookups.
int64_t GetIndexForId(const HloInstruction* index, int64_t id,
                      const MapIdToTableOffset& map_id, int depth = 0) {
  if (depth >= kMaxOffsetEvalDepth) {
    return -1;
  }
  // ID itself.
  int64_t maybe_mapped_id = map_id(index, id);
  if (maybe_mapped_id >= 0) {
    return maybe_mapped_id;
  }
  if (!IsTableLookup(index)) {
    VLOG(2) << "Index is not table lookup " << index->ToString();
    return -1;
  }
  while (IsSameTypeNoop(index)) {
    index = index->operand(0);
  }
  int64_t inner_index = GetIndexForId(index->operand(1), id, map_id, depth + 1);
  if (inner_index < 0) {
    VLOG(2) << "Failed to get inner index.";
    return -1;
  }
  // A table lookup.
  return GetTableEntry(index->operand(0), inner_index).value_or(-1);
}

bool IsPerIdOffsets(absl::Span<const HloInstruction*> offsets,
                    int64_t shard_size, const MapIdToTableOffset& map_id,
                    std::vector<int64_t> slice_group_sizes,
                    const HloInstruction* instruction, bool is_cross_module,
                    bool use_global_device_ids) {
  if (offsets.size() != slice_group_sizes.size()) {
    return false;
  }
  if (!is_cross_module || !use_global_device_ids) {
    return false;
  }

  int num_groups = instruction->replica_groups().size();
  int num_split_dims = slice_group_sizes.size();

  for (int64_t i = 0; i < num_groups; ++i) {
    for (int64_t j = 0; j < Product(slice_group_sizes); ++j) {
      int64_t final_table_entry = 0;
      int64_t id = instruction->replica_groups()[i].replica_ids(j);
      int64_t slice_group_size = Product(slice_group_sizes);
      for (int dim = 0; dim < num_split_dims; dim++) {
        auto scalar_offset = offsets[dim];
        while (IsSameTypeNoop(scalar_offset)) {
          scalar_offset = scalar_offset->operand(0);
        }
        if (!IsTableLookup(scalar_offset)) {
          return false;
        }
        int64_t table_index =
            GetIndexForId(scalar_offset->operand(1), id, map_id);
        if (table_index < 0) {
          return false;
        }

        std::optional<int64_t> table_entry =
            GetTableEntry(scalar_offset->operand(0), table_index);
        if (!table_entry) {
          return false;
        }
        slice_group_size /= slice_group_sizes[dim];
        final_table_entry += *table_entry * slice_group_size;
      }
      if (final_table_entry != shard_size * j) {
        return false;
      }
    }
  }

  return true;
}

using KnownRange = std::pair<int64_t, int64_t>;
using KnownRangeCache =
    absl::flat_hash_map<const HloInstruction*, std::optional<KnownRange>>;

struct BacktrackCache {
  absl::flat_hash_map<const HloInstruction*, const HloInstruction*> base;
  KnownRangeCache known_range;
  const MapIdToTableOffset* map_id = nullptr;
};

// Infers the tightest bounds on an instruction's result we can at compile time.
std::optional<KnownRange> GetKnownRange(
    const HloInstruction* hlo, KnownRangeCache* cache = nullptr,
    const MapIdToTableOffset* map_id = nullptr, int depth = 0) {
  if (cache != nullptr) {
    if (auto it = cache->find(hlo); it != cache->end()) {
      return it->second;
    }
  }
  if (depth >= kMaxOffsetEvalDepth) {
    return std::nullopt;
  }
  std::vector<const HloInstruction*> noop_path;
  const HloInstruction* cur = hlo;
  while (true) {
    if (cache != nullptr && cur != hlo) {
      if (auto it = cache->find(cur); it != cache->end()) {
        // Copy before emplace: absl::flat_hash_map may rehash and invalidate
        // `it`.
        const std::optional<KnownRange> cached = it->second;
        for (const HloInstruction* node : noop_path) {
          cache->emplace(node, cached);
        }
        return cached;
      }
    }
    if (!IsSameTypeNoop(cur)) {
      break;
    }
    if (cache != nullptr) {
      noop_path.push_back(cur);
    }
    cur = cur->operand(0);
  }
  std::optional<KnownRange> result = [&]() -> std::optional<KnownRange> {
    if (cur->opcode() == HloOpcode::kConvert) {
      if (!cur->shape().IsArray() || !cur->operand(0)->shape().IsArray()) {
        return std::nullopt;
      }
      const PrimitiveType src_type = cur->operand(0)->shape().element_type();
      const PrimitiveType dst_type = cur->shape().element_type();
      if (!primitive_util::IsIntegralType(src_type) ||
          !primitive_util::IsIntegralType(dst_type)) {
        return std::nullopt;
      }
      std::optional<KnownRange> src_range =
          GetKnownRange(cur->operand(0), cache, map_id, depth + 1);
      if (!src_range.has_value() ||
          !IsRangeRepresentableInType(*src_range, dst_type)) {
        return std::nullopt;
      }
      return src_range;
    }
    if (cur->opcode() == HloOpcode::kClamp) {
      if (!ShapeUtil::IsEffectiveScalar(cur->shape()) ||
          !primitive_util::IsIntegralType(cur->shape().element_type())) {
        return std::nullopt;
      }
      std::optional<KnownRange> lo =
          GetKnownRange(cur->operand(0), cache, map_id, depth + 1);
      std::optional<KnownRange> hi =
          GetKnownRange(cur->operand(2), cache, map_id, depth + 1);
      if (!lo.has_value() || !hi.has_value() || lo->first != lo->second ||
          hi->first != hi->second || lo->first > hi->first) {
        return std::nullopt;
      }
      std::optional<KnownRange> inner =
          GetKnownRange(cur->operand(1), cache, map_id, depth + 1);
      if (!inner.has_value()) {
        return std::make_pair(lo->first, hi->first);
      }
      return std::make_pair(std::clamp(inner->first, lo->first, hi->first),
                            std::clamp(inner->second, lo->first, hi->first));
    }
    // partition-id(), replica-id(), and map_id-recognized device IDs (e.g.
    // MegaScale GlobalPartitionId/GlobalReplicaId or flattened global IDs) are
    // non-negative device IDs <= INT32_MAX.
    if (HloPredicateIsOp<HloOpcode::kPartitionId, HloOpcode::kReplicaId>(cur) ||
        (map_id != nullptr && cur->shape().IsArray() &&
         ShapeUtil::IsEffectiveScalar(cur->shape()) &&
         primitive_util::IsIntegralType(cur->shape().element_type()) &&
         (*map_id)(cur, /*id=*/0) >= 0)) {
      return std::make_pair(int64_t{0},
                            int64_t{std::numeric_limits<int32_t>::max()});
    }
    if (IsTableLookup(cur)) {
      const HloInstruction* table = cur->operand(0);
      if (table->opcode() == HloOpcode::kIota) {
        int64_t size = table->shape().dimensions(0);
        if (size <= 0) {
          return std::nullopt;
        }
        const int64_t max_no_wrap =
            table->shape().element_type() == U32
                ? static_cast<int64_t>(std::numeric_limits<uint32_t>::max())
                : static_cast<int64_t>(std::numeric_limits<int32_t>::max());
        if (size - 1 <= max_no_wrap) {
          return std::make_pair(int64_t{0}, size - 1);
        }
        return std::nullopt;
      }
      if (table->IsConstant()) {
        int64_t size = table->shape().dimensions(0);
        if (size <= 0) {
          return std::nullopt;
        }
        int64_t min_v = std::numeric_limits<int64_t>::max();
        int64_t max_v = std::numeric_limits<int64_t>::min();
        for (int64_t i = 0; i < size; ++i) {
          std::optional<int64_t> v = table->literal().GetIntegralAsS64({i});
          if (!v.has_value()) {
            return std::nullopt;
          }
          min_v = std::min(min_v, *v);
          max_v = std::max(max_v, *v);
        }
        return std::make_pair(min_v, max_v);
      }
    }
    if (cur->IsConstant() && ShapeUtil::IsEffectiveScalar(cur->shape())) {
      std::optional<int64_t> v = GetScalarInt64Value(cur);
      if (v.has_value()) {
        return std::make_pair(*v, *v);
      }
    }
    return std::nullopt;
  }();
  if (cache != nullptr) {
    cache->emplace(cur, result);
    for (const HloInstruction* node : noop_path) {
      cache->emplace(node, result);
    }
  }
  return result;
}

// Returns true if `hlo` is an integer kConvert that preserves the mathematical
// value of its operand for all valid runtime values.
bool IsLosslessIntConvert(const HloInstruction* hlo,
                          KnownRangeCache* cache = nullptr,
                          const MapIdToTableOffset* map_id = nullptr,
                          int depth = 0) {
  if (hlo->opcode() != HloOpcode::kConvert || !hlo->shape().IsArray()) {
    return false;
  }
  const HloInstruction* src = hlo->operand(0);
  if (!src->shape().IsArray()) {
    return false;
  }
  const PrimitiveType src_type = src->shape().element_type();
  const PrimitiveType dst_type = hlo->shape().element_type();
  if (IsTypeLosslessIntConvert(src_type, dst_type)) {
    return true;
  }
  if (!primitive_util::IsIntegralType(src_type) ||
      !primitive_util::IsIntegralType(dst_type)) {
    return false;
  }
  std::optional<KnownRange> src_range =
      GetKnownRange(src, cache, map_id, depth);
  return src_range.has_value() &&
         IsRangeRepresentableInType(*src_range, dst_type);
}

// Backtracks through no-ops to find the "base" instruction responsible for
// some instruction's value.
const HloInstruction* BacktrackToBase(const HloInstruction* instruction,
                                      BacktrackCache* cache = nullptr,
                                      int depth = 0) {
  if (cache != nullptr) {
    if (auto it = cache->base.find(instruction); it != cache->base.end()) {
      return it->second;
    }
  }
  if (depth >= kMaxOffsetEvalDepth) {
    return instruction;
  }
  KnownRangeCache* range_cache =
      cache != nullptr ? &cache->known_range : nullptr;
  const MapIdToTableOffset* map_id = cache != nullptr ? cache->map_id : nullptr;
  const HloInstruction* cur = instruction;
  std::vector<const HloInstruction*> path;

  while (true) {
    if (cache != nullptr && cur != instruction) {
      if (auto it = cache->base.find(cur); it != cache->base.end()) {
        cur = it->second;
        break;
      }
    }
    if (IsSameTypeNoop(cur) ||
        IsLosslessIntConvert(cur, range_cache, map_id, depth)) {
      if (cache != nullptr) {
        path.push_back(cur);
      }
      cur = cur->operand(0);
      continue;
    }

    if (cur->opcode() == HloOpcode::kClamp) {
      // For some clamp ops it's possible to prove they are no-ops at compile
      // time.
      std::optional<int64_t> lower_bound = GetScalarInt64Value(
          BacktrackToBase(cur->operand(0), cache, depth + 1));
      std::optional<int64_t> upper_bound = GetScalarInt64Value(
          BacktrackToBase(cur->operand(2), cache, depth + 1));
      std::optional<KnownRange> range =
          GetKnownRange(cur->operand(1), range_cache, map_id, depth + 1);
      if (lower_bound.has_value() && upper_bound.has_value() &&
          range.has_value() && range->first >= *lower_bound &&
          range->second <= *upper_bound) {
        if (cache != nullptr) {
          path.push_back(cur);
        }
        cur = cur->operand(1);
        continue;
      }
    }

    break;
  }

  if (cache != nullptr) {
    cache->base.emplace(cur, cur);
    for (const HloInstruction* node : path) {
      cache->base.emplace(node, cur);
    }
  }
  return cur;
}

// Evaluates an offset expression for a given device ID, returning the computed
// offset value. Handles multiply, clamp, subtract, convert, table lookup, and
// direct ID patterns. Returns nullopt if the expression cannot be resolved.
std::optional<int64_t> EvaluateOffset(
    const HloInstruction* expr, int64_t id, const MapIdToTableOffset& map_id,
    BacktrackCache* backtrack_cache,
    absl::flat_hash_map<const HloInstruction*, std::optional<int64_t>>*
        eval_cache,
    int depth = 0) {
  if (auto it = eval_cache->find(expr); it != eval_cache->end()) {
    return it->second;
  }
  if (depth >= kMaxOffsetEvalDepth) {
    return std::nullopt;
  }
  std::optional<int64_t> result = [&]() -> std::optional<int64_t> {
    if (!expr->shape().IsArray() ||
        !ShapeUtil::IsEffectiveScalar(expr->shape()) ||
        !primitive_util::IsIntegralType(expr->shape().element_type())) {
      return std::nullopt;
    }
    auto eval_operand = [&](const HloInstruction* operand) {
      return EvaluateOffset(BacktrackToBase(operand, backtrack_cache), id,
                            map_id, backtrack_cache, eval_cache, depth + 1);
    };
    const PrimitiveType dst_type = expr->shape().element_type();
    if (expr->opcode() == HloOpcode::kConvert ||
        expr->opcode() == HloOpcode::kBitcast) {
      if (expr->opcode() == HloOpcode::kBitcast) {
        const Shape& src_shape = expr->operand(0)->shape();
        if (!src_shape.IsArray() || !ShapeUtil::IsEffectiveScalar(src_shape) ||
            !primitive_util::IsIntegralType(src_shape.element_type()) ||
            primitive_util::BitWidth(dst_type) !=
                primitive_util::BitWidth(src_shape.element_type())) {
          return std::nullopt;
        }
      }
      std::optional<int64_t> inner = eval_operand(expr->operand(0));
      if (!inner.has_value()) {
        return std::nullopt;
      }
      return CastToIntegralType(static_cast<uint64_t>(*inner), dst_type);
    }

    if (expr->opcode() == HloOpcode::kMultiply) {
      int64_t const_operand = -1;
      if (expr->operand(0)->IsConstant()) {
        const_operand = 0;
      } else if (expr->operand(1)->IsConstant()) {
        const_operand = 1;
      } else {
        return std::nullopt;
      }
      std::optional<int64_t> multiplier =
          GetScalarInt64Value(expr->operand(const_operand));
      if (!multiplier || *multiplier == 0) {
        return std::nullopt;
      }
      std::optional<int64_t> inner =
          eval_operand(expr->operand(1 - const_operand));
      if (!inner) {
        return std::nullopt;
      }
      return CastToIntegralType(
          static_cast<uint64_t>(*inner) * static_cast<uint64_t>(*multiplier),
          dst_type);
    }

    if (expr->opcode() == HloOpcode::kClamp) {
      std::optional<int64_t> inner = eval_operand(expr->operand(1));
      if (!inner) {
        return std::nullopt;
      }
      std::optional<int64_t> lower = GetScalarInt64Value(
          BacktrackToBase(expr->operand(0), backtrack_cache));
      std::optional<int64_t> upper = GetScalarInt64Value(
          BacktrackToBase(expr->operand(2), backtrack_cache));
      if (!lower || !upper) {
        return std::nullopt;
      }
      return std::min(*upper, std::max(*inner, *lower));
    }

    if (expr->opcode() == HloOpcode::kSubtract) {
      // Structural guard matching old IsPerIdOffset: when the subtract is
      // multiply(id, const) - table_lookup(id), require both operands to
      // derive from the same id_base instruction. This prevents accepting
      // patterns where a non-provable clamp wraps one branch but not the other.
      // TODO(maggioni): Make sure this is actually needed. Its to pass existing
      // GPU tests
      const HloInstruction* lhs_base =
          BacktrackToBase(expr->operand(0), backtrack_cache);
      const HloInstruction* rhs_base =
          BacktrackToBase(expr->operand(1), backtrack_cache);
      if (lhs_base->opcode() == HloOpcode::kMultiply &&
          IsTableLookup(rhs_base)) {
        const HloInstruction* id_operand = nullptr;
        if (lhs_base->operand(0)->IsConstant()) {
          id_operand = lhs_base->operand(1);
        } else if (lhs_base->operand(1)->IsConstant()) {
          id_operand = lhs_base->operand(0);
        }
        if (id_operand) {
          const HloInstruction* id_base =
              BacktrackToBase(id_operand, backtrack_cache);
          const HloInstruction* table_idx_base =
              BacktrackToBase(rhs_base->operand(1), backtrack_cache);
          if (id_base != table_idx_base) {
            VLOG(2) << "Subtract pattern rejected: id_base mismatch between "
                       "multiply and table lookup";
            return std::nullopt;
          }
        }
      }
      std::optional<int64_t> lhs = EvaluateOffset(
          lhs_base, id, map_id, backtrack_cache, eval_cache, depth + 1);
      std::optional<int64_t> rhs = EvaluateOffset(
          rhs_base, id, map_id, backtrack_cache, eval_cache, depth + 1);
      if (!lhs || !rhs) {
        return std::nullopt;
      }
      return CastToIntegralType(
          static_cast<uint64_t>(*lhs) - static_cast<uint64_t>(*rhs), dst_type);
    }

    if (IsTableLookup(expr)) {
      int64_t table_index = GetIndexForId(expr->operand(1), id, map_id);
      if (table_index < 0) {
        return std::nullopt;
      }
      return GetTableEntry(expr->operand(0), table_index);
    }

    // Direct ID: the offset is the mapped id itself.
    int64_t mapped = map_id(expr, id);
    if (mapped >= 0) {
      return mapped;
    }

    return std::nullopt;
  }();
  eval_cache->emplace(expr, result);
  return result;
}

// Checks that `offset` used in dynamic-slice matches the sequential sharding
// across devices within the same replica group.
// Specifically, it checks if the offset for j-th device in a replica group
// is exactly equal to shard_size * j.
// `shard_size` is the dynamic_slice_sizes on split dimension.
// `group_size` is the number of devices in a replica group.
bool IsPerIdOffset(const HloInstruction* offset, int64_t shard_size,
                   const MapIdToTableOffset& map_id, int64_t group_size,
                   const HloInstruction* instruction, bool is_cross_module,
                   bool use_global_device_ids) {
  const bool iota_group = instruction->replica_groups().empty() ||
                          (is_cross_module && !use_global_device_ids);
  const int64_t num_groups =
      iota_group ? 1 : instruction->replica_groups().size();

  BacktrackCache backtrack_cache;
  backtrack_cache.map_id = &map_id;
  absl::flat_hash_map<const HloInstruction*, std::optional<int64_t>> eval_cache;
  offset = BacktrackToBase(offset, &backtrack_cache);
  for (int64_t i = 0; i < num_groups; ++i) {
    for (int64_t j = 0; j < group_size; ++j) {
      int64_t id =
          iota_group ? j : instruction->replica_groups()[i].replica_ids(j);
      eval_cache.clear();
      auto val =
          EvaluateOffset(offset, id, map_id, &backtrack_cache, &eval_cache);
      if (!val || *val != shard_size * j) {
        VLOG(2) << "Offset mismatch for device " << id << ": got "
                << (val ? absl::StrCat(*val) : "nullopt") << ", expected "
                << shard_size * j;
        return false;
      }
    }
  }
  return true;
}

std::optional<ReduceScatterSpec> SpecFromReduceScatterInstr(
    const HloInstruction* rs_instr, int64_t num_partitions,
    int64_t num_replicas, int64_t min_rank, bool is_constrain_layout,
    bool use_global_device_ids, bool is_cross_module) {
  if (rs_instr->shape().dimensions().size() < min_rank) {
    return std::nullopt;
  }
  CHECK(rs_instr->opcode() == HloOpcode::kReduceScatter);
  ReduceScatterSpec spec;
  spec.split_dim = rs_instr->dimensions(0);
  if (!is_cross_module) {
    spec.sharded_replicas = num_replicas;
    spec.group_size = rs_instr->replica_groups().empty()
                          ? num_replicas
                          : rs_instr->replica_groups()[0].replica_ids_size();
  } else if (use_global_device_ids) {
    spec.sharded_replicas = num_replicas;
    spec.sharded_partitions = num_partitions;
    spec.group_size = rs_instr->replica_groups()[0].replica_ids_size();
  } else {
    spec.sharded_partitions = num_partitions;
    spec.group_size = num_partitions;
  }
  spec.original_split_dims = {spec.split_dim};
  spec.dynamic_slice = nullptr;
  return spec;
}

int64_t GetGroupSize(bool is_cross_module, bool use_global_device_ids,
                     int64_t num_partitions, int64_t num_replicas,
                     const HloChannelInstruction* instruction) {
  if (!is_cross_module) {
    return instruction->replica_groups().empty()
               ? num_replicas
               : instruction->replica_groups()[0].replica_ids_size();
  }
  if (use_global_device_ids) {
    return instruction->replica_groups()[0].replica_ids_size();
  }
  return num_partitions;
}

MapIdToTableOffset CreateMapIdFn(bool is_cross_module,
                                 bool use_global_device_ids,
                                 int64_t num_partitions, int64_t num_replicas,
                                 const HloChannelInstruction* instruction,
                                 HloPredicate match_partition_id,
                                 HloPredicate match_replica_id) {
  if (!is_cross_module) {
    return [=](const HloInstruction* hlo, int64_t id) {
      return match_replica_id(hlo) ? id : -1;
    };
  }
  if (use_global_device_ids) {
    bool orthogonal_replicas = true;
    std::vector<int64_t> partition_id_to_index(num_partitions, -1);
    for (int64_t g = 0; g < instruction->replica_groups().size(); ++g) {
      const auto& group = instruction->replica_groups()[g];
      for (int64_t i = 0; i < group.replica_ids_size(); ++i) {
        int64_t global_id = group.replica_ids(i);
        int64_t partition_id = global_id % num_partitions;
        if (partition_id_to_index[partition_id] == -1) {
          partition_id_to_index[partition_id] = i;
          continue;
        }
        if (partition_id_to_index[partition_id] != i ||
            global_id / num_partitions !=
                group.replica_ids(0) / num_partitions) {
          orthogonal_replicas = false;
          break;
        }
      }
    }
    return [=](const HloInstruction* hlo, int64_t id) -> int64_t {
      if (match_replica_id(hlo)) {
        return num_partitions == 1 ? id : -1;
      }
      if (match_partition_id(hlo)) {
        if (num_replicas == 1) {
          return id;
        }
        return orthogonal_replicas ? id % num_partitions : -1;
      }
      auto is_replica_mul_num_partitions = [&](const HloInstruction* operand) {
        return operand->opcode() == HloOpcode::kMultiply &&
               ((operand->operand(0)->opcode() == HloOpcode::kReplicaId &&
                 operand->operand(1)->IsConstant() &&
                 GetScalarInt64Value(operand->operand(1)) == num_partitions) ||
                (operand->operand(1)->opcode() == HloOpcode::kReplicaId &&
                 operand->operand(0)->IsConstant() &&
                 GetScalarInt64Value(operand->operand(0)) == num_partitions));
      };
      if (hlo->opcode() == HloOpcode::kAdd &&
          ((match_partition_id(hlo->operand(0)) &&
            is_replica_mul_num_partitions(hlo->operand(1))) ||
           (match_partition_id(hlo->operand(1)) &&
            is_replica_mul_num_partitions(hlo->operand(0))))) {
        return id;
      }
      return -1;
    };
  }
  // is_cross_module && !use_global_device_ids
  return [=](const HloInstruction* hlo, int64_t id) {
    return match_partition_id(hlo) ? id : -1;
  };
}

}  // namespace

std::optional<ReduceScatterSpec> MatchReduceScatter(
    const HloAllReduceInstructionBase* ar, int64_t num_partitions,
    int64_t num_replicas, bool allow_multiple_split_dims,
    bool allow_intervening_reshape, int64_t min_rank,
    HloPredicate match_partition_id, HloPredicate match_replica_id,
    bool allow_intervening_bitcast, bool allow_intervening_elementwise) {
  if (ar->opcode() == HloOpcode::kReduceScatter) {
    return SpecFromReduceScatterInstr(
        ar, num_partitions, num_replicas, min_rank, ar->constrain_layout(),
        ar->use_global_device_ids(), ar->channel_id().has_value());
  }
  bool is_cross_module =
      ar->channel_id() && ar->opcode() == HloOpcode::kAllReduce;
  auto spec = MatchWithDynamicSlice(
      ar, num_partitions, num_replicas, allow_multiple_split_dims,
      allow_intervening_reshape, min_rank, match_partition_id, match_replica_id,
      ar->constrain_layout(), ar->use_global_device_ids(), is_cross_module,
      allow_intervening_bitcast, /*allow_multiple_users=*/false,
      allow_intervening_elementwise);
  return spec;
}

std::optional<ReduceScatterSpec> AllGatherDynamicSliceCancellation(
    const HloAllGatherInstruction* ag, int64_t num_partitions,
    int64_t num_replicas, bool allow_multiple_split_dims,
    bool allow_intervening_reshape, int64_t min_rank,
    HloPredicate match_partition_id, HloPredicate match_replica_id,
    bool allow_intervening_bitcast, bool allow_multiple_users) {
  bool is_cross_module =
      ag->channel_id() && ag->opcode() == HloOpcode::kAllGather;
  auto spec = MatchWithDynamicSlice(
      ag, num_partitions, num_replicas, allow_multiple_split_dims,
      allow_intervening_reshape, min_rank, match_partition_id, match_replica_id,
      ag->constrain_layout(), ag->use_global_device_ids(), is_cross_module,
      allow_intervening_bitcast, allow_multiple_users);

  if (!spec.has_value()) {
    return std::nullopt;
  }
  if (spec->dynamic_slice && spec->split_dim != ag->all_gather_dimension()) {
    VLOG(2) << "Mismatch AG and DS: AG: " << ag->ToString()
            << ", DS: " << spec->dynamic_slice->ToString()
            << ", ag_dim: " << ag->all_gather_dimension()
            << ", ds_dim: " << spec->split_dim;
    return std::nullopt;
  }
  return spec;
}

std::optional<std::pair<std::vector<ReplicaGroup>, std::vector<ReplicaGroup>>>
BuildDSSplitReplicaGroups(const HloChannelInstruction* instruction,
                          const HloInstruction* dynamic_slice,
                          int64_t split_dim, int64_t ds_factor,
                          const std::vector<ReplicaGroup>& ici_replica_groups,
                          int64_t num_partitions, int64_t num_replicas,
                          bool is_cross_module, bool use_global_device_ids,
                          HloPredicate match_partition_id,
                          HloPredicate match_replica_id) {
  // Step 1: Build device-to-shard map from the DS offset expression.
  MapIdToTableOffset map_id = CreateMapIdFn(
      is_cross_module, use_global_device_ids, num_partitions, num_replicas,
      instruction, match_partition_id, match_replica_id);

  int64_t shard_size = dynamic_slice->dynamic_slice_sizes()[split_dim];
  if (shard_size == 0) {
    return std::nullopt;
  }

  const HloInstruction* offset = dynamic_slice->operand(split_dim + 1);

  const bool iota_group = instruction->replica_groups().empty() ||
                          (is_cross_module && !use_global_device_ids);
  const int64_t num_groups =
      iota_group ? 1 : instruction->replica_groups().size();

  absl::flat_hash_map<int64_t, int64_t> shard_map;

  BacktrackCache backtrack_cache;
  backtrack_cache.map_id = &map_id;
  absl::flat_hash_map<const HloInstruction*, std::optional<int64_t>> eval_cache;
  offset = BacktrackToBase(offset, &backtrack_cache);
  for (int64_t i = 0; i < num_groups; ++i) {
    int64_t group_size =
        iota_group
            ? (is_cross_module ? num_partitions * num_replicas : num_replicas)
            : instruction->replica_groups()[i].replica_ids_size();
    for (int64_t j = 0; j < group_size; ++j) {
      int64_t id =
          iota_group ? j : instruction->replica_groups()[i].replica_ids(j);
      if (shard_map.contains(id)) {
        continue;
      }

      eval_cache.clear();
      auto offset_val =
          EvaluateOffset(offset, id, map_id, &backtrack_cache, &eval_cache);
      if (!offset_val) {
        VLOG(2) << "Failed to evaluate offset for device " << id;
        return std::nullopt;
      }

      if (*offset_val < 0 || *offset_val % shard_size != 0) {
        VLOG(2) << "Offset " << *offset_val
                << " is not a clean multiple of shard_size " << shard_size
                << " for device " << id;
        return std::nullopt;
      }
      shard_map[id] = *offset_val / shard_size;
    }
  }

  // Step 2: Build outer/inner replica groups from the shard map.
  // Outer groups (size=ds_factor): one device from each shard bucket.
  // These are used for the first RS, which scatters across shards.
  std::vector<ReplicaGroup> outer_groups;
  // Inner groups (size=local_group_size/ds_factor): all devices wanting
  // the same shard. Used for the second RS within each shard bucket.
  std::vector<ReplicaGroup> inner_groups;

  for (const auto& group : ici_replica_groups) {
    int64_t local_group_size = group.replica_ids_size();
    if (local_group_size % ds_factor != 0) {
      VLOG(2) << "local_group_size " << local_group_size
              << " not divisible by ds_factor " << ds_factor;
      return std::nullopt;
    }
    int64_t inner_group_size = local_group_size / ds_factor;

    // Bucket devices by their shard index.
    std::vector<std::vector<int64_t>> buckets(ds_factor);
    for (int64_t j = 0; j < group.replica_ids_size(); ++j) {
      int64_t dev = group.replica_ids(j);
      auto it = shard_map.find(dev);
      if (it == shard_map.end() || it->second < 0 || it->second >= ds_factor) {
        VLOG(2) << "Device " << dev << " has invalid shard index";
        return std::nullopt;
      }
      buckets[it->second].push_back(dev);
    }

    // Validate: every bucket has exactly inner_group_size devices.
    for (int64_t s = 0; s < ds_factor; ++s) {
      if (static_cast<int64_t>(buckets[s].size()) != inner_group_size) {
        VLOG(2) << "Non-uniform bucket sizes in shard assignment";
        return std::nullopt;
      }
    }

    // Outer groups (size=ds_factor): one device from each bucket.
    for (int64_t k = 0; k < inner_group_size; ++k) {
      ReplicaGroup& outer = outer_groups.emplace_back();
      for (int64_t s = 0; s < ds_factor; ++s) {
        outer.add_replica_ids(buckets[s][k]);
      }
    }

    // Inner groups (size=inner_group_size): all devices wanting same shard.
    if (inner_group_size > 1) {
      for (int64_t s = 0; s < ds_factor; ++s) {
        ReplicaGroup& inner = inner_groups.emplace_back();
        for (auto dev : buckets[s]) {
          inner.add_replica_ids(dev);
        }
      }
    }
  }

  return std::make_pair(std::move(outer_groups), std::move(inner_groups));
}
bool IsDynamicSlicingLocalDeviceFromAllGather(
    HloInstruction* ds, HloAllGatherInstruction* all_gather,
    int64_t num_partitions, int64_t num_replicas, bool is_cross_module,
    bool use_global_device_ids) {
  // Check if the user is a DynamicSlice.
  if (ds->opcode() != HloOpcode::kDynamicSlice) {
    return false;
  }

  const HloInstruction* ag_operand = all_gather->operand(0);
  int64_t all_gather_dimension = all_gather->all_gather_dimension();

  int64_t shard_size = ag_operand->shape().dimensions(all_gather_dimension);

  // The offset operand index in DynamicSlice is 1 + dimension index.
  int64_t operand_index = all_gather_dimension + 1;
  if (operand_index >= ds->operand_count()) {
    VLOG(2) << "DynamicSlice operand index is out of bounds.";
    return false;
  }
  const HloInstruction* offset_hlo = ds->operand(operand_index);

  MapIdToTableOffset map_id = CreateMapIdFn(
      is_cross_module, use_global_device_ids, num_partitions, num_replicas,
      all_gather, HloPredicateIsOp<HloOpcode::kPartitionId>,
      HloPredicateIsOp<HloOpcode::kReplicaId>);
  int64_t group_size = GetGroupSize(is_cross_module, use_global_device_ids,
                                    num_partitions, num_replicas, all_gather);

  // IsPerIdOffset checks if the offset for the j-th device (partition_id)
  // is equal to shard_size * j.
  if (IsPerIdOffset(offset_hlo, shard_size, map_id, group_size, all_gather,
                    is_cross_module, use_global_device_ids)) {
    return true;
  }
  HloInstruction* shard_size_constant;
  HloInstruction* offset_constant;
  int64_t dynamic_slice_size_in_ag_dim =
      ds->dynamic_slice_sizes()[all_gather_dimension];
  if (Match(ds, m::DynamicSlice().WithOperand(
                    operand_index,
                    m::Add(m::MultiplyAnyOrder(
                               m::Convert((m::AnyOf<HloInstruction>(
                                   m::PartitionId(), m::ReplicaId()))),
                               m::Constant(&shard_size_constant)),
                           m::Constant(&offset_constant))))) {
    std::optional<int64_t> shard_size_constant_value =
        GetScalarInt64Value(shard_size_constant);
    if (!shard_size_constant_value.has_value() ||
        shard_size_constant_value != shard_size) {
      VLOG(2) << "Constant does not match the shard size: "
              << shard_size_constant->ToString();
      return false;
    }
    std::optional<int64_t> offset_constant_value =
        GetScalarInt64Value(offset_constant);
    if (!offset_constant_value.has_value()) {
      VLOG(2) << "Offset is not a constant: " << offset_constant->ToString();
      return false;
    }
    if (*offset_constant_value + dynamic_slice_size_in_ag_dim <= shard_size) {
      return true;
    }
    VLOG(2) << "Offset is invalid for shard size: " << shard_size << " "
            << "offset_value: " << *offset_constant_value << " "
            << "dynamic_slice_size_in_ag_dim: " << dynamic_slice_size_in_ag_dim;
  }
  VLOG(2) << "The match pattern is not recognized: " << offset_hlo->ToString();
  return false;
}

std::optional<SplitDimSpec> ExtractSplitDimSpec(
    const HloInstruction& dynamic_slice, bool allow_multiple_split_dims) {
  SplitDimSpec spec;
  // First find a single dimension where the input and output of dynamic slice
  // differ.
  int num_dims = 0;
  for (int64_t dim = 0;
       dim < dynamic_slice.operand(0)->shape().dimensions().size(); ++dim) {
    if (dynamic_slice.operand(0)->shape().dimensions(dim) ==
        dynamic_slice.shape().dimensions(dim)) {
      continue;
    }
    num_dims++;
    VLOG(2) << "select dim: " << dim;
    spec.split_dim = dim;
    spec.split_dim_size = dynamic_slice.dynamic_slice_sizes()[dim];
  }
  if (spec.split_dim != -1 && num_dims == 1) {
    // No recomputation needed if dynamic-slice has unique dimension to slice.
    spec.split_dims.push_back(spec.split_dim);
    return spec;
  }
  // Recompute split dim if dynamic-slice has multiple dimensions to slice.
  spec.split_dim = -1;
  const Shape& shape = dynamic_slice.operand(0)->shape();
  for (int64_t dim = 0; dim < shape.dimensions().size(); ++dim) {
    auto offset = dynamic_slice.operand(dim + 1);
    // Skip trivial (1) dimensions or if the index is a constant 0.
    if (shape.dimensions(dim) == 1 ||
        (offset->opcode() == HloOpcode::kConstant &&
         offset->literal().IsZero({}))) {
      continue;
    }
    spec.split_dims.push_back(dim);
    if (spec.split_dim != -1) {
      if (!allow_multiple_split_dims || spec.split_dim != (dim - 1)) {
        VLOG(2) << "Only support split on consecutive dims "
                << dynamic_slice.ToString();
        return std::nullopt;
      }
      continue;
    }
    spec.split_dim = dim;
    spec.split_dim_size = dynamic_slice.dynamic_slice_sizes()[dim];
  }
  return spec;
}

std::optional<PartitionOffsetSpec> ExtractPartitionOffsetSpec(
    const HloAllGatherInstruction* ag, int64_t num_partitions) {
  VLOG(1) << "Extracting partition offset spec for: " << ag->ToString()
          << " with num_partitions = " << num_partitions;
  PartitionOffsetSpec spec;
  int64_t all_gather_shard_size =
      ag->operand(0)->shape().dimensions(ag->all_gather_dimension());
  VLOG(5) << "AG: " << ag->ToString() << ", num_partitions: " << num_partitions
          << ", all_gather_shard_size: " << all_gather_shard_size;
  if (all_gather_shard_size <= 0) {
    VLOG(5) << "AG does not have valid all gather shard size "
            << ag->ToString();
    return std::nullopt;
  }

  if (ag->replica_groups().empty()) {
    VLOG(5) << "AG " << ag->ToString()
            << " has no replica groups, assuming iota.";
    spec.per_replica_group_offsets.resize(1);
    OffsetToIdMap& offset_map = spec.per_replica_group_offsets[0];
    for (int64_t i = 0; i < num_partitions; ++i) {
      int64_t offset = i * all_gather_shard_size;
      int64_t partition_id = i;
      VLOG(5) << "  - group 0, partition_id " << partition_id << " -> offset "
              << offset;
      if (!offset_map.try_emplace(offset, partition_id).second) {
        VLOG(2) << "Duplicate offset " << offset << " in replica group 0"
                << " for partition " << partition_id << " in AG "
                << ag->ToString();
        return std::nullopt;
      }
    }
    VLOG(3) << "Successfully extracted partition offset spec for "
            << ag->ToString();
    return spec;
  }

  spec.per_replica_group_offsets.resize(ag->replica_groups().size());
  for (int64_t group_idx = 0; group_idx < ag->replica_groups().size();
       ++group_idx) {
    VLOG(5) << "Processing replica group " << group_idx;
    const auto& group = ag->replica_groups()[group_idx];
    for (int64_t replica_idx = 0; replica_idx < group.replica_ids_size();
         ++replica_idx) {
      int64_t offset = replica_idx * all_gather_shard_size;
      int64_t partition_id = group.replica_ids(replica_idx);
      VLOG(5) << "  - group " << group_idx << ", partition_id " << partition_id
              << " -> offset " << offset;
      if (spec.per_replica_group_offsets[group_idx].contains(offset)) {
        VLOG(5) << "Duplicate offset " << offset << " in replica group "
                << group_idx << " in AG " << ag->ToString();
        return std::nullopt;
      }
      spec.per_replica_group_offsets[group_idx].emplace(offset, partition_id);
    }
  }
  VLOG(10) << "Successfully extracted partition offset spec.";
  return spec;
}

std::optional<AllGatherDynamicSliceMatchSpec> MatchAllGatherDynamicSliceOffset(
    const HloAllGatherInstruction* ag, const HloInstruction* ds,
    const PartitionOffsetSpec& ag_shard_offset_spec,
    PartitionOffsetSpec& ds_offset_dest_id_spec, int64_t num_partitions) {
  AllGatherDynamicSliceMatchSpec spec;

  if (ag_shard_offset_spec.per_replica_group_offsets.size() !=
      ds_offset_dest_id_spec.per_replica_group_offsets.size()) {
    VLOG(2) << "AG " << ag->ToString() << " and DS " << ds->ToString()
            << " have different replica group sizes: "
            << ag_shard_offset_spec.per_replica_group_offsets.size() << " vs "
            << ds_offset_dest_id_spec.per_replica_group_offsets.size() << ".";
    return std::nullopt;
  }
  for (int i = 0; i < ag_shard_offset_spec.per_replica_group_offsets.size();
       ++i) {
    const OffsetToIdMap& ag_offset_map =
        ag_shard_offset_spec.per_replica_group_offsets[i];
    const OffsetToIdMap& ds_offset_map =
        ds_offset_dest_id_spec.per_replica_group_offsets[i];

    if (ag_offset_map.size() != ds_offset_map.size()) {
      VLOG(2) << "AG does not have valid partition offset spec "
              << ag->ToString() << " for replica group " << i;
      return std::nullopt;
    }
    for (const auto& [offset, src_id] : ag_offset_map) {
      auto it = ds_offset_map.find(offset);
      if (it == ds_offset_map.end()) {
        VLOG(2) << "AG does not have valid partition offset spec "
                << ag->ToString() << " for replica group " << i
                << " for DS offset " << ds->ToString();
        return std::nullopt;
      }
      spec.permutation_pairs.emplace_back(src_id, it->second);
    }
  }
  // Canonicalize into ascending (source, target) order so output is
  // deterministic across processes and independent of replica-group ordering.
  absl::c_sort(spec.permutation_pairs);
  return spec;
}

std::optional<AllGatherDynamicSliceMatchSpec>
MatchPermutedSliceAndPartitionOffset(const HloAllGatherInstruction* ag,
                                     int64_t num_partitions,
                                     int64_t num_replicas,
                                     HloPredicate match_partition_id,
                                     bool allow_multiple_users) {
  // Section 1: basic checks.
  // Only matches for multi-partition cases.
  if (num_replicas > 1 || num_partitions <= 1) {
    VLOG(2) << "Only supports single-replica, multi-partition cases, but got "
            << "num_replicas=" << num_replicas
            << ", num_partitions=" << num_partitions << ".";
    return std::nullopt;
  }

  // Only matches for COLLECTIVE_OP_GROUP_MODE_FLATTENED_ID collective mode.
  absl::StatusOr<CollectiveOpGroupMode> mode = GetCollectiveOpGroupMode(ag);

  if (!mode.ok() ||
      mode.value() !=
          CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_FLATTENED_ID) {
    VLOG(2) << "AG does not use global device ids or channel id "
            << ag->ToString();
    return std::nullopt;
  }

  // Section 2: Extract the dynamic slice using ag.
  std::optional<CollectiveUsers> collective_users =
      FindUniqueDynamicSliceUserFromCollective(
          ag, allow_multiple_users, /*allow_intervening_reshape*/ true,
          /*allow_intervening_bitcast*/ true);

  if (!collective_users.has_value() || !collective_users->dynamic_slice) {
    VLOG(2) << "AG user is not dynamic slice " << ag->ToString();
    return std::nullopt;
  }
  HloInstruction* dynamic_slice = collective_users->dynamic_slice;

  // Extract the split dim spec from ds.
  // check that we only support single split dymension.
  std::optional<SplitDimSpec> split_dim_spec =
      ExtractSplitDimSpec(*dynamic_slice, /*allow_multiple_split_dims*/ false);
  if (!split_dim_spec.has_value() || split_dim_spec->split_dims.size() > 1) {
    VLOG(2) << "Failed to extract a single split dimension from dynamic-slice "
            << dynamic_slice->ToString();
    return std::nullopt;
  }
  // Check the split dimension matches the all-gather dimension
  // and the dynamic-slice split dimension size matches
  // the all-gather shard size.
  if (split_dim_spec->split_dim != ag->all_gather_dimension() ||
      dynamic_slice->shape().dimensions(split_dim_spec->split_dim) !=
          ag->operand(0)->shape().dimensions(ag->all_gather_dimension())) {
    VLOG(2) << "AG does not have valid split dim spec " << ag->ToString()
            << " for DS " << dynamic_slice->ToString() << " on split_dim"
            << split_dim_spec->split_dim;
    return std::nullopt;
  }
  MapIdToTableOffset map_partition_id = [&](const HloInstruction* hlo,
                                            int64_t id) {
    return HloPredicateIsOp<HloOpcode::kPartitionId>(hlo) ? id : -1;
  };

  VLOG(2) << "dynamic slice: " << dynamic_slice->ToString()
          << " split dim: " << split_dim_spec->split_dim;
  // Section 3: extract the offset spec from dynamic slice and ag.
  std::optional<PartitionOffsetSpec> ds_offset_spec =
      GetIndicesSpecForDynamicSliceWithMultiply(
          ag, dynamic_slice->operand(split_dim_spec->split_dim + 1),
          map_partition_id, split_dim_spec->split_dim_size);
  if (!ds_offset_spec.has_value()) {
    VLOG(2) << "AG does not have valid indices spec " << ag->ToString()
            << " for DS " << dynamic_slice->ToString() << " on split_dim"
            << split_dim_spec->split_dim;
    return std::nullopt;
  }

  std::optional<PartitionOffsetSpec> ag_offset_spec =
      ExtractPartitionOffsetSpec(ag, num_partitions);

  if (!ag_offset_spec.has_value()) {
    VLOG(2) << "AG does not have valid partition offset spec " << ag->ToString()
            << " for num_partitions " << num_partitions;
    return std::nullopt;
  }

  // Section 4: match the offset spec from dynamic slice and ag.
  return MatchAllGatherDynamicSliceOffset(
      ag, dynamic_slice, ag_offset_spec.value(), ds_offset_spec.value(),
      num_partitions);
}

bool CheckUniformReplicaGroups(const HloChannelInstruction* instruction) {
  CHECK_NE(instruction, nullptr);
  if (instruction->replica_groups().size() <= 1) {
    return true;
  }
  const int64_t size = instruction->replica_groups().front().replica_ids_size();
  absl::Span<const ReplicaGroup> rgs = instruction->replica_groups();
  return absl::c_all_of(rgs.subspan(1), [size](const ReplicaGroup& group) {
    return group.replica_ids_size() == size;
  });
}

namespace {

// Decides whether `instruction`, an operand of `user`, is a broadcast of a
// scalar that can be re-created with a different shape. It has to have the
// dimensions of `user`: operations such as clamp and select also accept rank-0
// operands, which are not sliced together with `user`. A broadcast with
// control dependencies cannot be re-created either, as the new broadcast would
// not be ordered by them.
Decision CanRecreateScalarBroadcast(const HloInstruction* instruction,
                                    const HloInstruction* user) {
  if (instruction->opcode() != HloOpcode::kBroadcast ||
      !ShapeUtil::IsScalar(instruction->operand(0)->shape())) {
    return Decision::Forbid("not a broadcast of a scalar");
  }
  if (!ShapeUtil::SameDimensions(instruction->shape(), user->shape())) {
    return Decision::Forbid(
        "the scalar broadcast does not have the dimensions of its user");
  }
  if (instruction->HasControlDependencies()) {
    return Decision::Forbid("the scalar broadcast has control dependencies");
  }
  return Decision::Allow();
}

// Decides whether a dynamic-slice of `user` can be replaced by `user` applied
// to a dynamic-slice of `operand`. This is the case if `user` only applies a
// per-element function to `operand`: it is either a copy, or an elementwise
// operation whose remaining operands are all broadcasts of scalars to the
// dimensions of `user`.
Decision CanSliceCommuteWithUser(const HloInstruction* user,
                                 const HloInstruction* operand) {
  if (user->HasSideEffect()) {
    return Decision::Forbid("the user has side effects");
  }
  if (user->HasControlDependencies()) {
    return Decision::Forbid("the user has control dependencies");
  }
  if (!user->shape().IsArray() || user->shape().is_dynamic()) {
    return Decision::Forbid("the user does not have a static array shape");
  }
  if (!ShapeUtil::SameDimensions(user->shape(), operand->shape())) {
    return Decision::Forbid("the user changes the dimensions");
  }
  // Check the opcode instead of HloInstruction::IsElementwise(), which also
  // holds for elementwise fusions. Those cannot be re-created with a different
  // shape, as their fused computation keeps the original shapes.
  if (!HloInstruction::IsOpElementwise(user->opcode())) {
    return Decision::Forbid("the user is not an elementwise operation");
  }
  if (user->OperandIndices(operand).size() != 1) {
    return Decision::Forbid("the user consumes the operand more than once");
  }
  if (!absl::c_all_of(user->operands(), [&](const HloInstruction* other) {
        return other == operand ||
               CanRecreateScalarBroadcast(other, user).IsAllowed();
      })) {
    return Decision::Forbid(
        "another operand of the user is not a scalar broadcast with the "
        "dimensions of the user and without control dependencies");
  }
  return Decision::Allow();
}

}  // namespace

std::optional<CollectiveUsers> FindUniqueDynamicSliceUserFromCollective(
    const HloChannelInstruction* absl_nonnull instruction,
    bool allow_multiple_users, bool allow_intervening_reshape,
    bool allow_intervening_bitcast, bool allow_intervening_elementwise) {
  if (instruction->user_count() == 0) {
    VLOG(2) << "FindUniqueDynamicSliceUserFromCollective fails, No users for "
            << instruction->ToString();
    return std::nullopt;
  }

  HloInstruction* user = instruction->users()[0];
  if (allow_multiple_users) {
    for (HloInstruction* some_user : instruction->users()) {
      if ((allow_intervening_reshape &&
           some_user->opcode() == HloOpcode::kReshape) ||
          some_user->opcode() == HloOpcode::kDynamicSlice) {
        user = some_user;
        break;
      }
    }
  }

  CollectiveUsers result;
  if (allow_intervening_elementwise && instruction->user_count() == 1 &&
      !instruction->IsRoot() && instruction->shape().IsArray() &&
      !instruction->shape().is_dynamic()) {
    // Walk the chain of single-user copies and elementwise operations that
    // starts at the collective. The collective and the instructions of the
    // chain are replaced by the caller, so none of them may be the root of
    // the computation: a root stays live even if its only user is replaced.
    const HloInstruction* operand = instruction;
    while (user->opcode() != HloOpcode::kDynamicSlice) {
      Decision can_commute = CanSliceCommuteWithUser(user, operand);
      if (can_commute.IsForbidden()) {
        VLOG(2) << "FindUniqueDynamicSliceUserFromCollective cannot look "
                   "through "
                << user->name() << ": " << can_commute.Explain();
        break;
      }
      if (user->user_count() != 1 || user->IsRoot()) {
        VLOG(2) << "FindUniqueDynamicSliceUserFromCollective cannot look "
                   "through "
                << user->name() << ": user count != 1 or computation root";
        break;
      }
      result.elementwise.push_back(user);
      operand = user;
      user = user->users().front();
    }
    if (!result.elementwise.empty()) {
      // The chain has to end in a dynamic-slice that slices its last
      // instruction. A reshape or bitcast after the chain is not supported.
      if (user->opcode() != HloOpcode::kDynamicSlice ||
          user->operand(0) != operand ||
          user->OperandIndices(operand).size() != 1 ||
          user->HasControlDependencies() || user->shape().is_dynamic()) {
        VLOG(2) << "FindUniqueDynamicSliceUserFromCollective fails, the "
                   "elementwise users of "
                << instruction->name() << " do not end in a dynamic-slice";
        return std::nullopt;
      }
      result.dynamic_slice = user;
      return result;
    }
  }

  if (allow_intervening_reshape) {
    if (user->opcode() == HloOpcode::kReshape) {
      if (user->user_count() != 1) {
        VLOG(2) << "FindUniqueDynamicSliceUserFromCollective fails, Reshape "
                   "user count > 1 for "
                << user->ToString();
        return std::nullopt;
      }
      result.reshape = user;
      user = user->users().front();
    }
  }

  if (allow_intervening_bitcast) {
    if (user->opcode() == HloOpcode::kBitcast) {
      if (user->user_count() != 1) {
        VLOG(2) << "FindUniqueDynamicSliceUserFromCollective fails, Bitcast "
                   "user count > 1 for "
                << user->ToString();
        return std::nullopt;
      }
      result.bitcast = user;
      user = user->users().front();
    }
  }

  if (user->opcode() == HloOpcode::kDynamicSlice) {
    result.dynamic_slice = user;
    return result;
  }
  VLOG(2) << "FindUniqueDynamicSliceUserFromCollective fails, user is not "
             "dynamic slice, user_opcode="
          << HloOpcodeString(user->opcode()) << " user_name=" << user->name()
          << " user_shape=" << user->shape().ToString()
          << " collective=" << instruction->name();
  return std::nullopt;
}

std::optional<ReduceScatterSpec> MatchWithDynamicSlice(
    const HloChannelInstruction* instruction, int64_t num_partitions,
    int64_t num_replicas, bool allow_multiple_split_dims,
    bool allow_intervening_reshape, int64_t min_rank,
    HloPredicate match_partition_id, HloPredicate match_replica_id,
    bool is_constrain_layout, bool use_global_device_ids, bool is_cross_module,
    bool allow_intervening_bitcast, bool allow_multiple_users,
    bool allow_intervening_elementwise) {
  if (!instruction->shape().IsArray() || is_constrain_layout) {
    VLOG(2) << "MatchWithDynamicSlice fails, "
               "Unsupported_collective_or_constrain_layout "
            << instruction->ToString();
    return std::nullopt;
  }
  if (instruction->shape().dimensions().size() -
          absl::c_count(instruction->shape().dimensions(), 1) <
      min_rank) {
    VLOG(2) << "MatchWithDynamicSlice fails, Should be at least rank-"
            << min_rank << " excluding trivial dimensions "
            << instruction->ToString();
    return std::nullopt;
  }
  if (!allow_multiple_users && instruction->user_count() != 1) {
    VLOG(2) << "MatchWithDynamicSlice fails, All-gather user_count != 1 "
            << instruction->ToString();
    return std::nullopt;
  }
  if (!CheckUniformReplicaGroups(instruction)) {
    VLOG(2) << "MatchWithDynamicSlice fails, Non-uniform_replica_groups "
            << instruction->ToString();
    return std::nullopt;
  }

  std::optional<CollectiveUsers> ds_user =
      FindUniqueDynamicSliceUserFromCollective(
          instruction, allow_multiple_users, allow_intervening_reshape,
          allow_intervening_bitcast, allow_intervening_elementwise);

  if (!ds_user.has_value()) {
    VLOG(2)
        << "MatchWithDynamicSlice fails, AG or AR user is not dynamic slice "
        << instruction->ToString();
    return std::nullopt;
  }

  HloInstruction* user = ds_user->dynamic_slice;
  HloInstruction* reshape = ds_user->reshape;

  MapIdToTableOffset map_id = CreateMapIdFn(
      is_cross_module, use_global_device_ids, num_partitions, num_replicas,
      instruction, match_partition_id, match_replica_id);
  std::optional<int64_t> optional_group_size =
      GetGroupSize(is_cross_module, use_global_device_ids, num_partitions,
                   num_replicas, instruction);
  if (!optional_group_size) {
    VLOG(2) << "MatchWithDynamicSlice fails, GetGroupSize_returned_nullopt "
            << instruction->ToString();
    return std::nullopt;
  }
  int64_t group_size = *optional_group_size;

  ReduceScatterSpec spec;
  spec.dynamic_slice = user;
  spec.intervening_elementwise = std::move(ds_user->elementwise);
  if (!is_cross_module) {
    spec.sharded_replicas = num_replicas;
  } else if (use_global_device_ids) {
    spec.sharded_replicas = num_replicas;
    spec.sharded_partitions = num_partitions;
  } else {
    // Right now all cross-partition all-reduces' subgroups refer to replicas
    // unless they use use_global_device_ids.
    if (instruction->replica_groups().size() != num_replicas ||
        instruction->replica_groups()[0].replica_ids_size() != 1) {
      VLOG(2) << "MatchWithDynamicSlice fails, Unsupported size > 1 replica "
                 "groups for cross-partition, non-global ID "
              << instruction->ToString();
      return std::nullopt;
    }
    spec.sharded_partitions = num_partitions;
  }
  if (group_size < 2) {
    VLOG(2) << "MatchWithDynamicSlice fails, Group_size < 2, nothing to do "
            << instruction->ToString();
    return std::nullopt;
  }
  spec.group_size = group_size;
  CHECK_NE(user, nullptr);
  std::optional<SplitDimSpec> split_dim_spec =
      ExtractSplitDimSpec(*user, allow_multiple_split_dims);
  if (!split_dim_spec) {
    VLOG(2) << "MatchWithDynamicSlice fails, ExtractSplitDimSpec_failed ds="
            << user->ToString();
    return std::nullopt;
  }
  spec.split_dim = split_dim_spec->split_dim;
  std::vector<int64_t> split_dims = std::move(split_dim_spec->split_dims);
  std::vector<int64_t> group_sizes;
  group_sizes.reserve(split_dims.size());
  for (auto dim : split_dims) {
    group_sizes.push_back(user->operand(0)->shape().dimensions(dim) /
                          user->dynamic_slice_sizes()[dim]);
  }

  if (Product(group_sizes) != group_size) {
    VLOG(2) << "MatchWithDynamicSlice fails, Group size mismatch "
            << user->ToString() << " vs " << instruction->ToString();
    return std::nullopt;
  }
  if (split_dims.size() > 1) {
    std::vector<const HloInstruction*> offsets;
    int shard_size = 1;
    for (auto dim : split_dims) {
      offsets.push_back(user->operand(dim + 1));
      shard_size *= user->dynamic_slice_sizes()[dim];
    }
    if (!IsPerIdOffsets(absl::MakeSpan(offsets), shard_size, map_id,
                        group_sizes, instruction, is_cross_module,
                        use_global_device_ids)) {
      VLOG(2) << "MatchWithDynamicSlice fails, IsPerIdOffsets() failed "
              << instruction->ToString();
      return std::nullopt;
    }
  } else {
    if (!IsPerIdOffset(user->operand(spec.split_dim + 1),
                       user->dynamic_slice_sizes()[spec.split_dim], map_id,
                       group_size, instruction, is_cross_module,
                       use_global_device_ids)) {
      VLOG(2) << "MatchWithDynamicSlice fails, IsPerIdOffset() failed "
              << instruction->ToString();
      return std::nullopt;
    }
  }

  // If there was a reshape, allow only if the split dims are left unmodified
  // by the reshape. Also rewrite the split dims so that they are in terms of
  // the shape for the all-reduce as opposed to that of the reshape.
  if (reshape) {
    std::vector<std::pair<int64_t, int64_t>> unmodified_dims =
        ShapeUtil::DimensionsUnmodifiedByReshape(reshape->operand(0)->shape(),
                                                 reshape->shape());
    // Map each unmodified output dim of reshape to the corresponding input dim.
    absl::flat_hash_map<int64_t, int64_t> unmodified_output_to_input_map;
    for (const auto& io_pair : unmodified_dims) {
      unmodified_output_to_input_map.insert({io_pair.second, io_pair.first});
    }

    bool all_split_dims_unmodified =
        absl::c_all_of(split_dims, [&](int64_t out_dim) {
          return unmodified_output_to_input_map.contains(out_dim);
        });
    if (!all_split_dims_unmodified) {
      VLOG(2) << "MatchWithDynamicSlice fails, Split dimensions are modified "
                 "by reshape";
      return std::nullopt;
    }

    // rewrite the split dim and original_split_dims to be in terms of the
    // shape of the all-reduce.
    spec.split_dim = unmodified_output_to_input_map.at(spec.split_dim);
    for (int64_t& split_dim : split_dims) {
      split_dim = unmodified_output_to_input_map.at(split_dim);
    }
  }

  spec.original_split_dims = split_dims;
  return spec;
}

// Generates a new PartitionOffsetSpec where the offsets are multiplied by the
// multiplier in `offset_type` arithmetic. Returns nullopt if multiplication
// overflows U64 > INT64_MAX or produces duplicate offsets within a group.
std::optional<PartitionOffsetSpec> GenerateMultipliedPartitionOffsetSpec(
    const PartitionOffsetSpec& offset_partition_spec, int64_t multiplier,
    PrimitiveType offset_type) {
  PartitionOffsetSpec multiplied_indices_spec;
  multiplied_indices_spec.per_replica_group_offsets.resize(
      offset_partition_spec.per_replica_group_offsets.size());
  for (int64_t rg_idx = 0;
       rg_idx < offset_partition_spec.per_replica_group_offsets.size();
       ++rg_idx) {
    for (const auto& [offset, partition_id] :
         offset_partition_spec.per_replica_group_offsets[rg_idx]) {
      std::optional<int64_t> multiplied_offset = CastToIntegralType(
          static_cast<uint64_t>(offset) * static_cast<uint64_t>(multiplier),
          offset_type);
      if (!multiplied_offset.has_value() ||
          !multiplied_indices_spec.per_replica_group_offsets[rg_idx]
               .try_emplace(*multiplied_offset, partition_id)
               .second) {
        return std::nullopt;
      }
    }
  }
  return multiplied_indices_spec;
}

std::optional<PartitionOffsetSpec> GetIndicesSpecForDynamicSlice(
    const HloAllGatherInstruction* absl_nonnull ag_instr,
    const HloInstruction* absl_nonnull offset_hlo,
    const std::function<int64_t(const HloInstruction*, int64_t)>& map_id) {
  if (!ag_instr || !offset_hlo) {
    return std::nullopt;
  }
  PartitionOffsetSpec indices_spec;
  if (ag_instr->replica_groups().empty()) {
    return std::nullopt;
  }
  indices_spec.per_replica_group_offsets.resize(
      ag_instr->replica_groups().size());

  if (!IsTableLookup(offset_hlo)) {
    return std::nullopt;
  }
  VLOG(2) << "GetIndicesSpecForDynamicSlice: offset_hlo is a table lookup, "
             "table operand: "
          << offset_hlo->operand(0)->ToString()
          << " offset_hlo: " << offset_hlo->ToString();

  while (IsSameTypeNoop(offset_hlo)) {
    offset_hlo = offset_hlo->operand(0);
  }
  CHECK_EQ(offset_hlo->opcode(), HloOpcode::kDynamicSlice);
  for (int64_t group_idx = 0; group_idx < ag_instr->replica_groups().size();
       ++group_idx) {
    const ReplicaGroup& group = ag_instr->replica_groups()[group_idx];
    for (int64_t partition_id : group.replica_ids()) {
      if (offset_hlo->operand_count() < 2) {
        VLOG(2) << "offset_hlo->operand_count() is "
                << offset_hlo->operand_count();
        return std::nullopt;
      }
      int64_t table_index =
          GetIndexForId(offset_hlo->operand(1), partition_id, map_id);
      VLOG(2) << "offset_hlo: " << offset_hlo->ToString();
      VLOG(2) << "table_index: " << table_index;
      if (offset_hlo->operand(0)->IsConstant()) {
        VLOG(2) << offset_hlo->operand(0)->literal().ToString();
      }
      if (table_index < 0) {
        VLOG(2) << "Failed to infer table index from "
                << offset_hlo->operand(1);
        return std::nullopt;
      }

      std::optional<int64_t> table_entry =
          GetTableEntry(offset_hlo->operand(0), table_index);
      if (!table_entry) {
        VLOG(2) << "table_index " << table_index << " is out of bounds.";
        return std::nullopt;
      }
      int64_t slice_offset = *table_entry;
      VLOG(2) << "slice_offset: " << slice_offset;
      if (!indices_spec.per_replica_group_offsets[group_idx]
               .try_emplace(slice_offset, partition_id)
               .second) {
        VLOG(2) << "slice_offset:" << slice_offset
                << " already exists in the map.";
        return std::nullopt;
      }
    }
  }

  return indices_spec;
}

std::optional<PartitionOffsetSpec> GetIndicesSpecForDynamicSliceWithMultiply(
    const HloAllGatherInstruction* absl_nonnull ag_instr,
    const HloInstruction* absl_nonnull offset_hlo,
    const std::function<int64_t(const HloInstruction*, int64_t)>& map_id,
    int64_t split_dim_size) {
  if (!ag_instr || !offset_hlo) {
    return std::nullopt;
  }
  if (ag_instr->replica_groups().empty()) {
    return std::nullopt;
  }
  // Traverses up the instruction graph for layout instructions.
  while (IsSameTypeNoop(offset_hlo)) {
    offset_hlo = offset_hlo->operand(0);
  }
  if (offset_hlo->opcode() == HloOpcode::kMultiply) {
    if (!ShapeUtil::IsEffectiveScalar(offset_hlo->shape())) {
      VLOG(2) << "Offset is not a scalar " << offset_hlo->ToString();
      return std::nullopt;
    }
    int64_t const_operand_idx = -1;
    if (offset_hlo->operand(0)->IsConstant()) {
      const_operand_idx = 0;
    } else if (offset_hlo->operand(1)->IsConstant()) {
      const_operand_idx = 1;
    } else {
      VLOG(2) << "Offset is not multiple(const, ...) "
              << offset_hlo->ToString();
      return std::nullopt;
    }
    std::optional<int64_t> multiplier =
        GetScalarInt64Value(offset_hlo->operand(const_operand_idx));

    if (!multiplier.has_value()) {
      VLOG(2) << "Multiplier is unknown, offset_hlo: "
              << offset_hlo->operand(const_operand_idx)->ToString();
      return std::nullopt;
    }
    if (*multiplier <= 0 || split_dim_size % *multiplier != 0) {
      VLOG(2) << "Multiplier is non-positive or cannot evenly divide "
                 "split_dim_size: "
              << split_dim_size << " multiplier: " << *multiplier
              << " offset_hlo: "
              << offset_hlo->operand(const_operand_idx)->ToString();
      return std::nullopt;
    }

    VLOG(10) << "detected valid multiplier: " << *multiplier;
    std::optional<PartitionOffsetSpec> offset_partition_spec =
        GetIndicesSpecForDynamicSlice(
            ag_instr, offset_hlo->operand(1 - const_operand_idx), map_id);
    if (!offset_partition_spec.has_value()) {
      VLOG(2) << "Failed to get indices spec for dynamic slice "
              << offset_hlo->operand(1 - const_operand_idx)->ToString();
      return std::nullopt;
    }
    return GenerateMultipliedPartitionOffsetSpec(
        offset_partition_spec.value(), *multiplier,
        offset_hlo->shape().element_type());
  }
  // Falls back to non-multiply handling when multiply is not found.
  return GetIndicesSpecForDynamicSlice(ag_instr, offset_hlo, map_id);
}

bool MatchDsPadAllGather(HloInstruction* ds_hlo, HloInstruction** pad_hlo,
                         HloInstruction** ag_hlo) {
  namespace m = ::xla::match;
  return Match(ds_hlo,
               m::DynamicSlice().WithOperand(
                   0, m::Pad(pad_hlo, m::AllGather(ag_hlo), m::Constant())));
}

const HloInstruction* FindCanonicalSendRecvStartOp(const HloInstruction* hlo) {
  CHECK(hlo->opcode() == HloOpcode::kSend ||
        hlo->opcode() == HloOpcode::kRecv ||
        hlo->opcode() == HloOpcode::kSendDone ||
        hlo->opcode() == HloOpcode::kRecvDone);
  // If the instruction is wrapped in an async computation, return
  // the instruction itself.
  if (hlo->parent()->IsAsyncComputation()) {
    return hlo;
  }

  // Find container while loop and index for the send/recv case or
  // return canonical start op directly.
  const HloInstruction* while_op = nullptr;
  int64_t i = -1;
  if (hlo->opcode() == HloOpcode::kSend || hlo->opcode() == HloOpcode::kRecv) {
    CHECK_EQ(hlo->users().size(), 1);
    const HloInstruction* unique_user = hlo->users().front();

    // Return send/recv inst directly if this is a simple send/recv
    // pair.
    if (unique_user->opcode() == HloOpcode::kSendDone ||
        unique_user->opcode() == HloOpcode::kRecvDone) {
      return hlo;
    }

    // Find while loop and index, otherwise.
    CHECK(unique_user->opcode() == HloOpcode::kTuple ||
          unique_user->opcode() == HloOpcode::kWhile);
    if (unique_user->IsRoot()) {
      // send/recv op in the loop body.
      auto maybe_while_op =
          unique_user->parent()->GetUniqueCaller(HloOpcode::kWhile);
      CHECK(maybe_while_op);
      while_op = *maybe_while_op;
      i = unique_user->operand_index(hlo);
    } else {
      // send/recv leading into the loop.
      CHECK_EQ(unique_user->users().size(), 1);
      CHECK(unique_user->users().front()->opcode() == HloOpcode::kWhile);
      while_op = unique_user->users().front();
      i = unique_user->operand_index(hlo);
    }
  }

  // Find container while loop and index for the send-done/recv-done
  // case or return canonical start op directly.
  if (hlo->opcode() == HloOpcode::kSendDone ||
      hlo->opcode() == HloOpcode::kRecvDone) {
    const HloInstruction* operand = hlo->operand(0);

    // Return send/recv hlo directly if this is a simple send/recv
    // pair.
    if (operand->opcode() == HloOpcode::kSend ||
        operand->opcode() == HloOpcode::kRecv) {
      return operand;
    }

    // Find while loop and index, otherwise.
    CHECK(operand->opcode() == HloOpcode::kGetTupleElement);
    const auto* gte = Cast<HloGetTupleElementInstruction>(operand);
    const HloInstruction* iter_tuple = operand->operand(0);
    if (iter_tuple->opcode() == HloOpcode::kParameter) {
      // send-done/recv-done in the loop body.
      CHECK(Cast<HloParameterInstruction>(iter_tuple)->parameter_number() == 0);
      auto maybe_while =
          iter_tuple->parent()->GetUniqueCaller(HloOpcode::kWhile);
      CHECK(maybe_while);
      while_op = *maybe_while;
      i = gte->tuple_index();
    } else {
      // send-done/recv-done proceeding the loop.
      CHECK(iter_tuple->opcode() == HloOpcode::kWhile);
      while_op = iter_tuple;
      i = gte->tuple_index();
    }
  }

  // Extract canonical start op from while loop's init.
  CHECK(while_op != nullptr);
  CHECK(0 <= i && i < while_op->shape().tuple_shapes().size());
  const HloInstruction* init = while_op->operand(0);
  const HloInstruction* canonical_start_op = init->operand(i);
  CHECK(canonical_start_op->opcode() == HloOpcode::kSend ||
        canonical_start_op->opcode() == HloOpcode::kRecv);
  return canonical_start_op;
}

bool IsPipelinedP2P(const HloInstruction* instruction) {
  if (auto* send_recv = DynCast<HloSendRecvInstruction>(instruction)) {
    return !send_recv->is_host_transfer() &&
           instruction->has_frontend_attribute(kSendRecvPipelineAttr);
  }
  return false;
}

}  // namespace xla
