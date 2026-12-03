/* Copyright 2025 The OpenXLA Authors.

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

#ifndef XLA_HLO_IR_HLO_ORIGINAL_VALUE_UTIL_H_
#define XLA_HLO_IR_HLO_ORIGINAL_VALUE_UTIL_H_

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_original_value.h"
#include "xla/tsl/util/sorted_range.h"

namespace xla {

// Checks if the type of the map is a matching integer map.
template <typename T>
concept IsMatchingIntegerMap =
    std::integral<typename T::key_type> &&
    std::same_as<typename T::key_type, typename T::mapped_type>;

// Copies original arrays in the source original value to the destination
// original value according to the given mapping of old to new tuple indices.
// Both original values must be non-null, and every mapped subtree of the source
// must be compatible with the destination subtree it is mapped to. A violation
// means the caller lost track of which value an element holds, which is a bug
// in the caller rather than a value that should be forgotten.
template <typename MapType>
  requires IsMatchingIntegerMap<MapType>
void CopyOriginalValue(
    const std::shared_ptr<OriginalValue>& src_original_value,
    const std::shared_ptr<OriginalValue>& dest_original_value,
    const MapType& old_to_new_tuple_idx) {
  CHECK_NE(src_original_value, nullptr);
  CHECK_NE(dest_original_value, nullptr);
  for (const auto& [old_idx, new_idx] :
       tsl::SortedRange(old_to_new_tuple_idx)) {
    CHECK_OK(dest_original_value->mutable_tree()->CopyCompatibleSubtreeFrom(
        src_original_value->tree(), {old_idx}, {new_idx}))
        << "Incompatible OriginalValue subtree when mapping from old_idx "
        << old_idx << " to new_idx " << new_idx;
  }
}

// Copies the original value of the source to the destination instruction.
// Original arrays in the source original value are rearranged in the new
// original value according to the given mapping of old to new tuple indices.
template <typename MapType>
  requires IsMatchingIntegerMap<MapType>
void CopyOriginalValue(const HloInstruction* src_instruction,
                       HloInstruction* dest_instruction,
                       const MapType& old_to_new_tuple_idx) {
  const std::shared_ptr<OriginalValue> old_original_value =
      src_instruction->original_value();
  if (!old_original_value) {
    return;
  }
  auto new_original_value = std::make_shared<xla::OriginalValue>(
      dest_instruction->shape(), old_original_value->call_hierarchy());
  CopyOriginalValue(old_original_value, new_original_value,
                    old_to_new_tuple_idx);
  dest_instruction->set_original_value(new_original_value);
}

// Copies the original value of the source to the destination instruction.
// Original arrays in the source original value are rearranged in the new
// original value according to the given vector of old to new tuple indices.
// Elements with negative values in the vector are treated as pruned/unused.
template <typename IntType>
  requires std::integral<IntType>
void CopyOriginalValue(const HloInstruction* src_instruction,
                       HloInstruction* dest_instruction,
                       const std::vector<IntType>& old_to_new_tuple_idx) {
  absl::flat_hash_map<IntType, IntType> mapping;
  for (size_t old_idx = 0; old_idx < old_to_new_tuple_idx.size(); ++old_idx) {
    if constexpr (std::is_signed_v<IntType>) {
      if (old_to_new_tuple_idx[old_idx] < 0) {
        continue;
      }
    }
    mapping[static_cast<IntType>(old_idx)] = old_to_new_tuple_idx[old_idx];
  }
  CopyOriginalValue(src_instruction, dest_instruction, mapping);
}

// Copies the original value of the source to the destination instruction if the
// shapes of the source and destination are compatible. This performs a deep
// copy if clone is set to true. Otherwise, it performs a shallow copy. Print a
// warning if the shapes are not compatible and issue_warning is set to true.
void CopyOriginalValue(const HloInstruction* src_instruction,
                       HloInstruction* dest_instruction, bool clone,
                       bool issue_warning);

// Updates the original value of `instruction` after its tuple shape was widened
// in place by appending elements to it. The original values of the existing
// elements are kept, and the appended elements are left without original
// values. Does nothing if `instruction` has no original value, or if its
// original value does not match the leading elements of its shape.
//
// REQUIRES: `instruction != nullptr`.
void AppendEmptyElementsToOriginalValue(HloInstruction* instruction);

// Removes duplicates of original value objects referenced in the module to save
// memory storage.
void DeduplicateOriginalValues(HloModule* module);
}  // namespace xla

#endif  // XLA_HLO_IR_HLO_ORIGINAL_VALUE_UTIL_H_
