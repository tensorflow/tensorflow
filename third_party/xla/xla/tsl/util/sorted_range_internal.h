/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.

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

#ifndef XLA_TSL_UTIL_SORTED_RANGE_INTERNAL_H_
#define XLA_TSL_UTIL_SORTED_RANGE_INTERNAL_H_

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "absl/container/fixed_array.h"

namespace tsl {
namespace internal_sorted_range {

template <typename Range>
using RangeValueType =
    std::remove_cvref_t<decltype(*std::begin(std::declval<Range&>()))>;

template <typename Range>
using RangeKeyType =
    std::remove_cvref_t<decltype((*std::begin(std::declval<Range&>())).first)>;

template <typename T>
concept PairLike = requires(const T& t) {
  t.first;
  t.second;
};

template <typename T>
inline constexpr bool kContainsPointerLikeImpl = std::is_pointer_v<T>;

template <typename T>
inline constexpr bool kContainsPointerLike =
    kContainsPointerLikeImpl<std::remove_cvref_t<T>>;

template <typename T, typename Deleter>
inline constexpr bool kContainsPointerLikeImpl<std::unique_ptr<T, Deleter>> =
    true;

template <typename T>
inline constexpr bool kContainsPointerLikeImpl<std::shared_ptr<T>> = true;

template <typename T>
inline constexpr bool kContainsPointerLikeImpl<std::optional<T>> =
    kContainsPointerLike<T>;

template <typename T, size_t N>
inline constexpr bool kContainsPointerLikeImpl<std::array<T, N>> =
    kContainsPointerLike<T>;

template <typename T, typename Alloc>
inline constexpr bool kContainsPointerLikeImpl<std::vector<T, Alloc>> =
    kContainsPointerLike<T>;

template <typename... Ts>
inline constexpr bool kContainsPointerLikeImpl<std::tuple<Ts...>> =
    (kContainsPointerLike<Ts> || ...);

template <typename... Ts>
inline constexpr bool kContainsPointerLikeImpl<std::variant<Ts...>> =
    (kContainsPointerLike<Ts> || ...);

template <PairLike T>
inline constexpr bool kContainsPointerLikeImpl<T> =
    kContainsPointerLike<decltype(std::declval<const T&>().first)> ||
    kContainsPointerLike<decltype(std::declval<const T&>().second)>;

template <typename Compare>
inline constexpr bool kIsStandardOrderingComparatorImpl = false;

template <typename T>
inline constexpr bool kIsStandardOrderingComparatorImpl<std::less<T>> = true;

template <typename T>
inline constexpr bool kIsStandardOrderingComparatorImpl<std::greater<T>> = true;

template <typename Compare>
inline constexpr bool kIsStandardOrderingComparator =
    kIsStandardOrderingComparatorImpl<std::remove_cvref_t<Compare>>;

template <typename Range, typename Compare>
class SortedRangeImpl {
  using Pointer = decltype(&*std::begin(std::declval<Range&>()));

 public:
  SortedRangeImpl(Range& range, Compare cmp) : elements_(range.size()) {
    size_t i = 0;
    for (auto& elem : range) {
      elements_[i++] = &elem;
    }
    std::sort(elements_.begin(), elements_.end(),
              [&cmp](Pointer a, Pointer b) { return cmp(*a, *b); });
  }

  struct Iterator {
    typename absl::FixedArray<Pointer>::const_iterator it;

    bool operator==(const Iterator& other) const { return it == other.it; }
    bool operator!=(const Iterator& other) const { return it != other.it; }

    Iterator& operator++() {
      ++it;
      return *this;
    }
    decltype(auto) operator*() const { return **it; }
  };

  Iterator begin() const { return Iterator{elements_.begin()}; }
  Iterator end() const { return Iterator{elements_.end()}; }

 private:
  absl::FixedArray<Pointer> elements_;
};

}  // namespace internal_sorted_range
}  // namespace tsl

#endif  // XLA_TSL_UTIL_SORTED_RANGE_INTERNAL_H_
