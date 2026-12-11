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

#include "xla/tsl/util/sorted_range.h"

#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/util/sorted_range_internal.h"

namespace tsl {
namespace {

TEST(SortedRangeTest, SortedRangeVector) {
  std::vector<int> v = {3, 1, 4, 1, 5, 9};
  std::vector<int> sorted;
  for (int x : SortedRange(v)) {
    sorted.push_back(x);
  }
  EXPECT_EQ(sorted, std::vector<int>({1, 1, 3, 4, 5, 9}));
}

TEST(SortedRangeTest, SortedRangeConstContainer) {
  const std::vector<int> v = {3, 1, 4, 1, 5, 9};
  std::vector<int> sorted;
  for (const int x : SortedRange(v)) {
    sorted.push_back(x);
  }
  EXPECT_EQ(sorted, std::vector<int>({1, 1, 3, 4, 5, 9}));
}

TEST(SortedRangeTest, SortedRangeModifiable) {
  std::vector<int> v = {3, 1, 4};
  for (int& x : SortedRange(v, std::less<int>())) {
    x *= 2;
  }
  EXPECT_EQ(v[0], 6);
  EXPECT_EQ(v[1], 2);
  EXPECT_EQ(v[2], 8);
}

TEST(SortedRangeTest, SortedRangeMapByKey) {
  absl::flat_hash_map<std::string, int> m = {{"c", 3}, {"a", 1}, {"b", 2}};
  std::vector<std::string> keys;
  std::vector<int> values;

  for (const auto& [key, value] : KeySortedRange(m)) {
    keys.push_back(key);
    values.push_back(value);
  }

  EXPECT_EQ(keys, std::vector<std::string>({"a", "b", "c"}));
  EXPECT_EQ(values, std::vector<int>({1, 2, 3}));
}

TEST(SortedRangeTest, EmptyContainer) {
  std::vector<int> v;
  std::vector<int> sorted;
  for (int x : SortedRange(v, std::less<int>())) {
    sorted.push_back(x);
  }
  EXPECT_TRUE(sorted.empty());
}

TEST(SortedRangeTest, SingleElement) {
  std::vector<int> v = {42};
  std::vector<int> sorted;
  for (int x : SortedRange(v, std::less<int>())) {
    sorted.push_back(x);
  }
  EXPECT_EQ(sorted, std::vector<int>({42}));
}

TEST(SortedRangeTest, CustomComparator) {
  std::vector<int> v = {3, 1, 4, 1, 5, 9};
  std::vector<int> sorted;
  for (int x : SortedRange(v, std::greater<int>())) {
    sorted.push_back(x);
  }
  EXPECT_EQ(sorted, std::vector<int>({9, 5, 4, 3, 1, 1}));
}

TEST(SortedRangeTest, Array) {
  std::array<int, 6> arr = {3, 1, 4, 1, 5, 9};
  std::vector<int> sorted;
  for (int x : SortedRange(arr, std::less<int>())) {
    sorted.push_back(x);
  }
  EXPECT_EQ(sorted, std::vector<int>({1, 1, 3, 4, 5, 9}));
}

TEST(SortedRangeTest, FlatHashSet) {
  absl::flat_hash_set<int> s = {3, 1, 4, 5, 9};
  std::vector<int> sorted;
  for (int x : SortedRange(s, std::less<int>())) {
    sorted.push_back(x);
  }
  EXPECT_EQ(sorted, std::vector<int>({1, 3, 4, 5, 9}));
}

TEST(SortedRangeTest, BTreeSet) {
  absl::btree_set<int> s = {3, 1, 4, 5, 9};
  std::vector<int> sorted;
  for (int x : SortedRange(s, std::less<int>())) {
    sorted.push_back(x);
  }
  EXPECT_EQ(sorted, std::vector<int>({1, 3, 4, 5, 9}));
}

TEST(SortedRangeTest, FlatHashMapByKey) {
  absl::flat_hash_map<std::string, int> m = {{"c", 3}, {"a", 1}, {"b", 2}};
  std::vector<std::string> keys;
  std::vector<int> values;

  for (const auto& kv : KeySortedRange(m)) {
    keys.push_back(kv.first);
    values.push_back(kv.second);
  }

  EXPECT_EQ(keys, std::vector<std::string>({"a", "b", "c"}));
  EXPECT_EQ(values, std::vector<int>({1, 2, 3}));
}

TEST(SortedRangeTest, BTreeMapByKey) {
  absl::btree_map<std::string, int> m = {{"c", 3}, {"a", 1}, {"b", 2}};
  std::vector<std::string> keys;
  std::vector<int> values;

  for (const auto& kv : KeySortedRange(m)) {
    keys.push_back(kv.first);
    values.push_back(kv.second);
  }

  EXPECT_EQ(keys, std::vector<std::string>({"a", "b", "c"}));
  EXPECT_EQ(values, std::vector<int>({1, 2, 3}));
}

TEST(SortedRangeTest, PointerLikeTraits) {
  struct PairLikeWithPointer {
    int first;
    const int* second;
  };
  struct PairLikeWithoutPointer {
    int first;
    std::string second;
  };
  struct CustomComparator {
    bool operator()(const int* a, const int* b) const { return *a < *b; }
  };
  struct CustomDeleter {
    void operator()(int* p) const { delete p; }
  };

  static_assert(internal_sorted_range::kContainsPointerLike<int*>);
  static_assert(internal_sorted_range::kContainsPointerLike<const int*>);
  static_assert(internal_sorted_range::kContainsPointerLike<int* const>);
  static_assert(internal_sorted_range::kContainsPointerLike<const int* const&>);
  static_assert(internal_sorted_range::kContainsPointerLike<void*>);
  static_assert(
      internal_sorted_range::kContainsPointerLike<std::unique_ptr<int>>);
  static_assert(internal_sorted_range::kContainsPointerLike<
                std::unique_ptr<int, CustomDeleter>>);
  static_assert(
      internal_sorted_range::kContainsPointerLike<std::shared_ptr<int>>);
  static_assert(
      internal_sorted_range::kContainsPointerLike<std::optional<int*>>);
  static_assert(
      internal_sorted_range::kContainsPointerLike<std::array<const int*, 2>>);
  static_assert(
      internal_sorted_range::kContainsPointerLike<std::vector<const int*>>);
  static_assert(internal_sorted_range::kContainsPointerLike<
                std::variant<int, const int*>>);
  static_assert(
      internal_sorted_range::kContainsPointerLike<std::pair<int*, int>>);
  static_assert(
      internal_sorted_range::kContainsPointerLike<std::pair<const int*, int>>);
  static_assert(
      internal_sorted_range::kContainsPointerLike<std::pair<int, int*>>);
  static_assert(internal_sorted_range::kContainsPointerLike<
                std::pair<int, std::optional<std::unique_ptr<int>>>>);
  static_assert(internal_sorted_range::kContainsPointerLike<
                std::pair<std::vector<const int*>, int>>);
  static_assert(
      internal_sorted_range::kContainsPointerLike<PairLikeWithPointer>);
  static_assert(internal_sorted_range::kContainsPointerLike<
                std::tuple<int, std::string, const int*>>);

  static_assert(!internal_sorted_range::kContainsPointerLike<int>);
  static_assert(!internal_sorted_range::kContainsPointerLike<const int&>);
  static_assert(!internal_sorted_range::kContainsPointerLike<std::string>);
  static_assert(
      !internal_sorted_range::kContainsPointerLike<std::optional<int>>);
  static_assert(
      !internal_sorted_range::kContainsPointerLike<std::array<int, 2>>);
  static_assert(!internal_sorted_range::kContainsPointerLike<std::vector<int>>);
  static_assert(!internal_sorted_range::kContainsPointerLike<
                std::variant<int, std::string>>);
  static_assert(!internal_sorted_range::kContainsPointerLike<
                std::pair<int, std::string>>);
  static_assert(!internal_sorted_range::kContainsPointerLike<
                std::pair<const std::string, int>>);
  static_assert(
      !internal_sorted_range::kContainsPointerLike<PairLikeWithoutPointer>);
  static_assert(!internal_sorted_range::kContainsPointerLike<
                std::tuple<int, std::string>>);
  static_assert(!internal_sorted_range::kContainsPointerLike<std::tuple<>>);

  static_assert(internal_sorted_range::kContainsPointerLike<
                internal_sorted_range::RangeValueType<
                    absl::flat_hash_set<const int*>>>);
  static_assert(internal_sorted_range::kContainsPointerLike<
                internal_sorted_range::RangeValueType<
                    absl::flat_hash_map<int*, int>>>);
  static_assert(
      internal_sorted_range::kContainsPointerLike<
          internal_sorted_range::RangeKeyType<absl::flat_hash_map<int*, int>>>);
  static_assert(internal_sorted_range::kContainsPointerLike<
                internal_sorted_range::RangeValueType<
                    const absl::flat_hash_map<int, int*>>>);
  static_assert(!internal_sorted_range::kContainsPointerLike<
                internal_sorted_range::RangeKeyType<
                    const absl::flat_hash_map<int, int*>>>);
  static_assert(internal_sorted_range::kContainsPointerLike<
                internal_sorted_range::RangeKeyType<
                    absl::flat_hash_map<std::pair<int, int*>, int>>>);
  static_assert(internal_sorted_range::kContainsPointerLike<
                internal_sorted_range::RangeKeyType<
                    absl::flat_hash_map<std::vector<const int*>, int>>>);
  static_assert(!internal_sorted_range::kContainsPointerLike<
                internal_sorted_range::RangeValueType<
                    const absl::flat_hash_map<std::string, int>>>);

  static_assert(
      internal_sorted_range::kIsStandardOrderingComparator<std::less<>>);
  static_assert(
      internal_sorted_range::kIsStandardOrderingComparator<std::less<int*>>);
  static_assert(
      internal_sorted_range::kIsStandardOrderingComparator<const std::less<>&>);
  static_assert(
      internal_sorted_range::kIsStandardOrderingComparator<std::greater<>>);
  static_assert(internal_sorted_range::kIsStandardOrderingComparator<
                std::greater<const int*>>);
  static_assert(
      !internal_sorted_range::kIsStandardOrderingComparator<CustomComparator>);
}

TEST(SortedRangeTest, SortedRangePointersWithCustomComparator) {
  int a = 30;
  int b = 10;
  int c = 20;
  absl::flat_hash_set<const int*> s = {&a, &b, &c};
  std::vector<int> values;
  for (const int* ptr : SortedRange(
           s, [](const int* lhs, const int* rhs) { return *lhs < *rhs; })) {
    values.push_back(*ptr);
  }
  EXPECT_EQ(values, std::vector<int>({10, 20, 30}));
}

TEST(SortedRangeTest, KeySortedRangeWithPointerValues) {
  int a = 10;
  int b = 20;
  int c = 30;
  const absl::flat_hash_map<int, int*> m = {{3, &c}, {1, &a}, {2, &b}};
  std::vector<int> keys;
  std::vector<int*> values;
  for (const auto& [key, value] : KeySortedRange(m)) {
    keys.push_back(key);
    values.push_back(value);
  }
  EXPECT_EQ(keys, std::vector<int>({1, 2, 3}));
  EXPECT_EQ(values, std::vector<int*>({&a, &b, &c}));
}

TEST(SortedRangeTest, SortedRangePointerKeyMapWithCustomComparator) {
  int k1 = 1;
  int k2 = 2;
  int k3 = 3;
  absl::flat_hash_map<const int*, std::string> m = {
      {&k3, "c"}, {&k1, "a"}, {&k2, "b"}};
  std::vector<int> keys;
  std::vector<std::string> values;
  for (const auto& [key, value] :
       SortedRange(m, [](const auto& lhs, const auto& rhs) {
         return *lhs.first < *rhs.first;
       })) {
    keys.push_back(*key);
    values.push_back(value);
  }
  EXPECT_EQ(keys, std::vector<int>({1, 2, 3}));
  EXPECT_EQ(values, std::vector<std::string>({"a", "b", "c"}));
}

}  // namespace
}  // namespace tsl
