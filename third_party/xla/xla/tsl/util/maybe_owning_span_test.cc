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

#include "xla/tsl/util/maybe_owning_span.h"

#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/types/span.h"

namespace tsl {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::Optional;

static_assert(!std::is_copy_constructible_v<MaybeOwningSpan<uint8_t>>);
static_assert(!std::is_copy_assignable_v<MaybeOwningSpan<uint8_t>>);
static_assert(std::is_move_constructible_v<MaybeOwningSpan<uint8_t>>);
static_assert(std::is_move_assignable_v<MaybeOwningSpan<uint8_t>>);

TEST(MaybeOwningSpanTest, BorrowedAndOwned) {
  std::vector<uint8_t> backing = {1, 2, 3, 4};
  MaybeOwningSpan<uint8_t> borrowed(absl::MakeConstSpan(backing));
  EXPECT_FALSE(borrowed.is_owned());
  EXPECT_FALSE(borrowed.empty());
  EXPECT_EQ(borrowed.data(), backing.data());
  EXPECT_EQ(borrowed.size(), 4);
  EXPECT_EQ(borrowed.span(), absl::MakeConstSpan(backing));
  EXPECT_THAT(borrowed.borrowed(), Optional(absl::MakeConstSpan(backing)));
  EXPECT_EQ(borrowed.borrowed()->data(), backing.data());
  std::vector<uint8_t> copied = std::move(borrowed).TakeOwned();
  EXPECT_EQ(copied, backing);
  EXPECT_NE(copied.data(), backing.data());

  std::vector<uint8_t> owned_vec = {5, 6, 7};
  const uint8_t* orig_ptr = owned_vec.data();
  MaybeOwningSpan<uint8_t> owned(std::move(owned_vec));
  EXPECT_TRUE(owned.is_owned());
  EXPECT_FALSE(owned.empty());
  EXPECT_EQ(owned.data(), orig_ptr);
  EXPECT_EQ(owned.size(), 3);
  EXPECT_THAT(owned.span(), ElementsAre(5, 6, 7));
  EXPECT_EQ(owned.borrowed(), std::nullopt);
  std::vector<uint8_t> moved = std::move(owned).TakeOwned();
  EXPECT_EQ(moved.data(), orig_ptr);
  EXPECT_THAT(moved, ElementsAre(5, 6, 7));
}

TEST(MaybeOwningSpanTest, Empty) {
  MaybeOwningSpan<uint8_t> empty_borrowed(absl::Span<const uint8_t>{});
  EXPECT_FALSE(empty_borrowed.is_owned());
  EXPECT_TRUE(empty_borrowed.empty());
  EXPECT_EQ(empty_borrowed.size(), 0);
  EXPECT_THAT(empty_borrowed.span(), IsEmpty());
  EXPECT_THAT(empty_borrowed.borrowed(), Optional(IsEmpty()));
  EXPECT_THAT(std::move(empty_borrowed).TakeOwned(), IsEmpty());

  MaybeOwningSpan<uint8_t> empty_owned(std::vector<uint8_t>{});
  EXPECT_TRUE(empty_owned.is_owned());
  EXPECT_TRUE(empty_owned.empty());
  EXPECT_EQ(empty_owned.size(), 0);
  EXPECT_THAT(empty_owned.span(), IsEmpty());
  EXPECT_EQ(empty_owned.borrowed(), std::nullopt);
  EXPECT_THAT(std::move(empty_owned).TakeOwned(), IsEmpty());
}

TEST(MaybeOwningSpanTest, NonTrivialElementType) {
  std::vector<std::string> backing = {"alpha", "beta"};
  MaybeOwningSpan<std::string> borrowed(absl::MakeConstSpan(backing));
  EXPECT_THAT(borrowed.span(), ElementsAre("alpha", "beta"));
  EXPECT_THAT(std::move(borrowed).TakeOwned(), ElementsAre("alpha", "beta"));

  std::vector<std::string> owned_vec = {"gamma", "delta"};
  const std::string* orig_ptr = owned_vec.data();
  MaybeOwningSpan<std::string> owned(std::move(owned_vec));
  EXPECT_EQ(owned.data(), orig_ptr);
  std::vector<std::string> moved = std::move(owned).TakeOwned();
  EXPECT_EQ(moved.data(), orig_ptr);
  EXPECT_THAT(moved, ElementsAre("gamma", "delta"));
}

}  // namespace
}  // namespace tsl
