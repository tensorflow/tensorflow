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

#include "xla/backends/cpu/collectives/packed_all_gather.h"

#include <array>
#include <cstddef>
#include <limits>
#include <optional>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"

namespace xla::cpu {
namespace {

TEST(PackedAllGatherTest, RestoresEachOperandInRankOrder) {
  constexpr size_t ranks = 4;
  std::array<char, 2> input_a{};
  std::array<char, 3> input_b{};
  std::array<char, ranks * 2> output_a{};
  std::array<char, ranks * 3> output_b{};
  const std::array buffers = {
      PackedAllGather::Buffer{input_a.data(), output_a.data(), input_a.size()},
      PackedAllGather::Buffer{nullptr, nullptr, 0},
      PackedAllGather::Buffer{input_b.data(), output_b.data(), input_b.size()},
  };
  const std::optional<PackedAllGather> layout =
      PackedAllGather::Create(buffers, ranks, 25);
  ASSERT_TRUE(layout.has_value());
  EXPECT_EQ(layout->packet_bytes(), 5);
  EXPECT_EQ(layout->receive_bytes(), 20);
  std::vector<char> packets(layout->receive_bytes());
  for (size_t rank = 0; rank < ranks; ++rank) {
    input_a.fill(static_cast<char>('a' + rank));
    input_b.fill(static_cast<char>('A' + rank));
    EXPECT_THAT(
        layout->Pack(buffers, packets.data() + rank * layout->packet_bytes()),
        absl_testing::IsOk());
  }
  EXPECT_THAT(layout->Unpack(buffers, packets.data()), absl_testing::IsOk());
  EXPECT_EQ((std::array<char, 8>{'a', 'a', 'b', 'b', 'c', 'c', 'd', 'd'}),
            output_a);
  EXPECT_EQ((std::array<char, 12>{'A', 'A', 'A', 'B', 'B', 'B', 'C', 'C', 'C',
                                  'D', 'D', 'D'}),
            output_b);
}

TEST(PackedAllGatherTest, DeclinesOverBudgetAndOverflowingPlans) {
  const std::array buffers = {
      PackedAllGather::Buffer{nullptr, nullptr, 4},
      PackedAllGather::Buffer{nullptr, nullptr, 1},
  };
  EXPECT_FALSE(PackedAllGather::Create(buffers, 4, 24).has_value());
  EXPECT_FALSE(PackedAllGather::Create(buffers, 0, 100).has_value());
  EXPECT_FALSE(
      PackedAllGather::Create(buffers, std::numeric_limits<size_t>::max(), 100)
          .has_value());
}

TEST(PackedAllGatherTest, RejectsMismatchedLayoutsAndNullBuffers) {
  std::array<char, 2> input{};
  std::array<char, 4> output{};
  const std::array buffers = {
      PackedAllGather::Buffer{input.data(), output.data(), input.size()},
  };
  const std::optional<PackedAllGather> layout =
      PackedAllGather::Create(buffers, 2, 16);
  ASSERT_TRUE(layout.has_value());

  std::vector<char> packet(layout->packet_bytes());
  std::vector<char> received(layout->receive_bytes());
  EXPECT_THAT(layout->Pack({}, packet.data()),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(layout->Unpack({}, received.data()),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(layout->Pack(buffers, nullptr),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(layout->Unpack(buffers, nullptr),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));

  const std::array wrong_size = {
      PackedAllGather::Buffer{input.data(), output.data(), 3},
  };
  EXPECT_THAT(layout->Pack(wrong_size, packet.data()),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(layout->Unpack(wrong_size, received.data()),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));

  const std::array null_input = {
      PackedAllGather::Buffer{nullptr, output.data(), 2},
  };
  EXPECT_THAT(layout->Pack(null_input, packet.data()),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));

  const std::array null_output = {
      PackedAllGather::Buffer{input.data(), nullptr, 2},
  };
  EXPECT_THAT(layout->Unpack(null_output, received.data()),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace xla::cpu
