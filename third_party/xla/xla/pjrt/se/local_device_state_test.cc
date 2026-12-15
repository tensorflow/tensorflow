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

#include "xla/pjrt/se/local_device_state.h"

#include <memory>
#include <optional>
#include <utility>
#include <variant>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/statusor.h"
#include "xla/stream_executor/host/host_executor.h"
#include "xla/stream_executor/host/host_platform.h"
#include "xla/stream_executor/host/host_stream.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"

namespace xla {
namespace {

using ::testing::VariantWith;

// A host stream that reports the priority it was created at.
class PriorityHostStream : public se::host::HostStream {
 public:
  PriorityHostStream(se::StreamExecutor* executor,
                     std::variant<se::StreamPriority, int> priority)
      : HostStream(executor), priority_(priority) {}

  std::variant<se::StreamPriority, int> priority() const override {
    return priority_;
  }

 private:
  std::variant<se::StreamPriority, int> priority_;
};

// A host executor whose streams report the priority they were created at, and
// the platform's default priority if they were created without one. The host
// platform has no stream priorities: the streams of a plain
// `se::host::HostExecutor` always report the default priority.
class PriorityHostExecutor : public se::host::HostExecutor {
 public:
  using HostExecutor::HostExecutor;

  absl::StatusOr<std::unique_ptr<se::Stream>> CreateStream(
      std::optional<std::variant<se::StreamPriority, int>> priority) override {
    return std::make_unique<PriorityHostStream>(
        this, priority.value_or(se::StreamPriority::Default));
  }
};

// Creates device states on a host device whose streams report the priority
// they were created at.
class LocalDeviceStateTest : public ::testing::Test {
 protected:
  std::unique_ptr<LocalDeviceState> MakeDeviceState(
      std::optional<LocalDeviceState::StreamOptions> stream_options) {
    return std::make_unique<LocalDeviceState>(
        &executor_, /*client=*/nullptr, LocalDeviceState::kComputeSynchronized,
        /*max_inflight_computations=*/std::nullopt, /*allow_event_reuse=*/false,
        /*use_callback_stream=*/false, /*device_ordinal=*/-1,
        std::move(stream_options));
  }

  se::host::HostPlatform platform_;
  PriorityHostExecutor executor_{&platform_, /*device_ordinal=*/0};
};

TEST_F(LocalDeviceStateTest, OneDefaultStreamWithoutStreamOptions) {
  std::unique_ptr<LocalDeviceState> state = MakeDeviceState(std::nullopt);

  EXPECT_EQ(state->num_compute_streams(), 1);
  EXPECT_THAT(state->compute_stream()->priority(),
              VariantWith<se::StreamPriority>(se::StreamPriority::Default));
  EXPECT_EQ(state->ComputeStreamForPriority(-3), state->compute_stream());
  EXPECT_EQ(state->ComputeStreamForPriority(3), state->compute_stream());
}

TEST_F(LocalDeviceStateTest, OneDefaultStreamWithoutPriorities) {
  std::unique_ptr<LocalDeviceState> state =
      MakeDeviceState(LocalDeviceState::StreamOptions{});

  EXPECT_EQ(state->num_compute_streams(), 1);
  EXPECT_THAT(state->compute_stream()->priority(),
              VariantWith<se::StreamPriority>(se::StreamPriority::Default));
  EXPECT_EQ(state->ComputeStreamForPriority(-3), state->compute_stream());
  EXPECT_EQ(state->ComputeStreamForPriority(3), state->compute_stream());
}

TEST_F(LocalDeviceStateTest, OneComputeStreamForOnePriority) {
  std::unique_ptr<LocalDeviceState> state = MakeDeviceState(
      LocalDeviceState::StreamOptions{.compute_stream_priorities = {-1}});

  EXPECT_EQ(state->num_compute_streams(), 1);
  EXPECT_THAT(state->compute_stream()->priority(), VariantWith<int>(-1));
  EXPECT_EQ(state->ComputeStreamForPriority(-3), state->compute_stream());
  EXPECT_EQ(state->ComputeStreamForPriority(3), state->compute_stream());
}

TEST_F(LocalDeviceStateTest, ComputeStreamPerDistinctPriority) {
  std::unique_ptr<LocalDeviceState> state =
      MakeDeviceState(LocalDeviceState::StreamOptions{
          .compute_stream_priorities = {-3, 0, -1, -3}});

  EXPECT_EQ(state->num_compute_streams(), 3);
  EXPECT_THAT(state->ComputeStreamForPriority(0)->priority(),
              VariantWith<int>(0));
  EXPECT_THAT(state->ComputeStreamForPriority(-1)->priority(),
              VariantWith<int>(-1));
  EXPECT_THAT(state->ComputeStreamForPriority(-3)->priority(),
              VariantWith<int>(-3));
}

TEST_F(LocalDeviceStateTest, ComputeStreamHasTheLargestPriorityValue) {
  std::unique_ptr<LocalDeviceState> state =
      MakeDeviceState(LocalDeviceState::StreamOptions{
          .compute_stream_priorities = {-3, -1, -2}});

  EXPECT_THAT(state->compute_stream()->priority(), VariantWith<int>(-1));
  EXPECT_EQ(state->compute_stream(), state->ComputeStreamForPriority(-1));
}

TEST_F(LocalDeviceStateTest, CreatesOtherStreamsAtThePriorityOfComputeStream) {
  std::unique_ptr<LocalDeviceState> state =
      MakeDeviceState(LocalDeviceState::StreamOptions{
          .compute_stream_priorities = {-3, -1, -2}});

  EXPECT_THAT(state->host_to_device_stream()->priority(), VariantWith<int>(-1));
  EXPECT_THAT(state->GetDeviceToHostStream()->priority(), VariantWith<int>(-1));
  EXPECT_THAT(state->GetFixedSizePoolUsageStream()->priority(),
              VariantWith<int>(-1));
  EXPECT_THAT(state->GetExternalReadyEventStream()->priority(),
              VariantWith<int>(-1));
  // Device-to-device streams are created at the highest priority.
  EXPECT_THAT(state->GetDeviceToDeviceStream()->priority(),
              VariantWith<se::StreamPriority>(se::StreamPriority::Highest));
}

TEST_F(LocalDeviceStateTest, ComputeStreamForPriorityReturnsTheClosestStream) {
  std::unique_ptr<LocalDeviceState> state =
      MakeDeviceState(LocalDeviceState::StreamOptions{
          .compute_stream_priorities = {0, -1, -4}});

  // Priorities beyond the created ones map to the nearest end.
  EXPECT_THAT(state->ComputeStreamForPriority(5)->priority(),
              VariantWith<int>(0));
  EXPECT_THAT(state->ComputeStreamForPriority(-9)->priority(),
              VariantWith<int>(-4));
  // Priorities between two streams map to the closer one.
  EXPECT_THAT(state->ComputeStreamForPriority(-2)->priority(),
              VariantWith<int>(-1));
  EXPECT_THAT(state->ComputeStreamForPriority(-3)->priority(),
              VariantWith<int>(-4));
}

TEST_F(LocalDeviceStateTest, ComputeStreamForPriorityReturnsTheSmallerValue) {
  std::unique_ptr<LocalDeviceState> state =
      MakeDeviceState(LocalDeviceState::StreamOptions{
          .compute_stream_priorities = {0, -2, -4}});

  EXPECT_THAT(state->ComputeStreamForPriority(-1)->priority(),
              VariantWith<int>(-2));
  EXPECT_THAT(state->ComputeStreamForPriority(-3)->priority(),
              VariantWith<int>(-4));
}

}  // namespace
}  // namespace xla
