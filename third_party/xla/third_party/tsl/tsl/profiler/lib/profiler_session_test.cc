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
#include "tsl/profiler/lib/profiler_session.h"

#include <any>
#include <atomic>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/profiler/utils/time_utils.h"
#include "xla/tsl/profiler/utils/timestamp_utils.h"
#include "tsl/profiler/lib/fake_streaming_profiler.h"
#include "tsl/profiler/lib/profiler_factory.h"
#include "tsl/profiler/lib/profiler_interface.h"
#include "tsl/profiler/protobuf/profiler_options.pb.h"
#include "tsl/profiler/protobuf/xplane.pb.h"

namespace tsl {
namespace {

using ::absl_testing::IsOk;
using ::tensorflow::ProfileOptions;
using ::tensorflow::profiler::XSpace;
using ::testing::ElementsAre;
using ::tsl::profiler::ClearRegisteredProfilersForTest;
using ::tsl::profiler::ConsumeResult;
using ::tsl::profiler::FakeStreamingProfiler;
using ::tsl::profiler::GetCurrentTimeNanos;
using ::tsl::profiler::GetSessionTimestamps;
using ::tsl::profiler::RegisterProfilerFactory;

class ProfilerSessionTest : public ::testing::Test {
 protected:
  void SetUp() override { ClearRegisteredProfilersForTest(); }
  void TearDown() override { ClearRegisteredProfilersForTest(); }

  static ProfileOptions MakeOptions(bool continuous = false) {
    ProfileOptions options = ProfilerSession::DefaultOptions();
    if (continuous) {
      (*options.mutable_advanced_configuration())["enable_continuous_profiling"]
          .set_bool_value(true);
    }
    return options;
  }

  static void Register(FakeStreamingProfiler::Options opts) {
    RegisterProfilerFactory([opts = std::move(opts)](const ProfileOptions&) {
      return std::make_unique<FakeStreamingProfiler>(opts);
    });
  }
};

TEST_F(ProfilerSessionTest, RepeatedStopPreservesFirstTimestamp) {
  for (bool continuous : {false, true}) {
    ClearRegisteredProfilersForTest();
    auto stop_calls = std::make_shared<std::atomic<int>>(0);
    Register({
        .name = "p",
        .on_stop = [stop_calls] {
          stop_calls->fetch_add(1);
          return absl::OkStatus();
        },
        .on_consume = [stop_calls]() -> absl::StatusOr<ConsumeResult> {
          if (stop_calls->load() == 0) {
            return ConsumeResult{};
          }
          return ConsumeResult{std::any(1), 64};
        },
        .on_serialize = [](std::any, XSpace* space) {
          space->add_planes()->set_name("final_plane");
          return absl::OkStatus();
        },
    });

    auto session = ProfilerSession::Create(MakeOptions(continuous));
    ASSERT_THAT(session->Status(), IsOk());
    ASSERT_THAT(session->Stop(), IsOk());
    const uint64_t after_first_stop_ns = GetCurrentTimeNanos();
    absl::SleepFor(absl::Milliseconds(2));
    EXPECT_THAT(session->Stop(), IsOk());
    EXPECT_EQ(stop_calls->load(), 1);

    XSpace space;
    if (continuous) {
      std::vector<XSpace> spaces = session->SerializeChunks();
      ASSERT_FALSE(spaces.empty());
      space = std::move(spaces.back());
    } else {
      ASSERT_THAT(session->CollectData(&space), IsOk());
    }
    auto timestamps = GetSessionTimestamps(space);
    ASSERT_TRUE(timestamps.has_value());
    EXPECT_GT(timestamps->first, 0);
    EXPECT_LE(timestamps->second, after_first_stop_ns);
  }
}

TEST_F(ProfilerSessionTest, SerializeChunksStopsLiveSessionAndAddsHostname) {
  auto stop_calls = std::make_shared<std::atomic<int>>(0);
  Register({
      .name = "p",
      .on_stop = [stop_calls] {
        stop_calls->fetch_add(1);
        return absl::OkStatus();
      },
      .on_consume = [stop_calls]() -> absl::StatusOr<ConsumeResult> {
        if (stop_calls->load() == 0) {
          return ConsumeResult{};
        }
        return ConsumeResult{std::any(1), 64};
      },
      .on_serialize = [](std::any, XSpace* space) {
        space->add_planes()->set_name("chunk_plane");
        return absl::OkStatus();
      },
  });

  ProfileOptions opts = MakeOptions(/*continuous=*/true);
  opts.set_override_hostname("worker-7");
  auto session = ProfilerSession::Create(opts);
  ASSERT_THAT(session->Status(), IsOk());

  std::vector<XSpace> spaces = session->SerializeChunks();
  EXPECT_EQ(stop_calls->load(), 1);
  ASSERT_FALSE(spaces.empty());
  for (const XSpace& space : spaces) {
    EXPECT_THAT(space.hostnames(), ElementsAre("worker-7"));
    auto timestamps = GetSessionTimestamps(space);
    ASSERT_TRUE(timestamps.has_value());
    EXPECT_GE(timestamps->second, timestamps->first);
  }
  EXPECT_THAT(ProfilerSession::Create(MakeOptions())->Status(), IsOk());
}

TEST_F(ProfilerSessionTest,
       RaiseErrorOnStartFailureDoesNotPollInContinuousMode) {
  auto consume_calls = std::make_shared<std::atomic<int>>(0);
  Register({
      .name = "healthy",
      .on_consume = [consume_calls]() -> absl::StatusOr<ConsumeResult> {
        consume_calls->fetch_add(1);
        return ConsumeResult{.data = 1, .estimated_size_bytes = 64};
      },
  });
  Register({
      .name = "failing",
      .on_start = [] { return absl::InternalError("start failed"); },
  });

  ProfileOptions opts = MakeOptions(/*continuous=*/true);
  opts.set_raise_error_on_start_failure(true);
  auto session = ProfilerSession::Create(opts);
  EXPECT_EQ(session->Status().code(), absl::StatusCode::kInternal);
  absl::SleepFor(absl::Milliseconds(20));
  EXPECT_EQ(session->Stop().code(), absl::StatusCode::kInternal);
  EXPECT_EQ(consume_calls->load(), 0);
}

TEST_F(ProfilerSessionTest, SerializeChunksReturnsEmptyWhenStatusNotOk) {
  auto collect_calls = std::make_shared<std::atomic<int>>(0);
  Register({
      .name = "failing",
      .on_start = [] { return absl::InternalError("start failed"); },
      .on_collect_data = [collect_calls](XSpace*) {
        collect_calls->fetch_add(1);
        return absl::OkStatus();
      },
  });

  ProfileOptions opts = MakeOptions(/*continuous=*/true);
  opts.set_raise_error_on_start_failure(true);
  auto session = ProfilerSession::Create(opts);
  ASSERT_EQ(session->Status().code(), absl::StatusCode::kInternal);
  EXPECT_TRUE(session->SerializeChunks().empty());
  EXPECT_EQ(collect_calls->load(), 0);
}

}  // namespace
}  // namespace tsl
