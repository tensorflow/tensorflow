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
#include "tsl/profiler/lib/profiler_collection.h"

#include <any>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "xla/tsl/platform/test.h"
#include "tsl/profiler/lib/fake_streaming_profiler.h"
#include "tsl/profiler/lib/profiler_controller.h"
#include "tsl/profiler/lib/profiler_interface.h"
#include "tsl/profiler/protobuf/xplane.pb.h"

namespace tsl {
namespace profiler {
namespace {

using ::testing::ElementsAre;

std::unique_ptr<ProfilerInterface> MakeFake(
    FakeStreamingProfiler::Options options) {
  return std::make_unique<ProfilerController>(
      std::make_unique<FakeStreamingProfiler>(std::move(options)));
}

TEST(ProfilerCollectionTest, FailedStartDropsChildAndKeepsSurvivors) {
  bool failed_child_touched = false;
  std::vector<std::unique_ptr<ProfilerInterface>> profilers;
  profilers.push_back(MakeFake({
      .name = "bad",
      .on_start = []() { return absl::InternalError("init"); },
      .on_stop = [&]() {
        failed_child_touched = true;
        return absl::OkStatus();
      },
      .on_consume = [&]() -> absl::StatusOr<ConsumeResult> {
        failed_child_touched = true;
        return ConsumeResult{};
      },
  }));
  profilers.push_back(MakeFake({
      .name = "good",
      .on_consume = []() { return ConsumeResult{.data = std::string("good")}; },
      .on_serialize = [](std::any data, tensorflow::profiler::XSpace* space) {
        space->add_planes()->set_name(
            std::any_cast<std::string>(std::move(data)));
        return absl::OkStatus();
      },
  }));
  profilers.push_back(MakeFake({
      .name = "legacy",
      .on_collect_data = [](tensorflow::profiler::XSpace* space) {
        space->add_planes()->set_name("legacy");
        return absl::OkStatus();
      },
  }));

  ProfilerCollection collection(std::move(profilers));
  EXPECT_EQ(collection.Start().code(), absl::StatusCode::kInternal);
  ASSERT_OK_AND_ASSIGN(ConsumeResult chunk, collection.Consume());
  ASSERT_TRUE(chunk.data.has_value());

  tensorflow::profiler::XSpace space;
  ASSERT_OK(collection.Serialize(std::move(chunk.data), &space));
  ASSERT_OK(collection.Stop());
  ASSERT_OK(collection.CollectData(&space));

  EXPECT_FALSE(failed_child_touched);
  ASSERT_EQ(space.planes_size(), 2);
  EXPECT_EQ(space.planes(0).name(), "good");
  EXPECT_EQ(space.planes(1).name(), "legacy");
  EXPECT_THAT(space.errors(), ElementsAre("bad: INTERNAL: init"));
}

TEST(ProfilerCollectionTest, DeduplicatesNamedAndUnnamedErrorsAcrossCalls) {
  std::vector<std::unique_ptr<ProfilerInterface>> profilers;
  profilers.push_back(MakeFake({
      .name = "bad",
      .on_consume = []() { return absl::InternalError("io"); },
  }));
  profilers.push_back(MakeFake({
      .on_stop = []() { return absl::InternalError("stop"); },
  }));

  ProfilerCollection collection(std::move(profilers));
  ASSERT_OK(collection.Start());
  ASSERT_OK_AND_ASSIGN(ConsumeResult first, collection.Consume());
  ASSERT_TRUE(first.data.has_value());
  tensorflow::profiler::XSpace space;
  ASSERT_OK(collection.Serialize(std::move(first.data), &space));

  // Repeat identical error is deduplicated and leaves nothing new to flush.
  ASSERT_OK_AND_ASSIGN(ConsumeResult second, collection.Consume());
  EXPECT_FALSE(second.data.has_value());

  EXPECT_EQ(collection.Stop().code(), absl::StatusCode::kInternal);
  ASSERT_OK_AND_ASSIGN(ConsumeResult stop_chunk, collection.Consume());
  ASSERT_TRUE(stop_chunk.data.has_value());
  ASSERT_OK(collection.Serialize(std::move(stop_chunk.data), &space));
  EXPECT_THAT(space.errors(),
              ElementsAre("bad: INTERNAL: io", "INTERNAL: stop"));
}

TEST(ProfilerCollectionTest, CollectDataSkipsChildrenThatAnsweredConsume) {
  bool streamed_collected = false;
  bool errored_collected = false;
  std::vector<std::unique_ptr<ProfilerInterface>> profilers;
  profilers.push_back(MakeFake({
      .name = "stream",
      .on_collect_data = [&](tensorflow::profiler::XSpace*) {
        streamed_collected = true;
        return absl::OkStatus();
      },
      .on_consume = []() { return ConsumeResult{std::string("stream"), 8}; },
      .on_serialize = [](std::any data, tensorflow::profiler::XSpace* space) {
        space->add_planes()->set_name(
            std::any_cast<std::string>(std::move(data)));
        return absl::OkStatus();
      },
  }));
  profilers.push_back(MakeFake({
      .name = "read_at_stop",
      .on_collect_data = [](tensorflow::profiler::XSpace* space) {
        space->add_planes()->set_name("read_at_stop");
        return absl::OkStatus();
      },
      .on_consume = []() { return ConsumeResult{}; },
  }));
  profilers.push_back(MakeFake({
      .name = "err_stream",
      .on_collect_data = [&](tensorflow::profiler::XSpace*) {
        errored_collected = true;
        return absl::OkStatus();
      },
      .on_consume = []() { return absl::InternalError("boom"); },
  }));
  profilers.push_back(MakeFake({
      .name = "legacy",
      .on_collect_data = [](tensorflow::profiler::XSpace* space) {
        space->add_planes()->set_name("legacy");
        return absl::OkStatus();
      },
  }));

  ProfilerCollection collection(std::move(profilers));
  ASSERT_OK(collection.Start());
  ASSERT_OK_AND_ASSIGN(ConsumeResult error_chunk, collection.Consume());
  ASSERT_TRUE(error_chunk.data.has_value());
  ASSERT_OK(collection.Stop());

  tensorflow::profiler::XSpace space;
  ASSERT_OK(collection.Serialize(std::move(error_chunk.data), &space));
  ASSERT_OK(collection.CollectData(&space));
  EXPECT_FALSE(streamed_collected);
  EXPECT_FALSE(errored_collected);
  ASSERT_EQ(space.planes_size(), 3);
  EXPECT_EQ(space.planes(0).name(), "stream");
  EXPECT_EQ(space.planes(1).name(), "read_at_stop");
  EXPECT_EQ(space.planes(2).name(), "legacy");
  EXPECT_THAT(space.errors(), ElementsAre("err_stream: INTERNAL: boom"));
}

TEST(ProfilerCollectionTest, SerializeKeepsSiblingPlaneAndRecordsChildError) {
  std::vector<std::unique_ptr<ProfilerInterface>> profilers;
  profilers.push_back(MakeFake({
      .name = "good",
      .on_consume = []() { return ConsumeResult{.data = std::string("good")}; },
      .on_serialize = [](std::any data, tensorflow::profiler::XSpace* space) {
        space->add_planes()->set_name(
            std::any_cast<std::string>(std::move(data)));
        return absl::OkStatus();
      },
  }));
  profilers.push_back(MakeFake({
      .name = "bad",
      .on_consume = []() { return ConsumeResult{.data = 1}; },
      .on_serialize = [](std::any, tensorflow::profiler::XSpace*) {
        return absl::InternalError("ser");
      },
  }));

  ProfilerCollection collection(std::move(profilers));
  ASSERT_OK(collection.Start());
  ASSERT_OK_AND_ASSIGN(ConsumeResult chunk, collection.Consume());

  tensorflow::profiler::XSpace space;
  EXPECT_EQ(collection.Serialize(std::move(chunk.data), &space).code(),
            absl::StatusCode::kInternal);
  ASSERT_EQ(space.planes_size(), 1);
  EXPECT_EQ(space.planes(0).name(), "good");
  EXPECT_THAT(space.errors(), ElementsAre("bad: INTERNAL: ser"));
}

TEST(ProfilerCollectionTest, CollectDataFlushesUnconsumedErrors) {
  std::vector<std::unique_ptr<ProfilerInterface>> profilers;
  profilers.push_back(MakeFake({
      .name = "bad",
      .on_start = []() { return absl::InternalError("init"); },
  }));

  ProfilerCollection collection(std::move(profilers));
  EXPECT_EQ(collection.Start().code(), absl::StatusCode::kInternal);
  tensorflow::profiler::XSpace space;
  ASSERT_OK(collection.CollectData(&space));
  EXPECT_THAT(space.errors(), ElementsAre("bad: INTERNAL: init"));
}

TEST(ProfilerCollectionTest, CollectDataSkipsChildThatFailedStop) {
  bool bad_collected = false;
  std::vector<std::unique_ptr<ProfilerInterface>> profilers;
  profilers.push_back(MakeFake({
      .name = "bad",
      .on_stop = []() { return absl::InternalError("stop"); },
      .on_collect_data = [&](tensorflow::profiler::XSpace*) {
        bad_collected = true;
        return absl::OkStatus();
      },
  }));
  profilers.push_back(MakeFake({
      .name = "stream",
      .on_stop = []() { return absl::InternalError("stop_stream"); },
      .on_consume = []() {
        return ConsumeResult{.data = std::string("stream")};
      },
      .on_serialize = [](std::any data, tensorflow::profiler::XSpace* space) {
        space->add_planes()->set_name(
            std::any_cast<std::string>(std::move(data)));
        return absl::OkStatus();
      },
  }));

  ProfilerCollection collection(std::move(profilers));
  ASSERT_OK(collection.Start());
  EXPECT_EQ(collection.Stop().code(), absl::StatusCode::kInternal);

  tensorflow::profiler::XSpace space;
  ASSERT_OK_AND_ASSIGN(ConsumeResult chunk, collection.Consume());
  ASSERT_TRUE(chunk.data.has_value());
  ASSERT_OK(collection.Serialize(std::move(chunk.data), &space));
  ASSERT_OK(collection.CollectData(&space));

  EXPECT_FALSE(bad_collected);
  ASSERT_EQ(space.planes_size(), 1);
  EXPECT_EQ(space.planes(0).name(), "stream");
  EXPECT_THAT(space.errors(), ElementsAre("bad: INTERNAL: stop",
                                          "stream: INTERNAL: stop_stream"));
}

TEST(ProfilerCollectionTest, ConsumeSignalsErrorOnceWithoutSerialize) {
  std::vector<std::unique_ptr<ProfilerInterface>> profilers;
  profilers.push_back(MakeFake({
      .name = "bad",
      .on_consume = []() { return absl::InternalError("io"); },
  }));

  ProfilerCollection collection(std::move(profilers));
  ASSERT_OK(collection.Start());

  ASSERT_OK_AND_ASSIGN(ConsumeResult first, collection.Consume());
  ASSERT_TRUE(first.data.has_value());

  // Second Consume before any Serialize does not emit another 0-byte chunk.
  ASSERT_OK_AND_ASSIGN(ConsumeResult second, collection.Consume());
  EXPECT_FALSE(second.data.has_value());

  tensorflow::profiler::XSpace space;
  ASSERT_OK(collection.Serialize(std::move(first.data), &space));
  EXPECT_THAT(space.errors(), ElementsAre("bad: INTERNAL: io"));
}

TEST(ProfilerCollectionTest, NullSpaceRejectedBySerializeAndCollectData) {
  std::vector<std::unique_ptr<ProfilerInterface>> profilers;
  profilers.push_back(MakeFake({
      .name = "bad",
      .on_start = []() { return absl::InternalError("init"); },
  }));

  ProfilerCollection collection(std::move(profilers));
  EXPECT_EQ(collection.Start().code(), absl::StatusCode::kInternal);
  ASSERT_OK_AND_ASSIGN(ConsumeResult chunk, collection.Consume());
  ASSERT_TRUE(chunk.data.has_value());

  EXPECT_EQ(collection.Serialize(chunk.data, nullptr).code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(collection.CollectData(nullptr).code(),
            absl::StatusCode::kInvalidArgument);

  tensorflow::profiler::XSpace space;
  ASSERT_OK(collection.Serialize(std::move(chunk.data), &space));
  EXPECT_THAT(space.errors(), ElementsAre("bad: INTERNAL: init"));
}

TEST(ProfilerCollectionTest, StopReannouncesUnflushedErrorsForPostStopConsume) {
  bool idle_collected = false;
  std::vector<std::unique_ptr<ProfilerInterface>> profilers;
  profilers.push_back(MakeFake({
      .name = "bad",
      .on_start = []() { return absl::InternalError("init"); },
  }));
  profilers.push_back(MakeFake({
      .name = "idle",
      .on_collect_data = [&](tensorflow::profiler::XSpace*) {
        idle_collected = true;
        return absl::OkStatus();
      },
      .on_consume = []() { return ConsumeResult{}; },
  }));

  ProfilerCollection collection(std::move(profilers));
  EXPECT_EQ(collection.Start().code(), absl::StatusCode::kInternal);

  // Mid-run carrier chunk emitted once, then dropped (never serialized).
  ASSERT_OK_AND_ASSIGN(ConsumeResult dropped_chunk, collection.Consume());
  ASSERT_TRUE(dropped_chunk.data.has_value());
  ASSERT_OK_AND_ASSIGN(ConsumeResult mid_run_idle, collection.Consume());
  EXPECT_FALSE(mid_run_idle.data.has_value());

  // Stop re-arms unflushed errors for one post-stop Consume, and post-stop
  // Consume marks the idle streaming child as skipped for CollectData.
  ASSERT_OK(collection.Stop());
  ASSERT_OK_AND_ASSIGN(ConsumeResult post_stop_chunk, collection.Consume());
  ASSERT_TRUE(post_stop_chunk.data.has_value());
  ASSERT_OK_AND_ASSIGN(ConsumeResult second_post_stop, collection.Consume());
  EXPECT_FALSE(second_post_stop.data.has_value());

  tensorflow::profiler::XSpace space;
  ASSERT_OK(collection.Serialize(std::move(post_stop_chunk.data), &space));
  ASSERT_OK(collection.CollectData(&space));
  EXPECT_FALSE(idle_collected);
  EXPECT_THAT(space.errors(), ElementsAre("bad: INTERNAL: init"));
}

TEST(ProfilerCollectionTest, StopIsIdempotentAndPreservesChildData) {
  int stop_calls = 0;
  std::vector<std::unique_ptr<ProfilerInterface>> profilers;
  profilers.push_back(MakeFake({
      .name = "child",
      .on_stop = [&]() {
        return ++stop_calls == 1 ? absl::OkStatus()
                                 : absl::AbortedError("already stopped");
      },
      .on_collect_data = [](tensorflow::profiler::XSpace* space) {
        space->add_planes()->set_name("child");
        return absl::OkStatus();
      },
  }));

  ProfilerCollection collection(std::move(profilers));
  ASSERT_OK(collection.Start());
  ASSERT_OK(collection.Stop());
  ASSERT_OK(collection.Stop());

  tensorflow::profiler::XSpace space;
  ASSERT_OK(collection.CollectData(&space));
  EXPECT_EQ(stop_calls, 1);
  ASSERT_EQ(space.planes_size(), 1);
  EXPECT_EQ(space.planes(0).name(), "child");
  EXPECT_TRUE(space.errors().empty());
}

}  // namespace
}  // namespace profiler
}  // namespace tsl
