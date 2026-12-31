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
#include "xla/tsl/profiler/backends/cpu/threadpool_listener.h"

#include <any>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/synchronization/notification.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/platform/test_benchmark.h"
#include "xla/tsl/profiler/backends/cpu/traceme_recorder.h"
#include "xla/tsl/profiler/utils/time_utils.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "tsl/platform/tracing.h"
#include "tsl/profiler/lib/profiler_interface.h"
#include "tsl/profiler/lib/traceme.h"
#include "tsl/profiler/protobuf/xplane.pb.h"

namespace tsl {
namespace profiler {
namespace {

TEST(ThreadpoolListenerTest, StartAndStopWhileThreadEmitsEvents) {
  absl::Notification thread_started;
  absl::Notification stop_thread;

  std::unique_ptr<Thread> worker(
      Env::Default()->StartThread(ThreadOptions(), "event_emitter", [&]() {
        thread_started.Notify();
        while (!stop_thread.HasBeenNotified()) {
          uint64_t id = tracing::GetUniqueArg();
          tracing::RecordEvent(tracing::EventCategory::kScheduleClosure, id);
          tracing::ScopedRegion region(tracing::EventCategory::kRunClosure, id);
        }
      }));

  thread_started.WaitForNotification();

  ThreadpoolProfilerInterface listener;
  TraceMeRecorder::Start(/*level=*/1);
  EXPECT_OK(listener.Start());
  SleepForMillis(10);
  EXPECT_OK(listener.Stop());
  TraceMeRecorder::Events events = TraceMeRecorder::Stop();
  EXPECT_FALSE(events.empty());

  stop_thread.Notify();
  worker.reset();
}

std::vector<std::string> RecordThreadpoolCollectorEvents(uint64_t filter_mask) {
  TraceMeRecorder::Stop();
  TraceMeRecorder::Start(/*level=*/1, filter_mask);
  ThreadpoolEventCollector collector;
  collector.RecordEvent(/*arg=*/1);
  collector.StartRegion(/*arg=*/2);
  collector.StopRegion();
  std::vector<std::string> event_names;
  for (const auto& thread : TraceMeRecorder::Stop()) {
    for (const auto& event : thread.events) {
      event_names.push_back(event.name);
    }
  }
  return event_names;
}

TEST(ThreadpoolListenerTest, SelectiveFilterMaskSuppressesEvents) {
  constexpr uint64_t kSelectiveFilterMask =
      uint64_t{1} << kTraceMeHostEnqueueCallbackFilter;
  EXPECT_TRUE(RecordThreadpoolCollectorEvents(kSelectiveFilterMask).empty());
}

TEST(ThreadpoolListenerTest, DefaultFilterMaskCapturesEvents) {
  std::vector<std::string> event_names =
      RecordThreadpoolCollectorEvents(kTraceMeDefaultFilterMask);
  ASSERT_EQ(event_names.size(), 3);
  EXPECT_TRUE(absl::StartsWith(event_names[0], kThreadpoolListenerRecord));
  EXPECT_TRUE(absl::StartsWith(event_names[1], kThreadpoolListenerStartRegion));
  EXPECT_TRUE(absl::StartsWith(event_names[2], kThreadpoolListenerStopRegion));
}

TEST(ThreadpoolListenerTest, ErrorEmittedOnceAfterStop) {
  ThreadpoolProfilerInterface owner;
  ASSERT_TRUE(owner.Start().ok());
  ThreadpoolProfilerInterface colliding;
  ASSERT_TRUE(colliding.Start().ok());
  absl::StatusOr<ConsumeResult> before_stop = colliding.Consume();
  ASSERT_TRUE(before_stop.ok()) << before_stop.status();
  EXPECT_FALSE(before_stop->data.has_value());
  ASSERT_TRUE(colliding.Stop().ok());
  EXPECT_TRUE(ThreadpoolEventCollector::IsEnabled());
  EXPECT_EQ(colliding.Serialize(std::any{}, nullptr).code(),
            absl::StatusCode::kInvalidArgument);

  tensorflow::profiler::XSpace space;
  ASSERT_TRUE(colliding.CollectData(&space).ok());
  ASSERT_EQ(space.errors_size(), 1);
  EXPECT_TRUE(absl::StrContains(space.errors(0), "EventCollector is enabled"));

  tensorflow::profiler::XSpace repeat_space;
  ASSERT_TRUE(colliding.CollectData(&repeat_space).ok());
  EXPECT_EQ(repeat_space.errors_size(), 0);
  EXPECT_TRUE(ThreadpoolEventCollector::IsEnabled());
  ASSERT_TRUE(owner.Stop().ok());
  EXPECT_FALSE(ThreadpoolEventCollector::IsEnabled());
}

TEST(ThreadpoolListenerTest, CleanStopProducesEmptyConsumeResult) {
  ThreadpoolProfilerInterface listener;
  ASSERT_TRUE(listener.Start().ok());
  ASSERT_TRUE(listener.Stop().ok());
  EXPECT_EQ(listener.Serialize(std::any{}, nullptr).code(),
            absl::StatusCode::kInvalidArgument);

  absl::StatusOr<ConsumeResult> result = listener.Consume();
  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_FALSE(result->data.has_value());
  EXPECT_EQ(result->estimated_size_bytes, 0);
}

ThreadpoolProfilerInterface* g_listener = nullptr;

void StartListener(const benchmark::State& state) {
  TraceMeRecorder::Start(/*level=*/1);
  g_listener = new ThreadpoolProfilerInterface();
  CHECK_OK(g_listener->Start());
}

void StopListener(const benchmark::State& state) {
  CHECK_OK(g_listener->Stop());
  delete g_listener;
  g_listener = nullptr;
  TraceMeRecorder::Stop();
}

void BM_RecordEvent(benchmark::State& state) {
  for (auto _ : state) {
    tracing::RecordEvent(tracing::EventCategory::kScheduleClosure,
                         tracing::GetUniqueArg());
  }
}

BENCHMARK(BM_RecordEvent)
    ->Setup(StartListener)
    ->Teardown(StopListener)
    ->ThreadRange(1, 8);

}  // namespace
}  // namespace profiler
}  // namespace tsl
