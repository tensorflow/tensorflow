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
#include "tsl/profiler/lib/continuous_profiler_orchestrator.h"

#include <any>
#include <atomic>
#include <memory>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/notification.h"
#include "absl/time/time.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/test.h"
#include "tsl/profiler/lib/fake_streaming_profiler.h"
#include "tsl/profiler/lib/profiler_interface.h"
#include "tsl/profiler/protobuf/xplane.pb.h"

namespace tsl {
namespace profiler {
namespace {

using ::testing::Pointee;
using ::testing::Return;

class MockProfiler : public ProfilerInterface {
 public:
  MOCK_METHOD(absl::Status, Start, (), (override));
  MOCK_METHOD(absl::Status, Stop, (), (override));
  MOCK_METHOD(absl::Status, CollectData, (tensorflow::profiler::XSpace * space),
              (override));
  MOCK_METHOD(absl::StatusOr<ConsumeResult>, Consume, (), (override));

  absl::Status Serialize(std::any data,
                         tensorflow::profiler::XSpace* space) override {
    return SerializeMock(&data, space);
  }
  MOCK_METHOD(absl::Status, SerializeMock,
              (const std::any* data, tensorflow::profiler::XSpace* space));
};

// Custom Google Mock matcher to compare integers wrapped in std::any.
MATCHER_P(AnyEqInt, expected_value, "") {
  auto* val = std::any_cast<int>(&arg);
  return val != nullptr && *val == expected_value;
}

TEST(ContinuousProfilerOrchestratorTest,
     CircularBufferingAndCorrectSerialization) {
  auto mock_profiler = std::make_unique<MockProfiler>();
  MockProfiler* mock = mock_profiler.get();

  EXPECT_CALL(*mock, Start()).WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock, Stop()).WillOnce(Return(absl::OkStatus()));

  // Setup Consume mock to return sequential chunks with high sizes to shrink
  // the interval
  absl::Notification consumed_enough;
  std::atomic<int> consume_count(0);
  EXPECT_CALL(*mock, Consume())
      .WillRepeatedly([&]() -> absl::StatusOr<ConsumeResult> {
        int count = ++consume_count;
        if (count >= 4 && !consumed_enough.HasBeenNotified()) {
          consumed_enough.Notify();
        }
        return ConsumeResult{
            .data = std::any(count),
            .estimated_size_bytes = 600 * 1024 * 1024  // 600MB (>512MB)
        };
      });

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(mock_profiler));

  // Start orchestrator (spawns background loop)
  ASSERT_OK(orchestrator.Start());

  // Wait until we have consumed at least 4 chunks using notification.
  consumed_enough.WaitForNotification();

  // Stop orchestrator (terminates background loop)
  ASSERT_OK(orchestrator.Stop());

  // Verify polling interval remains at 2s.
  EXPECT_LE(orchestrator.polling_interval(), absl::Milliseconds(2000));

  // Verify that CollectData serializes the chunks in correct chronological
  // order!
  tensorflow::profiler::XSpace space;

  // We expect Serialize to be called for each chunk in order: 1, 2, 3...
  ::testing::InSequence seq;
  for (int i = 1; i <= consume_count; ++i) {
    EXPECT_CALL(*mock, SerializeMock(Pointee(AnyEqInt(i)), &space))
        .WillOnce(Return(absl::OkStatus()));
  }
  // And finally mock CollectData is called to collect remainder.
  EXPECT_CALL(*mock, CollectData(&space)).WillOnce(Return(absl::OkStatus()));

  // Call CollectData on the orchestrator.
  EXPECT_OK(orchestrator.CollectData(&space));
}

TEST(ContinuousProfilerOrchestratorTest, DynamicIntervalLowWatermarkScaling) {
  auto mock_profiler = std::make_unique<MockProfiler>();
  MockProfiler* mock = mock_profiler.get();

  EXPECT_CALL(*mock, Start()).WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock, Stop()).WillOnce(Return(absl::OkStatus()));

  // Consume returns a very small chunk (1MB < 5MB low watermark)
  absl::Notification first_consumed;
  EXPECT_CALL(*mock, Consume())
      .WillRepeatedly([&]() -> absl::StatusOr<ConsumeResult> {
        if (!first_consumed.HasBeenNotified()) {
          first_consumed.Notify();
        }
        return ConsumeResult{
            .data = std::any(1),
            .estimated_size_bytes = 1 * 1024 * 1024  // 1MB (<5MB)
        };
      });

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(mock_profiler));
  EXPECT_EQ(orchestrator.polling_interval(), absl::Seconds(2));  // initial

  // Start
  ASSERT_OK(orchestrator.Start());

  // Wait for the first immediate consume to run and adjust the interval
  first_consumed.WaitForNotification();

  // Stop immediately
  ASSERT_OK(orchestrator.Stop());

  // Verify interval scaled up from 2s to 4s due to low watermark!
  EXPECT_EQ(orchestrator.polling_interval(), absl::Seconds(4));
}

TEST(ContinuousProfilerOrchestratorTest, SerializeChunks) {
  auto mock_profiler = std::make_unique<MockProfiler>();
  MockProfiler* mock = mock_profiler.get();

  EXPECT_CALL(*mock, Start()).WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock, Stop()).WillOnce(Return(absl::OkStatus()));

  absl::Notification consumed_enough;
  std::atomic<int> consume_count(0);
  EXPECT_CALL(*mock, Consume())
      .WillRepeatedly([&]() -> absl::StatusOr<ConsumeResult> {
        int count = ++consume_count;
        if (count >= 2 && !consumed_enough.HasBeenNotified()) {
          consumed_enough.Notify();
        }
        return ConsumeResult{.data = std::any(count),
                             .estimated_size_bytes = 10 * 1024 * 1024};
      });

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(mock_profiler));

  ASSERT_OK(orchestrator.Start());
  consumed_enough.WaitForNotification();
  ASSERT_OK(orchestrator.Stop());

  EXPECT_CALL(*mock, SerializeMock(::testing::_, ::testing::_))
      .WillRepeatedly(Return(absl::InternalError("serialization error")));
  EXPECT_CALL(*mock, SerializeMock(Pointee(AnyEqInt(1)), ::testing::_))
      .WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock, CollectData(::testing::_))
      .WillOnce(Return(absl::OkStatus()));

  std::vector<tensorflow::profiler::XSpace> spaces =
      orchestrator.SerializeChunks();
  EXPECT_EQ(spaces.size(), consume_count.load());
}

TEST(ContinuousProfilerOrchestratorTest, CustomMemoryBudget) {
  auto mock_profiler = std::make_unique<MockProfiler>();
  ContinuousProfilerOrchestrator<ProfilerInterface> default_orchestrator(
      std::move(mock_profiler));
  EXPECT_EQ(default_orchestrator.max_buffer_bytes(), kDefaultMaxBufferBytes);

  auto mock_profiler2 = std::make_unique<MockProfiler>();
  ContinuousProfilerOrchestrator<ProfilerInterface> custom_orchestrator(
      std::move(mock_profiler2), 500 * 1024 * 1024);
  EXPECT_EQ(custom_orchestrator.max_buffer_bytes(), 500 * 1024 * 1024);
}

TEST(ContinuousProfilerOrchestratorTest, ByteBudgetAccounting) {
  auto mock_profiler = std::make_unique<MockProfiler>();
  MockProfiler* mock = mock_profiler.get();

  EXPECT_CALL(*mock, Start()).WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock, Stop()).WillOnce(Return(absl::OkStatus()));

  absl::Notification consumed_2;
  std::atomic<int> consume_count(0);
  EXPECT_CALL(*mock, Consume())
      .WillRepeatedly([&]() -> absl::StatusOr<ConsumeResult> {
        int count = ++consume_count;
        if (count <= 2) {
          if (count == 2 && !consumed_2.HasBeenNotified()) {
            consumed_2.Notify();
          }
          return ConsumeResult{
              .data = std::any(count),
              .estimated_size_bytes = 25 * 1024 * 1024,  // 25MB
          };
        }
        return absl::OutOfRangeError("End of stream");
      });

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(mock_profiler), 100 * 1024 * 1024);
  EXPECT_EQ(orchestrator.total_buffered_bytes(), 0);
  EXPECT_EQ(orchestrator.dropped_chunks_count(), 0);
  EXPECT_EQ(orchestrator.dropped_bytes_count(), 0);

  ASSERT_OK(orchestrator.Start());
  consumed_2.WaitForNotification();
  ASSERT_OK(orchestrator.Stop());

  EXPECT_EQ(orchestrator.total_buffered_bytes(), 50 * 1024 * 1024);
  EXPECT_EQ(orchestrator.dropped_chunks_count(), 0);
  EXPECT_EQ(orchestrator.dropped_bytes_count(), 0);

  std::vector<std::any> chunks = orchestrator.PopBuffer();
  EXPECT_EQ(chunks.size(), 2);
  EXPECT_EQ(orchestrator.total_buffered_bytes(), 0);
}

TEST(ContinuousProfilerOrchestratorTest, FIFOEvictionOnMemoryCap) {
  auto mock_profiler = std::make_unique<MockProfiler>();
  MockProfiler* mock = mock_profiler.get();

  EXPECT_CALL(*mock, Start()).WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock, Stop()).WillOnce(Return(absl::OkStatus()));

  absl::Notification consumed_3;
  std::atomic<int> consume_count(0);
  EXPECT_CALL(*mock, Consume())
      .WillRepeatedly([&]() -> absl::StatusOr<ConsumeResult> {
        int count = ++consume_count;
        if (count <= 3) {
          if (count == 3 && !consumed_3.HasBeenNotified()) {
            consumed_3.Notify();
          }
          return ConsumeResult{
              .data = std::any(count),
              .estimated_size_bytes = 40 * 1024 * 1024,  // 40MB
          };
        }
        return absl::OutOfRangeError("End of stream");
      });

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(mock_profiler), 100 * 1024 * 1024);  // 100MB limit

  ASSERT_OK(orchestrator.Start());
  consumed_3.WaitForNotification();
  ASSERT_OK(orchestrator.Stop());

  // Chunks: 1 (40MB), 2 (40MB), 3 (40MB). Total = 120MB > 100MB limit.
  // Chunk 1 is evicted. Retained: chunks 2 & 3 (80MB).
  EXPECT_EQ(orchestrator.total_buffered_bytes(), 80 * 1024 * 1024);
  EXPECT_EQ(orchestrator.dropped_chunks_count(), 1);
  EXPECT_EQ(orchestrator.dropped_bytes_count(), 40 * 1024 * 1024);

  DrainedBuffer drained = orchestrator.PopBufferWithTelemetry();
  ASSERT_EQ(drained.chunks.size(), 2);
  EXPECT_EQ(std::any_cast<int>(drained.chunks[0]), 2);
  EXPECT_EQ(std::any_cast<int>(drained.chunks[1]), 3);
  EXPECT_EQ(drained.cumulative_dropped_chunks, 1);
  EXPECT_EQ(drained.cumulative_dropped_bytes, 40 * 1024 * 1024);

  // Buffer is empty after drain, but cumulative drop counters persist
  EXPECT_EQ(orchestrator.total_buffered_bytes(), 0);
  EXPECT_EQ(orchestrator.dropped_chunks_count(), 1);
  EXPECT_EQ(orchestrator.dropped_bytes_count(), 40 * 1024 * 1024);
}

TEST(ContinuousProfilerOrchestratorTest, OversizedChunkRejection) {
  auto mock_profiler = std::make_unique<MockProfiler>();
  MockProfiler* mock = mock_profiler.get();

  EXPECT_CALL(*mock, Start()).WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock, Stop()).WillOnce(Return(absl::OkStatus()));

  absl::Notification consumed_1;
  std::atomic<int> consume_count(0);
  EXPECT_CALL(*mock, Consume())
      .WillRepeatedly([&]() -> absl::StatusOr<ConsumeResult> {
        int count = ++consume_count;
        if (count == 1) {
          consumed_1.Notify();
          return ConsumeResult{
              .data = std::any(count),
              .estimated_size_bytes = 60 * 1024 * 1024,  // 60MB > 50MB limit
          };
        }
        return absl::OutOfRangeError("End of stream");
      });

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(mock_profiler), 50 * 1024 * 1024);

  ASSERT_OK(orchestrator.Start());
  consumed_1.WaitForNotification();
  ASSERT_OK(orchestrator.Stop());

  EXPECT_EQ(orchestrator.total_buffered_bytes(), 0);
  EXPECT_EQ(orchestrator.dropped_chunks_count(), 1);
  EXPECT_EQ(orchestrator.dropped_bytes_count(), 60 * 1024 * 1024);
  EXPECT_TRUE(orchestrator.PopBuffer().empty());
}

TEST(ContinuousProfilerOrchestratorTest, IdleEmptyDataChunkNoOp) {
  auto mock_profiler = std::make_unique<MockProfiler>();
  MockProfiler* mock = mock_profiler.get();

  EXPECT_CALL(*mock, Start()).WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock, Stop()).WillOnce(Return(absl::OkStatus()));

  absl::Notification consumed_1;
  std::atomic<int> consume_count(0);
  EXPECT_CALL(*mock, Consume())
      .WillRepeatedly([&]() -> absl::StatusOr<ConsumeResult> {
        int count = ++consume_count;
        if (count == 1) {
          consumed_1.Notify();
          return ConsumeResult{
              .data = std::any(),  // empty data (no value)
              .estimated_size_bytes = 0,
          };
        }
        return absl::OutOfRangeError("End of stream");
      });

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(mock_profiler));

  ASSERT_OK(orchestrator.Start());
  consumed_1.WaitForNotification();
  ASSERT_OK(orchestrator.Stop());

  EXPECT_EQ(orchestrator.total_buffered_bytes(), 0);
  EXPECT_EQ(orchestrator.dropped_chunks_count(), 0);
  EXPECT_EQ(orchestrator.dropped_bytes_count(), 0);
  EXPECT_TRUE(orchestrator.PopBuffer().empty());
}

TEST(ContinuousProfilerOrchestratorTest, ZeroByteChunkWithDataIsBuffered) {
  auto mock_profiler = std::make_unique<MockProfiler>();
  MockProfiler* mock = mock_profiler.get();

  EXPECT_CALL(*mock, Start()).WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock, Stop()).WillOnce(Return(absl::OkStatus()));

  absl::Notification consumed_1;
  std::atomic<int> consume_count(0);
  EXPECT_CALL(*mock, Consume())
      .WillRepeatedly([&]() -> absl::StatusOr<ConsumeResult> {
        int count = ++consume_count;
        if (count == 1) {
          consumed_1.Notify();
          return ConsumeResult{
              .data = std::any(42),       // valid payload
              .estimated_size_bytes = 0,  // 0 estimated bytes
          };
        }
        return absl::OutOfRangeError("End of stream");
      });

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(mock_profiler));

  ASSERT_OK(orchestrator.Start());
  consumed_1.WaitForNotification();
  ASSERT_OK(orchestrator.Stop());

  EXPECT_EQ(orchestrator.total_buffered_bytes(), 0);
  EXPECT_EQ(orchestrator.dropped_chunks_count(), 0);
  EXPECT_EQ(orchestrator.dropped_bytes_count(), 0);
  std::vector<std::any> chunks = orchestrator.PopBuffer();
  ASSERT_EQ(chunks.size(), 1);
  EXPECT_EQ(std::any_cast<int>(chunks[0]), 42);
}

TEST(ContinuousProfilerOrchestratorTest, DropCountersAccuracy) {
  auto mock_profiler = std::make_unique<MockProfiler>();
  MockProfiler* mock = mock_profiler.get();

  EXPECT_CALL(*mock, Start()).WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock, Stop()).WillOnce(Return(absl::OkStatus()));

  absl::Notification consumed_3;
  std::atomic<int> consume_count(0);
  EXPECT_CALL(*mock, Consume())
      .WillRepeatedly([&]() -> absl::StatusOr<ConsumeResult> {
        int count = ++consume_count;
        if (count == 1) {
          return ConsumeResult{
              .data = std::any(1),
              .estimated_size_bytes = 60 * 1024 * 1024,  // 60MB
          };
        }
        if (count == 2) {
          return ConsumeResult{
              .data = std::any(2),
              .estimated_size_bytes = 120 * 1024 * 1024,  // 120MB (rejected)
          };
        }
        if (count == 3) {
          consumed_3.Notify();
          return ConsumeResult{
              .data = std::any(3),
              .estimated_size_bytes =
                  60 * 1024 * 1024,  // 60MB (evicts chunk 1)
          };
        }
        return absl::OutOfRangeError("End of stream");
      });

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(mock_profiler), 100 * 1024 * 1024);

  ASSERT_OK(orchestrator.Start());
  consumed_3.WaitForNotification();
  ASSERT_OK(orchestrator.Stop());

  EXPECT_EQ(orchestrator.total_buffered_bytes(), 60 * 1024 * 1024);
  EXPECT_EQ(orchestrator.dropped_chunks_count(), 2);
  EXPECT_EQ(orchestrator.dropped_bytes_count(), (120 + 60) * 1024 * 1024);

  DrainedBuffer drained = orchestrator.PopBufferWithTelemetry();
  ASSERT_EQ(drained.chunks.size(), 1);
  EXPECT_EQ(std::any_cast<int>(drained.chunks[0]), 3);
  EXPECT_EQ(drained.cumulative_dropped_chunks, 2);
  EXPECT_EQ(drained.cumulative_dropped_bytes, 180 * 1024 * 1024);
}

TEST(ContinuousProfilerOrchestratorTest, StopDrainAccounting) {
  auto mock_profiler = std::make_unique<MockProfiler>();
  MockProfiler* mock = mock_profiler.get();

  EXPECT_CALL(*mock, Start()).WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock, Stop()).WillOnce(Return(absl::OkStatus()));

  absl::Notification consumed_1;
  std::atomic<int> consume_count(0);
  EXPECT_CALL(*mock, Consume())
      .WillRepeatedly([&]() -> absl::StatusOr<ConsumeResult> {
        int count = ++consume_count;
        if (count == 1) {
          consumed_1.Notify();
          return ConsumeResult{
              .data = std::any(1),
              .estimated_size_bytes = 20 * 1024 * 1024,  // 20MB
          };
        }
        if (count == 2) {
          // Returned during Stop()
          return ConsumeResult{
              .data = std::any(2),
              .estimated_size_bytes = 30 * 1024 * 1024,  // 30MB
          };
        }
        return absl::OutOfRangeError("End of stream");
      });

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(mock_profiler), 100 * 1024 * 1024);

  ASSERT_OK(orchestrator.Start());
  consumed_1.WaitForNotification();
  ASSERT_OK(orchestrator.Stop());

  EXPECT_EQ(orchestrator.total_buffered_bytes(), 50 * 1024 * 1024);
  std::vector<std::any> chunks = orchestrator.PopBuffer();
  ASSERT_EQ(chunks.size(), 2);
  EXPECT_EQ(std::any_cast<int>(chunks[0]), 1);
  EXPECT_EQ(std::any_cast<int>(chunks[1]), 2);
}

TEST(ContinuousProfilerOrchestratorTest,
     StopJoinsPollingThreadBeforeStoppingProfiler) {
  absl::Notification consume_entered;
  absl::Notification release_consume;
  absl::Notification stop_entered;
  std::atomic<bool> in_consume{false};
  std::atomic<bool> stop_overlapped_consume{false};

  auto profiler =
      std::make_unique<FakeStreamingProfiler>(FakeStreamingProfiler::Options{
          .on_stop = [&]() {
            stop_overlapped_consume.store(in_consume.load());
            stop_entered.Notify();
            return absl::OkStatus();
          },
          .on_consume = [&]() -> absl::StatusOr<ConsumeResult> {
            if (!consume_entered.HasBeenNotified()) {
              in_consume.store(true);
              consume_entered.Notify();
              release_consume.WaitForNotification();
              in_consume.store(false);
            }
            return ConsumeResult{};
          },
      });

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(profiler));
  ASSERT_OK(orchestrator.Start());
  consume_entered.WaitForNotification();

  std::unique_ptr<tsl::Thread> stop_thread(tsl::Env::Default()->StartThread(
      tsl::ThreadOptions{}, "StopOrchestrator",
      [&]() { EXPECT_OK(orchestrator.Stop()); }));

  EXPECT_FALSE(
      stop_entered.WaitForNotificationWithTimeout(absl::Milliseconds(50)));
  release_consume.Notify();
  stop_thread.reset();
  EXPECT_TRUE(stop_entered.HasBeenNotified());
  EXPECT_FALSE(stop_overlapped_consume.load());
}

TEST(ContinuousProfilerOrchestratorTest,
     StartPollsEvenWhenProfilerStartReturnsError) {
  absl::Notification polled;
  auto profiler =
      std::make_unique<FakeStreamingProfiler>(FakeStreamingProfiler::Options{
          .on_start = []() { return absl::InternalError("one child failed"); },
          .on_consume = [&]() -> absl::StatusOr<ConsumeResult> {
            if (!polled.HasBeenNotified()) {
              polled.Notify();
              return ConsumeResult{.data = 1};
            }
            return ConsumeResult{};
          },
      });

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(profiler));
  EXPECT_EQ(orchestrator.Start().code(), absl::StatusCode::kInternal);
  polled.WaitForNotification();
  ASSERT_OK(orchestrator.Stop());
  EXPECT_EQ(orchestrator.PopBuffer().size(), 1);
}

TEST(ContinuousProfilerOrchestratorTest,
     FinalStopChunkBypassesBufferCapWithoutEvicting) {
  absl::Notification first_consumed;
  std::atomic<int> next_chunk{0};
  auto profiler =
      std::make_unique<FakeStreamingProfiler>(FakeStreamingProfiler::Options{
          .on_consume = [&]() -> absl::StatusOr<ConsumeResult> {
            int chunk_id = ++next_chunk;
            if (chunk_id == 1) {
              first_consumed.Notify();
              return ConsumeResult{.data = 1, .estimated_size_bytes = 80};
            }
            return ConsumeResult{.data = 2, .estimated_size_bytes = 200};
          },
      });

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(profiler), /*max_buffer_bytes=*/100);
  ASSERT_OK(orchestrator.Start());
  first_consumed.WaitForNotification();
  ASSERT_OK(orchestrator.Stop());

  EXPECT_EQ(orchestrator.dropped_chunks_count(), 0);
  std::vector<std::any> chunks = orchestrator.PopBuffer();
  ASSERT_EQ(chunks.size(), 2);
  EXPECT_EQ(std::any_cast<int>(chunks[0]), 1);
  EXPECT_EQ(std::any_cast<int>(chunks[1]), 2);
}

TEST(ContinuousProfilerOrchestratorTest, SerializeChunksAddsDropWarning) {
  absl::Notification first_consumed;
  std::atomic<bool> sent{false};
  auto profiler =
      std::make_unique<FakeStreamingProfiler>(FakeStreamingProfiler::Options{
          .on_collect_data = [](tensorflow::profiler::XSpace*) {
            return absl::OkStatus();
          },
          .on_consume = [&]() -> absl::StatusOr<ConsumeResult> {
            if (!sent.exchange(true)) {
              first_consumed.Notify();
              return ConsumeResult{.data = 1, .estimated_size_bytes = 100};
            }
            return ConsumeResult{};
          },
      });

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(profiler), /*max_buffer_bytes=*/50);
  ASSERT_OK(orchestrator.Start());
  first_consumed.WaitForNotification();
  ASSERT_OK(orchestrator.Stop());

  std::vector<tensorflow::profiler::XSpace> spaces =
      orchestrator.SerializeChunks();
  ASSERT_EQ(spaces.size(), 1);
  ASSERT_EQ(spaces[0].warnings_size(), 1);
  EXPECT_EQ(spaces[0].warnings(0),
            "Continuous profiling buffer overflow: dropped 1 chunk(s) (100 "
            "bytes) because buffer exceeded max limit of 50 bytes.");
}

TEST(ContinuousProfilerOrchestratorTest,
     SerializeChunksCollectsNonStreamingDataAtEnd) {
  auto profiler =
      std::make_unique<FakeStreamingProfiler>(FakeStreamingProfiler::Options{
          .on_collect_data = [](tensorflow::profiler::XSpace* space) {
            space->add_planes()->set_name("legacy");
            return absl::OkStatus();
          },
      });

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(profiler));
  ASSERT_OK(orchestrator.Start());
  ASSERT_OK(orchestrator.Stop());

  std::vector<tensorflow::profiler::XSpace> spaces =
      orchestrator.SerializeChunks();
  ASSERT_EQ(spaces.size(), 1);
  ASSERT_EQ(spaces[0].planes_size(), 1);
  EXPECT_EQ(spaces[0].planes(0).name(), "legacy");
}

TEST(ContinuousProfilerOrchestratorTest, StartFailureSkipsPollingWhenDisabled) {
  std::atomic<int> consume_calls{0};
  std::atomic<int> stop_calls{0};
  auto profiler =
      std::make_unique<FakeStreamingProfiler>(FakeStreamingProfiler::Options{
          .on_start = []() { return absl::InternalError("start failed"); },
          .on_stop = [&]() {
            stop_calls.fetch_add(1);
            return absl::OkStatus();
          },
          .on_consume = [&]() -> absl::StatusOr<ConsumeResult> {
            consume_calls.fetch_add(1);
            return ConsumeResult{.data = 1};
          },
      });

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(profiler), kDefaultMaxBufferBytes,
      /*poll_on_start_failure=*/false);
  EXPECT_EQ(orchestrator.Start().code(), absl::StatusCode::kInternal);
  EXPECT_EQ(stop_calls.load(), 1);
  ASSERT_OK(orchestrator.Stop());
  EXPECT_EQ(stop_calls.load(), 1);
  EXPECT_EQ(consume_calls.load(), 0);
  EXPECT_TRUE(orchestrator.PopBuffer().empty());
}

TEST(ContinuousProfilerOrchestratorTest,
     AddDroppedChunksWarningIfNotPresentFormatsDedupesAndHandlesNull) {
  AddDroppedChunksWarningIfNotPresent(1, 100, 50, nullptr);

  tensorflow::profiler::XSpace space;
  AddDroppedChunksWarningIfNotPresent(0, 0, 50, &space);
  EXPECT_EQ(space.warnings_size(), 0);

  AddDroppedChunksWarningIfNotPresent(2, 256, 128, &space);
  ASSERT_EQ(space.warnings_size(), 1);
  EXPECT_EQ(space.warnings(0),
            "Continuous profiling buffer overflow: dropped 2 chunk(s) (256 "
            "bytes) because buffer exceeded max limit of 128 bytes.");

  AddDroppedChunksWarningIfNotPresent(2, 256, 128, &space);
  EXPECT_EQ(space.warnings_size(), 1);
}

TEST(ContinuousProfilerOrchestratorTest, NameForwardsUnderlyingProfilerName) {
  auto profiler = std::make_unique<FakeStreamingProfiler>(
      FakeStreamingProfiler::Options{.name = "host_tracer"});
  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(profiler));
  EXPECT_EQ(orchestrator.name(), "host_tracer");
}

TEST(ContinuousProfilerOrchestratorTest, SerializeRejectsNullSpace) {
  absl::Notification first_consumed;
  std::atomic<bool> sent{false};
  auto profiler =
      std::make_unique<FakeStreamingProfiler>(FakeStreamingProfiler::Options{
          .on_consume = [&]() -> absl::StatusOr<ConsumeResult> {
            if (!sent.exchange(true)) {
              first_consumed.Notify();
              return ConsumeResult{1, 16};
            }
            return ConsumeResult{};
          },
          .on_serialize = [](std::any data,
                             tensorflow::profiler::XSpace* space) {
            space->add_planes()->set_name("ok");
            return absl::OkStatus();
          },
      });

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(profiler));
  ASSERT_OK(orchestrator.Start());
  first_consumed.WaitForNotification();
  ASSERT_OK(orchestrator.Stop());

  EXPECT_EQ(orchestrator.Serialize({}, nullptr).code(),
            absl::StatusCode::kInvalidArgument);

  tensorflow::profiler::XSpace space;
  ASSERT_OK(orchestrator.Serialize({}, &space));
  ASSERT_EQ(space.planes_size(), 1);
  EXPECT_EQ(space.planes(0).name(), "ok");
}

}  // namespace
}  // namespace profiler
}  // namespace tsl
