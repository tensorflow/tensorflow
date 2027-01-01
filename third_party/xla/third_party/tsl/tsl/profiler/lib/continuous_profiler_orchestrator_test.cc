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
#include "absl/synchronization/blocking_counter.h"
#include "absl/synchronization/notification.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/test.h"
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

  std::vector<tensorflow::profiler::XSpace> spaces =
      orchestrator.SerializeChunks();
  EXPECT_EQ(spaces.size(), 1);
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

TEST(ContinuousProfilerOrchestratorTest, ConsumeNowWhenNotRunningIsNoOp) {
  auto mock_profiler = std::make_unique<MockProfiler>();
  MockProfiler* mock = mock_profiler.get();
  EXPECT_CALL(*mock, Consume()).Times(0);

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(mock_profiler));

  EXPECT_OK(orchestrator.ConsumeNow());
  EXPECT_TRUE(orchestrator.PopBuffer().empty());
}

TEST(ContinuousProfilerOrchestratorTest, ConsumeNowAfterStopIsNoOp) {
  auto mock_profiler = std::make_unique<MockProfiler>();
  MockProfiler* mock = mock_profiler.get();
  EXPECT_CALL(*mock, Start()).WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock, Stop()).WillOnce(Return(absl::OkStatus()));

  std::atomic<int> consume_count(0);
  EXPECT_CALL(*mock, Consume())
      .WillRepeatedly([&]() -> absl::StatusOr<ConsumeResult> {
        return ConsumeResult{
            .data = std::any(
                consume_count.fetch_add(1, std::memory_order_relaxed) + 1),
            .estimated_size_bytes = 1};
      });

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(mock_profiler));
  ASSERT_OK(orchestrator.Start());
  ASSERT_OK(orchestrator.Stop());
  orchestrator.PopBuffer();
  const int count_after_stop = consume_count.load(std::memory_order_relaxed);

  EXPECT_OK(orchestrator.ConsumeNow());
  EXPECT_EQ(consume_count.load(std::memory_order_relaxed), count_after_stop);
  EXPECT_TRUE(orchestrator.PopBuffer().empty());
}

TEST(ContinuousProfilerOrchestratorTest, ConsumeNowBuffersChunkSynchronously) {
  auto mock_profiler = std::make_unique<MockProfiler>();
  MockProfiler* mock = mock_profiler.get();
  EXPECT_CALL(*mock, Start()).WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock, Stop()).WillOnce(Return(absl::OkStatus()));

  absl::Notification first_consumed;
  std::atomic<int> consume_count(0);
  EXPECT_CALL(*mock, Consume())
      .WillRepeatedly([&]() -> absl::StatusOr<ConsumeResult> {
        int count = consume_count.fetch_add(1, std::memory_order_relaxed) + 1;
        if (!first_consumed.HasBeenNotified()) first_consumed.Notify();
        return ConsumeResult{.data = std::any(count),
                             .estimated_size_bytes = 1};
      });

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(mock_profiler));
  ASSERT_OK(orchestrator.Start());
  // Drain whatever the background thread has buffered so far.
  first_consumed.WaitForNotification();
  orchestrator.PopBuffer();

  const int before = consume_count.load(std::memory_order_relaxed);
  ASSERT_OK(orchestrator.ConsumeNow());
  const int after = consume_count.load(std::memory_order_relaxed);
  ASSERT_GT(after, before);

  // The chunk consumed by ConsumeNow() is available right away, without
  // waiting for the next background poll.
  std::vector<std::any> chunks = orchestrator.PopBuffer();
  ASSERT_FALSE(chunks.empty());
  bool found = false;
  for (const std::any& chunk : chunks) {
    int value = std::any_cast<int>(chunk);
    if (value > before && value <= after) found = true;
  }
  EXPECT_TRUE(found);

  ASSERT_OK(orchestrator.Stop());
}

TEST(ContinuousProfilerOrchestratorTest, ConsumeNowPropagatesConsumeErrors) {
  auto mock_profiler = std::make_unique<MockProfiler>();
  MockProfiler* mock = mock_profiler.get();
  EXPECT_CALL(*mock, Start()).WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock, Stop()).WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock, Consume())
      .WillRepeatedly(Return(absl::InternalError("consume failed")));

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(mock_profiler));
  ASSERT_OK(orchestrator.Start());
  EXPECT_EQ(orchestrator.ConsumeNow().code(), absl::StatusCode::kInternal);
  EXPECT_TRUE(orchestrator.PopBuffer().empty());
  EXPECT_OK(orchestrator.Stop());
}

TEST(ContinuousProfilerOrchestratorTest, ConsumeNowIgnoresUnimplemented) {
  auto mock_profiler = std::make_unique<MockProfiler>();
  MockProfiler* mock = mock_profiler.get();
  EXPECT_CALL(*mock, Start()).WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock, Stop()).WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock, Consume())
      .WillRepeatedly(Return(absl::UnimplementedError("no consume")));

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(mock_profiler));
  ASSERT_OK(orchestrator.Start());
  EXPECT_OK(orchestrator.ConsumeNow());
  EXPECT_TRUE(orchestrator.PopBuffer().empty());
  ASSERT_OK(orchestrator.Stop());
}

TEST(ContinuousProfilerOrchestratorTest, ConsumeIsNeverCalledConcurrently) {
  auto mock_profiler = std::make_unique<MockProfiler>();
  MockProfiler* mock = mock_profiler.get();
  EXPECT_CALL(*mock, Start()).WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock, Stop()).WillOnce(Return(absl::OkStatus()));

  std::atomic<int> in_flight(0);
  std::atomic<int> max_in_flight(0);
  std::atomic<int> consume_count(0);
  EXPECT_CALL(*mock, Consume())
      .WillRepeatedly([&]() -> absl::StatusOr<ConsumeResult> {
        int now = in_flight.fetch_add(1, std::memory_order_relaxed) + 1;
        int prev_max = max_in_flight.load(std::memory_order_relaxed);
        while (now > prev_max &&
               !max_in_flight.compare_exchange_weak(
                   prev_max, now, std::memory_order_relaxed)) {
        }
        absl::SleepFor(absl::Microseconds(100));
        in_flight.fetch_sub(1, std::memory_order_relaxed);
        return ConsumeResult{
            .data = std::any(
                consume_count.fetch_add(1, std::memory_order_relaxed) + 1),
            .estimated_size_bytes = 1};
      });

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(mock_profiler));
  ASSERT_OK(orchestrator.Start());
  {
    std::vector<std::unique_ptr<tsl::Thread>> threads;
    for (int t = 0; t < 4; ++t) {
      threads.emplace_back(tsl::Env::Default()->StartThread(
          tsl::ThreadOptions{}, "ConsumeNowTest", [&orchestrator]() {
            for (int i = 0; i < 50; ++i) {
              orchestrator.ConsumeNow().IgnoreError();
              orchestrator.PopBuffer();
            }
          }));
    }
  }  // Joins the threads.
  ASSERT_OK(orchestrator.Stop());

  // Concurrent ConsumeNow() calls may be coalesced, so there can be fewer
  // Consume() calls than ConsumeNow() calls.
  EXPECT_GT(consume_count.load(std::memory_order_relaxed), 0);
  EXPECT_EQ(max_in_flight.load(std::memory_order_relaxed), 1);
}

TEST(ContinuousProfilerOrchestratorTest, ConcurrentConsumeNowCallsCoalesce) {
  auto mock_profiler = std::make_unique<MockProfiler>();
  MockProfiler* mock = mock_profiler.get();
  EXPECT_CALL(*mock, Start()).WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock, Stop()).WillOnce(Return(absl::OkStatus()));

  // The first (background) Consume() blocks until released, so that both
  // ConsumeNow() callers below enter while it is in flight.
  absl::Notification first_consume_started;
  absl::Notification release_first_consume;
  std::atomic<int> consume_count(0);
  EXPECT_CALL(*mock, Consume())
      .WillRepeatedly([&]() -> absl::StatusOr<ConsumeResult> {
        int count = consume_count.fetch_add(1, std::memory_order_relaxed) + 1;
        if (count == 1) {
          first_consume_started.Notify();
          release_first_consume.WaitForNotification();
        }
        return ConsumeResult{.data = std::any(count),
                             .estimated_size_bytes = 1};
      });

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(mock_profiler));
  ASSERT_OK(orchestrator.Start());
  first_consume_started.WaitForNotification();
  absl::BlockingCounter entering(2);
  {
    std::vector<std::unique_ptr<tsl::Thread>> threads;
    for (int t = 0; t < 2; ++t) {
      threads.emplace_back(tsl::Env::Default()->StartThread(
          tsl::ThreadOptions{}, "ConsumeNowCoalesceTest",
          [&orchestrator, &entering]() {
            entering.DecrementCount();
            EXPECT_OK(orchestrator.ConsumeNow());
          }));
    }
    // Both callers are about to enter ConsumeNow(); give them a moment to
    // block on the in-flight background Consume().
    entering.Wait();
    absl::SleepFor(absl::Milliseconds(50));
    release_first_consume.Notify();
  }  // Joins the threads.

  // One background Consume() plus a single Consume() shared by both callers.
  EXPECT_EQ(consume_count.load(std::memory_order_relaxed), 2);
  std::vector<std::any> chunks = orchestrator.PopBuffer();
  ASSERT_EQ(chunks.size(), 2);
  EXPECT_EQ(std::any_cast<int>(chunks[0]), 1);
  EXPECT_EQ(std::any_cast<int>(chunks[1]), 2);
  ASSERT_OK(orchestrator.Stop());
}

TEST(ContinuousProfilerOrchestratorTest,
     CoalescedConsumeNowReturnsSharedError) {
  auto mock_profiler = std::make_unique<MockProfiler>();
  MockProfiler* mock = mock_profiler.get();
  EXPECT_CALL(*mock, Start()).WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock, Stop()).WillOnce(Return(absl::OkStatus()));

  // The first (background) Consume() blocks until released and succeeds; all
  // later Consume() calls fail.
  absl::Notification first_consume_started;
  absl::Notification release_first_consume;
  std::atomic<int> consume_count(0);
  EXPECT_CALL(*mock, Consume())
      .WillRepeatedly([&]() -> absl::StatusOr<ConsumeResult> {
        int count = consume_count.fetch_add(1, std::memory_order_relaxed) + 1;
        if (count == 1) {
          first_consume_started.Notify();
          release_first_consume.WaitForNotification();
          return ConsumeResult{.data = std::any(count),
                               .estimated_size_bytes = 1};
        }
        return absl::InternalError("consume failed");
      });

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(mock_profiler));
  ASSERT_OK(orchestrator.Start());
  first_consume_started.WaitForNotification();
  absl::BlockingCounter entering(2);
  {
    std::vector<std::unique_ptr<tsl::Thread>> threads;
    for (int t = 0; t < 2; ++t) {
      threads.emplace_back(tsl::Env::Default()->StartThread(
          tsl::ThreadOptions{}, "ConsumeNowCoalesceErrorTest",
          [&orchestrator, &entering]() {
            entering.DecrementCount();
            // Both the caller that ran Consume() and the coalesced caller see
            // the failure.
            EXPECT_EQ(orchestrator.ConsumeNow().code(),
                      absl::StatusCode::kInternal);
          }));
    }
    // Both callers are about to enter ConsumeNow(); give them a moment to
    // block on the in-flight background Consume().
    entering.Wait();
    absl::SleepFor(absl::Milliseconds(50));
    release_first_consume.Notify();
  }  // Joins the threads.

  EXPECT_EQ(consume_count.load(std::memory_order_relaxed), 2);
  EXPECT_OK(orchestrator.Stop());
}

TEST(ContinuousProfilerOrchestratorTest, TracksLastSuccessfulConsumeTime) {
  auto mock_profiler = std::make_unique<MockProfiler>();
  MockProfiler* mock = mock_profiler.get();
  EXPECT_CALL(*mock, Start()).WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*mock, Stop()).WillOnce(Return(absl::OkStatus()));
  absl::Notification first_consumed;
  std::atomic<bool> fail(false);
  EXPECT_CALL(*mock, Consume())
      .WillRepeatedly([&]() -> absl::StatusOr<ConsumeResult> {
        if (!first_consumed.HasBeenNotified()) first_consumed.Notify();
        if (fail.load(std::memory_order_relaxed)) {
          return absl::InternalError("consume failed");
        }
        return ConsumeResult{.data = std::any(1), .estimated_size_bytes = 1};
      });

  ContinuousProfilerOrchestrator<ProfilerInterface> orchestrator(
      std::move(mock_profiler));
  EXPECT_EQ(orchestrator.last_successful_consume_time_ns(), 0);
  ASSERT_OK(orchestrator.Start());
  first_consumed.WaitForNotification();

  const int64_t before_ns = absl::GetCurrentTimeNanos();
  ASSERT_OK(orchestrator.ConsumeNow());
  const int64_t success_ns = orchestrator.last_successful_consume_time_ns();
  EXPECT_GE(success_ns, before_ns);

  // A failed consume does not move it.
  fail.store(true, std::memory_order_relaxed);
  EXPECT_FALSE(orchestrator.ConsumeNow().ok());
  EXPECT_EQ(orchestrator.last_successful_consume_time_ns(), success_ns);
  // The drained buffer reports the same time.
  EXPECT_EQ(
      orchestrator.PopBufferWithTelemetry().last_successful_consume_time_ns,
      success_ns);

  // The final consume in Stop() also moves it.
  fail.store(false, std::memory_order_relaxed);
  const int64_t before_stop_ns = absl::GetCurrentTimeNanos();
  ASSERT_OK(orchestrator.Stop());
  EXPECT_GE(orchestrator.last_successful_consume_time_ns(), before_stop_ns);
}

}  // namespace
}  // namespace profiler
}  // namespace tsl
