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

#include "xla/backends/gpu/runtime/thunk_executor.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/notification.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/runtime/buffer_allocations.h"
#include "xla/backends/gpu/runtime/command_buffer_thunk.h"
#include "xla/backends/gpu/runtime/command_executor.h"
#include "xla/backends/gpu/runtime/launch_ordering.h"
#include "xla/backends/gpu/runtime/memset_thunk.h"
#include "xla/backends/gpu/runtime/sequential_thunk.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk_test_utils.h"
#include "xla/backends/gpu/runtime/while_loop.h"
#include "xla/backends/gpu/runtime/while_thunk.h"
#include "xla/service/buffer_allocation.h"
#include "xla/service/platform_util.h"
#include "xla/service/service_executable_run_options.h"
#include "xla/service/shaped_slice.h"
#include "xla/shape.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/event.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/stream_executor_address_allocator.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

static absl::StatusOr<se::StreamExecutor*> GpuExecutor() {
  auto name =
      absl::AsciiStrToUpper(PlatformUtil::CanonicalPlatformName("gpu").value());
  auto* platform = se::PlatformManager::PlatformWithName(name).value();
  return platform->ExecutorForDevice(0).value();
}

static Thunk::ThunkInfo ThunkInfo(absl::string_view name) {
  Thunk::ThunkInfo info;
  info.profile_annotation = name;
  return info;
};

TEST(ThunkExecutorTest, LaunchOrderingHoldsOtherStreams) {
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor, GpuExecutor());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> producer_stream,
                       executor->CreateStream());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> consumer_stream,
                       executor->CreateStream());
  LaunchOrdering ordering(
      executor->GetOrConstructResource<LaunchEventPool>(executor));

  // Hold the producer stream, so its event stays pending.
  absl::Notification release;
  ASSERT_OK(
      producer_stream->DoHostCallback([&] { release.WaitForNotification(); }));
  ASSERT_OK_AND_ASSIGN(
      se::Event * event,
      ordering.TakeLaunchEvent(producer_stream.get(), "producer"));
  ASSERT_OK(producer_stream->RecordEvent(event));

  // The consumer stream holds until the producer launches.
  ASSERT_OK(ordering.WaitForLaunchEvents(consumer_stream.get(), "consumer"));
  std::atomic<bool> consumer_ran = false;
  ASSERT_OK(consumer_stream->DoHostCallback(
      [&] { consumer_ran.store(true, std::memory_order_release); }));
  EXPECT_EQ(event->PollForStatus(), se::Event::Status::kPending);
  EXPECT_FALSE(consumer_ran.load(std::memory_order_acquire));

  release.Notify();
  ASSERT_OK(consumer_stream->BlockHostUntilDone());
  EXPECT_TRUE(consumer_ran.load(std::memory_order_acquire));
}

TEST(ThunkExecutorTest, LaunchOrderingRetainsSupersededEvents) {
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor, GpuExecutor());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> producer_stream,
                       executor->CreateStream());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> other_stream,
                       executor->CreateStream());
  LaunchEventPool* pool =
      executor->GetOrConstructResource<LaunchEventPool>(executor);
  LaunchOrdering ordering(pool);

  ASSERT_OK_AND_ASSIGN(
      se::Event * first,
      ordering.TakeLaunchEvent(producer_stream.get(), "producer_0"));
  ASSERT_OK_AND_ASSIGN(
      se::Event * second,
      ordering.TakeLaunchEvent(producer_stream.get(), "producer_1"));
  ASSERT_OK_AND_ASSIGN(se::Event * third,
                       ordering.TakeLaunchEvent(other_stream.get(), "other"));

  EXPECT_NE(first, second);
  EXPECT_NE(first, third);
  EXPECT_NE(second, third);
  ASSERT_OK(ordering.Retire());
  ASSERT_OK(producer_stream->BlockHostUntilDone());
  ASSERT_OK(other_stream->BlockHostUntilDone());
}

TEST(ThunkExecutorTest, LaunchOrderingRetireDelaysReuseUntilStreamsComplete) {
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor, GpuExecutor());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> producer_stream,
                       executor->CreateStream());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> consumer_stream,
                       executor->CreateStream());
  LaunchEventPool* pool =
      executor->GetOrConstructResource<LaunchEventPool>(executor);

  absl::Notification release;
  se::Event* first_event = nullptr;
  {
    LaunchOrdering ordering(pool);
    ASSERT_OK(producer_stream->DoHostCallback(
        [&] { release.WaitForNotification(); }));
    ASSERT_OK_AND_ASSIGN(first_event,
                         ordering.TakeLaunchEvent(producer_stream.get(), "p0"));
    ASSERT_OK(producer_stream->RecordEvent(first_event));
    ASSERT_OK(ordering.WaitForLaunchEvents(consumer_stream.get(), "c0"));
    ASSERT_OK(ordering.Retire());
  }

  // While producer_stream is still blocked, the retired event must not be
  // reused by another execution.
  LaunchOrdering next_ordering(pool);
  ASSERT_OK_AND_ASSIGN(
      se::Event * second_event,
      next_ordering.TakeLaunchEvent(consumer_stream.get(), "p1"));
  EXPECT_NE(second_event, first_event);

  release.Notify();
  ASSERT_OK(producer_stream->BlockHostUntilDone());
  ASSERT_OK(consumer_stream->BlockHostUntilDone());
  ASSERT_OK(next_ordering.Retire());
  ASSERT_OK(consumer_stream->BlockHostUntilDone());

  // After the streams complete, retired events become available again.
  LaunchOrdering third_ordering(pool);
  ASSERT_OK_AND_ASSIGN(
      se::Event * reused_event,
      third_ordering.TakeLaunchEvent(producer_stream.get(), "p2"));
  EXPECT_TRUE(reused_event == first_event || reused_event == second_event);
  ASSERT_OK(third_ordering.Retire());
  ASSERT_OK(producer_stream->BlockHostUntilDone());
}

TEST(ThunkExecutorTest, LaunchEventPoolAbandonPreventsReuseUntilDestruction) {
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor, GpuExecutor());
  LaunchEventPool pool(executor);

  ASSERT_OK_AND_ASSIGN(LaunchEventPool::Event abandoned,
                       pool.GetOrCreateEvent());
  se::Event* abandoned_raw = abandoned->get();
  std::vector<LaunchEventPool::Event> events;
  events.push_back(std::move(abandoned));
  pool.Abandon(std::move(events));

  ASSERT_OK_AND_ASSIGN(LaunchEventPool::Event next, pool.GetOrCreateEvent());
  EXPECT_NE(next->get(), abandoned_raw);
}

TEST(ThunkExecutorDefinitionTrackerTest, InvokesCallbackAfterLastUse) {
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * stream_executor, GpuExecutor());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> stream,
                       stream_executor->CreateStream());

  BufferAllocation allocation0(/*index=*/0, /*size=*/4, /*color=*/0);
  BufferAllocation allocation1(/*index=*/1, /*size=*/4, /*color=*/0);
  BufferAllocation::Slice slice0(&allocation0, /*offset=*/0, /*size=*/4);
  BufferAllocation::Slice slice1(&allocation1, /*offset=*/0, /*size=*/4);
  Shape shape = ShapeUtil::MakeShape(S32, {1});

  ThunkSequence body;
  body.Emplace<MemzeroThunk>(ThunkInfo("first"), ShapedSlice{slice0, shape});
  body.Emplace<MemzeroThunk>(ThunkInfo("second"), ShapedSlice{slice1, shape});

  ThunkSequence sequence;
  const Thunk* while_ptr = sequence.Emplace<WhileThunk>(
      ThunkInfo("while"), slice0, ThunkSequence(), std::move(body),
      /*trip_count=*/1, /*devices_per_host=*/1);

  ThunkExecutor executor(std::move(sequence));
  ThunkExecutor::DefinitionPlan plan =
      ThunkExecutor::BuildDefinitionPlan(executor);
  ASSERT_EQ(plan.size(), 1);
  ASSERT_TRUE(plan.contains(while_ptr));
  EXPECT_THAT(
      plan.at(while_ptr),
      testing::UnorderedElementsAre(allocation0.index(), allocation1.index()));

  se::StreamExecutorAddressAllocator allocator(stream_executor);
  se::DeviceAddress<int32_t> storage0 =
      stream_executor->AllocateArray<int32_t>(1, 0);
  se::DeviceAddress<int32_t> storage1 =
      stream_executor->AllocateArray<int32_t>(1, 0);
  BufferAllocations allocations({storage0, storage1}, /*device_ordinal=*/0,
                                &allocator);
  TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
  thunk_params.WithCommandBufferTraceStream(stream.get());
  Thunk::ExecuteParams params = thunk_params.ExecuteParams();

  int callback_count = 0;
  auto callback =
      [&](se::Stream* callback_stream,
          absl::Span<const BufferAllocation::Index> indices) -> absl::Status {
    EXPECT_EQ(callback_stream, stream.get());
    EXPECT_THAT(indices, testing::UnorderedElementsAre(allocation0.index(),
                                                       allocation1.index()));
    ++callback_count;
    return absl::OkStatus();
  };
  ASSERT_OK_AND_ASSIGN(ThunkExecutor::ScopedDefinitionTracker tracker,
                       InstallDefinitionTracker(plan, callback));

  ASSERT_OK(executor.ExecuteOnStream(params));
  EXPECT_EQ(callback_count, 1);
  ASSERT_OK(stream->BlockHostUntilDone());
}

TEST(ThunkExecutorDefinitionTrackerTest, BuildsDefinitionPlan) {
  BufferAllocation allocation0(/*index=*/0, /*size=*/4, /*color=*/0);
  BufferAllocation allocation1(/*index=*/1, /*size=*/4, /*color=*/0);
  BufferAllocation::Slice slice0(&allocation0, /*offset=*/0, /*size=*/4);
  BufferAllocation::Slice slice1(&allocation1, /*offset=*/0, /*size=*/4);
  Shape shape = ShapeUtil::MakeShape(S32, {1});

  ThunkSequence sequence;
  const Thunk* first_ptr = sequence.Emplace<MemzeroThunk>(
      ThunkInfo("first"), ShapedSlice{slice0, shape});

  ThunkSequence body;
  const Thunk* body_ptr =
      body.Emplace<MemzeroThunk>(ThunkInfo("body"), ShapedSlice{slice1, shape});
  const Thunk* while_ptr = sequence.Emplace<WhileThunk>(
      ThunkInfo("while"), slice0, ThunkSequence(), std::move(body),
      /*trip_count=*/1, /*devices_per_host=*/1);

  const Thunk* last_ptr = sequence.Emplace<MemzeroThunk>(
      ThunkInfo("last"), ShapedSlice{slice0, shape});

  ThunkExecutor executor(std::move(sequence));
  ThunkExecutor::DefinitionPlan plan =
      ThunkExecutor::BuildDefinitionPlan(executor);

  ASSERT_EQ(plan.size(), 2);
  ASSERT_TRUE(plan.contains(last_ptr));
  EXPECT_THAT(plan.at(last_ptr), testing::ElementsAre(allocation0.index()));
  ASSERT_TRUE(plan.contains(while_ptr));
  EXPECT_THAT(plan.at(while_ptr), testing::ElementsAre(allocation1.index()));
  EXPECT_FALSE(plan.contains(first_ptr));
  EXPECT_FALSE(plan.contains(body_ptr));
}

TEST(SequentialThunkProgressTrackerTest, TrackProgress) {
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * stream_executor, GpuExecutor());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> stream,
                       stream_executor->CreateStream());

  static constexpr int64_t kLength = 4;
  static constexpr int64_t kByteLength = sizeof(int32_t) * kLength;

  // Create a buffer slice for each thunk added to a sequence.
  BufferAllocation alloc(/*index=*/0, kByteLength, /*color=*/0);
  std::vector<BufferAllocation::Slice> slices(kLength);
  for (int64_t i = 0; i < kLength; ++i) {
    slices[i] =
        BufferAllocation::Slice(&alloc, i * sizeof(int32_t), sizeof(int32_t));
  }

  // Prepare execute params for running thunk.
  se::StreamExecutorAddressAllocator allocator(stream_executor);

  se::DeviceAddress<int32_t> storage =
      stream_executor->AllocateArray<int32_t>(kLength, 0);
  BufferAllocations allocations({storage}, 0, &allocator);

  TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
  thunk_params.WithCommandBufferTraceStream(stream.get());
  Thunk::ExecuteParams params = thunk_params.ExecuteParams();

  // Create a trivial thunk sequence that runs memzero on each slice.
  Shape shape = ShapeUtil::MakeShape(S32, {kLength});

  // Create two thunk sequences to check that progress tracker is available to
  // both of them at run time.
  ThunkSequence outer_sequence(kLength), nested_sequence(kLength);
  for (int64_t i = 0; i < kLength; ++i) {
    outer_sequence[i] = std::make_unique<MemzeroThunk>(
        ThunkInfo(absl::StrCat("outer_memzero#", i)),
        ShapedSlice{slices[i], shape});
    nested_sequence[i] = std::make_unique<MemzeroThunk>(
        ThunkInfo(absl::StrCat("nested_memzero#", i)),
        ShapedSlice{slices[i], shape});
  }

  // Create a nested sequential thunk in the outer thunk sequence.
  outer_sequence.Emplace<SequentialThunk>(ThunkInfo("nested"),
                                          std::move(nested_sequence));

  ThunkExecutor executor(std::move(outer_sequence));
  ASSERT_OK_AND_ASSIGN(ThunkExecutor::ScopedProgressTracker tracker,
                       InstallProgressTracker(stream_executor, executor));

  static constexpr size_t kTotal = 1 + kLength * 2;  // 1 nested sequences
  ASSERT_EQ(tracker.num_thunks(), kTotal);

  // Before execution, no thunks have been launched so both queries return
  // empty results (thunks with InfinitePast executed time are filtered out).
  EXPECT_THAT(tracker.LastCompletedThunks(5), testing::IsEmpty());
  EXPECT_THAT(tracker.FirstPendingThunks(5), testing::IsEmpty());

  ASSERT_OK(executor.ExecuteOnStream(params));

  // After synchronization all executed thunks must be completed.
  ASSERT_OK(stream->BlockHostUntilDone());
  EXPECT_THAT(tracker.FirstPendingThunks(5), testing::IsEmpty());

  // CUDA API calls between thunks are slow enough to produce unique
  // timestamps, so we can check strict ordering. LastCompletedThunks returns
  // thunks sorted by executed time descending (most recent first).
  auto completed = tracker.LastCompletedThunks(5);
  ASSERT_EQ(completed.size(), 5);
  EXPECT_EQ(completed[0].name, "nested");
  EXPECT_EQ(completed[1].name, "nested_memzero#3");
  EXPECT_EQ(completed[2].name, "nested_memzero#2");
  EXPECT_EQ(completed[3].name, "nested_memzero#1");
  EXPECT_EQ(completed[4].name, "nested_memzero#0");

  // Execute the same thunk sequence a second time to verify that execution
  // events accumulate and the progress tracker reports 2x completed thunks.
  ASSERT_OK(executor.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());

  static constexpr size_t kThunksPerExecution = kLength + 1 + kLength;
  EXPECT_EQ(tracker.NumCompletedThunks(), 2 * kThunksPerExecution);
  EXPECT_EQ(tracker.NumPendingThunks(), 0);

  // LastCompletedThunks should return thunks from the second execution first
  // (most recent), then from the first execution.
  auto completed2 = tracker.LastCompletedThunks(5);
  ASSERT_EQ(completed2.size(), 5);
  EXPECT_EQ(completed2[0].name, "nested");
  EXPECT_EQ(completed2[1].name, "nested_memzero#3");
  EXPECT_EQ(completed2[2].name, "nested_memzero#2");
  EXPECT_EQ(completed2[3].name, "nested_memzero#1");
  EXPECT_EQ(completed2[4].name, "nested_memzero#0");

  // Second execution thunks must have later timestamps than first execution.
  for (size_t i = 0; i < completed2.size(); ++i) {
    EXPECT_GT(completed2[i].executed, completed[i].executed);
  }
}

TEST(SequentialThunkProgressTrackerTest, TrackWhileLoopNest) {
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * stream_executor, GpuExecutor());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> stream,
                       stream_executor->CreateStream());

  static constexpr int64_t kLength = 4;
  static constexpr int64_t kByteLength = sizeof(int32_t) * kLength;
  static constexpr int64_t kTripCount = 3;

  BufferAllocation alloc(/*index=*/0, kByteLength, /*color=*/0);
  BufferAllocation::Slice slice(&alloc, 0, sizeof(int32_t));

  se::StreamExecutorAddressAllocator allocator(stream_executor);

  se::DeviceAddress<int32_t> storage =
      stream_executor->AllocateArray<int32_t>(kLength, 0);
  BufferAllocations allocations({storage}, 0, &allocator);

  TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
  thunk_params.WithCommandBufferTraceStream(stream.get());
  Thunk::ExecuteParams params = thunk_params.ExecuteParams();

  Shape shape = ShapeUtil::MakeShape(S32, {1});

  // Build a while loop with a known trip count containing a single body thunk.
  ThunkSequence condition_thunks;  // empty, not used with trip_count
  ThunkSequence body_thunks = ThunkSequence::Of<MemzeroThunk>(
      ThunkInfo("loop_body_memzero"), ShapedSlice{slice, shape});

  ThunkSequence outer_sequence = ThunkSequence::Of<WhileThunk>(
      ThunkInfo("while_loop"), slice, std::move(condition_thunks),
      std::move(body_thunks), /*trip_count=*/kTripCount,
      /*devices_per_host=*/1);

  ThunkExecutor executor(std::move(outer_sequence));
  ASSERT_OK_AND_ASSIGN(ThunkExecutor::ScopedProgressTracker tracker,
                       InstallProgressTracker(stream_executor, executor));

  ASSERT_OK(executor.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());

  // The while loop body executes kTripCount times, plus one event for the
  // WhileThunk itself. LastCompletedThunks returns most recent first.
  auto completed = tracker.LastCompletedThunks(kTripCount + 1);
  ASSERT_EQ(completed.size(), kTripCount + 1);

  // The most recent event is the WhileThunk itself (recorded after all body
  // iterations complete). It has an empty loop nest since it runs at top level.
  EXPECT_EQ(completed[0].name, "while_loop");
  EXPECT_THAT(completed[0].loop_nest, testing::IsEmpty());

  // The remaining events are the body thunk executions in reverse iteration
  // order: iteration kTripCount-1 first, then kTripCount-2, etc.
  for (size_t i = 0; i < kTripCount; ++i) {
    const auto& thunk = completed[1 + i];
    EXPECT_EQ(thunk.name, "loop_body_memzero");
    ASSERT_EQ(thunk.loop_nest.size(), 1);
    EXPECT_EQ(thunk.loop_nest[0], WhileLoopState({"while_loop", kTripCount, 0,
                                                  kTripCount - 1 - i}));
  }
}

TEST(SequentialThunkProgressTrackerTest, TrackCommandBufferNestedThunks) {
  using ::testing::ElementsAre;
  using ::testing::IsEmpty;

  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * stream_executor, GpuExecutor());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> stream,
                       stream_executor->CreateStream());

  BufferAllocation alloc(/*index=*/0, /*size=*/8, /*color=*/0);
  BufferAllocation::Slice slice0(&alloc, 0, 4);
  BufferAllocation::Slice slice1(&alloc, 4, 4);
  Shape shape = ShapeUtil::MakeShape(S32, {1});

  ServiceExecutableRunOptions run_options;
  se::StreamExecutorAddressAllocator allocator(stream_executor);
  se::DeviceAddress<int32_t> storage =
      stream_executor->AllocateArray<int32_t>(2, 0);
  BufferAllocations allocations({storage}, 0, &allocator);
  Thunk::ExecuteParams params =
      Thunk::ExecuteParams::Create(run_options, allocations, stream.get(),
                                   stream.get(), nullptr, nullptr, nullptr);

  // Build a 2-level hierarchy inside the command buffer: an outer unnamed
  // SequentialThunk (which should be filtered out of nested_thunks) containing
  // a leaf MemzeroThunk and a named SequentialThunk (which should be retained)
  // wrapping a second MemzeroThunk.
  ThunkSequence deep_thunks;
  deep_thunks.Emplace<MemzeroThunk>(ThunkInfo("inner_op_1"),
                                    ShapedSlice{slice1, shape});
  auto named_seq = std::make_unique<SequentialThunk>(
      ThunkInfo("named_sub_sequence"), std::move(deep_thunks));

  ThunkSequence inner_thunks;
  inner_thunks.Emplace<MemzeroThunk>(ThunkInfo("inner_op_0"),
                                     ShapedSlice{slice0, shape});
  inner_thunks.push_back(std::move(named_seq));
  auto seq_thunk = std::make_unique<SequentialThunk>(Thunk::ThunkInfo(),
                                                     std::move(inner_thunks));

  ThunkSequence outer_sequence;
  outer_sequence.Emplace<CommandBufferThunk>(
      CommandExecutor(), ThunkInfo("empty_cmd_buf"), /*devices_in_process=*/1,
      /*thunks=*/nullptr);
  outer_sequence.Emplace<CommandBufferThunk>(
      CommandExecutor(), ThunkInfo("command_buffer_10"),
      /*devices_in_process=*/1, std::move(seq_thunk));

  std::optional<ThunkExecutor> executor(std::move(outer_sequence));
  ASSERT_OK_AND_ASSIGN(ThunkExecutor::ScopedProgressTracker tracker,
                       InstallProgressTracker(stream_executor, *executor));

  ASSERT_OK(executor->ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());

  // Destroy `executor` (and all owned `Thunk`s) before querying `tracker` so
  // ASan catches any dangling `const Thunk*` reads.
  executor.reset();

  std::vector<ThunkExecutor::ProgressTracker::ThunkExecution> completed =
      tracker.LastCompletedThunks(2);
  ASSERT_EQ(completed.size(), 2);
  EXPECT_EQ(completed[0].name, "command_buffer_10");
  EXPECT_EQ(completed[0].kind, Thunk::kCommandBuffer);
  EXPECT_THAT(completed[0].nested_thunks,
              ElementsAre(
                  ThunkExecutor::ProgressTracker::NestedThunk{
                      3, Thunk::kMemzero, "inner_op_0"},
                  ThunkExecutor::ProgressTracker::NestedThunk{
                      4, Thunk::kSequential, "named_sub_sequence"},
                  ThunkExecutor::ProgressTracker::NestedThunk{
                      5, Thunk::kMemzero, "inner_op_1"}));

  EXPECT_EQ(completed[1].name, "empty_cmd_buf");
  EXPECT_EQ(completed[1].kind, Thunk::kCommandBuffer);
  EXPECT_THAT(completed[1].nested_thunks, IsEmpty());
}

}  // namespace
}  // namespace xla::gpu
