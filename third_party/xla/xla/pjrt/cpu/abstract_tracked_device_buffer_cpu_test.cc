/* Copyright 2022 The OpenXLA Authors.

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

#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/types/span.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/pjrt/abstract_tracked_device_buffer.h"
#include "xla/pjrt/common_pjrt_client.h"
#include "xla/pjrt/cpu/abstract_cpu_buffer.h"
#include "xla/pjrt/cpu/cpu_client.h"
#include "xla/pjrt/cpu/raw_buffer.h"
#include "xla/pjrt/cpu_event.h"
#include "xla/pjrt/device_event.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/concurrency/async_value_ref.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/types.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

using ::tsl::MakeConstructedAsyncValueRef;
using ::tsl::thread::ThreadPool;

TEST(TrackedCpuDeviceBufferTest, Basic) {
  ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  AsyncWorkRunner* async_work_runner =
      absl::down_cast<CommonPjRtClient*>(client.get())->async_work_runner();
  PjRtMemorySpace* memory_space = client->memory_spaces()[0];
  std::string expected = "tracked_cpu_device_buffer_test";
  ASSERT_OK_AND_ASSIGN(
      auto buffer, CpuRawBuffer::Allocate(memory_space->ToCApiPtr(),
                                          expected.size(), async_work_runner));

  auto definition_event = MakeConstructedAsyncValueRef<CpuEvent>();

  ThreadPool thread_pool(tsl::Env::Default(), "tracked_buffer_test",
                         /*num_threads=*/4);

  thread_pool.Schedule([&]() {
    std::memcpy(buffer->buffer()->untyped_data(), expected.data(),
                expected.size());
    definition_event.SetStateConcrete();
  });

  absl::InlinedVector<PjRtDeviceEventRef, 2> definition_events;
  definition_events.push_back(PjRtDeviceEventRef(definition_event));
  AbstractTrackedDeviceBuffer tracked_buffer(
      buffer, std::move(definition_events), true);

  ASSERT_OK(tracked_buffer.BlockForOperationsToComplete(memory_space));

  auto result =
      tracked_buffer.raw_buffer()->down_cast<CpuRawBuffer>()->buffer();
  ASSERT_TRUE(result.IsAvailable());
  EXPECT_EQ(std::string(static_cast<const char*>(result->untyped_data()),
                        result->size_bytes()),
            expected);
}

TEST(TrackedCpuDeviceBufferTest, BasicError) {
  ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  AsyncWorkRunner* async_work_runner =
      absl::down_cast<CommonPjRtClient*>(client.get())->async_work_runner();
  PjRtMemorySpace* memory_space = client->memory_spaces()[0];
  ASSERT_OK_AND_ASSIGN(
      auto buffer,
      CpuRawBuffer::Allocate(memory_space->ToCApiPtr(), 64, async_work_runner));

  auto definition_event = MakeConstructedAsyncValueRef<CpuEvent>();

  ThreadPool thread_pool(tsl::Env::Default(), "tracked_buffer_test",
                         /*num_threads=*/4);

  thread_pool.Schedule([&]() {
    definition_event.SetError(
        Internal("tracked_cpu_device_buffer_test error."));
  });

  absl::InlinedVector<PjRtDeviceEventRef, 2> definition_events;
  definition_events.push_back(PjRtDeviceEventRef(definition_event));
  AbstractTrackedDeviceBuffer tracked_buffer(
      buffer, std::move(definition_events), true);

  EXPECT_FALSE(tracked_buffer.BlockForOperationsToComplete(memory_space).ok());
  EXPECT_EQ(tracked_buffer.BlockForOperationsToComplete(memory_space).message(),
            "Error Execute: tracked_cpu_device_buffer_test error.");
}

TEST(TrackedCpuDeviceBufferTest, GetReadyFutureFastPathSuccess) {
  ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  AsyncWorkRunner* async_work_runner =
      absl::down_cast<CommonPjRtClient*>(client.get())->async_work_runner();
  PjRtMemorySpace* memory_space = client->memory_spaces()[0];
  ASSERT_OK_AND_ASSIGN(
      auto buffer,
      CpuRawBuffer::Allocate(memory_space->ToCApiPtr(), 64, async_work_runner));

  auto definition_event = MakeConstructedAsyncValueRef<CpuEvent>();
  definition_event.SetStateConcrete();

  absl::InlinedVector<PjRtDeviceEventRef, 2> definition_events;
  definition_events.push_back(PjRtDeviceEventRef(definition_event));

  // CPU client has event tracking disabled by default, triggering fast path.
  AbstractTrackedDeviceBuffer tracked_buffer(
      buffer, std::move(definition_events),
      /*use_stream_based_compaction=*/false);

  auto ready_future = tracked_buffer.GetReadyFuture(memory_space);
  EXPECT_TRUE(ready_future.IsReady());
  EXPECT_OK(ready_future.Await());
}

TEST(TrackedCpuDeviceBufferTest, GetReadyFutureFastPathError) {
  ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  AsyncWorkRunner* async_work_runner =
      absl::down_cast<CommonPjRtClient*>(client.get())->async_work_runner();
  PjRtMemorySpace* memory_space = client->memory_spaces()[0];
  ASSERT_OK_AND_ASSIGN(
      auto buffer,
      CpuRawBuffer::Allocate(memory_space->ToCApiPtr(), 64, async_work_runner));

  auto definition_event = MakeConstructedAsyncValueRef<CpuEvent>();
  definition_event.SetError(absl::InternalError("test fast path error"));

  absl::InlinedVector<PjRtDeviceEventRef, 2> definition_events;
  definition_events.push_back(PjRtDeviceEventRef(definition_event));

  // CPU client has event tracking disabled by default, triggering fast path.
  AbstractTrackedDeviceBuffer tracked_buffer(
      buffer, std::move(definition_events),
      /*use_stream_based_compaction=*/false);

  auto ready_future = tracked_buffer.GetReadyFuture(memory_space);
  EXPECT_TRUE(ready_future.IsReady());
  absl::Status status = ready_future.Await();
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.message(), "test fast path error");
}

TEST(TrackedCpuDeviceBufferTest, GetReadyFutureFallbackPathSuccess) {
  ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  AsyncWorkRunner* async_work_runner =
      absl::down_cast<CommonPjRtClient*>(client.get())->async_work_runner();
  PjRtMemorySpace* memory_space = client->memory_spaces()[0];
  ASSERT_OK_AND_ASSIGN(
      auto buffer,
      CpuRawBuffer::Allocate(memory_space->ToCApiPtr(), 64, async_work_runner));

  auto definition_event = MakeConstructedAsyncValueRef<CpuEvent>();

  absl::InlinedVector<PjRtDeviceEventRef, 2> definition_events;
  definition_events.push_back(PjRtDeviceEventRef(definition_event));

  // Fallback path is triggered because the definition event is not concrete.
  AbstractTrackedDeviceBuffer tracked_buffer(
      buffer, std::move(definition_events),
      /*use_stream_based_compaction=*/true);

  auto ready_future = tracked_buffer.GetReadyFuture(memory_space);
  EXPECT_FALSE(ready_future.IsReady());

  definition_event.SetStateConcrete();

  EXPECT_OK(ready_future.Await());
}

TEST(TrackedCpuDeviceBufferTest, GetReadyFutureFallbackPathError) {
  ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  AsyncWorkRunner* async_work_runner =
      absl::down_cast<CommonPjRtClient*>(client.get())->async_work_runner();
  PjRtMemorySpace* memory_space = client->memory_spaces()[0];
  ASSERT_OK_AND_ASSIGN(
      auto buffer,
      CpuRawBuffer::Allocate(memory_space->ToCApiPtr(), 64, async_work_runner));

  auto definition_event = MakeConstructedAsyncValueRef<CpuEvent>();

  absl::InlinedVector<PjRtDeviceEventRef, 2> definition_events;
  definition_events.push_back(PjRtDeviceEventRef(definition_event));

  // Fallback path is triggered because the definition event is not concrete.
  AbstractTrackedDeviceBuffer tracked_buffer(
      buffer, std::move(definition_events),
      /*use_stream_based_compaction=*/true);

  auto ready_future = tracked_buffer.GetReadyFuture(memory_space);
  EXPECT_FALSE(ready_future.IsReady());

  definition_event.SetError(absl::InternalError("test fallback path error"));

  absl::Status status = ready_future.Await();
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.message(), "test fallback path error");
}

TEST(TrackedCpuDeviceBufferTest, DelayedAllocation) {
  ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  AsyncWorkRunner* async_work_runner =
      absl::down_cast<CommonPjRtClient*>(client.get())->async_work_runner();
  PjRtMemorySpace* memory_space = client->memory_spaces()[0];
  std::string expected = "tracked_cpu_device_buffer_test";

  auto buffer = CpuDeviceMemory::CreateDelayedMemory();
  auto malloc_event = MakeConstructedAsyncValueRef<CpuEvent>();
  malloc_event.AndThen([buffer, buffer_size = expected.size()]() mutable {
    CHECK_OK(CpuDeviceMemory::AllocateInto(buffer_size, buffer.AsPtr()));
  });

  auto definition_event = MakeConstructedAsyncValueRef<CpuEvent>();
  absl::InlinedVector<PjRtDeviceEventRef, 2> definition_events;
  definition_events.push_back(PjRtDeviceEventRef(definition_event));

  auto raw_buffer =
      tsl::MakeRef<CpuRawBuffer>(memory_space->ToCApiPtr(), buffer,
                                 /*buffer_size=*/expected.size(),
                                 /*is_mutable=*/true, async_work_runner);
  AbstractTrackedDeviceBuffer tracked_buffer(
      raw_buffer, std::move(definition_events), true);
  auto result = raw_buffer->buffer();

  ASSERT_FALSE(result.IsAvailable());
  ASSERT_EQ(raw_buffer->GetOnDeviceSizeInBytes(), expected.size());

  ThreadPool thread_pool(tsl::Env::Default(), "tracked_buffer_test",
                         /*num_threads=*/4);

  thread_pool.Schedule([&]() {
    malloc_event.SetStateConcrete();
    std::memcpy(buffer->untyped_data(), expected.data(), expected.size());
    definition_event.SetStateConcrete();
  });

  ASSERT_OK(tracked_buffer.BlockForOperationsToComplete(memory_space));

  EXPECT_EQ(std::string(static_cast<const char*>(result->untyped_data()),
                        result->size_bytes()),
            expected);
}

TEST(TrackedCpuDeviceBufferTest,
     StreamBasedCompactionDropsCompletedUsageEvents) {
  ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  AsyncWorkRunner* async_work_runner =
      absl::down_cast<CommonPjRtClient*>(client.get())->async_work_runner();
  PjRtMemorySpace* memory_space = client->memory_spaces()[0];
  ASSERT_OK_AND_ASSIGN(
      auto buffer,
      CpuRawBuffer::Allocate(memory_space->ToCApiPtr(), 64, async_work_runner));
  AbstractTrackedDeviceBuffer tracked_buffer(
      buffer, /*definition_events=*/{},
      /*use_stream_based_compaction=*/true);

  // CpuEvents have no definition stream, so they can't be merged per stream.
  // Complete most of them right away and leave every 100th one pending.
  constexpr int kNumEvents = 1000;
  std::vector<tsl::AsyncValueRef<CpuEvent>> pending_events;
  for (int i = 0; i < kNumEvents; ++i) {
    auto usage_event = MakeConstructedAsyncValueRef<CpuEvent>();
    tracked_buffer.AddUsageEvent(PjRtDeviceEventRef(usage_event));
    if (i % 100 == 0) {
      pending_events.push_back(std::move(usage_event));
    } else {
      usage_event.SetStateConcrete();
    }
  }

  absl::Span<const PjRtDeviceEventRef> usage_events =
      tracked_buffer.usage_events();
  EXPECT_LE(usage_events.size(), 32);
  for (const auto& pending_event : pending_events) {
    EXPECT_TRUE(absl::c_any_of(usage_events, [&](const PjRtDeviceEventRef& ev) {
      return ev.async_value() == pending_event.GetAsyncValue();
    }));
    pending_event.SetStateConcrete();
  }
}

TEST(TrackedCpuDeviceBufferTest,
     GetPendingUsageDeviceEventsSkipsReadyAndErroredEvents) {
  tsl::AsyncValueRef<CpuEvent> def_event =
      MakeConstructedAsyncValueRef<CpuEvent>();
  AbstractTrackedDeviceBuffer tracked_buffer(
      /*raw_buffer=*/{}, {PjRtDeviceEventRef(def_event)});

  tsl::AsyncValueRef<CpuEvent> ready_usage =
      MakeConstructedAsyncValueRef<CpuEvent>();
  tsl::AsyncValueRef<CpuEvent> error_usage =
      MakeConstructedAsyncValueRef<CpuEvent>();
  tsl::AsyncValueRef<CpuEvent> pending_usage =
      MakeConstructedAsyncValueRef<CpuEvent>();
  tracked_buffer.AddUsageEvent(PjRtDeviceEventRef(ready_usage));
  tracked_buffer.AddUsageEvent(PjRtDeviceEventRef(error_usage));
  tracked_buffer.AddUsageEvent(PjRtDeviceEventRef(pending_usage));
  ready_usage.SetStateConcrete();
  error_usage.SetError(absl::CancelledError("reader cancelled"));

  PjRtDeviceEventRefVector pending =
      tracked_buffer.GetPendingUsageDeviceEvents();
  ASSERT_EQ(pending.size(), 1);
  EXPECT_EQ(pending[0].async_value(), pending_usage.GetAsyncValue());

  PjRtDeviceEventRefVector combined =
      tracked_buffer.GetAsyncValueDefinitionAndUsageDeviceEvents();
  ASSERT_EQ(combined.size(), 2);
  EXPECT_EQ(combined[0].async_value(), def_event.GetAsyncValue());
  EXPECT_EQ(combined[1].async_value(), pending_usage.GetAsyncValue());

  def_event.SetStateConcrete();
  pending_usage.SetStateConcrete();
  EXPECT_TRUE(tracked_buffer.GetPendingUsageDeviceEvents().empty());
}

TEST(TrackedCpuDeviceBufferTest, PackOrCopyOobWrite) {
  Shape shape_large = ShapeUtil::MakeShape(S4, {16});
  std::vector<s4> data(16, s4(1));
  Literal literal = LiteralUtil::CreateR1<s4>(data);

  std::vector<char> dst(4, 0);

  // Asserts that the mismatched target size triggers the CHECK abort securely.
  EXPECT_DEATH(PackOrCopy(S4, literal, dst.data(), 4),
               "Mismatched packed target size in PackOrCopy");
}

}  // namespace
}  // namespace xla
