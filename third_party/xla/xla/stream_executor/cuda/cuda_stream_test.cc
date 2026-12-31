/* Copyright 2024 The OpenXLA Authors.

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

#include "xla/stream_executor/cuda/cuda_stream.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/synchronization/notification.h"
#include "absl/types/span.h"
#include "third_party/gpus/cuda/include/cuda.h"
#include "xla/stream_executor/activate_context.h"
#include "xla/stream_executor/cuda/cuda_event.h"
#include "xla/stream_executor/cuda/cuda_executor.h"
#include "xla/stream_executor/cuda/cuda_platform_id.h"
#include "xla/stream_executor/cuda/cuda_status.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/event.h"
#include "xla/stream_executor/gpu/gpu_test_kernels.h"
#include "xla/stream_executor/kernel.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/statusor.h"

namespace stream_executor {
namespace gpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;

class CudaStreamTest : public ::testing::Test {
 public:
  CudaExecutor* executor_;

 private:
  void SetUp() override {
    ASSERT_OK_AND_ASSIGN(Platform * platform,
                         stream_executor::PlatformManager::PlatformWithId(
                             stream_executor::cuda::kCudaPlatformId));
    ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                         platform->ExecutorForDevice(0));
    executor_ = reinterpret_cast<CudaExecutor*>(executor);
  }
};

TEST_F(CudaStreamTest, Memset32) {
  constexpr int kBufferNumElements = 42;
  DeviceAddress<uint32_t> buffer =
      executor_->AllocateArray<uint32_t>(kBufferNumElements, 0);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CudaStream> stream,
                       CudaStream::Create(executor_,
                                          /*priority=*/std::nullopt));

  // Should fail due to the invalid size parameter.
  EXPECT_THAT(stream->Memset32(&buffer, 0xDEADBEEF,
                               kBufferNumElements * sizeof(uint32_t) + 1),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Should fail due to the non-4-byte-aligned pointer.
  DeviceAddressBase unaligned_pointer =
      buffer.GetByteSlice(/*offset_bytes=*/1, /*size_bytes=*/0);
  EXPECT_THAT(stream->Memset32(&unaligned_pointer, 0xDEADBEEF,
                               kBufferNumElements * sizeof(uint32_t) + 1),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Correct call. Should succeed.
  EXPECT_THAT(stream->Memset32(&buffer, 0xDEADBEEF,
                               kBufferNumElements * sizeof(uint32_t)),
              IsOk());

  std::array<uint32_t, kBufferNumElements> host_buffer;
  EXPECT_THAT(stream->MemcpyD2H(buffer, absl::MakeSpan(host_buffer)), IsOk());

  EXPECT_THAT(stream->BlockHostUntilDone(), IsOk());
  EXPECT_THAT(host_buffer, Each(0xDEADBEEF));
}

TEST_F(CudaStreamTest, MemZero) {
  constexpr int kBufferNumElements = 42;
  DeviceAddress<uint32_t> buffer =
      executor_->AllocateArray<uint32_t>(kBufferNumElements, 0);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CudaStream> stream,
                       CudaStream::Create(executor_,
                                          /*priority=*/std::nullopt));

  EXPECT_THAT(stream->Memset32(&buffer, 0xDEADBEEF,
                               kBufferNumElements * sizeof(uint32_t)),
              IsOk());

  // We overwrite half the buffer with zeros.
  EXPECT_THAT(
      stream->MemZero(&buffer, kBufferNumElements / 2 * sizeof(uint32_t)),
      IsOk());

  std::array<uint32_t, kBufferNumElements> host_buffer;
  EXPECT_THAT(stream->MemcpyD2H(buffer, absl::MakeSpan(host_buffer)), IsOk());

  EXPECT_THAT(stream->BlockHostUntilDone(), IsOk());
  // We expect the first half of the buffer to be zeros.
  EXPECT_THAT(
      absl::MakeConstSpan(host_buffer).subspan(0, kBufferNumElements / 2),
      Each(0x0));

  // And it shouldn't have touched the second half.
  EXPECT_THAT(absl::MakeConstSpan(host_buffer).subspan(kBufferNumElements / 2),
              Each(0xDEADBEEF));
}

TEST_F(CudaStreamTest, MemcpyHostToDeviceAndBack) {
  constexpr int kBufferNumElements = 42;
  DeviceAddress<uint32_t> buffer =
      executor_->AllocateArray<uint32_t>(kBufferNumElements, 0);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CudaStream> stream,
                       CudaStream::Create(executor_,
                                          /*priority=*/std::nullopt));

  std::array<uint32_t, kBufferNumElements> src_buffer;
  std::generate(src_buffer.begin(), src_buffer.end(),
                [i = 0]() mutable { return i++; });

  EXPECT_THAT(stream->MemcpyH2D(absl::MakeConstSpan(src_buffer), &buffer),
              IsOk());

  std::array<uint32_t, kBufferNumElements> host_buffer;
  EXPECT_THAT(stream->MemcpyD2H(buffer, absl::MakeSpan(host_buffer)), IsOk());

  EXPECT_THAT(stream->BlockHostUntilDone(), IsOk());
  EXPECT_THAT(host_buffer, ElementsAreArray(src_buffer));
}

TEST_F(CudaStreamTest, MemcpyDeviceToDevice) {
  constexpr int kBufferNumElements = 42;
  DeviceAddress<uint32_t> buffer1 =
      executor_->AllocateArray<uint32_t>(kBufferNumElements, 0);
  DeviceAddress<uint32_t> buffer2 =
      executor_->AllocateArray<uint32_t>(kBufferNumElements, 0);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CudaStream> stream,
                       CudaStream::Create(executor_,
                                          /*priority=*/std::nullopt));

  EXPECT_THAT(stream->Memset32(&buffer1, 0xDEADBEEF,
                               kBufferNumElements * sizeof(uint32_t)),
              IsOk());

  EXPECT_THAT(stream->MemcpyD2D(&buffer2, buffer1,
                                kBufferNumElements * sizeof(uint32_t)),
              IsOk());

  std::array<uint32_t, kBufferNumElements> host_buffer;
  EXPECT_THAT(stream->MemcpyD2H(buffer2, absl::MakeSpan(host_buffer)), IsOk());

  EXPECT_THAT(stream->BlockHostUntilDone(), IsOk());
  EXPECT_THAT(host_buffer, Each(0xDEADBEEF));
}

TEST_F(CudaStreamTest, DoHostCallback) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CudaStream> stream,
                       CudaStream::Create(executor_,
                                          /*priority=*/std::nullopt));

  int callback_call_counter = 0;
  EXPECT_THAT(stream->DoHostCallback(
                  [&callback_call_counter]() { callback_call_counter++; }),
              IsOk());

  EXPECT_THAT(stream->BlockHostUntilDone(), IsOk());
  EXPECT_EQ(callback_call_counter, 1);
}

TEST_F(CudaStreamTest, LaunchKernel) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CudaStream> stream,
                       CudaStream::Create(executor_,
                                          /*priority=*/std::nullopt));
  ASSERT_OK_AND_ASSIGN(auto add, LoadAddI32TestKernel(executor_));

  constexpr int64_t kLength = 4;
  constexpr int64_t kByteLength = sizeof(int32_t) * kLength;

  // Prepare arguments: a=1, b=2, c=0
  DeviceAddress<int32_t> a = executor_->AllocateArray<int32_t>(kLength, 0);
  DeviceAddress<int32_t> b = executor_->AllocateArray<int32_t>(kLength, 0);
  DeviceAddress<int32_t> c = executor_->AllocateArray<int32_t>(kLength, 0);

  EXPECT_THAT(stream->Memset32(&a, 1, kByteLength), IsOk());
  EXPECT_THAT(stream->Memset32(&b, 2, kByteLength), IsOk());
  EXPECT_THAT(stream->MemZero(&c, kByteLength), IsOk());
  EXPECT_THAT(add.Launch(ThreadDim(), BlockDim(kLength), stream.get(), a, b, c),
              IsOk());

  EXPECT_THAT(stream->BlockHostUntilDone(), IsOk());

  std::array<int32_t, kLength> host_buffer;
  EXPECT_THAT(stream->MemcpyD2H(c, absl::MakeSpan(host_buffer)), IsOk());
  EXPECT_THAT(host_buffer, Each(3));
}

TEST_F(CudaStreamTest, LaunchKernelRecordsLaunchCompletionEvent) {
  if (executor_->GetDeviceDescription().driver_version() <
      SemanticVersion{12, 3, 0}) {
    GTEST_SKIP()
        << "Launch completion events require CUDA driver 12.3 or newer";
  }
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CudaStream> stream,
                       CudaStream::Create(executor_,
                                          /*priority=*/std::nullopt));
  ASSERT_OK_AND_ASSIGN(auto add, LoadAddI32TestKernel(executor_));
  ASSERT_OK_AND_ASSIGN(CudaEvent event,
                       CudaEvent::Create(executor_, /*allow_timing=*/false));
  DeviceAddress<int32_t> buffer = executor_->AllocateArray<int32_t>(1, 0);

  // Hold the stream so the launch is queued but its blocks are not dispatched.
  absl::Notification release;
  EXPECT_THAT(stream->DoHostCallback([&] { release.WaitForNotification(); }),
              IsOk());
  EXPECT_THAT(
      add.LaunchWithCompletionEvent(ThreadDim(), BlockDim(), stream.get(),
                                    &event, buffer, buffer, buffer),
      IsOk());
  EXPECT_EQ(event.PollForStatus(), Event::Status::kPending);

  release.Notify();
  EXPECT_THAT(stream->BlockHostUntilDone(), IsOk());
  EXPECT_EQ(event.PollForStatus(), Event::Status::kComplete);
}

TEST_F(CudaStreamTest, SetName) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CudaStream> stream,
                       CudaStream::Create(executor_,
                                          /*priority=*/std::nullopt));

  constexpr absl::string_view kStreamName = "Test stream";
  stream->SetName(std::string(kStreamName));
  EXPECT_EQ(stream->GetName(), kStreamName);
}

TEST_F(CudaStreamTest, WaitForEvent) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CudaStream> stream,
                       CudaStream::Create(executor_,
                                          /*priority=*/std::nullopt));

  ASSERT_OK_AND_ASSIGN(CudaEvent event,
                       CudaEvent::Create(executor_, /*allow_timing=*/false));

  EXPECT_THAT(stream->WaitFor(&event), IsOk());

  bool callback_called = false;
  EXPECT_THAT(
      stream->DoHostCallback([&callback_called]() { callback_called = true; }),
      IsOk());

  EXPECT_THAT(stream->RecordEvent(&event), IsOk());
  EXPECT_THAT(stream->BlockHostUntilDone(), IsOk());
  EXPECT_TRUE(callback_called);
}

TEST_F(CudaStreamTest, WaitForOtherStream) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CudaStream> stream1,
                       CudaStream::Create(executor_,
                                          /*priority=*/std::nullopt));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CudaStream> stream2,
                       CudaStream::Create(executor_,
                                          /*priority=*/std::nullopt));

  ASSERT_OK_AND_ASSIGN(CudaEvent event,
                       CudaEvent::Create(executor_, /*allow_timing=*/false));

  enum class ExecutionStage {
    kBeforeWaitForEvent,
    kAfterWaitForEvent,
    kAfterWaitForStream
  };

  // This mutex is needed to make thread sanitizer happy since it can't
  // instrument the barrier in CUDA binary libraries.
  absl::Mutex mutex;
  std::vector<ExecutionStage> execution_order;

  // - stream1 waits for the event to be recorded and
  // - stream2 waits for stream1 to be done.
  // - Afterwards stream2 invokes the host callback.
  EXPECT_THAT(stream1->DoHostCallback([&]() {
    absl::MutexLock lock(mutex);
    execution_order.push_back(ExecutionStage::kBeforeWaitForEvent);
  }),
              IsOk());
  EXPECT_THAT(stream1->WaitFor(&event), IsOk());
  EXPECT_THAT(stream1->DoHostCallback([&]() {
    absl::MutexLock lock(mutex);
    execution_order.push_back(ExecutionStage::kAfterWaitForEvent);
  }),
              IsOk());
  EXPECT_THAT(stream2->WaitFor(stream1.get()), IsOk());
  EXPECT_THAT(stream2->DoHostCallback([&]() {
    absl::MutexLock lock(mutex);
    execution_order.push_back(ExecutionStage::kAfterWaitForStream);
  }),
              IsOk());

  EXPECT_THAT(stream1->RecordEvent(&event), IsOk());
  EXPECT_THAT(stream2->BlockHostUntilDone(), IsOk());
  absl::MutexLock lock(mutex);
  EXPECT_THAT(execution_order,
              ElementsAre(ExecutionStage::kBeforeWaitForEvent,
                          ExecutionStage::kAfterWaitForEvent,
                          ExecutionStage::kAfterWaitForStream));
}

TEST_F(CudaStreamTest, DoHostCallbackWithStatusSuccess) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CudaStream> stream,
                       CudaStream::Create(executor_,
                                          /*priority=*/std::nullopt));

  bool callback_called = false;
  bool error_callback_called = false;

  EXPECT_THAT(stream->DoHostCallbackWithStatus(
                  [&callback_called]() {
                    callback_called = true;
                    return absl::OkStatus();
                  },
                  [&error_callback_called](absl::Status s) {
                    error_callback_called = true;
                  }),
              IsOk());

  EXPECT_THAT(stream->BlockHostUntilDone(), IsOk());
  EXPECT_TRUE(callback_called);
  EXPECT_FALSE(error_callback_called);
}

TEST_F(CudaStreamTest, DoHostCallbackWithStatusError) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CudaStream> stream,
                       CudaStream::Create(executor_,
                                          /*priority=*/std::nullopt));

  bool error_callback_called = false;
  absl::Status callback_status;

  EXPECT_THAT(stream->DoHostCallbackWithStatus(
                  []() { return absl::InternalError("Test error"); },
                  [&error_callback_called, &callback_status](absl::Status s) {
                    error_callback_called = true;
                    callback_status = s;
                  }),
              IsOk());
  EXPECT_THAT(stream->BlockHostUntilDone(), IsOk());
  EXPECT_TRUE(error_callback_called);
  EXPECT_THAT(callback_status,
              StatusIs(absl::StatusCode::kInternal, "Test error"));
}

TEST_F(CudaStreamTest, CaptureStreamIsolation) {
  if (executor_->GetDeviceDescription().driver_version() <
      SemanticVersion{12, 3, 0}) {
    GTEST_SKIP()
        << "Stream capture to graph requires CUDA driver 12.3 or newer";
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CudaStream> stream,
                       CudaStream::Create(executor_,
                                          /*priority=*/std::nullopt));

  absl::Notification capture_started;
  absl::Notification main_thread_done;
  std::atomic<bool> capture_finished = false;

  std::unique_ptr<tsl::Thread> capture_thread(tsl::Env::Default()->StartThread(
      tsl::ThreadOptions(), "capture_thread", [&]() -> void {
        CUgraph graph = nullptr;
        ASSERT_OK(cuda::ToStatus(cuGraphCreate(&graph, 0)));
        ASSERT_OK_AND_ASSIGN(
            auto handle,
            stream->BeginCapture(graph, /*dependencies=*/nullptr,
                                 /*dependency_data=*/nullptr,
                                 /*num_dependencies=*/0,
                                 CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));

        CudaStream* capture_stream = handle.capturing_stream();
        // BlockHostUntilDone is not allowed on capture streams.
        EXPECT_THAT(capture_stream->BlockHostUntilDone(),
                    StatusIs(absl::StatusCode::kFailedPrecondition));
        EXPECT_THAT(capture_stream->DoHostCallbackWithStatus(
                        []() { return absl::OkStatus(); }),
                    StatusIs(absl::StatusCode::kFailedPrecondition));
        capture_started.Notify();
        main_thread_done.WaitForNotification();
        capture_finished = true;

        ASSERT_OK(handle.EndCapture());
        ASSERT_THAT(cuda::ToStatus(cuGraphDestroy(graph)), IsOk());
      }));

  capture_started.WaitForNotification();

  // 3. Default stream is not capturing, and not blocked by the background
  // capture.
  EXPECT_TRUE(stream->BlockHostUntilDone().ok());
  EXPECT_FALSE(capture_finished);

  main_thread_done.Notify();
}

TEST_F(CudaStreamTest, NestedCaptureFails) {
  if (executor_->GetDeviceDescription().driver_version() <
      SemanticVersion{12, 3, 0}) {
    GTEST_SKIP()
        << "Stream capture to graph requires CUDA driver 12.3 or newer";
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CudaStream> stream,
                       CudaStream::Create(executor_,
                                          /*priority=*/std::nullopt));

  CUgraph graph;
  std::unique_ptr<ActivateContext> activation = executor_->Activate();
  ASSERT_EQ(cuGraphCreate(&graph, 0), CUDA_SUCCESS);
  absl::Cleanup cleanup_graph = [graph] { cuGraphDestroy(graph); };

  ASSERT_OK_AND_ASSIGN(auto handle1,
                       stream->BeginCapture(graph, /*dependencies=*/nullptr,
                                            /*dependency_data=*/nullptr,
                                            /*num_dependencies=*/0,
                                            CU_STREAM_CAPTURE_MODE_GLOBAL));

  CUgraph graph2;
  ASSERT_EQ(cuGraphCreate(&graph2, 0), CUDA_SUCCESS);
  absl::Cleanup cleanup_graph2 = [graph2] { cuGraphDestroy(graph2); };
  auto handle2_or = stream->BeginCapture(graph2, /*dependencies=*/nullptr,
                                         /*dependency_data=*/nullptr,
                                         /*num_dependencies=*/0,
                                         CU_STREAM_CAPTURE_MODE_GLOBAL);
  // Second capture on the same stream fails-fast
  EXPECT_THAT(handle2_or, StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(handle1.EndCapture(), IsOk());
}

TEST_F(CudaStreamTest, ConcurrentWaitForStream) {
  constexpr int kNumWaiters = 8;
  constexpr int kNumIterations = 50;
  constexpr int kNumElements = 256;

  DeviceAddress<uint32_t> device_buf =
      executor_->AllocateArray<uint32_t>(kNumElements, 0);
  absl::Cleanup free_buf = [&] { executor_->Deallocate(&device_buf); };

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CudaStream> source_stream,
                       CudaStream::Create(executor_,
                                          /*priority=*/std::nullopt));
  std::atomic<int> completed_callbacks{0};
  std::vector<std::unique_ptr<CudaStream>> waiter_streams;
  waiter_streams.reserve(kNumWaiters);
  for (int i = 0; i < kNumWaiters; ++i) {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<CudaStream> waiter,
        CudaStream::Create(executor_, /*priority=*/std::nullopt));
    waiter_streams.push_back(std::move(waiter));
  }

  ASSERT_OK(source_stream->Memset32(&device_buf, 0xCAFEBABE,
                                    kNumElements * sizeof(uint32_t)));

  absl::Notification start;
  std::vector<std::unique_ptr<tsl::Thread>> threads;
  threads.reserve(kNumWaiters);
  for (int t = 0; t < kNumWaiters; ++t) {
    CudaStream* waiter = waiter_streams[t].get();
    threads.push_back(
        std::unique_ptr<tsl::Thread>(tsl::Env::Default()->StartThread(
            tsl::ThreadOptions(), "concurrent_wait_for", [&, waiter]() {
              start.WaitForNotification();
              for (int iter = 0; iter < kNumIterations; ++iter) {
                ASSERT_OK(waiter->WaitFor(source_stream.get()));
                ASSERT_OK(waiter->DoHostCallback([&]() {
                  completed_callbacks.fetch_add(1, std::memory_order_relaxed);
                }));
              }
              ASSERT_OK(waiter->BlockHostUntilDone());
            })));
  }
  start.Notify();
  threads.clear();

  EXPECT_EQ(completed_callbacks.load(std::memory_order_relaxed),
            kNumWaiters * kNumIterations);
}

}  // namespace
}  // namespace gpu
}  // namespace stream_executor
