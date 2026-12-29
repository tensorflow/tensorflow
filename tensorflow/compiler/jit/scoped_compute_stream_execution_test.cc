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

#include "tensorflow/compiler/jit/scoped_compute_stream_execution.h"

#include <memory>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/synchronization/notification.h"
#include "absl/time/time.h"
#include "xla/stream_executor/mock_stream.h"
#include "xla/stream_executor/mock_stream_executor.h"
#include "xla/stream_executor/stream.h"
#include "xla/tsl/platform/env.h"

namespace tensorflow {
namespace {

using ::testing::NiceMock;
using ::testing::Return;

// Returns whether a launch on `stream` has to wait for a function that runs
// under RunWithComputeStreamLock(stream, should_lock) to return.
bool ExcludesLaunch(stream_executor::Stream* stream, bool should_lock) {
  absl::Notification launched;
  // Joined after the lock is released.
  std::unique_ptr<tsl::Thread> thread;
  return RunWithComputeStreamLock(stream, should_lock, [&] {
    thread.reset(
        tsl::Env::Default()->StartThread(tsl::ThreadOptions(), "launch", [&] {
          RunWithComputeStreamLock(stream, /*should_lock=*/true,
                                   [&] { launched.Notify(); });
        }));
    return !launched.WaitForNotificationWithTimeout(absl::Milliseconds(200));
  });
}

TEST(ScopedComputeStreamExecutionTest, LocksOnlyRegisteredStream) {
  NiceMock<stream_executor::MockStreamExecutor> executor;
  NiceMock<stream_executor::MockStream> stream;
  ON_CALL(stream, parent()).WillByDefault(Return(&executor));
  EXPECT_FALSE(ExcludesLaunch(&stream, /*should_lock=*/true));

  RegisterComputeStream(&stream);
  EXPECT_TRUE(ExcludesLaunch(&stream, /*should_lock=*/true));
  EXPECT_FALSE(ExcludesLaunch(&stream, /*should_lock=*/false));
}

TEST(ScopedComputeStreamExecutionTest, RunWithAllComputeStreamLocks) {
  NiceMock<stream_executor::MockStreamExecutor> executor;
  NiceMock<stream_executor::MockStreamExecutor> other_executor;
  NiceMock<stream_executor::MockStream> stream0;
  NiceMock<stream_executor::MockStream> stream1;
  NiceMock<stream_executor::MockStream> other_stream;
  ON_CALL(stream0, parent()).WillByDefault(Return(&executor));
  ON_CALL(stream1, parent()).WillByDefault(Return(&executor));
  ON_CALL(other_stream, parent()).WillByDefault(Return(&other_executor));
  RegisterComputeStream(&stream0);
  RegisterComputeStream(&stream1);
  RegisterComputeStream(&other_stream);

  absl::Notification launched0;
  absl::Notification launched1;
  absl::Notification launched_other;
  std::vector<std::unique_ptr<tsl::Thread>> threads;
  auto launch = [&](stream_executor::Stream* stream,
                    absl::Notification* launched) {
    threads.emplace_back(tsl::Env::Default()->StartThread(
        tsl::ThreadOptions(), "launch", [stream, launched] {
          RunWithComputeStreamLock(stream, /*should_lock=*/true,
                                   [&] { launched->Notify(); });
        }));
  };

  RunWithAllComputeStreamLocks(&executor, [&] {
    launch(&stream0, &launched0);
    launch(&stream1, &launched1);
    launch(&other_stream, &launched_other);
    // Only launches on the streams of `executor` have to wait.
    launched_other.WaitForNotification();
    EXPECT_FALSE(
        launched0.WaitForNotificationWithTimeout(absl::Milliseconds(200)));
    EXPECT_FALSE(launched1.HasBeenNotified());
  });
  launched0.WaitForNotification();
  launched1.WaitForNotification();
  threads.clear();
}

TEST(ScopedComputeStreamExecutionTest,
     RunWithAllComputeStreamLocksReturnsResult) {
  NiceMock<stream_executor::MockStreamExecutor> executor;
  NiceMock<stream_executor::MockStream> stream;
  ON_CALL(stream, parent()).WillByDefault(Return(&executor));
  RegisterComputeStream(&stream);

  EXPECT_EQ(RunWithAllComputeStreamLocks(&executor, [] { return 42; }), 42);
}

TEST(ScopedComputeStreamExecutionTest, DestroyedStreamIsNotLocked) {
  NiceMock<stream_executor::MockStreamExecutor> executor;
  {
    NiceMock<stream_executor::MockStream> stream;
    ON_CALL(stream, parent()).WillByDefault(Return(&executor));
    RegisterComputeStream(&stream);
  }

  // The lock of the destroyed stream is gone, and the stream is not accessed.
  bool ran = false;
  RunWithAllComputeStreamLocks(&executor, [&] { ran = true; });
  EXPECT_TRUE(ran);
}

}  // namespace
}  // namespace tensorflow
