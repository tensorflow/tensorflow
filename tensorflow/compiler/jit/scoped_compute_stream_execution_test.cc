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

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/synchronization/notification.h"
#include "absl/time/time.h"
#include "xla/stream_executor/mock_stream.h"
#include "xla/stream_executor/stream.h"
#include "xla/tsl/platform/env.h"

namespace tensorflow {
namespace {

using ::testing::NiceMock;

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
  NiceMock<stream_executor::MockStream> stream;
  EXPECT_FALSE(ExcludesLaunch(&stream, /*should_lock=*/true));

  RegisterComputeStream(&stream);
  EXPECT_TRUE(ExcludesLaunch(&stream, /*should_lock=*/true));
  EXPECT_FALSE(ExcludesLaunch(&stream, /*should_lock=*/false));
}

}  // namespace
}  // namespace tensorflow
