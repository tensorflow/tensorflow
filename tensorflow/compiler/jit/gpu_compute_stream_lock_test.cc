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

#include "tensorflow/compiler/jit/gpu_compute_stream_lock.h"

#include <gtest/gtest.h>
#include "absl/synchronization/mutex.h"

namespace tensorflow {
namespace {

// The mutexes are process-wide, so keep this the only test in the binary.
TEST(GpuComputeStreamLockTest, OnlyMutexRequiresExactlyOneStream) {
  EXPECT_EQ(GetOnlyComputeStreamEnqueueMutex(), nullptr);

  EXPECT_EQ(GetComputeStreamEnqueueMutex("GPU", -1), nullptr);
  EXPECT_EQ(GetOnlyComputeStreamEnqueueMutex(), nullptr);

  absl::Mutex* gpu0 = GetComputeStreamEnqueueMutex("GPU", 0);
  ASSERT_NE(gpu0, nullptr);
  EXPECT_EQ(GetComputeStreamEnqueueMutex("GPU", 0), gpu0);
  EXPECT_EQ(GetOnlyComputeStreamEnqueueMutex(), gpu0);

  EXPECT_NE(GetComputeStreamEnqueueMutex("GPU", 1), gpu0);
  EXPECT_EQ(GetOnlyComputeStreamEnqueueMutex(), nullptr);
}

}  // namespace
}  // namespace tensorflow
