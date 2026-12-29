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

#include "absl/functional/function_ref.h"
#include "absl/synchronization/mutex.h"
#include "xla/stream_executor/stream.h"

namespace tensorflow {
namespace {

// Attached to a compute stream and destroyed with it.
struct ComputeStreamLock : public stream_executor::Stream::Resource {
  absl::Mutex mu;
};

// Holds the lock of a compute stream for its lifetime.
class ScopedComputeStreamExecution {
 public:
  // Locks only if `should_lock` and `stream` is a registered compute stream.
  ScopedComputeStreamExecution(stream_executor::Stream* stream,
                               bool should_lock)
      : lock_(should_lock ? FindMutex(stream) : nullptr) {}

 private:
  static absl::Mutex* FindMutex(stream_executor::Stream* stream) {
    if (stream == nullptr) {
      return nullptr;
    }
    ComputeStreamLock* lock = stream->GetOrNullResource<ComputeStreamLock>();
    return lock == nullptr ? nullptr : &lock->mu;
  }

  absl::MutexLockMaybe lock_;
};

}  // namespace

void RegisterComputeStream(stream_executor::Stream* stream) {
  if (stream != nullptr) {
    stream->GetOrConstructResource<ComputeStreamLock>();
  }
}

namespace internal {

void RunWithComputeStreamLock(stream_executor::Stream* stream, bool should_lock,
                              absl::FunctionRef<void()> fn) {
  ScopedComputeStreamExecution scope(stream, should_lock);
  fn();
}

}  // namespace internal

}  // namespace tensorflow
