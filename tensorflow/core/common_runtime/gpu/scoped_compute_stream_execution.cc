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

#include "tensorflow/core/common_runtime/gpu/scoped_compute_stream_execution.h"

#include "absl/functional/function_ref.h"
#include "absl/synchronization/mutex.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"

namespace tensorflow {
namespace {

// Attached to a stream executor: taken shared by per-stream operations and
// exclusively by whole-executor operations.
struct ExecutorComputeLock : public stream_executor::StreamExecutor::Resource {
  absl::Mutex mu;
};

// Attached to a compute stream and destroyed with it.
struct ComputeStreamLock : public stream_executor::Stream::Resource {
  explicit ComputeStreamLock(absl::Mutex* executor_mu)
      : executor_mu(executor_mu) {}

  // Owned by the stream executor of the stream, which outlives the stream.
  absl::Mutex* const executor_mu;
  absl::Mutex stream_mu;
};

}  // namespace

void RegisterComputeStream(stream_executor::Stream* stream) {
  if (stream != nullptr) {
    stream->GetOrConstructResource<ComputeStreamLock>(
        &stream->parent()->GetOrConstructResource<ExecutorComputeLock>()->mu);
  }
}

namespace internal {

void RunWithComputeStreamLock(stream_executor::Stream* stream, bool should_lock,
                              absl::FunctionRef<void()> fn) {
  ComputeStreamLock* lock = (should_lock && stream != nullptr)
                                ? stream->GetOrNullResource<ComputeStreamLock>()
                                : nullptr;
  if (lock == nullptr) {
    fn();
    return;
  }
  // Lock order is always executor_mu (shared) -> stream_mu (exclusive).
  absl::ReaderMutexLock executor_lock(*lock->executor_mu);
  absl::MutexLock stream_lock(lock->stream_mu);
  fn();
}

void RunWithSharedExecutorLock(stream_executor::StreamExecutor* executor,
                               absl::FunctionRef<void()> fn) {
  absl::ReaderMutexLock lock(
      executor->GetOrConstructResource<ExecutorComputeLock>()->mu);
  fn();
}

void RunWithAllComputeStreamLocks(stream_executor::StreamExecutor* executor,
                                  absl::FunctionRef<void()> fn) {
  absl::MutexLock lock(
      executor->GetOrConstructResource<ExecutorComputeLock>()->mu);
  fn();
}

}  // namespace internal

}  // namespace tensorflow
