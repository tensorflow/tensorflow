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

#include <algorithm>
#include <memory>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/synchronization/mutex.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"

namespace tensorflow {
namespace {

// Attached to a stream executor: the locks of its compute streams.
struct ComputeStreamLocks : public stream_executor::StreamExecutor::Resource {
  absl::Mutex mu;
  absl::flat_hash_set<std::shared_ptr<absl::Mutex>> locks ABSL_GUARDED_BY(mu);
};

// Attached to a compute stream and destroyed with it.
class ComputeStreamLock : public stream_executor::Stream::Resource {
 public:
  explicit ComputeStreamLock(ComputeStreamLocks* executor_locks)
      : executor_locks_(executor_locks) {
    absl::MutexLock lock(executor_locks_->mu);
    executor_locks_->locks.insert(mu_);
  }

  ~ComputeStreamLock() override {
    absl::MutexLock lock(executor_locks_->mu);
    executor_locks_->locks.erase(mu_);
  }

  absl::Mutex* mu() const { return mu_.get(); }

 private:
  // Owned by the stream executor of the stream, which outlives the stream.
  ComputeStreamLocks* const executor_locks_;
  // Shared with RunWithAllComputeStreamLocks, which may hold it when the stream
  // is destroyed.
  const std::shared_ptr<absl::Mutex> mu_ = std::make_shared<absl::Mutex>();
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
    return lock == nullptr ? nullptr : lock->mu();
  }

  absl::MutexLockMaybe lock_;
};

}  // namespace

void RegisterComputeStream(stream_executor::Stream* stream) {
  if (stream != nullptr) {
    stream->GetOrConstructResource<ComputeStreamLock>(
        stream->parent()->GetOrConstructResource<ComputeStreamLocks>());
  }
}

namespace internal {

void RunWithComputeStreamLock(stream_executor::Stream* stream, bool should_lock,
                              absl::FunctionRef<void()> fn) {
  ScopedComputeStreamExecution scope(stream, should_lock);
  fn();
}

void RunWithAllComputeStreamLocks(stream_executor::StreamExecutor* executor,
                                  absl::FunctionRef<void()> fn) {
  std::vector<std::shared_ptr<absl::Mutex>> mutexes;
  if (ComputeStreamLocks* executor_locks =
          executor->GetOrNullResource<ComputeStreamLocks>()) {
    absl::MutexLock lock(executor_locks->mu);
    mutexes.assign(executor_locks->locks.begin(), executor_locks->locks.end());
  }
  // Lock in a fixed order, so that two callers cannot deadlock each other.
  std::sort(mutexes.begin(), mutexes.end());
  std::vector<std::unique_ptr<absl::MutexLock>> locks;
  locks.reserve(mutexes.size());
  for (const std::shared_ptr<absl::Mutex>& mu : mutexes) {
    locks.push_back(std::make_unique<absl::MutexLock>(*mu));
  }
  fn();
}

}  // namespace internal

}  // namespace tensorflow
