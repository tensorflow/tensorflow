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

#ifndef TENSORFLOW_CORE_COMMON_RUNTIME_GPU_SCOPED_COMPUTE_STREAM_EXECUTION_H_
#define TENSORFLOW_CORE_COMMON_RUNTIME_GPU_SCOPED_COMPUTE_STREAM_EXECUTION_H_

#include <optional>
#include <type_traits>
#include <utility>

#include "absl/functional/function_ref.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"

namespace tensorflow {

// Marks `stream` as a GPU compute stream by attaching a lock to it (see
// RunWithComputeStreamLock). The lock lives as long as the stream. Marking a
// marked stream or nullptr is a no-op.
void RegisterComputeStream(stream_executor::Stream* stream);

namespace internal {
void RunWithComputeStreamLock(stream_executor::Stream* stream, bool should_lock,
                              absl::FunctionRef<void()> fn);
void RunWithSharedExecutorLock(stream_executor::StreamExecutor* executor,
                               absl::FunctionRef<void()> fn);
void RunWithAllComputeStreamLocks(stream_executor::StreamExecutor* executor,
                                  absl::FunctionRef<void()> fn);

template <typename Fn, typename Run, typename... Args>
auto RunWithResult(Fn&& fn, Run run, Args... args) {
  if constexpr (std::is_void_v<std::invoke_result_t<Fn&>>) {
    run(args..., fn);
  } else {
    std::optional<std::invoke_result_t<Fn&>> result;
    run(args..., [&] { result.emplace(fn()); });
    return std::move(*result);
  }
}
}  // namespace internal

// Runs `fn` and returns its result, if any. `fn` runs while holding the lock of
// `stream` if `should_lock` and `stream` is a registered compute stream. The
// lock serializes host-side enqueueing on the stream and excludes whole-device
// operations guarded by RunWithAllComputeStreamLocks on the stream's executor,
// while allowing sibling compute streams on the same executor to run in
// parallel.
//
// The lock is not reentrant. Do not hold it for modules with cross-device
// collectives or host transfers that may block on work targeting the same
// stream, and do not acquire resource variable locks while holding it.
template <typename Fn>
auto RunWithComputeStreamLock(stream_executor::Stream* stream, bool should_lock,
                              Fn&& fn) {
  return internal::RunWithResult(fn, internal::RunWithComputeStreamLock, stream,
                                 should_lock);
}

template <typename Fn>
auto RunWithComputeStreamLock(stream_executor::Stream* stream, Fn&& fn) {
  return internal::RunWithResult(fn, internal::RunWithComputeStreamLock, stream,
                                 /*should_lock=*/true);
}

// Runs `fn` and returns its result, if any. `fn` holds a shared lock on
// `executor`, excluding whole-device operations guarded by
// RunWithAllComputeStreamLocks while allowing concurrent compute-stream
// launches and other RunWithSharedExecutorLock calls on `executor`.
//
// The lock is not reentrant; the restrictions of RunWithComputeStreamLock
// apply.
template <typename Fn>
auto RunWithSharedExecutorLock(stream_executor::StreamExecutor* executor,
                               Fn&& fn) {
  return internal::RunWithResult(fn, internal::RunWithSharedExecutorLock,
                                 executor);
}

// Runs `fn` and returns its result, if any. `fn` runs with exclusive access
// over `executor`, excluding all RunWithComputeStreamLock calls on streams of
// `executor` (including streams registered concurrently),
// RunWithSharedExecutorLock calls, and other RunWithAllComputeStreamLocks calls
// on `executor`. Hold it while synchronizing `executor`.
//
// The lock is not reentrant; the restrictions of RunWithComputeStreamLock
// apply.
template <typename Fn>
auto RunWithAllComputeStreamLocks(stream_executor::StreamExecutor* executor,
                                  Fn&& fn) {
  return internal::RunWithResult(fn, internal::RunWithAllComputeStreamLocks,
                                 executor);
}

}  // namespace tensorflow

#endif  // TENSORFLOW_CORE_COMMON_RUNTIME_GPU_SCOPED_COMPUTE_STREAM_EXECUTION_H_
