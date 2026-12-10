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

#ifndef XLA_BACKENDS_GPU_RUNTIME_LAUNCH_ORDERING_H_
#define XLA_BACKENDS_GPU_RUNTIME_LAUNCH_ORDERING_H_

#include <cstddef>
#include <deque>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "xla/backends/gpu/runtime/event_pool.h"
#include "xla/stream_executor/event.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"

namespace xla::gpu {

// Launch-ordering events, kept apart from every other user of EventPool.
// Retired events are held alongside completion fences recorded on the streams
// that produced or waited on them and only return to the pool once GPU work on
// those streams has completed.
class LaunchEventPool : public stream_executor::StreamExecutor::Resource {
 public:
  using Event = EventPool::Event;

  explicit LaunchEventPool(stream_executor::StreamExecutor* executor)
      : event_pool_(executor), fence_pool_(executor) {}

  absl::StatusOr<Event> GetOrCreateEvent();
  absl::StatusOr<Event> GetOrCreateFence();

  // Retires `events` until all `fences` complete on the GPU.
  void Retire(std::vector<Event> events, std::vector<Event> fences);

  // Holds events whose completion fences could not be recorded until the pool
  // is destroyed, preventing premature reuse across executions.
  void Abandon(std::vector<Event> events);

 private:
  void ReclaimCompletedLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  struct RetiredBatch {
    std::vector<Event> events;
    std::vector<Event> fences;
  };

  EventPool event_pool_;
  EventPool fence_pool_;
  absl::Mutex mu_;
  std::deque<RetiredBatch> retired_ ABSL_GUARDED_BY(mu_);
  std::vector<Event> abandoned_ ABSL_GUARDED_BY(mu_);
};

// Kernels on one stream run in order. Across streams the GPU dispatches
// kernels as they become ready, not in the order the host issued them, so a
// compute kernel issued after a collective can take the SMs first and make the
// collective wait.
//
// A launch-completion event fires once all blocks of a kernel are dispatched,
// unlike a recorded event, which fires once the kernel completes. The thunk
// whose kernel records one is a producer, and every later thunk is a consumer
// whose stream waits on the events recorded before it, so its kernels start
// after the kernel of the producer is on the SMs, while that kernel still
// runs. Producers are NCCL, ragged all-to-all and XLA collective kernels.
// Compute kernels record no event and keep stream order among themselves. A
// wait needs only the latest launch of each other stream, so one
// LaunchOrdering per execution keeps one launch per stream. In
//
//   fusion.0, all-reduce.1, fusion.2, all-gather.3, fusion.4
//
// fusion.2 and all-gather.3 wait on all-reduce.1, fusion.4 on all-gather.3. A
// stream waits on each event once, and not on events recorded on itself.
class LaunchOrdering {
 public:
  explicit LaunchOrdering(LaunchEventPool* pool) : pool_(pool) {}

  LaunchOrdering(const LaunchOrdering&) = delete;
  LaunchOrdering& operator=(const LaunchOrdering&) = delete;
  LaunchOrdering(LaunchOrdering&&) = default;
  LaunchOrdering& operator=(LaunchOrdering&&) = default;

  // Returns the event the producer must record on its launch on stream.
  absl::StatusOr<stream_executor::Event*> TakeLaunchEvent(
      stream_executor::Stream* stream, absl::string_view producer);

  // Waits on launches other streams recorded since the stream last waited here.
  absl::Status WaitForLaunchEvents(stream_executor::Stream* stream,
                                   absl::string_view consumer);

  // Retires all borrowed launch events to the pool gated on completion fences
  // recorded on all streams that produced or waited on them.
  absl::Status Retire();

 private:
  struct Launch {
    size_t number;  // counts the launches of the execution from one
    stream_executor::Event* event;
  };

  // Records `stream` as participating in launch ordering (for Retire()).
  void RecordParticipatingStream(stream_executor::Stream* stream);

  LaunchEventPool* pool_;
  size_t launch_count_ = 0;
  std::vector<LaunchEventPool::Event> events_;
  absl::flat_hash_set<stream_executor::Stream*> seen_streams_;
  std::vector<stream_executor::Stream*> participating_streams_;
  std::vector<stream_executor::Stream*> producer_streams_;
  absl::flat_hash_map<stream_executor::Stream*, Launch> latest_;
  absl::flat_hash_map<stream_executor::Stream*, size_t> waited_;
};

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_RUNTIME_LAUNCH_ORDERING_H_
