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

#include "xla/backends/gpu/runtime/launch_ordering.h"

#include <cstddef>
#include <iterator>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "xla/backends/gpu/runtime/event_pool.h"
#include "xla/stream_executor/event.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/util.h"
#include "tsl/profiler/lib/traceme.h"

namespace xla::gpu {

void LaunchEventPool::ReclaimCompletedLocked() {
  while (!retired_.empty()) {
    const RetiredBatch& batch = retired_.front();
    bool all_done = absl::c_all_of(batch.fences, [](const Event& fence) {
      return fence->get()->PollForStatus() !=
             stream_executor::Event::Status::kPending;
    });
    if (!all_done) {
      break;
    }
    retired_.pop_front();
  }
}

absl::StatusOr<LaunchEventPool::Event> LaunchEventPool::GetOrCreateEvent() {
  {
    absl::MutexLock lock(mu_);
    ReclaimCompletedLocked();
  }
  return event_pool_.GetOrCreateEvent();
}

absl::StatusOr<LaunchEventPool::Event> LaunchEventPool::GetOrCreateFence() {
  return fence_pool_.GetOrCreateEvent();
}

void LaunchEventPool::Retire(std::vector<Event> events,
                             std::vector<Event> fences) {
  if (events.empty()) {
    return;
  }
  absl::MutexLock lock(mu_);
  ReclaimCompletedLocked();
  retired_.push_back({std::move(events), std::move(fences)});
}

void LaunchEventPool::Abandon(std::vector<Event> events) {
  if (events.empty()) {
    return;
  }
  absl::MutexLock lock(mu_);
  abandoned_.insert(abandoned_.end(), std::make_move_iterator(events.begin()),
                    std::make_move_iterator(events.end()));
}

void LaunchOrdering::RecordParticipatingStream(
    stream_executor::Stream* stream) {
  if (seen_streams_.insert(stream).second) {
    participating_streams_.push_back(stream);
  }
}

absl::StatusOr<stream_executor::Event*> LaunchOrdering::TakeLaunchEvent(
    stream_executor::Stream* stream, absl::string_view producer) {
  ABSL_ASSIGN_OR_RETURN(LaunchEventPool::Event event, pool_->GetOrCreateEvent());
  stream_executor::Event* raw = event->get();
  events_.push_back(std::move(event));
  RecordParticipatingStream(stream);
  const size_t launch_number = ++launch_count_;
  XLA_VLOG_DEVICE(3, stream->parent()->device_ordinal())
      << producer << " records launch event " << launch_number << " on "
      << stream;
  auto [it, inserted] =
      latest_.insert_or_assign(stream, Launch{launch_number, raw});
  if (inserted) {
    producer_streams_.push_back(stream);
  }
  return raw;
}

absl::Status LaunchOrdering::WaitForLaunchEvents(
    stream_executor::Stream* stream, absl::string_view consumer) {
  int waits = 0;
  size_t& waited = waited_[stream];
  for (stream_executor::Stream* producer : producer_streams_) {
    const Launch& launch = latest_.at(producer);
    if (producer == stream || launch.number <= waited) {
      continue;
    }
    ABSL_RETURN_IF_ERROR(stream->WaitFor(launch.event));
    if (waits++ == 0) {
      RecordParticipatingStream(stream);
    }
  }
  waited = launch_count_;
  if (waits > 0) {
    XLA_VLOG_DEVICE(3, stream->parent()->device_ordinal())
        << consumer << " waits on " << waits << " launch events on " << stream;
    tsl::profiler::TraceMe::InstantActivity([&] {
      return absl::StrFormat("LaunchOrdering: %s waits on %d launch(es)",
                             consumer, waits);
    });
  }
  return absl::OkStatus();
}

absl::Status LaunchOrdering::Retire() {
  if (events_.empty()) {
    return absl::OkStatus();
  }
  std::vector<LaunchEventPool::Event> events = std::move(events_);
  std::vector<stream_executor::Stream*> streams =
      std::move(participating_streams_);
  events_.clear();
  latest_.clear();
  waited_.clear();
  seen_streams_.clear();
  participating_streams_.clear();
  producer_streams_.clear();

  std::vector<LaunchEventPool::Event> fences;
  fences.reserve(streams.size());
  for (stream_executor::Stream* stream : streams) {
    absl::StatusOr<LaunchEventPool::Event> fence = pool_->GetOrCreateFence();
    if (!fence.ok()) {
      pool_->Abandon(std::move(events));
      return fence.status();
    }
    if (absl::Status status = stream->RecordEvent((*fence)->get());
        !status.ok()) {
      pool_->Abandon(std::move(events));
      return status;
    }
    fences.push_back(std::move(*fence));
  }
  pool_->Retire(std::move(events), std::move(fences));
  return absl::OkStatus();
}

}  // namespace xla::gpu
