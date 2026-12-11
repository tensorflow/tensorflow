/* Copyright 2019 The OpenXLA Authors.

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

#include "xla/pjrt/se/local_device_state.h"

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/base/casts.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "xla/client/local_client.h"
#include "xla/pjrt/async_work_runner.h"
#include "xla/pjrt/se/buffer_sequencing_event.h"
#include "xla/pjrt/worker_thread.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/sycl/sycl_platform_id.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/tsl/protobuf/error_codes.pb.h"
#include "xla/tsl/util/env_var.h"
#include "xla/util.h"
#include "tsl/profiler/lib/traceme.h"

namespace xla {

LocalDeviceState::LocalDeviceState(se::StreamExecutor* executor,
                                   LocalClient* client,
                                   AllocationModel allocation_model,
                                   std::optional<int> max_inflight_computations,
                                   bool allow_event_reuse,
                                   bool use_callback_stream, int device_ordinal,
                                   std::optional<StreamOptions> stream_options,
                                   bool schedule_async,
                                   DeviceErrorCallback device_error_callback)
    : allocation_model_(allocation_model),
      event_pool_(allow_event_reuse),
      executor_(executor),
      client_(client),
      device_error_callback_(std::move(device_error_callback)) {
  if (max_inflight_computations.has_value()) {
    compute_semaphore_.emplace(*max_inflight_computations);
  }

  // Setting XLA_PJRT_GPU_ALLOW_DELETE_BEFORE_FULFILL to false will:
  // 1. disallow the host to schedule `create buffer -> use -> delete ->
  // fulfill`, which is a use case unit tested in
  // StreamExecutorGpuClientTest.DeleteBufferThenFulfillBufferNoDeadLock.
  // 2. potentially reduce spikes in HBM usage because the host will wait for
  // buffer fulfillment to be scheduled before destructing it.
  absl::Status status =
      tsl::ReadBoolFromEnvVar("XLA_PJRT_GPU_ALLOW_DELETE_BEFORE_FULFILL", true,
                              &allow_delete_before_fulfill_);
  if (!status.ok()) {
    LOG(ERROR) << "Failed to read XLA_PJRT_GPU_ALLOW_DELETE_BEFORE_FULFILL: "
               << status;
  }

  // Setting XLA_PJRT_GPU_HOST_WAIT_CROSS_DEVICE_COPIES to true makes a D2D copy
  // wait on the host for events from other devices, instead of making its
  // stream wait on them. See b/578068384.
  status = tsl::ReadBoolFromEnvVar("XLA_PJRT_GPU_HOST_WAIT_CROSS_DEVICE_COPIES",
                                   false, &host_wait_cross_device_copies_);
  if (!status.ok()) {
    LOG(ERROR) << "Failed to read XLA_PJRT_GPU_HOST_WAIT_CROSS_DEVICE_COPIES: "
               << status;
  }

  local_hardware_id_ = executor_->device_ordinal();
  local_device_id_ =
      device_ordinal != -1 ? device_ordinal : executor_->device_ordinal();

  int num_device_to_host_streams =
      stream_options.has_value() ? stream_options->num_device_to_host_streams
                                 : kNumDeviceToHostStreams;
  int num_device_to_device_streams =
      stream_options.has_value() ? stream_options->num_device_to_device_streams
                                 : kNumDeviceToDeviceStreams;

  // Remove duplicate priority values and sort them in ascending order.
  absl::btree_set<int> compute_stream_priorities;
  if (stream_options.has_value()) {
    compute_stream_priorities.insert(
        stream_options->compute_stream_priorities.begin(),
        stream_options->compute_stream_priorities.end());
  }

  auto create_stream =
      [executor, &compute_stream_priorities](
          const std::string& name,
          std::optional<std::variant<se::StreamPriority, int>> priority =
              std::nullopt) {
        if (!priority.has_value() && !compute_stream_priorities.empty()) {
          // If no priority is given and priorities are specified, use the
          // largest priority value.
          priority = *compute_stream_priorities.rbegin();
        }
        absl::StatusOr<std::unique_ptr<se::Stream>> stream =
            executor->CreateStream(priority);
        CHECK_OK(stream) << "Failed to create stream: " << name;
        if (*stream != nullptr) {
          (*stream)->SetName(name);
        }
        return std::move(*stream);
      };
  if (compute_stream_priorities.empty()) {
    // One compute stream at the platform's default priority, keyed by 0.
    compute_streams_.emplace(0, create_stream("Compute"));
  }
  for (int priority : compute_stream_priorities) {
    compute_streams_.emplace(
        priority,
        create_stream(absl::StrFormat("Compute (priority %d)", priority),
                      priority));
  }
  host_to_device_stream_ = create_stream("Host-to-device");
  if (use_callback_stream) {
    callback_stream_map_ =
        absl::flat_hash_map<se::Stream*, std::unique_ptr<se::Stream>>();
  }
  device_to_host_streams_.reserve(num_device_to_host_streams);
  for (int i = 0; i < num_device_to_host_streams; ++i) {
    device_to_host_streams_.emplace_back(
        create_stream(absl::StrFormat("Device-to-host #%d", i)));
  }
  device_to_device_streams_.reserve(num_device_to_device_streams);
  // TODO(intel-tf): Allow non-zero (non-default) stream priority for SYCL
  // streams once the underlying implementation is available.
  se::StreamPriority d2d_priority =
      executor->GetPlatform()->id() == stream_executor::sycl::kSyclPlatformId
          ? se::StreamPriority::Default
          : se::StreamPriority::Highest;
  for (int i = 0; i < num_device_to_device_streams; ++i) {
    device_to_device_streams_.emplace_back(create_stream(
        absl::StrFormat("Device-to-device #%d", i), d2d_priority));
  }
  fixed_size_pool_usage_streams_.reserve(kNumFixedSizePoolUsageStreams);
  for (int i = 0; i < kNumFixedSizePoolUsageStreams; ++i) {
    fixed_size_pool_usage_streams_.emplace_back(
        create_stream(absl::StrFormat("Fixed size pool #%d", i)));
  }
  external_ready_event_streams_.reserve(kNumExternalReadyEventStreams);
  for (int i = 0; i < kNumExternalReadyEventStreams; ++i) {
    external_ready_event_streams_.emplace_back(
        create_stream(absl::StrFormat("External ready event #%d", i)));
  }
  tsl::ThreadOptions thread_options;
  thread_options.numa_node = executor->numa_node();
  execute_thread_ = std::make_unique<WorkerThread>(
      tsl::Env::Default(), thread_options, "py_xla_execute");
  if (schedule_async) {
    async_dispatch_thread_ = std::make_unique<WorkerThread>(
        tsl::Env::Default(), thread_options, "py_xla_dispatch");
  }
  callback_thread_ = std::make_unique<WorkerThread>(
      tsl::Env::Default(), thread_options, "py_xla_callback");
  cleanup_thread_ = std::make_unique<WorkerThread>(
      tsl::Env::Default(), thread_options, "py_xla_cleanup");
}

LocalDeviceState::~LocalDeviceState() {
  absl::Status status = SynchronizeAllActivity();
  if (!status.ok()) {
    LOG(ERROR) << "Error when closing device: " << status;
  }

  // 1. Join scheduling threads first to prevent any new work from being
  // enqueued.
  execute_thread_.reset();
  async_dispatch_thread_.reset();

  // 2. Clear streams and stream pools to trigger all pending
  // callbacks/finalizations.
  // Drain the callback thread before touching compute_events_.
  //
  // After SynchronizeAllActivity() above, all GPU host-callbacks registered
  // via hipLaunchHostFunc / ThenExecuteCallback have been *invoked*, which
  // means every callback_thread_->Schedule() call they contain has already
  // been issued.  Those closures (e.g. the AndThen that calls
  // compute_events_.pop_front()) may still be sitting in the queue or
  // actively executing.
  //
  // Because compute_events_ is declared *after* callback_thread_ in the
  // class, C++ destroys it *before* callback_thread_'s destructor joins the
  // worker thread — creating a window where pop_front() runs on an
  // already-destroyed deque (undefined behaviour / use-after-free).
  //
  // Draining the thread here closes that window: every closure enqueued
  // before this point completes before we touch compute_events_.
  callback_thread_->Drain();

  // Explicitly delete all the streams and events to ensure that their callbacks
  // are executed before the destruction of the LocalDeviceState and its
  // callback threads.
  external_ready_event_streams_.clear();
  fixed_size_pool_usage_streams_.clear();
  device_to_device_streams_.clear();
  device_to_host_streams_.clear();
  {
    absl::MutexLock lock(stream_pool_mu_);
    usage_stream_pool_ = {};
  }
  {
    absl::MutexLock lock(callback_stream_map_mu_);
    if (callback_stream_map_.has_value()) {
      callback_stream_map_.reset();
    }
  }
  host_to_device_stream_.reset();
  // Destroy the compute streams but keep their entries, so `compute_stream()`
  // still finds its entry and returns nullptr.
  for (auto& [priority, stream] : compute_streams_) {
    stream.reset();
  }

  // 3. Join callback/cleanup threads to execute all pending tasks.
  callback_thread_.reset();
  cleanup_thread_.reset();

  // 4. Finally, clear compute events.
  compute_events_.clear();
}

absl::Status LocalDeviceState::SynchronizeAllActivity() {
  absl::Status status;
  // TODO(phawkins): in theory the call to SynchronizeAllActivity below should
  // suffice. However on the Host platform SynchronizeAllActivity is a dummy
  // implementation that doesn't actually block. To make sure activity has
  // stopped, also block on the compute streams. If SynchronizeAllActivity is
  // fixed, we could remove the BlockHostUntilDone call.
  for (const auto& [priority, stream] : compute_streams_) {
    status.Update(stream->BlockHostUntilDone());
  }
  if (callback_stream_map_.has_value()) {
    absl::MutexLock lock(callback_stream_map_mu_);
    for (auto& callback_stream : callback_stream_map_.value()) {
      status.Update(callback_stream.second->BlockHostUntilDone());
    }
  }
  for (auto& stream : device_to_host_streams_) {
    status.Update(stream->BlockHostUntilDone());
  }
  bool ok = compute_stream()->parent()->SynchronizeAllActivity();
  if (!ok) {
    status.Update(Unknown("SynchronizeAllActivity failed."));
  }
  return status;
}

absl::Status LocalDeviceState::ThenMemcpyDeviceToDevice(
    se::Stream* transfer_stream, se::Stream* dst_stream,
    se::DeviceAddressBase src_buffer, se::DeviceAddressBase dst_buffer) {
  // The default implementation simply calls MemcpyD2D, and assumes that
  // the buffer addresses identify the devices. This does not work
  // on all platforms; this method is virtual so it can be overridden.
  return transfer_stream->MemcpyD2D(&dst_buffer, src_buffer, dst_buffer.size());
}

absl::Status LocalDeviceState::ThenExecuteCallback(
    se::Stream* stream, absl::AnyInvocable<void() &&> callback,
    absl::AnyInvocable<void(absl::Status) &&> error_cb, absl::string_view tag) {
  tsl::profiler::TraceMe traceme([&] {
    return tag.empty() ? "ThenExecuteCallback"
                       : absl::StrCat("ThenExecuteCallback:", tag);
  });
  if (callback_stream_map_.has_value()) {
    se::Stream* callback_exec_stream = nullptr;
    {
      // Prevent concurrent updates to the callback stream map.
      absl::MutexLock lock(callback_stream_map_mu_);
      auto it = callback_stream_map_->find(stream);
      if (it == callback_stream_map_->end()) {
        tsl::profiler::TraceMe traceme_create("CreateCallbackStream");
        ABSL_ASSIGN_OR_RETURN(auto new_stream, executor_->CreateStream());
        new_stream->SetName(
            absl::StrFormat("Callback for %s", stream->GetName()));
        it =
            callback_stream_map_->insert({stream, std::move(new_stream)}).first;
      }
      callback_exec_stream = it->second.get();
    }
    tsl::profiler::TraceMe traceme_create("LocalDeviceState::WaitFor");
    ABSL_RETURN_IF_ERROR(callback_exec_stream->WaitFor(stream));
    stream = callback_exec_stream;
  }
  if (error_cb || device_error_callback_) {
    error_cb = [this, cb = std::move(error_cb),
                worker = callback_thread_.get()](absl::Status status) mutable {
      worker->Schedule([this, cb = std::move(cb), status]() mutable {
        if (device_error_callback_ && !absl::IsCancelled(status)) {
          device_error_callback_(status);
        }
        if (cb) {
          std::move(cb)(status);
        }
      });
    };
  }
  return stream->DoHostCallback(
      [worker = callback_thread_.get(),
       callback{std::move(callback)}]() mutable {
        worker->Schedule(std::move(callback));
      },
      std::move(error_cb));
}

se::Stream* LocalDeviceState::ComputeStreamForPriority(int priority) const {
  // `compute_streams_` is ordered from the smallest to the largest value.
  // `lower_bound` returns the first element with a key >= `priority`.
  auto at_or_above = compute_streams_.lower_bound(priority);
  // If `priority` <= the first element's key, we use the first element.
  if (at_or_above == compute_streams_.begin()) {
    return at_or_above->second.get();
  }
  auto below = std::prev(at_or_above);
  // If `priority` > all the keys, we use the last element.
  if (at_or_above == compute_streams_.end()) {
    return below->second.get();
  }
  const int64_t distance_above = int64_t{at_or_above->first} - priority;
  const int64_t distance_below = int64_t{priority} - below->first;
  // Return the stream with the smaller distance. If the distances are equal,
  // return the stream with the higher priority.
  return distance_above < distance_below ? at_or_above->second.get()
                                         : below->second.get();
}

se::Stream* LocalDeviceState::GetDeviceToHostStream() {
  absl::MutexLock lock(mu_);
  int i = next_device_to_host_stream_;
  next_device_to_host_stream_ =
      (next_device_to_host_stream_ + 1) % device_to_host_streams_.size();
  return device_to_host_streams_.at(i).get();
}

se::Stream* LocalDeviceState::GetDeviceToDeviceStream() {
  absl::MutexLock lock(mu_);
  int i = next_device_to_device_stream_;
  next_device_to_device_stream_ =
      (next_device_to_device_stream_ + 1) % device_to_device_streams_.size();
  return device_to_device_streams_.at(i).get();
}

se::Stream* LocalDeviceState::GetFixedSizePoolUsageStream() {
  absl::MutexLock lock(mu_);
  int i = next_fixed_size_pool_usage_stream_;
  next_fixed_size_pool_usage_stream_ =
      (next_fixed_size_pool_usage_stream_ + 1) %
      fixed_size_pool_usage_streams_.size();
  return fixed_size_pool_usage_streams_.at(i).get();
}

se::Stream* LocalDeviceState::GetExternalReadyEventStream() {
  absl::MutexLock lock(mu_);
  int i = next_external_ready_event_stream_;
  next_external_ready_event_stream_ = (next_external_ready_event_stream_ + 1) %
                                      external_ready_event_streams_.size();
  return external_ready_event_streams_.at(i).get();
}

absl::StatusOr<se::Stream*> LocalDeviceState::GetStreamFromExternalStream(
    std::intptr_t stream) {
  // TODO(skyewm): replace with map lookup if performance is an issue (currently
  // it just iterates over 4 streams).
  for (const std::unique_ptr<se::Stream>& se_stream :
       external_ready_event_streams_) {
    if (absl::bit_cast<std::intptr_t>(
            se_stream->platform_specific_handle().stream) == stream) {
      return se_stream.get();
    }
  }
  return NotFound(
      "GetStreamFromExternalStream failed to find stream. Only GPU streams "
      "used for dlpack imports are supported.");
}

std::vector<se::Stream*> LocalDeviceState::GetDeviceToDeviceStreams() {
  absl::MutexLock lock(mu_);
  std::vector<se::Stream*> result;
  result.reserve(device_to_device_streams_.size());
  for (const auto& stream : device_to_device_streams_) {
    result.push_back(stream.get());
  }
  return result;
}

std::unique_ptr<se::Stream> LocalDeviceState::BorrowStreamFromPool() {
  {
    absl::MutexLock lock(stream_pool_mu_);
    if (!usage_stream_pool_.empty()) {
      std::unique_ptr<se::Stream> stream = std::move(usage_stream_pool_.top());
      usage_stream_pool_.pop();
      auto status = stream->RefreshStatus();  // Can return error::Unimplemented
      // Stream may fail with "ABORTED: Bad connection".
      if (status.code() != tsl::error::ABORTED) {
        CHECK(stream->ok()) << status;
      }
      return stream;
    }
  }

  // The stream pool is empty, create a new stream.
  absl::StatusOr<std::unique_ptr<se::Stream>> stream =
      compute_stream()->parent()->CreateStream();
  CHECK_OK(stream);
  (*stream)->SetName("Pool stream");
  return std::move(*stream);
}

void LocalDeviceState::ReturnStreamToPool(std::unique_ptr<se::Stream> stream) {
  auto status = stream->RefreshStatus();  // Can return error::Unimplemented
  // Stream may fail with "ABORTED: Bad connection".
  if (status.code() != tsl::error::ABORTED) {
    CHECK(stream->ok()) << status;
  }
  absl::MutexLock lock(stream_pool_mu_);
  usage_stream_pool_.push(std::move(stream));
}

absl::Status LocalDeviceState::AllocateAndRecordEvent(
    BufferSequencingEventRef event, se::Stream* stream, absl::string_view tag,
    absl::AnyInvocable<void() &&> cleanup) {
  auto status = [&]() {
    ABSL_ASSIGN_OR_RETURN(EventPool::Handle device_event,
                     event_pool().AllocateEvent(stream->parent()));
    event_pool().ThenRecordEvent(stream, device_event);
    event->SetSequencingEvent(std::move(device_event), stream);
    return ThenExecuteCallback(
        stream,
        [event, cleanup = std::move(cleanup)]() mutable {
          if (cleanup) {
            std::move(cleanup)();
            cleanup = nullptr;
          }
          event.SetStateConcrete();
        },
        [event](absl::Status status) {
          event.SetError(event->AppendErrorContext(status));
        },
        tag);
  }();
  if (!status.ok()) {
    event.SetError(event->AppendErrorContext(status));
  }
  return status;
}

absl::StatusOr<BufferSequencingEventRef>
LocalDeviceState::GetEventForComputeStreamSyncPoint(
    size_t sync_point, AsyncWorkRunner* async_work_runner,
    bool nullptr_if_past) {
  mu_.lock();
  size_t cur_sync_point = next_compute_stream_sync_point_.load();
  if (sync_point < base_compute_event_sequence_id_ + compute_events_.size()) {
    BufferSequencingEventRef event;
    if (sync_point < base_compute_event_sequence_id_) {
      if (!nullptr_if_past) {
        DCHECK_GT(compute_events_.size(), 0);
        event = compute_events_.front();
      }
    } else {
      event = compute_events_[sync_point - base_compute_event_sequence_id_];
    }
    mu_.unlock();
    return event;
  }
  next_compute_stream_sync_point_.store(cur_sync_point + 1);
  auto event = BufferSequencingEvent::Create(async_work_runner);
  auto status = AllocateAndRecordEvent(event, compute_stream(),
                                       "GetEventForComputeStreamSyncPoint");
  if (!status.ok()) {
    mu_.unlock();
    return status;
  }
  while (!(cur_sync_point - base_compute_event_sequence_id_ <
           compute_events_.size())) {
    // Pad for any failed event allocations.
    compute_events_.push_back(event);
  }
  mu_.unlock();
  event.AndThen([this, cur_sync_point]() {
    absl::MutexLock l(mu_);
    while (base_compute_event_sequence_id_ < cur_sync_point) {
      compute_events_.pop_front();
      ++base_compute_event_sequence_id_;
    }
  });
  return event;
}

}  // namespace xla
