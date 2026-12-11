/* Copyright 2023 The OpenXLA Authors.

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
#include "xla/pjrt/tf_pjrt_client.h"

#include <atomic>
#include <cstddef>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/base/casts.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "xla/future.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/runtime/device_id.h"

namespace xla {
namespace {

absl::Status WrapBuffers(TfPjRtClient* client,
                         std::vector<std::unique_ptr<PjRtBuffer>>& buffers) {
  absl::Status status;
  for (std::unique_ptr<PjRtBuffer>& buffer : buffers) {
    absl::StatusOr<std::unique_ptr<PjRtBuffer>> wrapped =
        client->WrapBuffer(std::move(buffer));
    if (!wrapped.ok()) {
      status.Update(wrapped.status());
    } else {
      buffer = std::move(*wrapped);
    }
  }
  return status;
}

}  // namespace

TfPjRtBuffer::TfPjRtBuffer(TfPjRtClient* client,
                           std::unique_ptr<PjRtBuffer> wrapped)
    : client_(client), wrapped_(std::move(wrapped)) {
  tracked_ = client_->TryTrackBuffer(this);
}

TfPjRtBuffer::~TfPjRtBuffer() { client_->UntrackAndDestroyBuffer(this); }

void TfPjRtBuffer::DestroyWrappedBuffer() {
  client_->UntrackAndDestroyBuffer(this);
}

PjRtClient* TfPjRtBuffer::client() const { return client_; }
PjRtClient* TfPjRtExecutable::client() const { return client_; }

absl::StatusOr<std::unique_ptr<PjRtBuffer>> TfPjRtBuffer::CopyToMemorySpace(
    PjRtMemorySpace* dst_memory_space) {
  return client_->WrapBuffer(wrapped_->CopyToMemorySpace(dst_memory_space));
}

TfPjRtExecutable::TfPjRtExecutable(
    TfPjRtClient* client, std::unique_ptr<PjRtLoadedExecutable> wrapped)
    : client_(client), wrapped_(std::move(wrapped)) {}

absl::StatusOr<std::vector<std::vector<std::unique_ptr<PjRtBuffer>>>>
TfPjRtExecutable::Execute(
    absl::Span<const std::vector<PjRtBuffer*>> argument_handles,
    const ExecuteOptions& options,
    std::optional<std::vector<Future<>>>& returned_futures) const {
  std::vector<std::vector<PjRtBuffer*>> unwrapped_argument_handles;
  unwrapped_argument_handles.reserve(argument_handles.size());
  for (auto& handles : argument_handles) {
    unwrapped_argument_handles.emplace_back();
    auto& unwrapped_handles = unwrapped_argument_handles.back();
    unwrapped_handles.reserve(handles.size());
    for (PjRtBuffer* buffer : handles) {
      unwrapped_handles.push_back(
          absl::down_cast<TfPjRtBuffer*>(buffer)->wrapped());
    }
  }
  ABSL_ASSIGN_OR_RETURN(auto out, wrapped_->Execute(unwrapped_argument_handles,
                                               options, returned_futures));
  absl::Status status;
  for (auto& buffer_list : out) {
    status.Update(WrapBuffers(client_, buffer_list));
  }
  ABSL_RETURN_IF_ERROR(status);
  return out;
}

absl::StatusOr<std::vector<std::unique_ptr<PjRtBuffer>>>
TfPjRtExecutable::ExecuteSharded(absl::Span<PjRtBuffer* const> argument_handles,
                                 PjRtDevice* device,
                                 const ExecuteOptions& options,
                                 std::optional<Future<>>& returned_future,
                                 bool fill_future) const {
  std::vector<PjRtBuffer*> unwrapped_argument_handles;
  unwrapped_argument_handles.reserve(argument_handles.size());
  for (PjRtBuffer* buffer : argument_handles) {
    unwrapped_argument_handles.push_back(
        absl::down_cast<TfPjRtBuffer*>(buffer)->wrapped());
  }
  // Only fill `returned_future` once wrapping has succeeded, so that it is left
  // unmodified on error.
  std::optional<Future<>> future;
  ABSL_ASSIGN_OR_RETURN(auto out,
                   wrapped_->ExecuteSharded(unwrapped_argument_handles, device,
                                            options, future, fill_future));
  ABSL_RETURN_IF_ERROR(WrapBuffers(client_, out));
  if (fill_future) {
    returned_future = std::move(future);
  }
  return out;
}
absl::StatusOr<std::vector<std::unique_ptr<PjRtBuffer>>>
TfPjRtExecutable::ExecutePortable(
    absl::Span<PjRtBuffer* const> argument_handles, PjRtDevice* device,
    const ExecuteOptions& options, std::optional<Future<>>& returned_future,
    bool fill_future) const {
  std::vector<PjRtBuffer*> unwrapped_argument_handles;
  unwrapped_argument_handles.reserve(argument_handles.size());
  for (PjRtBuffer* buffer : argument_handles) {
    unwrapped_argument_handles.push_back(
        absl::down_cast<TfPjRtBuffer*>(buffer)->wrapped());
  }
  // Only fill `returned_future` once wrapping has succeeded, so that it is left
  // unmodified on error.
  std::optional<Future<>> future;
  ABSL_ASSIGN_OR_RETURN(auto out,
                   wrapped_->ExecutePortable(unwrapped_argument_handles, device,
                                             options, future, fill_future));
  ABSL_RETURN_IF_ERROR(WrapBuffers(client_, out));
  if (fill_future) {
    returned_future = std::move(future);
  }
  return out;
}

TfPjRtClient::TfPjRtClient(std::unique_ptr<PjRtClient> wrapped)
    : wrapped_(std::move(wrapped)) {
  LOG(INFO) << "TfPjRtClient created.";
  int num_mutexes = wrapped_->addressable_device_count();
  alive_buffers_ = std::vector<DeviceBuffers>(num_mutexes);
  for (int i = 0; i < num_mutexes; ++i) {
    mutex_id_from_device_id_.insert(
        {wrapped_->addressable_devices()[i]->global_device_id(), i});
  }
}

TfPjRtClient::~TfPjRtClient() { LOG(INFO) << "TfPjRtClient destroyed."; }

absl::StatusOr<std::unique_ptr<PjRtBuffer>> TfPjRtClient::WrapBuffer(
    absl::StatusOr<std::unique_ptr<PjRtBuffer>> to_wrap) {
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<PjRtBuffer> buffer, std::move(to_wrap));
  if (buffer == nullptr) {
    return absl::InternalError("Wrapped PJRT buffer in TfPjRtClient is null.");
  }
  auto wrapped = std::make_unique<TfPjRtBuffer>(this, std::move(buffer));
  if (!wrapped->tracked_) {
    return absl::InternalError(
        "Wrapped PJRT client in TfPjRtClient is already destroyed.");
  }
  return wrapped;
}

absl::StatusOr<std::unique_ptr<PjRtLoadedExecutable>>
TfPjRtClient::WrapExecutable(
    absl::StatusOr<std::unique_ptr<PjRtLoadedExecutable>> to_wrap) {
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<PjRtLoadedExecutable> executable,
                   std::move(to_wrap));
  return std::unique_ptr<PjRtLoadedExecutable>(
      std::make_unique<TfPjRtExecutable>(this, std::move(executable)));
}

static int GetMutexId(
    const TfPjRtBuffer* buffer,
    const absl::flat_hash_map<GlobalDeviceId, int>& mutex_id_from_device_id) {
  auto iters = mutex_id_from_device_id.find(
      buffer->wrapped()->device()->global_device_id());
  CHECK(iters != mutex_id_from_device_id.end())
      << "Mutex id not found for device id: "
      << buffer->wrapped()->device()->global_device_id();
  return iters->second;
}

static size_t GetThreadShardIndex(size_t num_shards) {
  static std::atomic<size_t> next_shard{0};
  thread_local size_t shard =
      next_shard.fetch_add(1, std::memory_order_relaxed);
  return shard % num_shards;
}

void TfPjRtClient::TrackBuffer(TfPjRtBuffer* buffer) { TryTrackBuffer(buffer); }

bool TfPjRtClient::TryTrackBuffer(TfPjRtBuffer* buffer) {
  if (buffer->wrapped_ == nullptr) {
    return false;
  }
  if (alive_buffers_.empty()) {
    return true;
  }
  int destroy_shard = -1;
  std::unique_ptr<PjRtBuffer> to_destroy;
  bool tracked = false;
  {
    DeviceBuffers& gate =
        alive_buffers_[GetThreadShardIndex(alive_buffers_.size())];
    absl::ReaderMutexLock gate_lock(gate.track_mu);
    if (gate.track_closed) {
      to_destroy = std::move(buffer->wrapped_);
    } else {
      int mutex_id = GetMutexId(buffer, mutex_id_from_device_id_);
      DeviceBuffers& shard = alive_buffers_[mutex_id];
      absl::MutexLock lock(shard.mu);
      if (shard.destroyed) {
        to_destroy = std::move(buffer->wrapped_);
        if (to_destroy != nullptr) {
          ++shard.active_destroys;
          destroy_shard = mutex_id;
        }
      } else {
        buffer->mutex_id_ = mutex_id;
        shard.alive_buffers.insert(buffer);
        tracked = true;
      }
    }
  }
  // Destroy outside both track_mu and shard.mu so delete callbacks cannot
  // deadlock if they touch another TfPjRtBuffer.
  if (to_destroy != nullptr) {
    to_destroy.reset();
    if (destroy_shard >= 0) {
      DeviceBuffers& shard = alive_buffers_[destroy_shard];
      absl::MutexLock lock(shard.mu);
      DCHECK_GT(shard.active_destroys, 0);
      --shard.active_destroys;
    }
  }
  return tracked;
}

void TfPjRtClient::UntrackBuffer(const TfPjRtBuffer* buffer) {
  int mutex_id = buffer->mutex_id_;
  if (mutex_id < 0) {
    return;
  }
  absl::MutexLock lock(alive_buffers_[mutex_id].mu);
  alive_buffers_[mutex_id].alive_buffers.erase(buffer);
}

void TfPjRtClient::UntrackAndDestroyBuffer(TfPjRtBuffer* buffer) {
  int mutex_id = buffer->mutex_id_;
  if (mutex_id < 0) {
    buffer->wrapped_.reset(nullptr);
    return;
  }
  DeviceBuffers& shard = alive_buffers_[mutex_id];
  std::unique_ptr<PjRtBuffer> to_destroy;
  {
    absl::MutexLock lock(shard.mu);
    shard.alive_buffers.erase(buffer);
    to_destroy = std::move(buffer->wrapped_);
    if (to_destroy != nullptr) {
      ++shard.active_destroys;
    }
  }
  if (to_destroy != nullptr) {
    to_destroy.reset();
    absl::MutexLock lock(shard.mu);
    DCHECK_GT(shard.active_destroys, 0);
    --shard.active_destroys;
  }
}

void TfPjRtClient::DestroyWrappedBuffersAndClient() {
  absl::MutexLock destroy_lock(destroy_mu_);
  int num_mutexes = alive_buffers_.size();
  std::vector<std::unique_ptr<PjRtBuffer>> to_destroy;
  for (int i = 0; i < num_mutexes; ++i) {
    absl::MutexLock lock(alive_buffers_[i].mu);
    alive_buffers_[i].destroyed = true;
    // NOLINTNEXTLINE(*-custom-deterministic-iteration-order)
    for (TfPjRtBuffer* buffer : alive_buffers_[i].alive_buffers) {
      if (buffer->wrapped_ != nullptr) {
        to_destroy.push_back(std::move(buffer->wrapped_));
      }
    }
    alive_buffers_[i].alive_buffers.clear();
  }
  // Destroy wrapped buffers outside shard locks so delete callbacks cannot
  // deadlock if they destroy another TfPjRtBuffer on the same shard.
  to_destroy.clear();
  // Close all sharded track_mu gates before awaiting active_destroys so no
  // in-flight TrackBuffer() call can access device state or increment
  // active_destroys after this loop completes.
  for (int i = 0; i < num_mutexes; ++i) {
    absl::MutexLock lock(alive_buffers_[i].track_mu);
    alive_buffers_[i].track_closed = true;
  }
  for (int i = 0; i < num_mutexes; ++i) {
    absl::MutexLock lock(alive_buffers_[i].mu);
    alive_buffers_[i].mu.Await(absl::Condition(
        +[](int* active_destroys) { return *active_destroys == 0; },
        &alive_buffers_[i].active_destroys));
  }
  wrapped_.reset(nullptr);
  LOG(INFO) << "TfPjRtClient::DestroyWrappedBuffersAndClient completed.";
}

std::optional<PjRtPluginAttributes> TfPjRtClient::plugin_attributes() const {
  PjRtPluginAttributes attributes =
      PjRtClient::plugin_attributes().value_or(PjRtPluginAttributes());
  attributes.attributes["serialize_with_sdy"] = true;
  return attributes;
}

std::unique_ptr<TfPjRtClient> TfPjRtClient::CreateTfPjRtClient(
    std::unique_ptr<PjRtClient> wrapped) {
  return std::make_unique<TfPjRtClient>(std::move(wrapped));
}

}  // namespace xla
