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

#ifndef XLA_PJRT_CHUNK_TRANSFER_UTILS_H_
#define XLA_PJRT_CHUNK_TRANSFER_UTILS_H_

#include <utility>

#include "absl/container/inlined_vector.h"
#include "absl/functional/any_invocable.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/pjrt/async_work_runner.h"
#include "xla/pjrt/device_event.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/raw_buffer.h"

namespace xla {
namespace internal {

// Joins per-chunk device events into a single event on `memory_space`. If
// `partial_error` is non-OK, waits for any already-launched `events` to finish
// before surfacing `partial_error` so in-flight DMAs cannot outlive buffers.
absl::StatusOr<PjRtDeviceEventRef> JoinChunkEvents(
    PjRtMemorySpace* memory_space,
    absl::InlinedVector<PjRtDeviceEventRef, 8> events,
    absl::Status partial_error = absl::OkStatus());

// Signals `allocation_event` immediately on launch error or empty dependencies,
// or after `transfer_dependency_events` complete.
void SignalAllocationEventWhenReady(
    AsyncWorkRunner* async_work_runner, const absl::Status& launch_status,
    PjRtDeviceEventRefVector transfer_dependency_events,
    absl::AnyInvocable<void(absl::Status) &&> allocation_event);

// Forwards `transfer_event` to `device_promise` (on the device memory space)
// and settles `host_promise` (on the host memory space) once it completes,
// keeping both raw buffers alive for the duration of the transfer. Either
// promise may be null.
void CompleteCopyWithEvent(absl::StatusOr<PjRtDeviceEventRef> transfer_event,
                           PjRtRawBufferRef host_raw_buffer,
                           PjRtRawBufferRef device_raw_buffer,
                           PjRtDeviceEventPromiseRef device_promise,
                           PjRtDeviceEventPromiseRef host_promise);

// Launches `transfer_one` for each chunk and joins the resulting device events
// via `JoinChunkEvents`.
template <typename ChunkT, typename TransferOneFn>
absl::StatusOr<PjRtDeviceEventRef> CopyChunksWithEvents(
    PjRtMemorySpace* memory_space, absl::Span<const ChunkT> chunks,
    TransferOneFn transfer_one) {
  absl::InlinedVector<PjRtDeviceEventRef, 8> chunk_events;
  chunk_events.reserve(chunks.size());
  for (const ChunkT& chunk : chunks) {
    absl::StatusOr<PjRtDeviceEventRef> ev = transfer_one(chunk);
    if (!ev.ok()) {
      return JoinChunkEvents(memory_space, std::move(chunk_events),
                             ev.status());
    }
    chunk_events.push_back(*std::move(ev));
  }
  return JoinChunkEvents(memory_space, std::move(chunk_events));
}

}  // namespace internal
}  // namespace xla

#endif  // XLA_PJRT_CHUNK_TRANSFER_UTILS_H_
