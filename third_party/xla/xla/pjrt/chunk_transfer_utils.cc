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

#include "xla/pjrt/chunk_transfer_utils.h"

#include <optional>
#include <tuple>
#include <utility>

#include "absl/base/casts.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/any_invocable.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/pjrt/async_work_runner.h"
#include "xla/pjrt/common_pjrt_client.h"
#include "xla/pjrt/device_event.h"
#include "xla/pjrt/device_event_utils.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/raw_buffer.h"

namespace xla {
namespace internal {

absl::StatusOr<PjRtDeviceEventRef> JoinChunkEvents(
    PjRtMemorySpace* memory_space,
    absl::InlinedVector<PjRtDeviceEventRef, 8> events,
    absl::Status partial_error) {
  auto* common_client =
      absl::down_cast<CommonPjRtClient*>(memory_space->client());
  if (events.empty()) {
    if (!partial_error.ok()) {
      return partial_error;
    }
    PjRtDeviceEventPromiseRef promise;
    PjRtDeviceEventRef ready_event;
    ABSL_ASSIGN_OR_RETURN(
        std::tie(promise, ready_event),
        common_client->CreateLinkedEventPromise(memory_space, "CopyChunks"));
    promise.SetReady();
    return ready_event;
  }
  if (partial_error.ok() && events.size() == 1) {
    return std::move(events[0]);
  }

  // Copy dependency refs before moving `events` into the lambda capture so
  // argument evaluation order cannot pass an empty moved-from span.
  absl::InlinedVector<PjRtDeviceEventRef, 8> deps = events;
  PjRtDeviceEventPromiseRef promise;
  PjRtDeviceEventRef combined_event;
  ABSL_ASSIGN_OR_RETURN(
      std::tie(promise, combined_event),
      common_client->CreateLinkedEventPromise(memory_space, "CopyChunks"));
  if (common_client->event_tracking_enabled()) {
    common_client->AddEventDependencies(memory_space, promise.event(), events);
  }
  ExecuteWhenReady(
      absl::MakeConstSpan(deps), common_client->async_work_runner(),
      [promise = std::move(promise), events = std::move(events),
       partial_error = std::move(partial_error)]() mutable {
        if (!partial_error.ok()) {
          promise.SetError(std::move(partial_error));
        } else if (absl::Status status = GetErrors(events); !status.ok()) {
          promise.SetError(std::move(status));
        } else {
          promise.SetReady();
        }
      });
  return combined_event;
}

void SignalAllocationEventWhenReady(
    AsyncWorkRunner* async_work_runner, const absl::Status& launch_status,
    PjRtDeviceEventRefVector transfer_dependency_events,
    absl::AnyInvocable<void(absl::Status) &&> allocation_event) {
  if (!allocation_event) {
    return;
  }
  if (!launch_status.ok()) {
    std::move(allocation_event)(launch_status);
    return;
  }
  if (transfer_dependency_events.empty()) {
    std::move(allocation_event)(absl::OkStatus());
    return;
  }
  ExecuteWhenReady(
      PjRtDeviceEventSpan(transfer_dependency_events), async_work_runner,
      [allocation_event = std::move(allocation_event),
       transfer_dependency_events = transfer_dependency_events]() mutable {
        std::move(allocation_event)(GetErrors(transfer_dependency_events));
      });
}

void CompleteCopyWithEvent(absl::StatusOr<PjRtDeviceEventRef> transfer_event,
                           PjRtRawBufferRef host_raw_buffer,
                           PjRtRawBufferRef device_raw_buffer,
                           PjRtDeviceEventPromiseRef device_promise,
                           PjRtDeviceEventPromiseRef host_promise) {
  if (!transfer_event.ok()) {
    if (device_promise) {
      device_promise.SetError(transfer_event.status());
    }
    if (host_promise) {
      host_promise.SetError(transfer_event.status());
    }
    return;
  }
  PjRtDeviceEventRef event = *std::move(transfer_event);
  PjRtDeviceEventRef event_copy = event;
  event.AndThen([host_raw_buffer = std::move(host_raw_buffer),
                 device_raw_buffer = std::move(device_raw_buffer),
                 host_promise = std::move(host_promise),
                 ev = std::move(event_copy)]() {
    if (!host_promise) {
      return;
    }
    if (std::optional<absl::Status> error = ev.GetErrorIfPresent()) {
      host_promise.SetError(std::move(*error));
    } else {
      host_promise.SetReady();
    }
  });
  if (device_promise) {
    device_promise.Set(std::move(event));
  }
}

}  // namespace internal
}  // namespace xla
