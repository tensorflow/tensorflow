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

#include "xla/backends/gpu/collectives/rccl_registered_memory.h"

#include <memory>
#include <string>
#include <utility>

#include "absl/functional/any_invocable.h"
#include "absl/log/log.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/synchronization/mutex.h"
#include "rocm/include/rccl/rccl.h"
#include "xla/backends/gpu/collectives/rccl_errors.h"
#include "xla/backends/gpu/collectives/rccl_types.h"
#include "xla/future.h"
#include "xla/stream_executor/device_address.h"
#include "xla/tsl/concurrency/executor.h"
#include "xla/util.h"

namespace xla::gpu {

namespace {

Future<> Execute(absl::AnyInvocable<absl::Status() &&> f,
                 tsl::Executor* executor) {
  return executor != nullptr ? MakeFutureOn<void>(*executor, std::move(f))
                             : Future<>(std::move(f)());
}

}  // namespace

RcclRegisteredMemory::RcclRegisteredMemory(
    std::shared_ptr<RcclCommState> comm, void* handle,
    stream_executor::DeviceAddressBase addr,
    std::shared_ptr<tsl::Executor> executor)
    : comm_(std::move(comm)),
      handle_(handle),
      addr_(addr),
      executor_(std::move(executor)) {}

absl::StatusOr<std::unique_ptr<RcclRegisteredMemory>>
RcclRegisteredMemory::Create(std::shared_ptr<RcclCommState> comm_state,
                             stream_executor::DeviceAddressBase addr,
                             std::shared_ptr<tsl::Executor> executor) {
  if (comm_state == nullptr) {
    return absl::InvalidArgumentError("RCCL comm state is null.");
  }
  void* handle = nullptr;
  {
    absl::MutexLock lock(comm_state->mutex);
    if (comm_state->comm == nullptr) {
      return absl::FailedPreconditionError(
          "RCCL communicator has been aborted or destroyed.");
    }
    VLOG(3) << absl::StrFormat(
        "Create RCCL registered memory on comm=%p from: ptr=%p; size=%ld",
        comm_state->comm, addr.opaque(), addr.size());
    XLA_RCCL_RETURN_IF_ERROR(ncclCommRegister(comm_state->comm, addr.opaque(),
                                              addr.size(), &handle));
  }
  return absl::WrapUnique(new RcclRegisteredMemory(
      std::move(comm_state), handle, addr, std::move(executor)));
}

RcclRegisteredMemory::~RcclRegisteredMemory() {
  // The deregistration below is posted to executor_ and awaited. If this
  // destructor ran on executor_'s thread (e.g. released inside another
  // Execute callback), that would self-deadlock.
  //
  // The communicator may have been aborted or destroyed while this
  // registration was still alive, which resets comm_->comm to nullptr.
  absl::Status status =
      Execute(
          [this] {
            // ToString() takes comm_->mutex, which is not reentrant.
            VLOG(3) << absl::StrFormat("Destroy %v executor=%p", *this,
                                       executor_.get());
            absl::MutexLock lock(comm_->mutex);
            if (comm_->comm != nullptr) {
              XLA_RCCL_LOG_IF_ERROR(ncclCommDeregister(comm_->comm, handle_));
            }
            return absl::OkStatus();
          },
          executor_.get())
          .Await();
  if (!status.ok()) {
    LOG(ERROR) << "Failed to destroy RCCL registered memory: " << status;
  }
}

stream_executor::DeviceAddressBase RcclRegisteredMemory::addr() const {
  return addr_;
}

std::string RcclRegisteredMemory::ToString() const {
  ncclComm_t comm;
  {
    absl::MutexLock lock(comm_->mutex);
    comm = comm_->comm;
  }
  return absl::StrFormat(
      "RcclRegisteredMemory(comm=%p, handle=%p, ptr=%p, size=%ld)", comm,
      handle_, addr_.opaque(), addr_.size());
}

}  // namespace xla::gpu
