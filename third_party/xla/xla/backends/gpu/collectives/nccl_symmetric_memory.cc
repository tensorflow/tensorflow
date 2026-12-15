/* Copyright 2025 The OpenXLA Authors.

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

#include "xla/backends/gpu/collectives/nccl_symmetric_memory.h"

#include <cstddef>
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
#include "xla/backends/gpu/collectives/cancellation_token.h"
#include "xla/backends/gpu/collectives/nccl_errors.h"
#include "xla/backends/gpu/collectives/nccl_types.h"
#include "xla/core/collectives/rank_id.h"
#include "xla/core/collectives/symmetric_memory.h"
#include "xla/future.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/stream_executor.h"

// Include NCCL after XLA headers.
#include "third_party/nccl/nccl.h"
#include "third_party/nccl/nccl_device.h"  // IWYU pragma: keep
#include "xla/tsl/concurrency/executor.h"

namespace xla::gpu {

namespace {

Future<> Execute(absl::AnyInvocable<absl::Status() &&> f,
                 std::shared_ptr<tsl::Executor> executor) {
  return executor ? MakeFutureOn<void>(*executor, std::move(f))
                  : Future<>(std::move(f)());
}

void LogInterconnectStatus(stream_executor::StreamExecutor* stream_executor) {
  if (stream_executor == nullptr) {
    LOG(ERROR) << "Interconnect Status: Unknown (StreamExecutor not available)";
    return;
  }

  absl::StatusOr<std::string> interconnect_status_or =
      stream_executor->GetInterconnectStatus();
  if (!interconnect_status_or.ok()) {
    LOG(ERROR) << "Failed to get interconnect status: "
               << interconnect_status_or.status();
    return;
  }

  LOG(ERROR) << "Interconnect Status: " << *interconnect_status_or;
}

}  // namespace

NcclSymmetricMemory::NcclSymmetricMemory(
    std::shared_ptr<NcclCommState> comm_state, ncclWindow_t win,
    stream_executor::DeviceAddressBase addr,
    std::shared_ptr<tsl::Executor> executor, bool symmetric_window)
    : comm_state_(std::move(comm_state)),
      win_(win),
      addr_(addr),
      executor_(std::move(executor)),
      symmetric_window_(symmetric_window) {}

absl::StatusOr<std::unique_ptr<NcclSymmetricMemory>>
NcclSymmetricMemory::Create(std::shared_ptr<NcclCommState> comm_state,
                            stream_executor::DeviceAddressBase addr,
                            const std::shared_ptr<tsl::Executor> executor,
                            stream_executor::StreamExecutor* stream_executor,
                            bool symmetric_window,
                            const CancellationToken* cancel) {
  if (comm_state == nullptr) {
    return absl::InvalidArgumentError("NCCL comm_state is null.");
  }

  ncclWindow_t win = nullptr;
  absl::Status status;
  {
    absl::MutexLock lock(comm_state->mutex);
    ncclComm_t comm = comm_state->comm;
    if (comm == nullptr) {
      return absl::InvalidArgumentError("NCCL comm is null.");
    }
    if (cancel != nullptr && cancel->IsCancelled()) {
      return absl::FailedPreconditionError("NCCL communicator aborted.");
    }
    // Difference between NCCL_WIN_COLL_SYMMETRIC and NCCL_WIN_DEFAULT is purely
    // semantic.
    // With NCCL_WIN_COLL_SYMMETRIC user should guarantee that logical memory
    // under the window is symmetrical at all participants. This allows NCCL to
    // run copy engine and RMA symmetrical kernels. We are using currently
    // NCCL_WIN_DEFAULT by default to disable these kernels because XLA runtime
    // might cache window handlers, which causes NCCL to incorrectly choose a
    // symmetric kernel on a default non-symmetric memory, just because another
    // executable cached a window handler.
    int win_flags =
        symmetric_window ? NCCL_WIN_COLL_SYMMETRIC : NCCL_WIN_DEFAULT;
    VLOG(3) << absl::StrFormat(
        "Create NCCL symmetric memory on comm=%p from: ptr=%p; size=%ld; "
        "win_flags=%d",
        comm, addr.opaque(), addr.size(), win_flags);
    // Allocate the output window handle on the heap so it stays valid if a
    // non-blocking ncclCommWindowRegister is still executing in NCCL's
    // background thread when polling stops early (e.g. on cancellation or an
    // async error).
    auto pending_win = std::make_unique<ncclWindow_t>(nullptr);
    status = XLA_NCCL_STATUS(ncclCommWindowRegister(
        comm, addr.opaque(), addr.size(), pending_win.get(), win_flags));
    if (status.ok()) {
      // On a non-blocking communicator, ncclCommWindowRegister enqueues
      // registration asynchronously (and may return ncclSuccess or
      // ncclInProgress while `*pending_win` is still null). Poll until NCCL
      // completes so `*pending_win` is published before reading it.
      CancellationToken default_cancel;
      status =
          PollUntilDone(comm, cancel != nullptr ? *cancel : default_cancel);
      if (!status.ok()) {
        // Polling stopped before completion (e.g. cancellation or async error);
        // NCCL's background thread may still write `*pending_win` until
        // ncclCommAbort or ncclCommDestroy joins it. Keep the output slot owned
        // by `comm_state` so NCCL cannot write to freed memory.
        comm_state->pending_windows.push_back(std::move(pending_win));
      } else {
        win = *pending_win;
        if (win != nullptr && symmetric_window) {
          ++comm_state->num_symmetric_windows;
        }
      }
    }
  }

  if (!status.ok()) {
    if (!absl::IsCancelled(status)) {
      LogInterconnectStatus(stream_executor);
    }
    return status;
  }

  if (win == nullptr) {
    LogInterconnectStatus(stream_executor);
    return absl::FailedPreconditionError(
        "ncclCommWindowRegister returned a null window because NCCL symmetric "
        "memory is not supported on this communicator (e.g. P2P/NVLink or "
        "CUMEM is unavailable on fractional/virtualized GPU slices).");
  }

  return absl::WrapUnique(new NcclSymmetricMemory(
      std::move(comm_state), win, addr, executor, symmetric_window));
}

NcclSymmetricMemory::~NcclSymmetricMemory() {
  if (win_ == nullptr) {
    return;
  }
  absl::Status status =
      Execute(
          [&] {
            VLOG(3) << absl::StrFormat(
                "Destroy %v with addr=%p, size=%ld executor=%p", *this,
                addr_.opaque(), addr_.size(), executor_.get());
            absl::MutexLock lock(comm_state_->mutex);
            if (comm_state_->comm == nullptr ||
                !comm_state_->pending_windows.empty()) {
              // Skip ncclCommWindowDeregister if the communicator is already
              // torn down or has an interrupted async window registration whose
              // NCCL background thread may still be mutating window state;
              // communicator teardown cleans up remaining windows.
              return absl::OkStatus();
            }
            ncclResult_t nccl_status =
                ncclCommWindowDeregister(comm_state_->comm, win_);
            if (nccl_status == ncclSuccess && symmetric_window_) {
              --comm_state_->num_symmetric_windows;
            }
            XLA_NCCL_LOG_IF_ERROR(nccl_status);
            return absl::OkStatus();
          },
          executor_)
          .Await();
  if (!status.ok()) {
    LOG(ERROR) << "Failed to destroy NCCL symmetric memory: " << status;
  }
}

stream_executor::DeviceAddressBase NcclSymmetricMemory::addr() const {
  return addr_;
}

absl::StatusOr<stream_executor::DeviceAddressBase>
NcclSymmetricMemory::multimem_addr() const {
  if (win_ == nullptr) {
    return absl::FailedPreconditionError(
        "Cannot get multimem address from null NCCL window.");
  }
  void* multimem = nullptr;
  XLA_NCCL_RETURN_IF_ERROR(ncclGetLsaMultimemDevicePointer(win_, 0, &multimem));
  if (multimem != nullptr) {
    return stream_executor::DeviceAddressBase(multimem, addr_.size());
  }
  return absl::UnimplementedError(
      "Multimem not supported on this NCCL version or device");
}

absl::StatusOr<stream_executor::DeviceAddressBase>
NcclSymmetricMemory::peer_addr(RankId peer) const {
  if (win_ == nullptr) {
    return absl::FailedPreconditionError(
        "Cannot get peer address from null NCCL window.");
  }
  void* peer_addr = nullptr;
  XLA_NCCL_RETURN_IF_ERROR(
      ncclGetPeerDevicePointer(win_, 0, peer.value(), &peer_addr));
  if (peer_addr != nullptr) {
    return stream_executor::DeviceAddressBase(peer_addr, addr_.size());
  }
  return absl::FailedPreconditionError(absl::StrFormat(
      "Peer rank %d is not load/store accessible from this rank",
      peer.value()));
}

// NOLINTBEGIN(misc-include-cleaner): comes from <nccl_device.h>.
absl::StatusOr<SymmetricMemory::CftHandle>
NcclSymmetricMemory::multimem_cft_handle() const {
  if (win_ == nullptr) {
    return absl::FailedPreconditionError(
        "Cannot get multimem CFT handle from null NCCL window.");
  }
  absl::MutexLock lock(comm_state_->mutex);
  if (comm_state_->comm == nullptr) {
    return absl::FailedPreconditionError(
        "Cannot get multimem CFT handle from a destroyed NCCL communicator.");
  }
#if NCCL_VERSION_CODE >= 23100
  ncclCftLeId le_id = 0;
  size_t le_offset = 0;
  XLA_NCCL_RETURN_IF_ERROR(
      ncclGetMultimemDeviceLeInfo(win_, 0, &le_id, &le_offset));
  return SymmetricMemory::CftHandle{le_id, le_offset};
#else
  return absl::UnimplementedError(
      "Multimem CFT handle requires ncclGetMultimemDeviceLeInfo "
      "(NCCL >= 2.31.0)");
#endif
}

absl::StatusOr<SymmetricMemory::CftHandle> NcclSymmetricMemory::peer_cft_handle(
    RankId peer) const {
  if (win_ == nullptr) {
    return absl::FailedPreconditionError(
        "Cannot get peer CFT handle from null NCCL window.");
  }
  absl::MutexLock lock(comm_state_->mutex);
  if (comm_state_->comm == nullptr) {
    return absl::FailedPreconditionError(
        "Cannot get peer CFT handle from a destroyed NCCL communicator.");
  }
#if NCCL_VERSION_CODE >= 23100
  ncclCftLeId le_id = 0;
  size_t le_offset = 0;
  XLA_NCCL_RETURN_IF_ERROR(
      ncclGetPeerDeviceLeInfo(win_, 0, peer.value(), &le_id, &le_offset));
  return SymmetricMemory::CftHandle{le_id, le_offset};
#else
  return absl::UnimplementedError(
      "Peer CFT handle requires ncclGetPeerDeviceLeInfo (NCCL >= 2.31.0)");
#endif
}
// NOLINTEND(misc-include-cleaner)

std::string NcclSymmetricMemory::ToString() const {
  absl::MutexLock lock(comm_state_->mutex);
  return absl::StrFormat(
      "NcclSymmetricMemory(comm=%p, win=%p, ptr=%p, size=%ld)",
      comm_state_->comm, win_, addr_.opaque(), addr_.size());
}

NcclSymmetricMemory::PackedKernelArg NcclSymmetricMemory::PackKernelArg()
    const {
  return win_;
}

}  // namespace xla::gpu
