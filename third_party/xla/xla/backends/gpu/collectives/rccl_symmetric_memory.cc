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

#include "xla/backends/gpu/collectives/rccl_symmetric_memory.h"

#include <cstddef>
#include <memory>
#include <string>
#include <utility>

#include "absl/functional/any_invocable.h"
#include "absl/log/log.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "rocm/include/rccl/rccl.h"
#include "rocm/rocm_config.h"  // defines TF_ROCM_VERSION
#include "xla/backends/gpu/collectives/cancellation_token.h"
#include "xla/backends/gpu/collectives/rccl_errors.h"
#include "xla/backends/gpu/collectives/rccl_types.h"
#include "xla/core/collectives/rank_id.h"
#include "xla/future.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/rocm/rocm_vmm_allocator.h"
#include "xla/tsl/concurrency/executor.h"
#include "xla/util.h"

#if (TF_ROCM_VERSION >= 100000)
// ROCm/RCCL 10.0+ exposes the host-side symmetric-memory pointer helper
// ncclGetPeerDevicePointer as an `NCCL_EXTERN_C __host__` symbol exported from
// librccl.so.
//
// These are declared in RCCL's nccl_device/core.h, but that header is NOT
// shipped by the ROCm install -- the installed RCCL dev package only provides
// rocm/include/rccl/rccl.h (nccl_device/ lives solely in the RCCL source
// tree).
//
// PROVENANCE: copied verbatim from RCCL hip-version_10.2.62640,
// nccl_device/core.h.
extern "C" {
ncclResult_t ncclGetPeerDevicePointer(ncclWindow_t window, size_t offset,
                                      int peer, void** outPtr);
}  // extern "C"
#endif  // TF_ROCM_VERSION >= 100000

namespace xla::gpu {

namespace {

constexpr bool kHasRcclSymmetricMemory = (TF_ROCM_VERSION >= 100000);

ncclResult_t GetPeerDevicePointer(ncclWindow_t window, size_t offset, int peer,
                                  void** out_ptr) {
#if (TF_ROCM_VERSION >= 100000)
  return ncclGetPeerDevicePointer(window, offset, peer, out_ptr);
#else
  (void)window;
  (void)offset;
  (void)peer;
  *out_ptr = nullptr;
  return ncclInvalidUsage;
#endif  // TF_ROCM_VERSION >= 100000
}

Future<> Execute(absl::AnyInvocable<absl::Status() &&> f,
                 tsl::Executor* executor) {
  return executor != nullptr ? MakeFutureOn<void>(*executor, std::move(f))
                             : Future<>(std::move(f)());
}

constexpr absl::string_view kCuMemDisabledError =
    "RCCL symmetric memory (NCCL windows) requires NCCL_CUMEM_ENABLE=1. On "
    "ROCm this variable defaults to 0, which leaves the communicator's "
    "symmetricSupport disabled and makes "
    "ncclCommWindowRegister(NCCL_WIN_COLL_SYMMETRIC) silently fall back to a "
    "non-symmetric window. Export NCCL_CUMEM_ENABLE=1 before launching to "
    "enable symmetric memory, or disable the symmetric-memory collective "
    "path.";

// Hint printed when ncclCommWindowRegister rejects a buffer.
constexpr absl::string_view kSymmetricMemoryAllocatorHint =
    "Only VMM-backed buffers can be registered as RCCL symmetric windows. "
    "Re-run with --xla_gpu_enable_allocator_spatial_partitioning=false, so "
    "that collective memory is allocated through ncclMemAlloc, or with "
    "--xla_gpu_enable_allocator_spatial_partitioning=true "
    "--xla_gpu_command_buffer_update_mode=SKIP_TEMP to use the VMM allocator.";

}  // namespace

RcclSymmetricMemory::RcclSymmetricMemory(
    std::shared_ptr<RcclCommState> comm_state, ncclWindow_t win,
    stream_executor::DeviceAddressBase addr,
    std::shared_ptr<tsl::Executor> executor)
    : comm_state_(std::move(comm_state)),
      win_(win),
      addr_(addr),
      executor_(std::move(executor)) {}

absl::StatusOr<std::unique_ptr<RcclSymmetricMemory>>
RcclSymmetricMemory::Create(std::shared_ptr<RcclCommState> comm_state,
                            stream_executor::DeviceAddressBase addr,
                            std::shared_ptr<tsl::Executor> executor,
                            const CancellationToken& cancel,
                            bool symmetric_window) {
  if (comm_state == nullptr) {
    return absl::InvalidArgumentError("RCCL comm state is null.");
  }
  {
    absl::MutexLock lock(comm_state->mutex);
    if (comm_state->comm == nullptr) {
      return absl::FailedPreconditionError(
          "RCCL communicator has been aborted or destroyed.");
    }
    VLOG(3) << absl::StrFormat(
        "Create RCCL symmetric memory on comm=%p from: ptr=%p; size=%ld; "
        "symmetric_window=%v",
        comm_state->comm, addr.opaque(), addr.size(), symmetric_window);
  }

  if constexpr (!kHasRcclSymmetricMemory) {
    // Symmetric-memory windows require ncclCommWindowRegister and
    // ncclGetPeerDevicePointer (ROCm/RCCL >= 10.0).
    return absl::UnimplementedError(
        "RCCL symmetric memory requires ncclCommWindowRegister (ROCm/RCCL "
        ">= 10.0)");
  } else {
    // Require NCCL_CUMEM_ENABLE=1 before touching the window-registration path.
    // Without it RCCL's comm->symmetricSupport is false and the registration
    // below silently downgrades to a non-symmetric window.
    if (!stream_executor::gpu::IsNcclCuMemEnabled()) {
      LOG_FIRST_N(WARNING, 1) << kCuMemDisabledError;
      return absl::FailedPreconditionError(kCuMemDisabledError);
    }

    // Heap-allocated so the output stays valid if we return before the
    // registration completes; see the poll below.
    auto win = std::make_unique<ncclWindow_t>(nullptr);
    {
      absl::MutexLock lock(comm_state->mutex);
      ncclComm_t comm = comm_state->comm;
      if (comm == nullptr) {
        return absl::FailedPreconditionError(
            "RCCL communicator has been aborted or destroyed.");
      }

      // ncclCommWindowRegister is available in ROCm/RCCL 10.0+.
      int win_flags =
          symmetric_window ? NCCL_WIN_COLL_SYMMETRIC : NCCL_WIN_DEFAULT;
      if (absl::Status status = XLA_RCCL_STATUS(ncclCommWindowRegister(
              comm, addr.opaque(), addr.size(), win.get(), win_flags));
          !status.ok()) {
        // Carry the hint in the status, not just in the log: the status is what
        // reaches the user, the log line may be buried in other ranks' output.
        absl::Status annotated(
            status.code(),
            absl::StrCat(status.message(), " ", kSymmetricMemoryAllocatorHint));
        LOG(ERROR) << absl::StrFormat(
            "Failed to register an RCCL symmetric window on comm=%p (ptr=%p, "
            "size=%ld): %s",
            comm, addr.opaque(), addr.size(), annotated.message());
        return annotated;
      }

      // On a non-blocking communicator the registration is asynchronous
      // (XLA_RCCL_STATUS maps ncclInProgress to OK) and `*win` is only
      // populated once the communicator reports done.
      if (absl::Status status = PollUntilDone(comm, cancel); !status.ok()) {
        // The registration may still be in flight, so RCCL can write through
        // the output pointer after we return. Leave the storage allocated and
        // unread.
        LOG(WARNING) << "Leaking RCCL window output storage after a failed "
                        "registration poll: "
                     << status;
        (void)win.release();
        return status;
      }

      // RCCL returns ncclSuccess with a null window when the communicator does
      // not support symmetric memory at all.
      if (*win == nullptr) {
        return absl::FailedPreconditionError(absl::StrFormat(
            "ncclCommWindowRegister returned a null window on comm=%p (ptr=%p, "
            "size=%ld): this communicator does not support symmetric memory.",
            comm, addr.opaque(), addr.size()));
      }

      // Validate that the window is genuinely symmetric / load-store
      // accessible.
      //
      // ncclCommWindowRegister(NCCL_WIN_COLL_SYMMETRIC) can return ncclSuccess
      // even when the runtime silently downgrades the registration to a
      // non-symmetric window (e.g. when the device/communicator does not
      // actually support LSA symmetric memory: the RCCL log shows
      // "windowRegisterNonSym" and "Symmetric memory is not supported"). In
      // that case the window is NOT usable with ncclGetPeerDevicePointer, and
      // the collective kernel would later crash deep inside RCCL ("Could not
      // find communicator matching window").
      int self_rank = 0;
      if (absl::Status status =
              XLA_RCCL_STATUS(ncclCommUserRank(comm, &self_rank));
          !status.ok()) {
        XLA_RCCL_LOG_IF_ERROR(ncclCommWindowDeregister(comm, *win));
        return status;
      }

      void* self_peer_addr = nullptr;
      ncclResult_t probe_status =
          GetPeerDevicePointer(*win, 0, self_rank, &self_peer_addr);
      if (probe_status != ncclSuccess || self_peer_addr == nullptr) {
        // The window is not a usable symmetric/LSA window. Deregister it and
        // fail cleanly rather than leaking the window or crashing later.
        XLA_RCCL_LOG_IF_ERROR(ncclCommWindowDeregister(comm, *win));
        const char* rccl_err = probe_status != ncclSuccess
                                   ? ncclGetErrorString(probe_status)
                                   : "null peer pointer";
        absl::string_view win_flag_name =
            symmetric_window ? "NCCL_WIN_COLL_SYMMETRIC" : "NCCL_WIN_DEFAULT";
        return absl::FailedPreconditionError(absl::StrFormat(
            "ncclCommWindowRegister(%s) succeeded on comm=%p "
            "(ptr=%p, size=%ld) but the window is not load/store accessible "
            "(ncclGetPeerDevicePointer probe failed: %s). The "
            "device/communicator does not support symmetric (LSA) memory for "
            "this clique, so the Triton one-shot collective kernel cannot be "
            "used. Fall back to a non-symmetric collective strategy (e.g. the "
            "library collective or the rendezvous path).",
            win_flag_name, comm, addr.opaque(), addr.size(), rccl_err));
      }
    }

    return absl::WrapUnique(new RcclSymmetricMemory(std::move(comm_state), *win,
                                                    addr, std::move(executor)));
  }
}

RcclSymmetricMemory::~RcclSymmetricMemory() {
  if constexpr (kHasRcclSymmetricMemory) {
    // ncclCommWindowDeregister is available in ROCm/RCCL 10.0+.
    if (win_ == nullptr) {
      return;
    }

    // The deregistration below is posted to executor_ and awaited. If this
    // destructor ran on executor_'s thread (e.g. released inside another
    // Execute callback), that would self-deadlock.
    //
    // The communicator may have been aborted or destroyed while this window was
    // still alive (e.g. when a clique is aborted), which resets
    // comm_state_->comm to nullptr; deregistering on the freed ncclComm_t would
    // be a use-after-free.
    absl::Status status =
        Execute(
            [&] {
              VLOG(3) << absl::StrFormat(
                  "Destroy %v with addr=%p, size=%ld executor=%p", *this,
                  addr_.opaque(), addr_.size(), executor_.get());
              absl::MutexLock lock(comm_state_->mutex);
              if (comm_state_->comm != nullptr) {
                XLA_RCCL_LOG_IF_ERROR(
                    ncclCommWindowDeregister(comm_state_->comm, win_));
              }
              return absl::OkStatus();
            },
            executor_.get())
            .Await();
    if (!status.ok()) {
      LOG(ERROR) << "Failed to destroy RCCL symmetric memory: " << status;
    }
  }
}

stream_executor::DeviceAddressBase RcclSymmetricMemory::addr() const {
  return addr_;
}

absl::StatusOr<stream_executor::DeviceAddressBase>
RcclSymmetricMemory::peer_addr(RankId peer) const {
  if constexpr (!kHasRcclSymmetricMemory) {
    return absl::UnimplementedError(
        "Peer address requires ncclGetPeerDevicePointer (ROCm/RCCL >= 10.0)");
  } else {
    // ncclGetPeerDevicePointer is available in ROCm/RCCL 10.0+.
    if (win_ == nullptr) {
      return absl::FailedPreconditionError(
          "Cannot get peer address from null RCCL window.");
    }
    // The window belongs to comm_state_->comm; RCCL looks the communicator up
    // from the window, so an aborted comm would be dereferenced after free.
    absl::MutexLock lock(comm_state_->mutex);
    if (comm_state_->comm == nullptr) {
      return absl::FailedPreconditionError(
          "Cannot get peer address from a destroyed RCCL communicator.");
    }
    void* peer_addr = nullptr;
    XLA_RCCL_RETURN_IF_ERROR(
        GetPeerDevicePointer(win_, 0, peer.value(), &peer_addr));
    if (peer_addr) {
      return stream_executor::DeviceAddressBase(peer_addr, addr_.size());
    }
    return absl::FailedPreconditionError(absl::StrFormat(
        "Peer rank %d is not load/store accessible from this rank",
        peer.value()));
  }
}

std::string RcclSymmetricMemory::ToString() const {
  ncclComm_t comm;
  {
    absl::MutexLock lock(comm_state_->mutex);
    comm = comm_state_->comm;
  }
  return absl::StrFormat(
      "RcclSymmetricMemory(comm=%p, win=%p, ptr=%p, size=%ld)", comm, win_,
      addr_.opaque(), addr_.size());
}

RcclSymmetricMemory::PackedKernelArg RcclSymmetricMemory::PackKernelArg()
    const {
  return win_;
}

}  // namespace xla::gpu
