/* Copyright 2024 The OpenXLA Authors.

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

#include "xla/backends/gpu/collectives/nccl_communicator.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ios>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/base/casts.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/any_invocable.h"
#include "absl/functional/function_ref.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "third_party/gpus/cuda/include/cuda.h"
#include "third_party/gpus/cuda/include/driver_types.h"
#include "xla/backends/gpu/collectives/cancellation_token.h"
#include "xla/backends/gpu/collectives/gpu_collectives.h"
#include "xla/backends/gpu/collectives/gpu_communicator.h"
#include "xla/backends/gpu/collectives/nccl_errors.h"
#include "xla/backends/gpu/collectives/nccl_group.h"
#include "xla/backends/gpu/collectives/nccl_registered_memory.h"
#include "xla/backends/gpu/collectives/nccl_symmetric_memory.h"
#include "xla/backends/gpu/collectives/nccl_types.h"
#include "xla/backends/gpu/collectives/single_threaded_executor.h"
#include "xla/backends/gpu/runtime/ffi_kernel_registry.h"
#include "xla/backends/gpu/runtime/multi_gpu_barrier.h"
#include "xla/core/collectives/communicator.h"
#include "xla/core/collectives/rank_id.h"
#include "xla/core/collectives/reduction_kind.h"
#include "xla/core/collectives/registered_memory.h"
#include "xla/core/collectives/symmetric_memory.h"
#include "xla/ffi/api/record_c_api.h"
#include "xla/future.h"
#include "xla/primitive_util.h"
#include "xla/stream_executor/command_buffer.h"
#include "xla/stream_executor/cuda/cuda_event.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/event.h"
#include "xla/stream_executor/gpu/multi_gpu_barrier_kernel.h"
#include "xla/stream_executor/kernel_args.h"
#include "xla/stream_executor/memory_allocation.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/concurrency/executor.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/util/tied_ref.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

// Include NCCL after XLA headers.
#include "third_party/nccl/nccl.h"                     // IWYU pragma: keep
#include "third_party/nccl/nccl_device.h"  // IWYU pragma: keep

namespace xla::gpu {
namespace {

CUstream AsCudaStream(se::Stream* stream) {
  return absl::bit_cast<CUstream>(stream->platform_specific_handle().stream);
}

se::Stream* ToStream(const Communicator::Executor& executor) {
  return absl::down_cast<const GpuCollectives::Executor&>(executor).stream();
}

#if NCCL_VERSION_CODE >= 23200
int GetRuntimeNcclVersion() {
  static const int version = [] {
    int v = 0;
    return ncclGetVersion(&v) == ncclSuccess ? v : 0;
  }();
  return version;
}

// Builds a per-collective configuration that disables symmetric kernels and
// Copy Engine (CE) paths when buffers are not in the collective memory space,
// or when a launch completion event is attached (since CE does not record it).
// Note: if the NCCL_CTA_POLICY env var forces Zero-CTA, NCCL ignores per-call
// `config.CTAPolicy` and may route AllGather/AlltoAll via CE; see
// `SupportsLaunchCompletion()`. `allow_alg_selection` should be false for
// collectives like AlltoAll that do not have entries in NCCL's algorithm
// registry and lower to P2P Send/Recv when CE is not used.
ncclCollConfig_t MakeNonCollectiveMemoryConfig(
    bool allow_alg_selection = true) {
  ncclCollConfig_t config = NCCL_COLLCONFIG_INITIALIZER;
  config.CTAPolicy = NCCL_CTA_POLICY_DEFAULT;
  if (allow_alg_selection) {
    config.algSelection = "^symk";
    config.forceAlgSelection = 1;
  }
  return config;
}
#endif  // NCCL_VERSION_CODE >= 23200

cudaEvent_t LaunchCompletionEvent(const Communicator::Executor& executor) {
  se::Event* event =
      absl::down_cast<const GpuCollectives::Executor&>(executor).launch_event();
  return event == nullptr
             ? nullptr
             : absl::down_cast<se::gpu::CudaEvent*>(event)->GetHandle();
}

ncclResult_t LaunchNcclAllReduce(const void* sendbuff, void* recvbuff,
                                 size_t count, ncclDataType_t datatype,
                                 ncclRedOp_t op, ncclComm_t comm,
                                 CUstream stream,
                                 [[maybe_unused]] bool disable_rma,
                                 [[maybe_unused]] cudaEvent_t launch_event) {
#if NCCL_VERSION_CODE >= 23200
  if ((disable_rma || launch_event != nullptr) &&
      GetRuntimeNcclVersion() >= 23200) {
    ncclCollConfig_t config = MakeNonCollectiveMemoryConfig();
    config.launchCompletionEvent = launch_event;
    return ncclAllReduceConfig(sendbuff, recvbuff, count, datatype, op, comm,
                               stream, &config);
  }
#endif
  return ncclAllReduce(sendbuff, recvbuff, count, datatype, op, comm, stream);
}

ncclResult_t LaunchNcclBroadcast(const void* sendbuff, void* recvbuff,
                                 size_t count, ncclDataType_t datatype,
                                 int root, ncclComm_t comm, CUstream stream,
                                 [[maybe_unused]] bool disable_rma,
                                 [[maybe_unused]] cudaEvent_t launch_event) {
#if NCCL_VERSION_CODE >= 23200
  if ((disable_rma || launch_event != nullptr) &&
      GetRuntimeNcclVersion() >= 23200) {
    ncclCollConfig_t config = MakeNonCollectiveMemoryConfig();
    config.launchCompletionEvent = launch_event;
    return ncclBroadcastConfig(sendbuff, recvbuff, count, datatype, root, comm,
                               stream, &config);
  }
#endif
  return ncclBroadcast(sendbuff, recvbuff, count, datatype, root, comm, stream);
}

ncclResult_t LaunchNcclReduce(const void* sendbuff, void* recvbuff,
                              size_t count, ncclDataType_t datatype,
                              ncclRedOp_t op, int root, ncclComm_t comm,
                              CUstream stream,
                              [[maybe_unused]] bool disable_rma,
                              [[maybe_unused]] cudaEvent_t launch_event) {
#if NCCL_VERSION_CODE >= 23200
  if ((disable_rma || launch_event != nullptr) &&
      GetRuntimeNcclVersion() >= 23200) {
    ncclCollConfig_t config = MakeNonCollectiveMemoryConfig();
    config.launchCompletionEvent = launch_event;
    return ncclReduceConfig(sendbuff, recvbuff, count, datatype, op, root, comm,
                            stream, &config);
  }
#endif
  return ncclReduce(sendbuff, recvbuff, count, datatype, op, root, comm,
                    stream);
}

ncclResult_t LaunchNcclReduceScatter(
    const void* sendbuff, void* recvbuff, size_t recvcount,
    ncclDataType_t datatype, ncclRedOp_t op, ncclComm_t comm, CUstream stream,
    [[maybe_unused]] bool disable_rma,
    [[maybe_unused]] cudaEvent_t launch_event) {
#if NCCL_VERSION_CODE >= 23200
  if ((disable_rma || launch_event != nullptr) &&
      GetRuntimeNcclVersion() >= 23200) {
    ncclCollConfig_t config = MakeNonCollectiveMemoryConfig();
    config.launchCompletionEvent = launch_event;
    return ncclReduceScatterConfig(sendbuff, recvbuff, recvcount, datatype, op,
                                   comm, stream, &config);
  }
#endif
  return ncclReduceScatter(sendbuff, recvbuff, recvcount, datatype, op, comm,
                           stream);
}

ncclResult_t LaunchNcclAllGather(const void* sendbuff, void* recvbuff,
                                 size_t sendcount, ncclDataType_t datatype,
                                 ncclComm_t comm, CUstream stream,
                                 [[maybe_unused]] bool disable_rma,
                                 [[maybe_unused]] cudaEvent_t launch_event) {
#if NCCL_VERSION_CODE >= 23200
  if ((disable_rma || launch_event != nullptr) &&
      GetRuntimeNcclVersion() >= 23200) {
    ncclCollConfig_t config = MakeNonCollectiveMemoryConfig();
    config.launchCompletionEvent = launch_event;
    return ncclAllGatherConfig(sendbuff, recvbuff, sendcount, datatype, comm,
                               stream, &config);
  }
#endif
  return ncclAllGather(sendbuff, recvbuff, sendcount, datatype, comm, stream);
}

ncclResult_t LaunchNcclAllToAll(const void* sendbuff, void* recvbuff,
                                size_t count, ncclDataType_t datatype,
                                ncclComm_t comm, CUstream stream,
                                [[maybe_unused]] bool disable_rma,
                                [[maybe_unused]] cudaEvent_t launch_event) {
#if NCCL_VERSION_CODE >= 23200
  if ((disable_rma || launch_event != nullptr) &&
      GetRuntimeNcclVersion() >= 23200) {
    ncclCollConfig_t config =
        MakeNonCollectiveMemoryConfig(/*allow_alg_selection=*/false);
    config.launchCompletionEvent = launch_event;
    return ncclAlltoAllConfig(sendbuff, recvbuff, count, datatype, comm, stream,
                              &config);
  }
#endif
  return ncclAlltoAll(sendbuff, recvbuff, count, datatype, comm, stream);
}

NcclCapabilities GetCapabilities(std::shared_ptr<NcclCommState> comm_state) {
  bool support_device_comm = false;
  bool support_one_sided_comm = false;
  bool support_gin = false;
  bool support_cft = false;
  std::optional<int> lsa_size;
  std::string one_sided_comm_unsupported_reason = "";

  ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
  {
    absl::MutexLock lock(comm_state->mutex);
    ncclResult_t status = ncclCommQueryProperties(comm_state->comm, &props);
    if (status != ncclSuccess) {
      return {
          /*supports_device_comm=*/false,
          /*supports_one_sided_comm=*/false,
          /*supports_gin=*/false,
          /*supports_cft=*/false,
          /*lsa_size=*/std::nullopt,
          /*one_sided_comm_unsupported_reason=*/
          absl::StrFormat("NCCL failed to query communicator properties: %s",
                          ncclGetErrorString(status)),
      };
    }
  }

  if (props.hostRmaSupport) {
    support_one_sided_comm = true;
  } else {
    one_sided_comm_unsupported_reason = absl::StrFormat(
        "NCCL reports this communicator does not support host "
        "RMA (hostRmaSupport=false). This is typically caused "
        "by the hardware, network fabric, or NCCL runtime "
        "configuration not supporting one-sided communication "
        "(NCCL version: %d)",
        NCCL_VERSION_CODE);
  }

  if (props.deviceApiSupport) {
    support_device_comm = true;
  }

  // ginType reports FULL any-to-any GIN; rail-only support lives in
  // railedGinType, which we skip since our kernels need full connectivity.
  if (props.ginType != NCCL_GIN_TYPE_NONE) {
    support_gin = true;
  }

  // NCCL partitions communicator ranks into equal-sized contiguous LSA teams.
  // NCCL 2.29 derives these teams from its logical topology. On MNNVL, one
  // logical topology node and therefore one LSA team can span multiple physical
  // hosts.
  if (props.nLsaTeams > 0 && props.nRanks % props.nLsaTeams == 0) {
    lsa_size = props.nRanks / props.nLsaTeams;
  }

#if NCCL_VERSION_CODE >= 23200
  support_cft = props.cftSupport;
#endif

  return {
      /*supports_device_comm=*/support_device_comm,
      /*supports_one_sided_comm=*/support_one_sided_comm,
      /*supports_gin=*/support_gin,
      /*supports_cft=*/support_cft,
      /*lsa_size=*/lsa_size,
      /*one_sided_comm_unsupported_reason=*/one_sided_comm_unsupported_reason,
  };
}

// Releases a communicator that Create has not published yet. ncclCommAbort
// stays blocking and completes before it returns. `poll_status` is the
// caller's poll error, logged if abort fails.
void AbortUnownedCommunicator(ncclComm_t comm,
                              const absl::Status& poll_status) {
  ncclResult_t abort = ncclCommAbort(comm);
  if (abort != ncclSuccess) {
    LOG(ERROR) << "Failed to abort NCCL communicator " << comm
               << " after initialization poll failed: "
               << ncclGetErrorString(abort) << "; poll status: " << poll_status;
  }
}

}  // namespace

absl::Status NcclCapabilities::GetOneSidedCommUnsupportedError(
    absl::string_view op) const {
  return Unimplemented("%s is not supported: %s", op,
                       one_sided_comm_unsupported_reason);
}

//==-----------------------------------------------------------------------===//
// NCCL Communicator
//==-----------------------------------------------------------------------===//

NcclCommunicator::NcclCommunicator(se::StreamExecutor* stream_executor,
                                   std::shared_ptr<NcclCommState> comm,
                                   std::unique_ptr<tsl::Executor> executor,
                                   std::shared_ptr<CancellationToken> cancel)
    : stream_executor_(stream_executor),
      comm_(std::move(comm)),
      executor_(std::move(executor)),
      cancel_(std::move(cancel)) {
  capabilities_ = GetCapabilities(comm_);
  XLA_VLOG_DEVICE(1, stream_executor_->device_ordinal())
      << absl::StreamFormat("Created NCCL communicator %v (gin=%d)", *this,
                            capabilities_.supports_gin);
}

bool NcclCommunicator::SupportsDeviceComm() const {
  return capabilities_.supports_device_comm;
}

bool NcclCommunicator::SupportsGin() const {
  return capabilities_.supports_gin;
}

// Returns true when NCCL_CTA_POLICY forces Zero-CTA execution, which
// overrides per-call ncclCollConfig_t::CTAPolicy in NCCL and can route
// AllGather/AlltoAll through Copy Engine without recording launch events.
bool IsNcclCtaPolicyZeroForced() {
  const char* policy = std::getenv("NCCL_CTA_POLICY");
  if (policy == nullptr) {
    return false;
  }
  absl::string_view stripped = absl::StripAsciiWhitespace(policy);
  return absl::EqualsIgnoreCase(stripped, "zero") ||
         absl::EqualsIgnoreCase(stripped, "nccl_cta_policy_zero") ||
         stripped == "2";
}

// Headers and the soname-loaded library must both have the 2.32 config calls.
bool NcclCommunicator::SupportsLaunchCompletion() const {
  static const bool supported = [] {
    int version = 0;
    return NCCL_VERSION_CODE >= 23200 &&
           ncclGetVersion(&version) == ncclSuccess && version >= 23200;
  }();
  return supported && !IsNcclCtaPolicyZeroForced() &&
         stream_executor_->GetDeviceDescription().driver_version() >=
             se::SemanticVersion{12, 3, 0};
}

std::optional<int> NcclCommunicator::LsaSize() const {
  return capabilities_.lsa_size;
}

absl::StatusOr<std::unique_ptr<GpuDeviceCommunicator>>
NcclCommunicator::CreateDeviceComm(
    const GpuDeviceCommunicator::Requirements& requirements) {
  return ExecuteAwait<std::unique_ptr<GpuDeviceCommunicator>>(
      [this, requirements]()
          -> absl::StatusOr<std::unique_ptr<GpuDeviceCommunicator>> {
        XLA_VLOG_DEVICE(5, stream_executor_->device_ordinal())
            << "Creating device communicator with requirements: "
            << requirements;
        if (cancel_->IsCancelled()) {
          return FailedPrecondition("NcclCommunicator aborted");
        }

        return NcclDeviceCommunicator::CreateFrom(*this, requirements);
      });
}

absl::StatusOr<std::unique_ptr<RegisteredMemory>>
NcclCommunicator::CreateRegisteredMemory(se::DeviceAddressBase addr) {
  return ExecuteAwait<std::unique_ptr<RegisteredMemory>>(
      [this, addr]() -> absl::StatusOr<std::unique_ptr<RegisteredMemory>> {
        XLA_VLOG_DEVICE(5, stream_executor_->device_ordinal())
            << "Registering buffer for device address: " << addr.opaque();
        if (cancel_->IsCancelled()) {
          return FailedPrecondition("NcclCommunicator aborted");
        }

        return NcclRegisteredMemory::Create(comm_, addr);
      });
}

absl::StatusOr<std::unique_ptr<SymmetricMemory>>
NcclCommunicator::CreateSymmetricMemory(se::DeviceAddressBase addr,
                                        bool symmetric_window) {
  return ExecuteAwait<std::unique_ptr<SymmetricMemory>>(
      [this, addr,
       symmetric_window]() -> absl::StatusOr<std::unique_ptr<SymmetricMemory>> {
        XLA_VLOG_DEVICE(5, stream_executor_->device_ordinal())
            << "Creating symmetric memory for device address: "
            << addr.opaque();
        if (cancel_->IsCancelled()) {
          return FailedPrecondition("NcclCommunicator aborted");
        }

        return NcclSymmetricMemory::Create(comm_, addr, executor_,
                                           stream_executor_, symmetric_window,
                                           cancel_.get());
      });
}

absl::StatusOr<std::shared_ptr<SymmetricMemory>>
NcclCommunicator::AcquireSymmetricMemory(se::DeviceAddressBase addr,
                                         bool symmetric_window) {
  // Declared before the lock so that deregistration runs after unlocking.
  std::shared_ptr<SymmetricMemory> stale;
  {
    absl::MutexLock lock(cached_symmetric_memories_mu_);
    if (cancel_->IsCancelled()) {
      return FailedPrecondition("NcclCommunicator aborted");
    }
    auto it = cached_symmetric_memories_.find(addr.opaque());
    if (it != cached_symmetric_memories_.end()) {
      CachedSymmetricMemory& cached = it->second;
      if (cached.memory->addr() == addr &&
          cached.symmetric_window == symmetric_window) {
        return cached.memory;
      }
      // NCCL does not allow several windows on the same address, so the stale
      // window must be deregistered before registering the new one. It can't
      // be while somebody else still holds it.
      if (cached.memory.use_count() > 1) {
        return FailedPrecondition(
            "Symmetric memory at %p is still in use; cannot re-register it "
            "with size %d and symmetric_window=%v",
            addr.opaque(), addr.size(), symmetric_window);
      }
      stale = std::move(cached.memory);
      cached_symmetric_memories_.erase(it);
    }
  }
  stale.reset();

  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<SymmetricMemory> symm,
                   CreateSymmetricMemory(addr, symmetric_window));
  // Scoped so `symm` is destroyed outside the lock if cancelled.
  {
    absl::MutexLock lock(cached_symmetric_memories_mu_);
    if (cancel_->IsCancelled()) {
      return FailedPrecondition("NcclCommunicator aborted");
    }
    cached_symmetric_memories_[addr.opaque()] = {symm, symmetric_window};
  }
  return symm;
}

void NcclCommunicator::ReleaseSymmetricMemory(se::DeviceAddressBase addr) {
  // Declared before the lock so that deregistration runs after unlocking.
  std::shared_ptr<SymmetricMemory> released;
  absl::MutexLock lock(cached_symmetric_memories_mu_);
  if (auto it = cached_symmetric_memories_.find(addr.opaque());
      it != cached_symmetric_memories_.end()) {
    released = std::move(it->second.memory);
    cached_symmetric_memories_.erase(it);
  }
}

void NcclCommunicator::ClearCachedSymmetricMemories() {
  // Declared before the lock so that deregistration runs after unlocking.
  absl::flat_hash_map<void*, CachedSymmetricMemory> cached;
  absl::MutexLock lock(cached_symmetric_memories_mu_);
  cached.swap(cached_symmetric_memories_);
}

absl::StatusOr<std::unique_ptr<NcclCommunicator>> NcclCommunicator::Create(
    se::StreamExecutor* stream_executor,
    absl::AnyInvocable<absl::StatusOr<ncclComm_t>()> make_comm,
    std::shared_ptr<CancellationToken> cancel, bool is_async, tsl::Env& env) {
  if (cancel == nullptr) {
    cancel = std::make_shared<CancellationToken>();
  }
  auto f = [cancel, &make_comm]() -> absl::StatusOr<ncclComm_t> {
    ABSL_ASSIGN_OR_RETURN(ncclComm_t comm, make_comm());
    // For a split, make_comm waits for parent completion to publish the child
    // handle. The child can still be initializing, so wait for its readiness.
    // No NcclCommunicator owns this comm yet, so a failed poll must abort it
    // here. ncclCommDestroy can hang while the comm is still ncclInProgress.
    absl::Status ready = ::xla::gpu::PollUntilDone(comm, *cancel);
    if (!ready.ok()) {
      AbortUnownedCommunicator(comm, ready);
      return ready;
    }
    return comm;
  };

  if (!is_async) {
    // If this NcclCommunicator is synchronous, construct ncclComm_t in the
    // calling thread.
    ABSL_ASSIGN_OR_RETURN(ncclComm_t comm, f());
    auto comm_state = std::make_shared<NcclCommState>(comm);
    return absl::WrapUnique(new NcclCommunicator(stream_executor, comm_state,
                                                 nullptr, std::move(cancel)));
  }

  // If this NcclCommunicator is asynchronous, then all operations on the
  // underlying ncclComm_t, including its creation, must take place on the
  // single threaded executor.
  auto executor = std::make_unique<SingleThreadedExecutor>(env);
  ABSL_ASSIGN_OR_RETURN(ncclComm_t comm,
                   MakeFutureOn<ncclComm_t>(*executor, f).Await());
  auto comm_state = std::make_shared<NcclCommState>(comm);
  return absl::WrapUnique(new NcclCommunicator(
      stream_executor, comm_state, std::move(executor), std::move(cancel)));
}

NcclCommunicator::~NcclCommunicator() {
  auto f = [this]() -> absl::Status {
    if (comm_ == nullptr) {
      XLA_VLOG_DEVICE(1, stream_executor_->device_ordinal())
          << "Skipping destruction; null comm_ " << *this;
      return absl::OkStatus();
    }

    if (aborted_) {
      XLA_VLOG_DEVICE(1, stream_executor_->device_ordinal())
          << "Skipping destruction; already aborted " << *this;
      return absl::OkStatus();
    }

    // NcclCommunicator::ToString() acquires comm_->mutex, which is not
    // reentrant, so we must not stream `*this` while holding that mutex.
    // Get the string before locking.
    const std::string description = ToString();

    // Note that we intentionally don't call PollUntilDone. Once comm_ has
    // been destroyed, we can no longer safely touch it.
    absl::MutexLock lock(comm_->mutex);
    if (comm_->comm == nullptr) {
      XLA_VLOG_DEVICE(1, stream_executor_->device_ordinal())
          << "Skipping destruction; null comm " << description;
      return absl::OkStatus();
    }

    XLA_VLOG_DEVICE(1, stream_executor_->device_ordinal())
        << "Destroy " << description;
    ncclComm_t comm = std::exchange(comm_->comm, nullptr);
    comm_->num_symmetric_windows = 0;
    // ncclCommDestroy does not set abortFlag or abort an in-progress async
    // window registration job. If any registration stopped polling early or the
    // communicator's cancellation token was triggered, abort the communicator
    // so NCCL joins its background thread before we free the pending output
    // slots (and peers tearing down after shared cancellation do not block in
    // commDestroySync).
    absl::Status status =
        (comm_->pending_windows.empty() && !cancel_->IsCancelled())
            ? XLA_NCCL_STATUS(ncclCommDestroy(comm))
            : XLA_NCCL_STATUS(ncclCommAbort(comm));
    if (!status.ok() && !comm_->pending_windows.empty()) {
      XLA_LOG_DEVICE(WARNING, stream_executor_->device_ordinal())
          << "Leaking " << comm_->pending_windows.size()
          << " NCCL window output slot(s) after failed teardown: " << status;
      for (std::unique_ptr<ncclWindow_t>& win : comm_->pending_windows) {
        (void)win.release();
      }
    }
    comm_->pending_windows.clear();
    return status;
  };

  if (absl::Status s = Execute(f).Await(); !s.ok()) {
    XLA_LOG_DEVICE(ERROR, stream_executor_->device_ordinal())
        << "NcclCommunicator::~NcclCommunicator: " << s;
  }

  // Clear cached windows after teardown joins any background NCCL thread.
  ClearCachedSymmetricMemories();
}

absl::StatusOr<ncclComm_t> NcclCommunicator::Split(int color, int key,
                                                   ncclConfig_t config) const {
  absl::MutexLock lock(comm_->mutex);
  if (cancel_->IsCancelled()) {
    return FailedPrecondition("Cannot split an aborted NCCL communicator");
  }
  if (comm_->comm == nullptr) {
    return FailedPrecondition("Cannot split a null NCCL communicator");
  }

  if (config.blocking) {
    // A blocking split publishes the child handle before it returns, so no
    // polling or deferred cleanup is needed.
    ncclComm_t child = nullptr;
    XLA_NCCL_RETURN_IF_ERROR(
        ncclCommSplit(comm_->comm, color, key, &child, &config));
    return child;
  }

  // A nonblocking split can publish the child handle after ncclCommSplit
  // returns. Allocate the output on the heap so it can remain valid if this
  // method returns an error before completion.
  auto child = std::make_unique<ncclComm_t>(nullptr);
  absl::Status status = XLA_NCCL_STATUS(
      ncclCommSplit(comm_->comm, color, key, child.get(), &config));
  if (status.ok()) {
    // Only parent success establishes that the child handle is valid. Abort()
    // cancels this wait, so a peer that never completes the split cannot
    // deadlock Abort() on the parent mutex.
    status = ::xla::gpu::PollUntilDone(comm_->comm, *cancel_);
  }
  if (!status.ok()) {
    // When PollUntilDone returns an error, ncclCommGetAsyncError itself may
    // have failed. In that case we do not know whether the split completed,
    // and NCCL might still write to the memory pointed to by `child`.
    // Leave the output allocated and unread because NCCL may still write
    // to it.
    XLA_LOG_DEVICE(WARNING, stream_executor_->device_ordinal())
        << "Leaking NCCL split output storage after failed split: " << status;
    (void)child.release();
    return status;
  }
  if (*child == nullptr && color != NCCL_SPLIT_NOCOLOR) {
    // Parent completion should have published the child handle. Retain the
    // output conservatively if NCCL violates that completion contract.
    XLA_LOG_DEVICE(WARNING, stream_executor_->device_ordinal())
        << "Leaking NCCL split output storage: split reported success but "
           "the child communicator is null";
    (void)child.release();
    return Internal(
        "NCCL split completed with ncclSuccess, but child communicator is "
        "null");
  }
  // Parent completion publishes the handle. Create() still waits for the
  // child's readiness before use.
  return *child;
}

absl::Status NcclCommunicator::Abort() {
  // By setting the cancellation token all pending collectives scheduled on
  // executor_ will cancel. This will allow the aborting lambda below to run.
  cancel_->Cancel();

  absl::Status status = ExecuteAwait([this]() -> absl::Status {
    XLA_VLOG_DEVICE(1, stream_executor_->device_ordinal())
        << "Abort NCCL communicator: " << *this;
    if (aborted_) {
      return FailedPrecondition("NcclCommunicator already aborted");
    }
    aborted_ = true;
    // Note that we intentionally don't call PollUntilDone. Once comm_
    // has been aborted, we can no longer safely touch it.
    absl::MutexLock lock(comm_->mutex);
    ncclComm_t comm = std::exchange(comm_->comm, nullptr);
    comm_->num_symmetric_windows = 0;
    absl::Status status = XLA_NCCL_STATUS(ncclCommAbort(comm));
    if (!status.ok() && !comm_->pending_windows.empty()) {
      // If ncclCommAbort failed to join NCCL's background thread, retain the
      // 8-byte output slots rather than risking a use-after-free.
      XLA_LOG_DEVICE(WARNING, stream_executor_->device_ordinal())
          << "Leaking " << comm_->pending_windows.size()
          << " NCCL window output slot(s) after failed abort: " << status;
      for (std::unique_ptr<ncclWindow_t>& win : comm_->pending_windows) {
        (void)win.release();
      }
    }
    comm_->pending_windows.clear();
    return status;
  });

  ClearCachedSymmetricMemories();

  return status;
}

absl::Status NcclCommunicator::HealthCheck() const {
  return ExecuteAwait([this]() -> absl::Status {
    XLA_VLOG_DEVICE(5, stream_executor_->device_ordinal())
        << "Get last async error for NCCL communicator: " << *this;
    if (cancel_->IsCancelled()) {
      return FailedPrecondition("NcclCommunicator aborted");
    }

    ncclResult_t async_err;
    absl::MutexLock lock(comm_->mutex);
    XLA_NCCL_RETURN_IF_ERROR(ncclCommGetAsyncError(comm_->comm, &async_err));
    if (async_err == ncclSuccess) {
      return absl::OkStatus();
    }

    return Internal("%s. Last NCCL error (maybe unrelated): %s",
                    ncclGetLastError(comm_->comm),
                    ncclGetErrorString(async_err));
  });
}

absl::StatusOr<size_t> NcclCommunicator::NumRanks() const {
  return ExecuteAwait<size_t>([this]() -> absl::StatusOr<size_t> {
    XLA_VLOG_DEVICE(5, stream_executor_->device_ordinal())
        << "Get the number of ranks in NCCL communicator: " << *this;
    if (cancel_->IsCancelled()) {
      return FailedPrecondition("NcclCommunicator aborted");
    }

    // We intentionally don't call PollUntilDone. ncclCommCount is
    // blocking.
    int32_t count = 0;
    absl::MutexLock lock(comm_->mutex);
    XLA_NCCL_RETURN_IF_ERROR(ncclCommCount(comm_->comm, &count));
    return count;
  });
}

absl::StatusOr<size_t> NcclCommunicator::CurrentRank() {
  return ExecuteAwait<size_t>([this]() -> absl::StatusOr<size_t> {
    VLOG(5) << "Get the rank in NCCL communicator: " << *this;
    if (cancel_->IsCancelled()) {
      return FailedPrecondition("NcclCommunicator aborted");
    }

    int32_t rank = 0;
    absl::MutexLock lock(comm_->mutex);
    XLA_NCCL_RETURN_IF_ERROR(ncclCommUserRank(comm_->comm, &rank));
    return rank;
  });
}

Future<> NcclCommunicator::GroupExecute(
    absl::AnyInvocable<absl::Status() &&> group) {
  return Execute([group = std::move(group), this]() mutable {
    return GroupLaunch([&] { return std::move(group)(); });
  });
}

absl::Status NcclCommunicator::GroupLaunch(
    absl::FunctionRef<absl::Status()> group) {
  ABSL_ASSIGN_OR_RETURN(bool launched, NcclGroupLaunch(group));
  if (launched) {
    return PollUntilDone();
  }
  return absl::OkStatus();
}

Future<> NcclCommunicator::AllReduce(se::DeviceAddressBase send_buffer,
                                     se::DeviceAddressBase recv_buffer,
                                     PrimitiveType dtype, size_t count,
                                     ReductionKind reduction_kind,
                                     const Communicator::Executor& executor) {
  return Execute([send_buffer, recv_buffer, dtype, count, reduction_kind,
                  &executor, this]() -> absl::Status {
    return LaunchAllReduce(send_buffer, recv_buffer, dtype, count,
                           reduction_kind, executor, /*is_rma=*/false);
  });
}

Future<> NcclCommunicator::Broadcast(se::DeviceAddressBase send_buffer,
                                     se::DeviceAddressBase recv_buffer,
                                     PrimitiveType dtype, size_t count,
                                     RankId root, const Executor& executor) {
  return Execute(
      [send_buffer, recv_buffer, dtype, count, root, &executor, this]() {
        return LaunchBroadcast(send_buffer, recv_buffer, dtype, count, root,
                               executor, /*is_rma=*/false);
      });
}

Future<> NcclCommunicator::ReduceScatter(se::DeviceAddressBase send_buffer,
                                         se::DeviceAddressBase recv_buffer,
                                         PrimitiveType dtype, size_t count,
                                         ReductionKind reduction_kind,
                                         const Executor& executor) {
  return Execute([send_buffer, recv_buffer, dtype, count, reduction_kind,
                  &executor, this]() {
    return LaunchReduceScatter(send_buffer, recv_buffer, dtype, count,
                               reduction_kind, executor, /*is_rma=*/false);
  });
}

Future<> NcclCommunicator::AllGather(se::DeviceAddressBase send_buffer,
                                     se::DeviceAddressBase recv_buffer,
                                     PrimitiveType dtype, size_t count,
                                     const Executor& executor) {
  return Execute([send_buffer, recv_buffer, dtype, count, &executor, this]() {
    return LaunchAllGather(send_buffer, recv_buffer, dtype, count, executor,
                           /*is_rma=*/false);
  });
}

Future<> NcclCommunicator::AllToAll(
    absl::InlinedVector<se::DeviceAddressBase, 4> send_buffers,
    absl::InlinedVector<se::DeviceAddressBase, 4> recv_buffers,
    PrimitiveType dtype, size_t count, const Executor& executor) {
  return Execute([send_buffers, recv_buffers, dtype, count, &executor, this]() {
    return LaunchAllToAll(send_buffers, recv_buffers, dtype, count, executor,
                          /*is_rma=*/false);
  });
}

Future<> NcclCommunicator::CollectivePermute(
    se::DeviceAddressBase send_buffer, se::DeviceAddressBase recv_buffer,
    PrimitiveType dtype, size_t count, std::optional<RankId> source_rank,
    absl::Span<const RankId> target_ranks, const Executor& executor) {
  std::vector<RankId> owned_target_ranks(target_ranks.begin(),
                                         target_ranks.end());
  return Execute([send_buffer, recv_buffer, dtype, count, source_rank,
                  owned_target_ranks = std::move(owned_target_ranks), &executor,
                  this]() {
    return LaunchCollectivePermute(send_buffer, recv_buffer, dtype, count,
                                   source_rank, owned_target_ranks, executor);
  });
}

Future<> NcclCommunicator::Send(se::DeviceAddressBase send_buffer,
                                PrimitiveType dtype, size_t count, RankId peer,
                                const Executor& executor) {
  return Execute([send_buffer, dtype, count, peer, &executor, this]() {
    return LaunchSend(send_buffer, dtype, count, peer, executor);
  });
}

Future<> NcclCommunicator::Recv(se::DeviceAddressBase recv_buffer,
                                PrimitiveType dtype, size_t count, RankId peer,
                                const Executor& executor) {
  return Execute([recv_buffer, dtype, count, peer, &executor, this]() {
    return LaunchRecv(recv_buffer, dtype, count, peer, executor);
  });
}

Future<> NcclCommunicator::Put(se::DeviceAddressBase send_buffer,
                               SymmetricMemory* recv_buffer, size_t offset,
                               size_t count, RankId peer,
                               const Executor& executor) {
  return Execute([send_buffer, recv_buffer, offset, count, peer, &executor,
                  this]() {
    return LaunchPut(send_buffer, recv_buffer, offset, count, peer, executor);
  });
}

Future<> NcclCommunicator::Signal(RankId peer, const SignalDesc& signal_desc,
                                  const Executor& executor) {
  return Execute([peer, &signal_desc, &executor, this]() {
    return LaunchSignal(peer, signal_desc, executor);
  });
}

Future<> NcclCommunicator::WaitSignal(RankId peer, int op_cnt,
                                      const SignalDesc& signal_desc,
                                      const Executor& executor) {
  return Execute([peer, op_cnt, &signal_desc, &executor, this]() {
    return LaunchWaitSignal(peer, op_cnt, signal_desc, executor);
  });
}

Future<> NcclCommunicator::WaitSignals(
    absl::Span<const PeerWaitDesc> peer_wait_descs, const Executor& executor) {
  // Copy the aggregate descriptors before scheduling asynchronous work. The
  // SignalDesc references remain borrowed until the returned Future is ready.
  std::vector<PeerWaitDesc> peer_wait_descs_vec(peer_wait_descs.begin(),
                                                peer_wait_descs.end());
  return Execute(
      [peer_wait_descs = std::move(peer_wait_descs_vec), &executor, this]() {
        return LaunchWaitSignals(peer_wait_descs, executor);
      });
}

absl::Status NcclCommunicator::LaunchAllReduce(
    se::DeviceAddressBase send_buffer, se::DeviceAddressBase recv_buffer,
    PrimitiveType dtype, size_t count, ReductionKind reduction_kind,
    const Communicator::Executor& executor, bool is_rma) {
  if (cancel_->IsCancelled()) {
    return FailedPrecondition("NcclCommunicator aborted");
  }
  se::Stream* stream = ToStream(executor);

  {
    absl::MutexLock lock(comm_->mutex);
    XLA_VLOG_DEVICE(3, stream->parent()->device_ordinal())
        << absl::StreamFormat(
               "Launch NCCL AllReduce operation; send_buffer=%p; "
               "recv_buffer=%p; dtype=%s; count=%d; reduction_kind=%v; "
               "comm=%p; stream=%p",
               send_buffer.opaque(), recv_buffer.opaque(),
               primitive_util::LowercasePrimitiveTypeName(dtype), count,
               reduction_kind, comm_->comm, stream);

    ABSL_ASSIGN_OR_RETURN(ncclDataType_t nccl_dtype,
                     ToNcclDataType(dtype, /*is_reduction_op=*/true,
                                    stream->parent()
                                        ->GetDeviceDescription()
                                        .cuda_compute_capability()));

    bool disable_rma = !is_rma && comm_->has_symmetric_window();
    ABSL_RETURN_IF_ERROR(XLA_NCCL_STATUS(LaunchNcclAllReduce(
        send_buffer.opaque(), recv_buffer.opaque(), ToNcclCount(dtype, count),
        nccl_dtype, ToNcclReduction(reduction_kind), comm_->comm,
        AsCudaStream(stream), disable_rma, LaunchCompletionEvent(executor))));
  }
  if (!IsInsideNcclGroupLaunch()) {
    ABSL_RETURN_IF_ERROR(PollUntilDone());
  }
  return absl::OkStatus();
}

absl::Status NcclCommunicator::LaunchBroadcast(
    se::DeviceAddressBase send_buffer, se::DeviceAddressBase recv_buffer,
    PrimitiveType dtype, size_t count, RankId root, const Executor& executor,
    bool is_rma) {
  if (cancel_->IsCancelled()) {
    return FailedPrecondition("NcclCommunicator aborted");
  }
  se::Stream* stream = ToStream(executor);

  {
    absl::MutexLock lock(comm_->mutex);
    XLA_VLOG_DEVICE(3, stream->parent()->device_ordinal())
        << absl::StreamFormat(
               "Launch NCCL Broadcast operation; send_buffer=%p; "
               "recv_buffer=%p; dtype=%s; count=%d; root=%d; comm=%p; "
               "stream=%p",
               send_buffer.opaque(), recv_buffer.opaque(),
               primitive_util::LowercasePrimitiveTypeName(dtype), count,
               root.value(), comm_->comm, stream);

    ABSL_ASSIGN_OR_RETURN(ncclDataType_t nccl_dtype,
                     ToNcclDataType(dtype, false,
                                    stream->parent()
                                        ->GetDeviceDescription()
                                        .cuda_compute_capability()));

    bool disable_rma = !is_rma && comm_->has_symmetric_window();
    ABSL_RETURN_IF_ERROR(XLA_NCCL_STATUS(LaunchNcclBroadcast(
        send_buffer.opaque(), recv_buffer.opaque(), ToNcclCount(dtype, count),
        nccl_dtype, root.value(), comm_->comm, AsCudaStream(stream),
        disable_rma, LaunchCompletionEvent(executor))));
  }
  if (!IsInsideNcclGroupLaunch()) {
    ABSL_RETURN_IF_ERROR(PollUntilDone());
  }
  return absl::OkStatus();
}

absl::Status NcclCommunicator::LaunchReduce(
    se::DeviceAddressBase send_buffer, se::DeviceAddressBase recv_buffer,
    PrimitiveType dtype, size_t count, ReductionKind reduction_kind,
    RankId root, const Executor& executor, bool is_rma) {
  if (cancel_->IsCancelled()) {
    return FailedPrecondition("NcclCommunicator aborted");
  }
  se::Stream* stream = ToStream(executor);

  {
    absl::MutexLock lock(comm_->mutex);
    XLA_VLOG_DEVICE(3, stream->parent()->device_ordinal())
        << absl::StreamFormat(
               "Launch NCCL Reduce operation; send_buffer=%p; "
               "recv_buffer=%p; dtype=%s; count=%d; reduction_kind=%v; "
               "root=%d; comm=%p; stream=%p",
               send_buffer.opaque(), recv_buffer.opaque(),
               primitive_util::LowercasePrimitiveTypeName(dtype), count,
               reduction_kind, root.value(), comm_->comm, stream);

    ABSL_ASSIGN_OR_RETURN(ncclDataType_t nccl_dtype,
                     ToNcclDataType(dtype, /*is_reduction_op=*/true,
                                    stream->parent()
                                        ->GetDeviceDescription()
                                        .cuda_compute_capability()));

    bool disable_rma = !is_rma && comm_->has_symmetric_window();
    ABSL_RETURN_IF_ERROR(XLA_NCCL_STATUS(LaunchNcclReduce(
        send_buffer.opaque(), recv_buffer.opaque(), ToNcclCount(dtype, count),
        nccl_dtype, ToNcclReduction(reduction_kind), root.value(), comm_->comm,
        AsCudaStream(stream), disable_rma, LaunchCompletionEvent(executor))));
  }
  if (!IsInsideNcclGroupLaunch()) {
    ABSL_RETURN_IF_ERROR(PollUntilDone());
  }
  return absl::OkStatus();
}

absl::Status NcclCommunicator::LaunchReduceScatter(
    se::DeviceAddressBase send_buffer, se::DeviceAddressBase recv_buffer,
    PrimitiveType dtype, size_t count, ReductionKind reduction_kind,
    const Executor& executor, bool is_rma) {
  if (cancel_->IsCancelled()) {
    return FailedPrecondition("NcclCommunicator aborted");
  }
  se::Stream* stream = ToStream(executor);

  {
    absl::MutexLock lock(comm_->mutex);
    XLA_VLOG_DEVICE(3, stream->parent()->device_ordinal())
        << absl::StreamFormat(
               "Launch NCCL ReduceScatter operation; send_buffer=%p; "
               "recv_buffer=%p; dtype=%s; count=%d; reduction_kind=%v; "
               "comm=%p; stream=%p",
               send_buffer.opaque(), recv_buffer.opaque(),
               primitive_util::LowercasePrimitiveTypeName(dtype), count,
               reduction_kind, comm_->comm, stream);

    ABSL_ASSIGN_OR_RETURN(ncclDataType_t nccl_dtype,
                     ToNcclDataType(dtype, /*is_reduction_op=*/true,
                                    stream->parent()
                                        ->GetDeviceDescription()
                                        .cuda_compute_capability()));

    bool disable_rma = !is_rma && comm_->has_symmetric_window();
    ABSL_RETURN_IF_ERROR(XLA_NCCL_STATUS(LaunchNcclReduceScatter(
        send_buffer.opaque(), recv_buffer.opaque(), ToNcclCount(dtype, count),
        nccl_dtype, ToNcclReduction(reduction_kind), comm_->comm,
        AsCudaStream(stream), disable_rma, LaunchCompletionEvent(executor))));
  }
  if (!IsInsideNcclGroupLaunch()) {
    ABSL_RETURN_IF_ERROR(PollUntilDone());
  }
  return absl::OkStatus();
}

absl::Status NcclCommunicator::LaunchAllGather(
    se::DeviceAddressBase send_buffer, se::DeviceAddressBase recv_buffer,
    PrimitiveType dtype, size_t count, const Executor& executor, bool is_rma) {
  if (cancel_->IsCancelled()) {
    return FailedPrecondition("NcclCommunicator aborted");
  }
  se::Stream* stream = ToStream(executor);

  {
    absl::MutexLock lock(comm_->mutex);
    XLA_VLOG_DEVICE(3, stream->parent()->device_ordinal())
        << absl::StreamFormat(
               "Launch NCCL AllGather operation; send_buffer=%p; "
               "recv_buffer=%p; dtype=%s; count=%d; comm=%p; stream=%p",
               send_buffer.opaque(), recv_buffer.opaque(),
               primitive_util::LowercasePrimitiveTypeName(dtype), count,
               comm_->comm, stream);

    ABSL_ASSIGN_OR_RETURN(ncclDataType_t nccl_dtype,
                     ToNcclDataType(dtype, false,
                                    stream->parent()
                                        ->GetDeviceDescription()
                                        .cuda_compute_capability()));

    bool disable_rma = !is_rma && comm_->has_symmetric_window();
    ABSL_RETURN_IF_ERROR(XLA_NCCL_STATUS(LaunchNcclAllGather(
        send_buffer.opaque(), recv_buffer.opaque(), ToNcclCount(dtype, count),
        nccl_dtype, comm_->comm, AsCudaStream(stream), disable_rma,
        LaunchCompletionEvent(executor))));
  }
  if (!IsInsideNcclGroupLaunch()) {
    ABSL_RETURN_IF_ERROR(PollUntilDone());
  }
  return absl::OkStatus();
}

// If all buffers are contiguous returns a device address range that covers
// all of them, otherwise returns an empty optional.
static std::optional<se::DeviceAddressBase> IsContiguous(
    absl::Span<const se::DeviceAddressBase> buffers) {
  if (buffers.empty()) {
    return std::nullopt;
  }

  if (buffers.size() == 1) {
    return buffers[0];
  }

  size_t total_size = buffers[0].size();
  for (size_t i = 1; i < buffers.size(); ++i) {
    se::DeviceAddress<uint8_t> a(buffers[i - 1]);
    se::DeviceAddress<uint8_t> b(buffers[i]);
    total_size += b.size();

    if (a.base() + a.size() != b.base()) {
      return std::nullopt;
    }
  }

  return se::DeviceAddressBase(buffers[0].opaque(), total_size);
}

bool NcclCommunicator::AllToAllSupportsLaunchCompletion(
    absl::Span<const se::DeviceAddressBase> send_buffers,
    absl::Span<const se::DeviceAddressBase> recv_buffers) const {
  return SupportsLaunchCompletion() && IsContiguous(send_buffers) &&
         IsContiguous(recv_buffers);
}

absl::Status NcclCommunicator::LaunchAllToAll(
    absl::InlinedVector<se::DeviceAddressBase, 4> send_buffers,
    absl::InlinedVector<se::DeviceAddressBase, 4> recv_buffers,
    PrimitiveType dtype, size_t count, const Executor& executor, bool is_rma) {
  if (cancel_->IsCancelled()) {
    return FailedPrecondition("NcclCommunicator aborted");
  }
  se::Stream* stream = ToStream(executor);

  auto buffer_formatter = [](std::string* out, se::DeviceAddressBase buffer) {
    absl::StrAppendFormat(out, "%p", buffer.opaque());
  };

  auto send_contiguous = IsContiguous(send_buffers);
  auto recv_contiguous = IsContiguous(recv_buffers);

  {
    absl::MutexLock lock(comm_->mutex);
    XLA_VLOG_DEVICE(3, stream->parent()->device_ordinal())
        << absl::StreamFormat(
               "Launch NCCL AllToAll operation; send_buffers=[%s]; "
               "send_contiguous=%v; recv_buffers=[%s]; recv_contiguous=%v; "
               "dtype=%s; count=%d; comm=%p; stream=%p",
               absl::StrJoin(send_buffers, ", ", buffer_formatter),
               send_contiguous.has_value(),
               absl::StrJoin(recv_buffers, ", ", buffer_formatter),
               recv_contiguous.has_value(),
               primitive_util::LowercasePrimitiveTypeName(dtype), count,
               comm_->comm, stream);
  }

  if (send_buffers.size() != recv_buffers.size()) {
    return InvalidArgument(
        "Number of send buffers must match number of recv buffers: %d != %d",
        send_buffers.size(), recv_buffers.size());
  }

  int32_t num_ranks;
  {
    absl::MutexLock lock(comm_->mutex);
    XLA_NCCL_RETURN_IF_ERROR(ncclCommCount(comm_->comm, &num_ranks));
  }

  if (send_buffers.size() != num_ranks) {
    return InvalidArgument(
        "Number of send buffers must match number of ranks: %d != %d",
        send_buffers.size(), num_ranks);
  }

  ABSL_ASSIGN_OR_RETURN(
      ncclDataType_t nccl_dtype,
      ToNcclDataType(
          dtype, false,
          stream->parent()->GetDeviceDescription().cuda_compute_capability()));

  // If send and receive buffers are contiguous we can use all-to-all API from
  // NCCL directly without launching individual send/recv operations.
  if (send_contiguous && recv_contiguous) {
    {
      absl::MutexLock lock(comm_->mutex);
      bool disable_rma = !is_rma && comm_->has_symmetric_window();
      XLA_NCCL_RETURN_IF_ERROR(LaunchNcclAllToAll(
          send_contiguous->opaque(), recv_contiguous->opaque(),
          ToNcclCount(dtype, count), nccl_dtype, comm_->comm,
          AsCudaStream(stream), disable_rma, LaunchCompletionEvent(executor)));
    }
    if (!IsInsideNcclGroupLaunch()) {
      ABSL_RETURN_IF_ERROR(PollUntilDone());
    }
    return absl::OkStatus();
  }

  auto group = [&] {
    for (size_t i = 0; i < send_buffers.size(); ++i) {
      se::DeviceAddressBase send_buffer = send_buffers[i];
      se::DeviceAddressBase recv_buffer = recv_buffers[i];

      {
        absl::MutexLock lock(comm_->mutex);
        XLA_NCCL_RETURN_IF_ERROR(
            ncclSend(send_buffer.opaque(), ToNcclCount(dtype, count),
                     nccl_dtype, i, comm_->comm, AsCudaStream(stream)));
      }

      {
        absl::MutexLock lock(comm_->mutex);
        XLA_NCCL_RETURN_IF_ERROR(
            ncclRecv(recv_buffer.opaque(), ToNcclCount(dtype, count),
                     nccl_dtype, i, comm_->comm, AsCudaStream(stream)));
      }
    }
    return absl::OkStatus();
  };
  return GroupLaunch(group);
}

absl::Status NcclCommunicator::LaunchCollectivePermute(
    se::DeviceAddressBase send_buffer, se::DeviceAddressBase recv_buffer,
    PrimitiveType dtype, size_t count, std::optional<RankId> source_rank,
    absl::Span<const RankId> target_ranks, const Executor& executor) {
  if (cancel_->IsCancelled()) {
    return FailedPrecondition("NcclCommunicator aborted");
  }
  se::Stream* stream = ToStream(executor);

  auto rank_formatter = [](std::string* out, RankId rank) {
    absl::StrAppendFormat(out, "%d", rank.value());
  };

  {
    absl::MutexLock lock(comm_->mutex);
    XLA_VLOG_DEVICE(3, stream->parent()->device_ordinal())
        << absl::StreamFormat(
               "Launch NCCL CollectivePermute operation; send_buffer=%p; "
               "recv_buffer=%p; dtype=%s; source_rank=%s; target_[ranks=%s]; "
               "count=%d; comm=%p; stream=%p",
               send_buffer.opaque(), recv_buffer.opaque(),
               primitive_util::LowercasePrimitiveTypeName(dtype),
               source_rank ? absl::StrCat(source_rank->value()) : "<empty>",
               absl::StrJoin(target_ranks, ", ", rank_formatter), count,
               comm_->comm, stream);
  }

  ABSL_ASSIGN_OR_RETURN(
      ncclDataType_t nccl_dtype,
      ToNcclDataType(
          dtype, false,
          stream->parent()->GetDeviceDescription().cuda_compute_capability()));

  // Short-circuit if there is no source or target rank.
  if (!source_rank && target_ranks.empty()) {
    return absl::OkStatus();
  }

  auto group = [&] {
    if (source_rank) {
      {
        absl::MutexLock lock(comm_->mutex);
        XLA_NCCL_RETURN_IF_ERROR(ncclRecv(
            recv_buffer.opaque(), ToNcclCount(dtype, count), nccl_dtype,
            source_rank->value(), comm_->comm, AsCudaStream(stream)));
      }
    }

    for (RankId target_rank : target_ranks) {
      {
        absl::MutexLock lock(comm_->mutex);
        XLA_NCCL_RETURN_IF_ERROR(ncclSend(
            send_buffer.opaque(), ToNcclCount(dtype, count), nccl_dtype,
            target_rank.value(), comm_->comm, AsCudaStream(stream)));
      }
    }

    return absl::OkStatus();
  };

  return GroupLaunch(group);
}

absl::Status NcclCommunicator::LaunchSend(se::DeviceAddressBase send_buffer,
                                          PrimitiveType dtype, size_t count,
                                          RankId peer,
                                          const Executor& executor) {
  if (cancel_->IsCancelled()) {
    return FailedPrecondition("NcclCommunicator aborted");
  }
  se::Stream* stream = ToStream(executor);

  {
    absl::MutexLock lock(comm_->mutex);

    XLA_VLOG_DEVICE(3, stream->parent()->device_ordinal())
        << absl::StreamFormat(
               "Launch NCCL Send operation; send_buffer=%p; dtype=%s; "
               "count=%d; peer=%d; comm=%p; stream=%p",
               send_buffer.opaque(),
               primitive_util::LowercasePrimitiveTypeName(dtype), count,
               peer.value(), comm_->comm, stream);

    ABSL_ASSIGN_OR_RETURN(ncclDataType_t nccl_dtype,
                     ToNcclDataType(dtype, false,
                                    stream->parent()
                                        ->GetDeviceDescription()
                                        .cuda_compute_capability()));
    ABSL_RETURN_IF_ERROR(XLA_NCCL_STATUS(
        ncclSend(send_buffer.opaque(), ToNcclCount(dtype, count), nccl_dtype,
                 peer.value(), comm_->comm, AsCudaStream(stream))));
  }
  if (!IsInsideNcclGroupLaunch()) {
    ABSL_RETURN_IF_ERROR(PollUntilDone());
  }
  return absl::OkStatus();
}

absl::Status NcclCommunicator::LaunchRecv(se::DeviceAddressBase recv_buffer,
                                          PrimitiveType dtype, size_t count,
                                          RankId peer,
                                          const Executor& executor) {
  if (cancel_->IsCancelled()) {
    return FailedPrecondition("NcclCommunicator aborted");
  }
  se::Stream* stream = ToStream(executor);

  {
    absl::MutexLock lock(comm_->mutex);
    XLA_VLOG_DEVICE(3, stream->parent()->device_ordinal())
        << absl::StreamFormat(
               "Launch NCCL Recv operation; recv_buffer=%p; dtype=%s; "
               "count=%d; peer=%d; comm=%p; stream=%p",
               recv_buffer.opaque(),
               primitive_util::LowercasePrimitiveTypeName(dtype), count,
               peer.value(), comm_->comm, stream);

    ABSL_ASSIGN_OR_RETURN(ncclDataType_t nccl_dtype,
                     ToNcclDataType(dtype, false,
                                    stream->parent()
                                        ->GetDeviceDescription()
                                        .cuda_compute_capability()));
    ABSL_RETURN_IF_ERROR(XLA_NCCL_STATUS(
        ncclRecv(recv_buffer.opaque(), ToNcclCount(dtype, count), nccl_dtype,
                 peer.value(), comm_->comm, AsCudaStream(stream))));
  }
  if (!IsInsideNcclGroupLaunch()) {
    ABSL_RETURN_IF_ERROR(PollUntilDone());
  }
  return absl::OkStatus();
}

absl::Status NcclCommunicator::LaunchPut(se::DeviceAddressBase send_buffer,
                                         SymmetricMemory* recv_buffer,
                                         size_t offset, size_t count,
                                         RankId peer,
                                         const Executor& executor) {
  if (!capabilities_.supports_one_sided_comm) {
    return capabilities_.GetOneSidedCommUnsupportedError("Put");
  }
  if (cancel_->IsCancelled()) {
    return FailedPrecondition("NcclCommunicator aborted");
  }

  se::Stream* stream = ToStream(executor);

  auto& peer_win = absl::down_cast<NcclSymmetricMemory&>(*recv_buffer);
  {
    absl::MutexLock lock(comm_->mutex);
    XLA_VLOG_DEVICE(3, stream->parent()->device_ordinal())
        << absl::StreamFormat(
               "Launch NCCL Put operation; send_buffer=%p; peer_win=%v; "
               "offset=%d; count=%d; peer=%d; comm=%p; stream=%p",
               send_buffer.opaque(), peer_win, offset, count, peer.value(),
               comm_->comm, stream);
    XLA_NCCL_RETURN_IF_ERROR(ncclPutSignal(
        send_buffer.opaque(), count, ncclInt8, peer.value(), peer_win.win(),
        offset, 0, 0, 0, comm_->comm, AsCudaStream(stream)));
  }
  if (!IsInsideNcclGroupLaunch()) {
    ABSL_RETURN_IF_ERROR(PollUntilDone());
  }
  return absl::OkStatus();
}

absl::Status NcclCommunicator::LaunchSignal(RankId peer,
                                            const SignalDesc& signal_desc,
                                            const Executor& executor) {
  if (!capabilities_.supports_one_sided_comm) {
    return capabilities_.GetOneSidedCommUnsupportedError("Signal");
  }
  if (cancel_->IsCancelled()) {
    return FailedPrecondition("NcclCommunicator aborted");
  }

  se::Stream* stream = ToStream(executor);

  const auto& nccl_desc = absl::down_cast<const GpuSignalDesc&>(signal_desc);
  {
    absl::MutexLock lock(comm_->mutex);
    XLA_VLOG_DEVICE(3, stream->parent()->device_ordinal())
        << absl::StreamFormat(
               "Launch NCCL Signal operation; peer=%d; sig_idx=%d; ctx=%d; "
               "comm=%p; stream=%p",
               peer.value(), nccl_desc.sig_idx(), nccl_desc.ctx(), comm_->comm,
               stream);
    XLA_NCCL_RETURN_IF_ERROR(ncclSignal(peer.value(), nccl_desc.sig_idx(),
                                        nccl_desc.ctx(), 0, comm_->comm,
                                        AsCudaStream(stream)));
  }
  if (!IsInsideNcclGroupLaunch()) {
    ABSL_RETURN_IF_ERROR(PollUntilDone());
  }
  return absl::OkStatus();
}

absl::Status NcclCommunicator::LaunchWaitSignal(RankId peer, int op_cnt,
                                                const SignalDesc& signal_desc,
                                                const Executor& executor) {
  PeerWaitDesc peer_wait_desc{peer, op_cnt, signal_desc};
  return LaunchWaitSignals(absl::Span<const PeerWaitDesc>(&peer_wait_desc, 1),
                           executor);
}

absl::Status NcclCommunicator::LaunchWaitSignals(
    absl::Span<const PeerWaitDesc> peer_wait_descs, const Executor& executor) {
  if (!capabilities_.supports_one_sided_comm) {
    return capabilities_.GetOneSidedCommUnsupportedError("WaitSignals");
  }
  if (cancel_->IsCancelled()) {
    return FailedPrecondition("NcclCommunicator aborted");
  }
  if (peer_wait_descs.empty()) {
    return absl::OkStatus();
  }

  se::Stream* stream = ToStream(executor);

  std::vector<ncclWaitSignalDesc_t> nccl_descs(peer_wait_descs.size());

  for (size_t i = 0; i < peer_wait_descs.size(); ++i) {
    const auto* signal_desc =
        absl::down_cast<const GpuSignalDesc*>(&peer_wait_descs[i].signal_desc);

    ncclWaitSignalDesc_t& nccl_desc = nccl_descs[i];
    nccl_desc.peer = peer_wait_descs[i].peer.value();
    nccl_desc.opCnt = peer_wait_descs[i].op_cnt;
    nccl_desc.sigIdx = signal_desc->sig_idx();
    nccl_desc.ctx = signal_desc->ctx();
  }

  auto desc_formatter = [](std::string* out, const ncclWaitSignalDesc_t& desc) {
    absl::StrAppendFormat(out, "{peer=%d, op_cnt=%d, sig_idx=%d, ctx=%d}",
                          desc.peer, desc.opCnt, desc.sigIdx, desc.ctx);
  };

  {
    absl::MutexLock lock(comm_->mutex);
    XLA_VLOG_DEVICE(3, stream->parent()->device_ordinal())
        << absl::StreamFormat(
               "Launch NCCL WaitSignals operation; descs=[%s]; comm=%p; "
               "stream=%p",
               absl::StrJoin(nccl_descs, ", ", desc_formatter), comm_->comm,
               stream);
    XLA_NCCL_RETURN_IF_ERROR(ncclWaitSignal(static_cast<int>(nccl_descs.size()),
                                            nccl_descs.data(), comm_->comm,
                                            AsCudaStream(stream)));
  }

  if (!IsInsideNcclGroupLaunch()) {
    ABSL_RETURN_IF_ERROR(PollUntilDone());
  }

  return absl::OkStatus();
}

template <typename Fn>
std::invoke_result_t<Fn, const NcclCommunicator::CrossDeviceBarrierParams&>
NcclCommunicator::WithCrossDeviceBarrier(Fn&& fn) {
  absl::MutexLock lock(barrier_mu_);
  if (!is_cross_device_barrier_initiated_) {
    return FailedPrecondition(
        "Cross device barrier buffers are not set on this communicator. Did "
        "you set use_cross_device_barrier=true in BarrierRequirements?");
  }
  if (cancel_->IsCancelled()) {
    return FailedPrecondition("NcclCommunicator aborted");
  }
  ABSL_ASSIGN_OR_RETURN(size_t num_ranks, NumRanks());
  ABSL_ASSIGN_OR_RETURN(size_t current_rank, CurrentRank());
  auto sym_mem = tied_cross_device_barrier_symmetric_memory_.Lock();
  auto signal_value = tied_cross_device_barrier_signal_value_.Lock();
  if (sym_mem == nullptr || signal_value == nullptr) {
    return FailedPrecondition(
        "Cross device barrier buffers have been released on this communicator");
  }
  return fn(CrossDeviceBarrierParams{
      cross_device_barrier_kernel_, cross_device_barrier_ffi_kernel_.get(),
      num_ranks, RankId(current_rank), sym_mem.get(), signal_value->address()});
}

absl::Status NcclCommunicator::LaunchMultiGpuBarrier(const Executor& executor) {
  se::Stream* stream = ToStream(executor);
  return WithCrossDeviceBarrier([&](const CrossDeviceBarrierParams& p) {
    return xla::gpu::LaunchMultiGpuBarrierWithNccl(
        stream, p.kernel, p.num_ranks, p.rank, p.sym_mem, p.signal_value);
  });
}

absl::StatusOr<const XLA_FFI_Command*> NcclCommunicator::RecordMultiGpuBarrier(
    xla::ffi::RecordContext& record_ctx,
    const XLA_FFI_Command* absl_nullable cmd) {
  return WithCrossDeviceBarrier([&](const CrossDeviceBarrierParams& p) {
    return xla::gpu::RecordMultiGpuBarrierWithNccl(
        p.ffi_kernel, record_ctx, p.num_ranks, p.rank, p.sym_mem,
        p.signal_value, cmd);
  });
}

absl::StatusOr<const se::CommandBuffer::Command*>
NcclCommunicator::RecordMultiGpuBarrier(
    se::CommandBuffer* command_buffer,
    const se::CommandBuffer::Command* absl_nullable cmd,
    absl::Span<const se::CommandBuffer::Command* const> dependencies) {
  return WithCrossDeviceBarrier([&](const CrossDeviceBarrierParams& p) {
    return xla::gpu::RecordMultiGpuBarrierWithNccl(
        command_buffer, p.kernel, p.num_ranks, p.rank, p.sym_mem,
        p.signal_value, cmd, dependencies);
  });
}

absl::Status NcclCommunicator::InitializeCrossDeviceBarrier(
    tsl::TiedRef<se::MemoryAllocation> tied_signal_value,
    tsl::TiedRef<se::MemoryAllocation> tied_signal,
    tsl::TiedRef<SymmetricMemory> tied_symmetric_memory) {
  absl::MutexLock lock(barrier_mu_);
  if (!cross_device_barrier_kernel_) {
    ABSL_ASSIGN_OR_RETURN(
        se::gpu::MultiGpuBarrierWithNcclKernel::KernelType kernel,
        xla::gpu::LoadMultiGpuBarrierWithNcclKernel(stream_executor_));
    ABSL_ASSIGN_OR_RETURN(ScopedFfiKernel ffi_kernel,
                     xla::gpu::WrapDeviceKernelForFfi(
                         &*kernel, stream_executor_->device_ordinal()));
    cross_device_barrier_kernel_ = std::move(kernel);
    cross_device_barrier_ffi_kernel_ = std::move(ffi_kernel);
  }
  is_cross_device_barrier_initiated_ = true;
  tied_cross_device_barrier_signal_value_ = std::move(tied_signal_value);
  tied_cross_device_barrier_signal_ = std::move(tied_signal);
  tied_cross_device_barrier_symmetric_memory_ =
      std::move(tied_symmetric_memory);
  return absl::OkStatus();
}

absl::StatusOr<se::DeviceAddressBase> NcclCommunicator::GetCliqueSemaphore(
    RankId peer_rank, int64_t collective_id) const {
  absl::MutexLock lock(semaphore_mu_);
  int device = stream_executor_->device_ordinal();

  auto locked_sym = tied_clique_symmetric_memory_.Lock();
  if (locked_sym == nullptr) {
    return absl::NotFoundError(
        absl::StrFormat("%sSymmetric memory is not initialized for clique of "
                        "rank %d",
                        xla::XlaFormatDevice(device), peer_rank.value()));
  }

  ABSL_ASSIGN_OR_RETURN(se::DeviceAddressBase peer_addr,
                   locked_sym->peer_addr(peer_rank));

  if (collective_id < 0 || collective_id >= kMaxCollectiveIds) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%sCollective ID %d is out of range [0, %d) for rank %d",
        xla::XlaFormatDevice(device), collective_id, kMaxCollectiveIds,
        peer_rank.value()));
  }

  constexpr uint64_t kSemaphoreSliceBytes =
      kMaxCliqueSemaphores * sizeof(uint32_t);
  uint64_t offset_bytes = collective_id * kSemaphoreSliceBytes;
  if (offset_bytes + kSemaphoreSliceBytes > peer_addr.size()) {
    return absl::InternalError(absl::StrFormat(
        "%sSemaphore slice [%d, %d) bytes exceeds peer address size %d bytes",
        xla::XlaFormatDevice(device), offset_bytes,
        offset_bytes + kSemaphoreSliceBytes, peer_addr.size()));
  }

  return se::DeviceAddressBase(
      static_cast<char*>(peer_addr.opaque()) + offset_bytes,
      kSemaphoreSliceBytes);
}

void NcclCommunicator::InitializeCliqueSemaphore(
    tsl::TiedRef<se::MemoryAllocation> tied_semaphore,
    tsl::TiedRef<SymmetricMemory> tied_symmetric_memory) {
  absl::MutexLock lock(semaphore_mu_);
  tied_clique_semaphores_ = std::move(tied_semaphore);
  tied_clique_symmetric_memory_ = std::move(tied_symmetric_memory);
}

bool NcclCommunicator::IsCliqueSemaphoreInitialized() const {
  absl::MutexLock lock(semaphore_mu_);
  return tied_clique_semaphores_.Lock() != nullptr &&
         tied_clique_symmetric_memory_.Lock() != nullptr;
}

std::string NcclCommunicator::ToString() const {
  // comm_ should not be "touched" outside of executor_, but we are printing
  // the pointer itself and not touching the value, so this is safe.
  absl::MutexLock lock(comm_->mutex);
  return absl::StrFormat("NcclCommunicator(ncclComm_t=%p)", comm_->comm);
}

absl::Status NcclCommunicator::PollUntilDone() const {
  if (cancel_->IsCancelled()) {
    return FailedPrecondition("NcclCommunicator aborted");
  }
  absl::MutexLock lock(comm_->mutex);
  return ::xla::gpu::PollUntilDone(comm_->comm, *cancel_);
}

Future<> NcclCommunicator::Execute(
    absl::AnyInvocable<absl::Status() &&> f) const {
  return executor_ ? MakeFutureOn<void>(*executor_, std::move(f))
                   : Future<>(std::move(f)());
}

template <typename T>
Future<T> NcclCommunicator::Execute(
    absl::AnyInvocable<absl::StatusOr<T>() &&> f) const {
  return executor_ ? MakeFutureOn<T>(*executor_, std::move(f))
                   : Future<T>(std::move(f)());
}

//===----------------------------------------------------------------------===//
// NCCL device communicator
//===----------------------------------------------------------------------===//

NcclDeviceCommunicator::NcclDeviceCommunicator(
    std::shared_ptr<NcclCommState> parent_comm,
    se::StreamExecutor* stream_executor,
    // NOLINTNEXTLINE(misc-include-cleaner): ncclDevComm from nccl_device.h.
    std::shared_ptr<tsl::Executor> executor, ncclDevComm dev_comm,
    int32_t granted_cft_caps)
    : parent_comm_(parent_comm),
      stream_executor_(stream_executor),
      executor_(std::move(executor)),
      dev_comm_(dev_comm),
      granted_cft_caps_(granted_cft_caps) {}

NcclDeviceCommunicator::~NcclDeviceCommunicator() {
  DCHECK(stream_executor_) << "StreamExecutor is unavailable";
  XLA_VLOG_DEVICE(3, stream_executor_->device_ordinal())
      << absl::StreamFormat("Destroy NCCL device comm %v", *this);

  auto destroy_fn = [this]() -> absl::Status {
    auto activation = stream_executor_->Activate();
    {
      absl::MutexLock lock(parent_comm_->mutex);
      if (parent_comm_->comm == nullptr ||
          !parent_comm_->pending_windows.empty()) {
        // Skip ncclDevCommDestroy if the communicator is already torn down or
        // has an interrupted async window registration whose NCCL background
        // thread may still be mutating device-runtime state; communicator
        // teardown cleans up remaining device communicators.
        return absl::OkStatus();
      }
      return XLA_NCCL_STATUS(
          ncclDevCommDestroy(parent_comm_->comm, &dev_comm_));
    }
  };

  auto future = executor_
                    ? MakeFutureOn<void>(*executor_, std::move(destroy_fn))
                    : Future<>(std::move(destroy_fn)());
  absl::Status s = future.Await();
  if (!s.ok()) {
    XLA_LOG_DEVICE(ERROR, stream_executor_->device_ordinal())
        << "Failed to destroy device comm: " << s;
  }
}

absl::StatusOr<std::unique_ptr<NcclDeviceCommunicator>>
NcclDeviceCommunicator::CreateFrom(const NcclCommunicator& comm,
                                   const Requirements& requirements) {
  DCHECK(comm.stream_executor()) << "StreamExecutor is unavailable";
  XLA_VLOG_DEVICE(3, comm.stream_executor()->device_ordinal())
      << absl::StreamFormat(
             "Create NCCL device comm from %v: lsa_barrier_count=%d", comm,
             requirements.lsa_barrier_count);

  auto activation = comm.stream_executor()->Activate();

  const bool gin_requested = requirements.gin_connection_full ||
                             requirements.gin_signal_count > 0 ||
                             requirements.rail_gin_barrier_count > 0;
  const bool use_gin = gin_requested && comm.SupportsGin();
  if (gin_requested && !use_gin) {
    return Internal(
        "Device communicator requested GIN resources (%v) on %s but the NCCL "
        "communicator does not support GIN. Callers must gate GIN-using device "
        "kernels on NcclCommunicator::SupportsGin().",
        requirements, comm.ToString());
  }

  ncclDevCommRequirements reqs{};
  memset(&reqs, 0, sizeof(reqs));
  if (use_gin) {
    reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    reqs.barrierCount = requirements.barrier_count;
    reqs.railGinBarrierCount = requirements.rail_gin_barrier_count;
    reqs.ginSignalCount = requirements.gin_signal_count;
    // NOLINTBEGIN(misc-include-cleaner): comes from <nccl_device.h>.
    reqs.ginConnectionType = requirements.gin_connection_full
                                 ? NCCL_GIN_CONNECTION_FULL
                                 : NCCL_GIN_CONNECTION_NONE;
    // NOLINTEND(misc-include-cleaner)
  } else {
    reqs.size = sizeof(reqs);
    reqs.magic = NCCL_API_MAGIC;
    reqs.version = NCCL_VERSION_CODE;
  }
  reqs.lsaBarrierCount = requirements.lsa_barrier_count;
  int32_t granted_cft_caps = 0;
#if NCCL_VERSION_CODE >= 23200
  if (requirements.cft_caps != 0 && !comm.capabilities_.supports_cft) {
    XLA_LOG_DEVICE(WARNING, comm.stream_executor()->device_ordinal())
        << "Not all ranks in the communicator support CFT "
           "(ncclCommProperties_t::cftSupport=false); requested cft_caps="
        << std::hex << std::showbase << requirements.cft_caps << std::dec
        << std::noshowbase << " downgraded to 0.";
  } else {
    reqs.cftCaps = requirements.cft_caps;
    reqs.cftBarrierCount = requirements.cft_barrier_count;
  }
#endif

  std::shared_ptr<NcclCommState> comm_state = comm.comm_state();
  ncclDevComm dev_comm{};
  {
    absl::MutexLock lock(comm_state->mutex);
    ABSL_RETURN_IF_ERROR(
        XLA_NCCL_STATUS(ncclDevCommCreate(comm_state->comm, &reqs, &dev_comm)));
  }
#if NCCL_VERSION_CODE >= 23200
  granted_cft_caps = reqs.cftCaps;
#endif

  return absl::WrapUnique(
      new NcclDeviceCommunicator(comm_state, comm.stream_executor(),
                                 comm.executor(), dev_comm, granted_cft_caps));
}

PlatformCommunicatorHandle NcclDeviceCommunicator::platform_comm() const {
  return {const_cast<ncclDevComm*>(&dev_comm_)};
}

std::string NcclDeviceCommunicator::ToString() const {
  return absl::StrFormat("NcclDeviceCommunicator(ncclDevComm*=%p)", &dev_comm_);
}

se::PackedKernelArg NcclDeviceCommunicator::PackKernelArg() const {
  return se::PackedKernelArg(sizeof(ncclDevComm), [&](absl::Span<char> packed) {
    std::memcpy(packed.data(), &dev_comm_, sizeof(ncclDevComm));
  });
}

}  // namespace xla::gpu
