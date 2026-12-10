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

#ifndef XLA_BACKENDS_GPU_COLLECTIVES_NCCL_COMMUNICATOR_H_
#define XLA_BACKENDS_GPU_COLLECTIVES_NCCL_COMMUNICATOR_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>

#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/any_invocable.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/collectives/cancellation_token.h"
#include "xla/backends/gpu/collectives/gpu_communicator.h"
#include "xla/backends/gpu/collectives/gxl_communicator.h"
#include "xla/backends/gpu/collectives/nccl_types.h"
#include "xla/backends/gpu/runtime/ffi_kernel_registry.h"
#include "xla/core/collectives/communicator.h"
#include "xla/core/collectives/rank_id.h"
#include "xla/core/collectives/reduction_kind.h"
#include "xla/core/collectives/registered_memory.h"
#include "xla/core/collectives/symmetric_memory.h"
#include "xla/debug_options_flags.h"
#include "xla/ffi/api/kernel_c_api.h"
#include "xla/ffi/api/record_c_api.h"
#include "xla/future.h"
#include "xla/stream_executor/command_buffer.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/gpu/multi_gpu_barrier_kernel.h"
#include "xla/stream_executor/kernel_args.h"
#include "xla/stream_executor/memory_allocation.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/concurrency/executor.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/util/tied_ref.h"
#include "xla/xla_data.pb.h"

// Include NCCL after XLA headers.
#include "third_party/nccl/nccl.h"
#include "third_party/nccl/nccl_device.h"  // IWYU pragma: keep

namespace xla::ffi {
struct RecordContext;
}  // namespace xla::ffi

namespace xla::gpu {

using NcclSignalDesc = GpuSignalDesc;

struct NcclCapabilities {
  bool supports_device_comm;
  bool supports_one_sided_comm;
  bool supports_gin;
  bool supports_cft;
  std::optional<int> lsa_size;

  // Reason one-sided comm is not supported, cached at construction. Empty
  // if one-sided comm is supported.
  std::string one_sided_comm_unsupported_reason;

  absl::Status GetOneSidedCommUnsupportedError(absl::string_view op) const;
};

// XLA collectives communicator wrapping an NCCL communicator.
class NcclCommunicator : public GpuCommunicator {
  friend class NcclDeviceCommunicator;

 public:
  // Creates a NCCL communicator.
  //
  // make_comm should construct and return a new ncclComm_t. For example, it
  // could call ncclCommInitRank. make_comm should not return a ncclComm_t that
  // was created by a different thread.
  //
  // If is_async is true, all collective methods (e.g., AllReduce) are performed
  // asynchronously on a separate thread. Otherwise, they are performed
  // synchronously on the calling thread.
  static absl::StatusOr<std::unique_ptr<NcclCommunicator>> Create(
      se::StreamExecutor* stream_executor,
      absl::AnyInvocable<absl::StatusOr<ncclComm_t>()> make_comm,
      std::shared_ptr<CancellationToken> cancel, bool is_async = false,
      tsl::Env& env = *tsl::Env::Default());

  ~NcclCommunicator() override;

  // NcclCommunicator is not copyable or movable.
  NcclCommunicator(const NcclCommunicator&) = delete;
  NcclCommunicator(NcclCommunicator&&) = delete;
  NcclCommunicator& operator=(const NcclCommunicator&) = delete;
  NcclCommunicator& operator=(NcclCommunicator&&) = delete;

  // Creates a child communicator. All ranks in the parent communicator must
  // call concurrently and outside an NCCL group. Create() must still wait
  // for the child's readiness before use.
  //
  // A blocking split publishes the child handle before returning. For a
  // nonblocking split, this method waits for the parent to publish the child
  // handle.
  //
  // The parent mutex is held for the whole split. The wait for a nonblocking
  // split has no timeout, and only Abort() can interrupt it.
  absl::StatusOr<ncclComm_t> Split(int color, int key,
                                   ncclConfig_t config) const;

  absl::Status Abort() final;
  absl::Status HealthCheck() const final;
  absl::StatusOr<size_t> NumRanks() const final;
  absl::StatusOr<size_t> CurrentRank() final;

  PlatformCommunicatorHandle platform_comm() const final {
    absl::MutexLock lock(comm_->mutex);
    return PlatformCommunicatorHandle{comm_->comm};
  }

  bool SupportsDeviceComm() const final;
  bool SupportsGin() const final;
  bool SupportsLaunchCompletion() const final;
  bool AllToAllSupportsLaunchCompletion(
      absl::Span<const se::DeviceAddressBase> send_buffers,
      absl::Span<const se::DeviceAddressBase> recv_buffers) const final;
  std::optional<int> LsaSize() const final;

  GxlCommunicator* gxl_communicator() const final {
    return gxl_communicator_.get();
  }

  void set_gxl_communicator(
      std::unique_ptr<GxlCommunicator> gxl_communicator) final {
    gxl_communicator_ = std::move(gxl_communicator);
  }

  absl::StatusOr<std::unique_ptr<GpuDeviceCommunicator>> CreateDeviceComm(
      const GpuDeviceCommunicator::Requirements& requirements) final;

  absl::StatusOr<std::unique_ptr<RegisteredMemory>> CreateRegisteredMemory(
      se::DeviceAddressBase addr) final;

  absl::StatusOr<std::unique_ptr<SymmetricMemory>> CreateSymmetricMemory(
      se::DeviceAddressBase addr, bool symmetric_window) final;

  absl::StatusOr<std::shared_ptr<SymmetricMemory>> AcquireSymmetricMemory(
      se::DeviceAddressBase addr, bool symmetric_window) final;

  void ReleaseSymmetricMemory(se::DeviceAddressBase addr) final;

  Future<> GroupExecute(absl::AnyInvocable<absl::Status() &&> group) final;

  Future<> AllReduce(se::DeviceAddressBase send_buffer,
                     se::DeviceAddressBase recv_buffer, PrimitiveType dtype,
                     size_t count, ReductionKind reduction_kind,
                     const Executor& executor) final;

  Future<> Broadcast(se::DeviceAddressBase send_buffer,
                     se::DeviceAddressBase recv_buffer, PrimitiveType dtype,
                     size_t count, RankId root, const Executor& executor) final;

  Future<> ReduceScatter(se::DeviceAddressBase send_buffer,
                         se::DeviceAddressBase recv_buffer, PrimitiveType dtype,
                         size_t count, ReductionKind reduction_kind,
                         const Executor& executor) final;

  Future<> AllGather(se::DeviceAddressBase send_buffer,
                     se::DeviceAddressBase recv_buffer, PrimitiveType dtype,
                     size_t count, const Executor& executor) final;

  Future<> AllToAll(absl::InlinedVector<se::DeviceAddressBase, 4> send_buffers,
                    absl::InlinedVector<se::DeviceAddressBase, 4> recv_buffers,
                    PrimitiveType dtype, size_t count,
                    const Executor& executor) final;

  Future<> CollectivePermute(se::DeviceAddressBase send_buffer,
                             se::DeviceAddressBase recv_buffer,
                             PrimitiveType dtype, size_t count,
                             std::optional<RankId> source_rank,
                             absl::Span<const RankId> target_ranks,
                             const Executor& executor) final;

  Future<> Send(se::DeviceAddressBase send_buffer, PrimitiveType dtype,
                size_t count, RankId peer, const Executor& executor) final;

  Future<> Recv(se::DeviceAddressBase recv_buffer, PrimitiveType dtype,
                size_t count, RankId peer, const Executor& executor) final;

  Future<> Put(se::DeviceAddressBase send_buffer, SymmetricMemory* recv_buffer,
               size_t offset, size_t count, RankId peer,
               const Executor& executor) final;

  Future<> Signal(RankId peer, const SignalDesc& signal_desc,
                  const Executor& executor) final;

  Future<> WaitSignal(RankId peer, int op_cnt, const SignalDesc& signal_desc,
                      const Executor& executor) final;

  Future<> WaitSignals(absl::Span<const PeerWaitDesc> peer_wait_descs,
                       const Executor& executor) final;

  std::string ToString() const final;

  std::shared_ptr<NcclCommState> comm_state() const { return comm_; }

  se::StreamExecutor* stream_executor() const final { return stream_executor_; }

  bool IsBlocking() const { return executor_ == nullptr; }

  std::shared_ptr<tsl::Executor> executor() const { return executor_; }

  // Polls the communicator until any pending non-blocking operations are done
  // or aborted.
  absl::Status PollUntilDone() const;

 private:
  NcclCommunicator(se::StreamExecutor* stream_executor,
                   std::shared_ptr<NcclCommState> comm,
                   std::unique_ptr<tsl::Executor> executor,
                   std::shared_ptr<CancellationToken> cancel);

  void ClearCachedSymmetricMemories();

  absl::Status GroupLaunch(absl::FunctionRef<absl::Status()> group);

  absl::Status LaunchAllReduce(se::DeviceAddressBase send_buffer,
                               se::DeviceAddressBase recv_buffer,
                               PrimitiveType dtype, size_t count,
                               ReductionKind reduction_kind,
                               const Executor& executor, bool is_rma) final;

  absl::Status LaunchBroadcast(se::DeviceAddressBase send_buffer,
                               se::DeviceAddressBase recv_buffer,
                               PrimitiveType dtype, size_t count, RankId root,
                               const Executor& executor, bool is_rma) final;

  absl::Status LaunchReduce(se::DeviceAddressBase send_buffer,
                            se::DeviceAddressBase recv_buffer,
                            PrimitiveType dtype, size_t count,
                            ReductionKind reduction_kind, RankId root,
                            const Executor& executor, bool is_rma) final;

  absl::Status LaunchReduceScatter(se::DeviceAddressBase send_buffer,
                                   se::DeviceAddressBase recv_buffer,
                                   PrimitiveType dtype, size_t count,
                                   ReductionKind reduction_kind,
                                   const Executor& executor, bool is_rma) final;

  absl::Status LaunchAllGather(se::DeviceAddressBase send_buffer,
                               se::DeviceAddressBase recv_buffer,
                               PrimitiveType dtype, size_t count,
                               const Executor& executor, bool is_rma) final;

  absl::Status LaunchAllToAll(
      absl::InlinedVector<se::DeviceAddressBase, 4> send_buffers,
      absl::InlinedVector<se::DeviceAddressBase, 4> recv_buffers,
      PrimitiveType dtype, size_t count, const Executor& executor,
      bool is_rma) final;

  absl::Status LaunchCollectivePermute(se::DeviceAddressBase send_buffer,
                                       se::DeviceAddressBase recv_buffer,
                                       PrimitiveType dtype, size_t count,
                                       std::optional<RankId> source_rank,
                                       absl::Span<const RankId> target_ranks,
                                       const Executor& executor) final;

  absl::Status LaunchSend(se::DeviceAddressBase send_buffer,
                          PrimitiveType dtype, size_t count, RankId peer,
                          const Executor& executor) final;

  absl::Status LaunchRecv(se::DeviceAddressBase recv_buffer,
                          PrimitiveType dtype, size_t count, RankId peer,
                          const Executor& executor) final;

  absl::Status LaunchPut(se::DeviceAddressBase send_buffer,
                         SymmetricMemory* recv_buffer, size_t offset,
                         size_t count, RankId peer,
                         const Executor& executor) final;

  absl::Status LaunchSignal(RankId peer, const SignalDesc& signal_desc,
                            const Executor& executor) final;

  absl::Status LaunchWaitSignal(RankId peer, int op_cnt,
                                const SignalDesc& signal_desc,
                                const Executor& executor) final;

  absl::Status LaunchWaitSignals(absl::Span<const PeerWaitDesc> peer_wait_descs,
                                 const Executor& executor) final;

  absl::Status LaunchMultiGpuBarrier(const Executor& executor) final;

  absl::StatusOr<const XLA_FFI_Command*> RecordMultiGpuBarrier(
      xla::ffi::RecordContext& record_ctx,
      const XLA_FFI_Command* absl_nullable cmd) final;

  absl::StatusOr<const se::CommandBuffer::Command*> RecordMultiGpuBarrier(
      se::CommandBuffer* command_buffer,
      const se::CommandBuffer::Command* absl_nullable cmd,
      absl::Span<const se::CommandBuffer::Command* const> dependencies) final;

  absl::Status InitializeCrossDeviceBarrier(
      tsl::TiedRef<se::MemoryAllocation> tied_signal_value,
      tsl::TiedRef<se::MemoryAllocation> tied_signal,
      tsl::TiedRef<SymmetricMemory> tied_symmetric_memory) final;

  bool IsCrossDeviceBarrierInitiated() const final {
    absl::MutexLock lock(barrier_mu_);
    return is_cross_device_barrier_initiated_;
  }

  absl::StatusOr<stream_executor::DeviceAddressBase> GetCliqueSemaphore(
      RankId peer_rank, int64_t collective_id) const final;

  void InitializeCliqueSemaphore(
      tsl::TiedRef<se::MemoryAllocation> tied_semaphore,
      tsl::TiedRef<SymmetricMemory> tied_symmetric_memory) final;

  bool IsCliqueSemaphoreInitialized() const final;

  struct CrossDeviceBarrierParams {
    se::gpu::MultiGpuBarrierWithNcclKernel::KernelType& kernel;
    const XLA_FFI_Kernel* ffi_kernel;
    size_t num_ranks;
    RankId rank;
    SymmetricMemory* sym_mem;
    se::DeviceAddressBase signal_value;
  };

  template <typename Fn>
  std::invoke_result_t<Fn, const CrossDeviceBarrierParams&>
  WithCrossDeviceBarrier(Fn&& fn);

  // Executes f on executor_, or calls f directly if executor_ is null.
  Future<> Execute(absl::AnyInvocable<absl::Status() &&> f) const;

  // Executes f on executor_, or calls f directly if executor_ is null.
  template <typename T>
  Future<T> Execute(absl::AnyInvocable<absl::StatusOr<T>() &&> f) const;

  absl::Status ExecuteAwait(absl::AnyInvocable<absl::Status() &&> f) const {
    return Execute(std::move(f)).Await();
  }

  template <typename T>
  absl::StatusOr<T> ExecuteAwait(
      absl::AnyInvocable<absl::StatusOr<T>() &&> f) const {
    return Execute<T>(std::move(f)).Await();
  }

  // The stream executor (underlying GPU device) on which this communicator is
  // instantiated. We need to know the stream executor to be able to active
  // context for all operations that create or destroy device comms.
  se::StreamExecutor* stream_executor_;

  // Underlying NCCL communicator.
  std::shared_ptr<NcclCommState> comm_;

  // If not null, used to execute methods.
  //
  // NCCL communicators (instances of ncclComm_t) are not thread safe. Thus,
  // multiple threads cannot concurrently access the same ncclComm_t. This is
  // not surprising. What is very surprising is that multiple threads cannot
  // serially access the same ncclComm_t. In fact, a ncclComm_t must be created
  // by, live on, and be destroyed by a single thread. A ncclComm_t cannot be
  // accessed by any thread except the one that created it. To accomplish this,
  // we perform all comm_ operations on executor_, if it is not null.
  //
  // Concretely, the lack of thread safety comes from the fact that the NCCL
  // code uses thread-local variables that do not work properly when a
  // ncclComm_t is accessed from multiple threads. Empirically, the lack of
  // thread safety only manifests as buggy behavior when using non-blocking
  // communicators.
  std::shared_ptr<tsl::Executor> executor_;

  // Should all pending collectives cancel?
  std::shared_ptr<CancellationToken> cancel_;

  // Has comm_ been aborted?
  bool aborted_ = false;

  NcclCapabilities capabilities_;

  std::unique_ptr<GxlCommunicator> gxl_communicator_;

  mutable absl::Mutex barrier_mu_;
  bool is_cross_device_barrier_initiated_ ABSL_GUARDED_BY(barrier_mu_) = false;
  se::gpu::MultiGpuBarrierWithNcclKernel::KernelType
      cross_device_barrier_kernel_ ABSL_GUARDED_BY(barrier_mu_);
  // Safe with CommandBufferThunk: cached command buffers are tied to the
  // GpuClique and cleared before ~NcclCommunicator frees the barrier kernel.
  ScopedFfiKernel cross_device_barrier_ffi_kernel_ ABSL_GUARDED_BY(barrier_mu_);
  tsl::TiedRef<se::MemoryAllocation> tied_cross_device_barrier_signal_value_
      ABSL_GUARDED_BY(barrier_mu_);
  tsl::TiedRef<se::MemoryAllocation> tied_cross_device_barrier_signal_
      ABSL_GUARDED_BY(barrier_mu_);
  tsl::TiedRef<SymmetricMemory> tied_cross_device_barrier_symmetric_memory_
      ABSL_GUARDED_BY(barrier_mu_);

  mutable absl::Mutex semaphore_mu_;
  tsl::TiedRef<se::MemoryAllocation> tied_clique_semaphores_
      ABSL_GUARDED_BY(semaphore_mu_);
  tsl::TiedRef<SymmetricMemory> tied_clique_symmetric_memory_
      ABSL_GUARDED_BY(semaphore_mu_);

  struct CachedSymmetricMemory {
    std::shared_ptr<SymmetricMemory> memory;
    bool symmetric_window;
  };

  absl::Mutex cached_symmetric_memories_mu_;

  // Symmetric memory registrations returned by `AcquireSymmetricMemory`, keyed
  // by the registered base address.
  absl::flat_hash_map<void*, CachedSymmetricMemory> cached_symmetric_memories_
      ABSL_GUARDED_BY(cached_symmetric_memories_mu_);
};

//===----------------------------------------------------------------------===//
// NCCL device communicator
//===----------------------------------------------------------------------===//

// A device-side NCCL communicator.
class NcclDeviceCommunicator : public GpuDeviceCommunicator {
 public:
  ~NcclDeviceCommunicator() override;

  NcclDeviceCommunicator(NcclDeviceCommunicator&&) = delete;
  NcclDeviceCommunicator& operator=(NcclDeviceCommunicator&&) = delete;

  // Creates a new instance of a NCCL device communicator from the given host
  // communicator object.
  static absl::StatusOr<std::unique_ptr<NcclDeviceCommunicator>> CreateFrom(
      const NcclCommunicator& comm, const Requirements& requirements);

  PlatformCommunicatorHandle platform_comm() const final;

  // Returns the size of the load/store accessible communication.
  int64_t lsa_size() const final { return dev_comm_.lsaSize; };

  int32_t granted_cft_caps() const final { return granted_cft_caps_; }

  std::string ToString() const final;

  se::PackedKernelArg PackKernelArg() const final;

 private:
  NcclDeviceCommunicator(std::shared_ptr<NcclCommState> parent_comm,
                         se::StreamExecutor* stream_executor,
                         std::shared_ptr<tsl::Executor> executor,
                         ncclDevComm dev_comm, int32_t granted_cft_caps);

  std::shared_ptr<NcclCommState> parent_comm_;
  se::StreamExecutor* stream_executor_;
  std::shared_ptr<tsl::Executor> executor_;
  ncclDevComm dev_comm_;
  int32_t granted_cft_caps_ = 0;
};

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_COLLECTIVES_NCCL_COMMUNICATOR_H_
