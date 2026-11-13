/* Copyright 2017 The OpenXLA Authors.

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

#ifndef XLA_PJRT_SE_PJRT_STREAM_EXECUTOR_CLIENT_H_
#define XLA_PJRT_SE_PJRT_STREAM_EXECUTOR_CLIENT_H_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <typeindex>
#include <utility>
#include <vector>

#include "absl/base/casts.h"
#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/cord.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "riegeli/bytes/reader.h"
#include "xla/backends/gpu/runtime/gpu_executable_run_options.h"
#include "xla/client/executable_build_options.h"
#include "xla/client/local_client.h"
#include "xla/executable_run_options.h"
#include "xla/future.h"
#include "xla/hlo/builder/xla_computation.h"
#include "xla/hlo/ir/hlo_input_output_alias_config.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/layout.h"
#include "xla/literal.h"
#include "xla/pjrt/abstract_tracked_device_buffer.h"
#include "xla/pjrt/async_work_runner.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/common_pjrt_client.h"
#include "xla/pjrt/device_event.h"
#include "xla/pjrt/distributed/key_value_store_interface.h"
#include "xla/pjrt/dynamic_shapes.h"
#include "xla/pjrt/host_memory_allocator.h"
#include "xla/pjrt/maybe_owning_mlir_module.h"
#include "xla/pjrt/pjrt_abi_version.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_common.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_device_description.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/raw_buffer.h"
#include "xla/pjrt/raw_pjrt_client.h"
#include "xla/pjrt/scoped_async_tracking_event.h"
#include "xla/pjrt/se/buffer_sequencing_event.h"
#include "xla/pjrt/se/event_pool.h"
#include "xla/pjrt/se/local_device_state.h"
#include "xla/pjrt/se/pjrt_stream_executor_device_description.h"
#include "xla/pjrt/se/tracked_device_buffer.h"
#include "xla/pjrt/staging_buffer.h"
#include "xla/pjrt/transpose.h"
#include "xla/pjrt/utils.h"
#include "xla/runtime/chip_id.h"
#include "xla/runtime/device_id.h"
#include "xla/runtime/process_id.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/computation_placer.h"
#include "xla/service/executable.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/shape.h"
#include "xla/shape_tree.h"
#include "xla/stream_executor/device_address_allocator.h"
#include "xla/stream_executor/stream.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/tsl/framework/allocator.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/casts.h"
#include "tsl/platform/numa.h"

namespace xla {

class StreamExecutorExecutable;

class PjRtStreamExecutorMemorySpace : public PjRtMemorySpace {
 public:
  static constexpr absl::string_view kDefaultKind = "device";
  static const int kDefaultKindId;

  PjRtStreamExecutorMemorySpace(int id, PjRtDevice* device,
                                absl::string_view kind, int kind_id);

  PjRtClient* client() const override { return device_->client(); }

  absl::Span<PjRtDevice* const> devices() const override {
    return absl::Span<PjRtDevice* const>(&device_, device_ != nullptr ? 1 : 0);
  }

  int id() const override { return id_; }

  absl::string_view kind() const override { return kind_; }

  int kind_id() const override { return kind_id_; }

  absl::string_view DebugString() const override { return debug_string_; }

  absl::string_view ToString() const override { return to_string_; }

  PJRT_Memory* ToCApiPtr() override { return capi_delegator_.ToCApiPtr(); }

 private:
  int id_;
  PjRtDevice* device_ = nullptr;
  absl::string_view kind_;
  int kind_id_;
  std::string debug_string_;
  std::string to_string_;
  PjRtMemorySpaceCApiDelegator capi_delegator_;
};

// Carries GPU multi-slice (NVLink domain) and clique topology information.
// Temporarily owned by `PjRtStreamExecutorRawClient` until multi-slice GPU
// callers pass `GpuMultiSliceConfig` via `LoadOptions` / `ExecuteOptions`.
class GpuMultiSliceConfig : public MultiSliceConfig {
 public:
  GpuMultiSliceConfig(
      int32_t num_slices, int32_t slice_id,
      absl::flat_hash_map<int32_t, int32_t> num_devices_per_slice,
      absl::flat_hash_map<GlobalDeviceId, ProcessId> device_to_process)
      : num_slices_(num_slices),
        slice_id_(slice_id),
        num_devices_per_slice_(std::move(num_devices_per_slice)),
        device_to_process_(std::move(device_to_process)) {}

  int32_t NumSlices() const override { return num_slices_; }
  int32_t SliceId() const override { return slice_id_; }
  absl::flat_hash_map<int32_t, int32_t> NumDevicesPerSlice() const override {
    return num_devices_per_slice_;
  }
  std::string Serialize() const override {
    LOG(FATAL) << "GpuMultiSliceConfig::Serialize is not implemented.";
  }

  const absl::flat_hash_map<GlobalDeviceId, ProcessId>& device_to_process()
      const {
    return device_to_process_;
  }

 private:
  int32_t num_slices_;
  int32_t slice_id_;
  absl::flat_hash_map<int32_t, int32_t> num_devices_per_slice_;
  absl::flat_hash_map<GlobalDeviceId, ProcessId> device_to_process_;
};

class PjRtStreamExecutorRawClient : public PjRtRawClient {
 public:
  explicit PjRtStreamExecutorRawClient(
      PjRtPlatformId platform_id,
      std::vector<std::unique_ptr<LocalDeviceState>> local_device_states,
      std::unique_ptr<se::DeviceAddressAllocator> allocator,
      LocalClient* client,
      std::unique_ptr<HostMemoryAllocator> host_memory_allocator,
      bool should_stage_host_to_device_transfers,
      std::unique_ptr<AsyncWorkRunner> async_work_runner,
      se::StreamExecutor* absl_nonnull executor,
      std::unique_ptr<gpu::GpuExecutableRunOptions> gpu_run_options = nullptr,
      bool confidential_computing_enabled = false,
      tsl::RCReference<const GpuMultiSliceConfig> multi_slice_config = {});
  ~PjRtStreamExecutorRawClient() override;

  PjRtPlatformId platform_id() const { return platform_id_; }

  int local_device_count() const { return local_device_states_.size(); }

  // TODO(parkers): GpuMultiSliceConfig* should be passed into the relevant
  // APIs not attached to the RawClient.
  const GpuMultiSliceConfig* multi_slice_config() const {
    return multi_slice_config_.get();
  }

  LocalDeviceState* device_state(LocalDeviceId local_device_id) const {
    auto it = local_device_states_by_id_.find(local_device_id);
    return it != local_device_states_by_id_.end() ? it->second : nullptr;
  }

  absl::StatusOr<LocalDeviceState*> GetLocalDeviceState(
      LocalDeviceId local_device_id) const {
    LocalDeviceState* state = device_state(local_device_id);
    if (state == nullptr) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Device ", local_device_id.value(), " is not a local device."));
    }
    return state;
  }

  bool IsHostMemoryPinned(const void* ptr, uint64_t size) const;

  const gpu::GpuExecutableRunOptions* gpu_run_options() const {
    return gpu_run_options_.get();
  }
  gpu::GpuExecutableRunOptions* mutable_gpu_run_options() {
    return gpu_run_options_.get();
  }

  AsyncWorkRunner* async_work_runner() const {
    return async_work_runner_.get();
  }

  HostMemoryAllocator* GetHostMemoryAllocator() const {
    return host_memory_allocator_.get();
  }

  PjRtAsyncWorkRunnerInterface* c_async_work_runner() const override {
    return c_async_work_runner_.get();
  }

  PjRtHostMemoryAllocatorInterface* c_host_memory_allocator() const override {
    return c_host_memory_allocator_.get();
  }

  int GetNumaNode(LocalDeviceId local_device_id) const override {
    if (LocalDeviceState* state = device_state(local_device_id)) {
      return state->executor()->numa_node();
    }
    return tsl::port::kNUMANoAffinity;
  }

  bool should_stage_host_to_device_transfers() const {
    return should_stage_host_to_device_transfers_;
  }

  bool confidential_computing_enabled() const {
    return confidential_computing_enabled_;
  }

  bool has_custom_host_memory_allocator() const {
    return has_custom_host_memory_allocator_;
  }

  void RecordMemoryStats() override;

  se::StreamExecutor* executor() const { return executor_; }

  se::DeviceAddressAllocator* allocator() const { return allocator_; }
  LocalClient* client() const { return client_; }

  bool IsDmaMapped(const void* data, int64_t transfer_size) const override {
    return executor_ != nullptr &&
           executor_->IsHostMemoryPinned(data, transfer_size);
  }

  bool ShouldStageHostToDeviceTransfers(const void* data, int64_t size) const {
    if (confidential_computing_enabled_) {
      return false;
    }
    // Allocating multi-gigabyte pinned buffers can be very slow. In that case,
    // using a staging buffer is probably worse than not using one.
    // TODO(phawkins): add chunking for transfers.
    return should_stage_host_to_device_transfers_ &&
           size < (int64_t{1} << 30) && !IsDmaMapped(data, size);
  }

  tsl::AsyncValueRef<PjRtExecutable> ToAsyncExecutable(
      PjRtExecutableRef executable) const override;

  std::pair<tsl::AsyncValueRef<PjRtExecutable>,
            PjRtFulfillAsyncExecutableCallback>
  CreateLinkedExecutablePromise() const override;

  void ThenRecordEvent(BufferSequencingEventRef event,
                       LocalDeviceState* local_device,
                       EventPool::Handle device_event, se::Stream* stream);

  absl::Status AllocateAndRecordEvent(
      BufferSequencingEventRef event, LocalDeviceState* local_device,
      se::Stream* stream, absl::string_view tag = "",
      absl::AnyInvocable<void() &&> cleanup = {});

  void SetEventAsError(BufferSequencingEventRef event, absl::Status s);

  absl::Status WaitForAllocation(se::Stream* stream,
                                 const PjRtRawBufferInterface& raw_buffer);

  // Records the compute stream event for `raw_buffer`'s allocation now if its
  // memory is already available. The event is otherwise recorded lazily at the
  // tail of the compute stream when `WaitForAllocation` runs, so callers that
  // defer `WaitForAllocation` must call this before deferring to avoid a false
  // dependency on executions enqueued in the meantime. Errors are ignored here
  // and reported by `WaitForAllocation` instead.
  void MaterializeAllocationEvent(const PjRtRawBufferInterface& raw_buffer);

  static bool IsOnCpu(const PJRT_Memory* memory_space);

  absl::StatusOr<PjRtRawBufferRef> AllocateRawBuffer(
      PJRT_Memory* memory_space, size_t on_device_bytes_count,
      bool retry_on_oom, PjRtDeviceEventRef allocate_after) override;

  absl::StatusOr<PjRtRawBufferRef> AllocateRawBufferForExecute(
      PJRT_Memory* memory_space, size_t on_device_bytes_count,
      bool retry_on_oom) override;

  absl::StatusOr<
      std::pair<PjRtRawBufferRef, PjRtFulfillAliasRawBufferCallbackRef>>
  CreateRawBufferChannel(PJRT_Memory* memory_space,
                         size_t on_device_bytes_count) override;

  absl::StatusOr<std::pair<PjRtDeviceEventPromiseRef, PjRtDeviceEventRef>>
  CreateLinkedEventPromise(LocalDeviceId local_device_id, int memory_kind_id,
                           absl::string_view debug_info) override;

  void ScheduleRemoteSend(LocalDeviceId local_device_id, int memory_kind_id,
                          PjRtRawBufferRef raw_buffer,
                          PjRtDeviceEventRefVector definition_events,
                          PjRtDeviceEventPromiseRef usage_event_promise,
                          Future<std::string> serialized_descriptor,
                          PjRtBuffer::RemoteSendCallback on_done) override;

  absl::Status WaitOnStream(LocalDeviceId local_device_id,
                            PjRtDeviceEventRef event,
                            std::intptr_t stream) override;

  absl::StatusOr<std::intptr_t> GetStreamForExternalReadyEvents(
      LocalDeviceId local_device_id) const override;

  absl::StatusOr<tsl::AllocatorStats> GetAllocatorStats(
      LocalDeviceId local_device_id) const override;

  absl::Status ClearMemoryStats(LocalDeviceId local_device_id) override;

  virtual absl::StatusOr<PjRtDeviceEventRefVector> CrossHostReceiveBuffersInto(
      absl::Span<const PjRtRawBufferRef> buffers,
      PjRtCrossHostRecvNotifier notifier,
      PjRtDeviceEventSpan transfer_dependency_avs);

  virtual absl::StatusOr<PjRtDeviceEventRefVector> CrossHostTransferBuffers(
      PjRtDeviceEventRefVector transfer_dependencies,
      std::vector<CommonPjRtClient::CrossHostTransferSpec> transfer_specs);

  // Starts one external DMA access for `device_buffer` on `local_device`.
  // Backends that expose device memory as a Linux dma-buf override this.
  virtual tsl::AsyncValueRef<PjRtRawBufferInterface::ExternalDmaAccess>
  AcquireExternalDmaAccess(
      LocalDeviceState* local_device, const PJRT_Memory* memory_space,
      tsl::AsyncValueRef<RawSEDeviceMemory> device_buffer) {
    return tsl::MakeErrorAsyncValueRef(absl::UnimplementedError(
        "External DMA is not supported by this PjRtStreamExecutorRawClient."));
  }

  absl::StatusOr<PjRtDeviceEventRef> CreateDeviceEvent(
      LocalDeviceId local_device_id, int memory_kind_id,
      Future<> dependency) override;

  PjRtDeviceEventRef CreateErrorDeviceEvent(absl::Status error);

  absl::Status DmaMap(void* data, size_t buffer_size) override;

  absl::Status DmaUnmap(void* data) override;

  void LaunchOnDevice(LocalDeviceId device_id,
                      PjRtOnceCallbackRef execute_fn) const override;

  absl::StatusOr<PjRtRawBufferRef> ImportForeignMemory(
      PJRT_Memory* memory_space, void* device_ptr, size_t size,
      PjRtOnceCallbackRef on_delete_callback, bool is_mutable) override;

  absl::StatusOr<PjRtDeviceEventRef> CreateDeviceEventForStream(
      LocalDeviceId local_device_id, std::intptr_t stream) override;

  absl::Status TransferToInfeed(LocalDeviceId local_device_id,
                                const LiteralSlice& literal) override;

  absl::Status TransferFromOutfeed(LocalDeviceId local_device_id,
                                   MutableBorrowingLiteral literal) override;

  virtual void UpdateCompileOptionsTopology(
      const PjRtTopologyDescription& topology, CompileOptions* options) const {}

  absl::StatusOr<std::shared_ptr<DeviceAssignment>> UpdateCompileOptions(
      int process_index, const PjRtTopologyDescription& topology,
      CompileOptions* options, bool lookup_addressable_devices);

  absl::StatusOr<PjRtExecutableRef> CompileInternal(
      const XlaComputation& computation,
      const std::vector<const Shape*>& argument_layout_pointers,
      LayoutCanonicalizationCallback layout_canonicalization_callback,
      int process_index,
      std::optional<std::shared_ptr<KeyValueStoreInterface>> key_value_store,
      const PjRtTopologyDescription* topology,
      const PjRtTopologyDescription& target_topology, CompileOptions options);

  void Stop() {
    async_work_runner_.reset();
    c_async_work_runner_.reset();
  }

  // Compiles `computation` for `target_topology` using this client's compiler
  // backend.
  // - `topology`: The topology of the client performing the compilation (may be
  //   nullptr).
  // - `target_topology`: The topology the compiled executable is promised to
  //   run on (which may have a different number of hosts or devices than
  //   `topology`).
  // - Target topology properties (`num_nodes`, `slice_size`, default memory
  //   space) come from `target_topology`.
  // - Local device ordinals are only looked up when
  //   `topology == &target_topology`.
  absl::StatusOr<PjRtExecutableRef> CrossCompile(
      const XlaComputation& computation, CompileOptions options,
      int process_index,
      std::optional<std::shared_ptr<KeyValueStoreInterface>> key_value_store,
      const PjRtTopologyDescription* topology,
      const PjRtTopologyDescription& target_topology);

  // Same as above, but compiles `mlir_module`.
  absl::StatusOr<PjRtExecutableRef> CrossCompile(
      MaybeOwningMlirModule mlir_module, CompileOptions options,
      int process_index,
      std::optional<std::shared_ptr<KeyValueStoreInterface>> key_value_store,
      const PjRtTopologyDescription* topology,
      const PjRtTopologyDescription& target_topology);

  virtual void RecordMemoryStats(LocalDeviceState* local_device_state) {}

  absl::StatusOr<PjRtExecutableLoadStateRef> MakeLoadState(
      const LoadOptions& load_options) override;

 private:
  PjRtPlatformId platform_id_;
  se::DeviceAddressAllocator* allocator_ = nullptr;
  std::unique_ptr<se::DeviceAddressAllocator> owned_allocator_;
  LocalClient* client_ = nullptr;

  // Allocator to be used for staging memory transfers to devices.
  std::unique_ptr<HostMemoryAllocator> host_memory_allocator_;
  PjRtHostMemoryAllocatorRef c_host_memory_allocator_;
  bool has_custom_host_memory_allocator_ = false;

  // Should we always prefer to stage host-to-device transfers via memory
  // allocated on host_memory_allocator_? True only on GPU, where we prefer to
  // transfer via pinned memory.
  bool should_stage_host_to_device_transfers_;
  bool confidential_computing_enabled_ = false;

  se::StreamExecutor* absl_nonnull executor_;
  std::unique_ptr<gpu::GpuExecutableRunOptions> gpu_run_options_;
  tsl::thread::ThreadPool compile_thread_pool_;

  std::vector<std::unique_ptr<LocalDeviceState>> local_device_states_;
  absl::flat_hash_map<LocalDeviceId, LocalDeviceState*>
      local_device_states_by_id_;
  tsl::RCReference<const GpuMultiSliceConfig> multi_slice_config_;
  PjRtAsyncWorkRunnerRef c_async_work_runner_;
  std::unique_ptr<AsyncWorkRunner> async_work_runner_;
};

class PjRtStreamExecutorExecutableLoadState : public PjRtExecutableLoadState {
 public:
  explicit PjRtStreamExecutorExecutableLoadState(
      PjRtStreamExecutorRawClient* raw_client)
      : raw_client_(raw_client) {}

  ~PjRtStreamExecutorExecutableLoadState() override = default;

  void Delete() override { is_deleted_.store(true); }
  bool IsDeleted() const override { return is_deleted_.load(); }

  absl::Status Preload(PjRtExecutableInterface* executable) override;

  absl::StatusOr<std::unique_ptr<PjRtRawLoadedExecutable>> LoadRawExecutable(
      tsl::AsyncValueRef<PjRtExecutable> executable,
      const ExecuteOptions& options, size_t host_callback_idx,
      xla::RunId run_id, DeviceAndAssignment device_and_assign,
      int attempt) override;

  PjRtStreamExecutorRawClient* raw_client() const { return raw_client_; }

 private:
  PjRtStreamExecutorRawClient* raw_client_;
  std::atomic<bool> is_deleted_{false};
};

struct PjRtStreamExecutorExecutionOutput {
  // Buffers to be released after the execution is complete.
  std::vector<tsl::AsyncValueRef<RawSEDeviceMemory>> to_be_released;
  // For PjRtStreamExecutorClient implementations that
  // use ScopedDeviceAddress for donated inputs.
  std::vector<se::ScopedDeviceAddress<uint8_t>> se_to_be_released;
};

using RunAsyncHandlerFn = absl::StatusOr<PjRtStreamExecutorExecutionOutput> (*)(
    LocalExecutable& exec, PjRtStreamExecutorRawClient* raw_client,
    LocalDeviceState* local_device_state,
    absl::Span<const PjRtRawBufferRef> flat_arguments,
    absl::Span<const PjRtRawBufferRef> results,
    absl::Span<PjRtDeviceEventPromiseRef> result_definition_event_promises,
    ExecutableRunOptions run_options, bool parameter_is_tupled_arguments);

void RegisterRunAsyncHandler(std::type_index executable_type,
                             RunAsyncHandlerFn handler);

// Converts a 2D set of Device objects indexed by [replica][partition] into an
// xla::DeviceAssignment.
absl::StatusOr<DeviceAssignment> DevicesToDeviceAssignment(
    absl::Span<const std::vector<PjRtDevice*>> devices);

class PjRtStreamExecutorRawLoadedExecutable : public PjRtRawLoadedExecutable {
 public:
  PjRtStreamExecutorRawLoadedExecutable(
      int replica, int partition, size_t host_callback_idx, RunId run_id,
      LocalDeviceId local_device_id,
      std::shared_ptr<const DeviceAssignment> device_assignment,
      std::shared_ptr<LocalExecutable> executable,
      tsl::AsyncValueRef<StreamExecutorExecutable> se_executable,
      PjRtStreamExecutorRawClient* raw_client)
      : replica_(replica),
        partition_(partition),
        host_callback_idx_(host_callback_idx),
        run_id_(run_id),
        local_device_id_(local_device_id),
        device_assignment_(std::move(device_assignment)),
        executable_(std::move(executable)),
        se_executable_(std::move(se_executable)),
        raw_client_(raw_client) {}
  PjRtRawLoadedExecutable::RawExecuteResult Execute(
      const ExecuteOptions& options, absl::Span<const PjRtRawBufferRef> inputs,
      absl::Span<const PjRtRawBufferRef> results,
      PjRtDeviceEventRefVector extra_deps,
      PjRtDeviceEventRefVector control_deps, bool is_predetermined_error,
      bool fill_future) &&
      override;

 private:
  int replica_;
  int partition_;
  // Index of this device in the send and recv callbacks of ExecuteOptions.
  size_t host_callback_idx_;
  RunId run_id_;
  LocalDeviceId local_device_id_;
  std::shared_ptr<const DeviceAssignment> device_assignment_;
  std::shared_ptr<LocalExecutable> executable_;
  tsl::AsyncValueRef<StreamExecutorExecutable> se_executable_;
  PjRtStreamExecutorRawClient* raw_client_;
};

}  // namespace xla

#endif  // XLA_PJRT_SE_PJRT_STREAM_EXECUTOR_CLIENT_H_
