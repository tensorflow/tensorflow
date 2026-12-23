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

#ifndef XLA_PJRT_COMMON_PJRT_CLIENT_H_
#define XLA_PJRT_COMMON_PJRT_CLIENT_H_

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/any_invocable.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/cord.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "riegeli/base/any.h"
#include "riegeli/bytes/reader.h"
#include "xla/executable_run_options.h"
#include "xla/future.h"
#include "xla/layout.h"
#include "xla/literal.h"
#include "xla/pjrt/abstract_tracked_device_buffer.h"
#include "xla/pjrt/async_work_runner.h"
#include "xla/pjrt/device_event.h"
#include "xla/pjrt/distributed/coordination/coordination_service.pb.h"
#include "xla/pjrt/dynamic_shapes.h"
#include "xla/pjrt/infer_dispatch_info.h"
#include "xla/pjrt/linearize_throttler.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_device_description.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/raw_buffer.h"
#include "xla/pjrt/raw_pjrt_client.h"
#include "xla/pjrt/strided_gather.h"
#include "xla/pjrt/tiled_linearizer.h"
#include "xla/pjrt/transpose.h"
#include "xla/runtime/device_id.h"
#include "xla/shape.h"
#include "xla/tsl/concurrency/async_value.h"
#include "xla/tsl/concurrency/async_value_ref.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {

// Source and destination task incarnations, in that order. An empty snapshot
// returns nullopt. A non-empty snapshot that is missing a participating task
// returns FailedPrecondition.
absl::StatusOr<std::optional<std::array<IncarnationId, 2>>>
TransferIncarnations(
    int src_process_index, int dst_process_index,
    const absl::flat_hash_map<TaskId, IncarnationId>& incarnations);

struct CommonPjRtClientArgs {
  PjRtPlatformId platform_id;
  std::string platform_name;
  std::string platform_version;
  int process_index;
  std::shared_ptr<const xla::PjRtTopologyDescription> topology;
  PjRtRawClientRef absl_nonnull raw_client;
  std::shared_ptr<KeyValueStoreInterface> kv_store;
  std::optional<PjRtPluginAttributes> plugin_attributes = std::nullopt;
  std::optional<LinearizeThrottler::Options> throttler_options = std::nullopt;
  std::optional<TiledLinearizer::ParallelismOptions> tiled_linearizer_options =
      std::nullopt;
};

// A common base class for Pjrt clients based on raw buffers.
class CommonPjRtClient : public PjRtClient {
 public:
  explicit CommonPjRtClient(CommonPjRtClientArgs args);

  ~CommonPjRtClient() override;

  // TODO(parkers): Devices should be constructed inside the constructor
  // once the device types are unified.
  void AttachDevices(
      std::vector<std::unique_ptr<PjRtDevice>> devices,
      std::vector<std::unique_ptr<PjRtMemorySpace>> memory_spaces);

  int process_index() const override { return process_index_; }

  int device_count() const override { return devices_.size(); }
  int addressable_device_count() const override {
    return addressable_devices_.size();
  }
  absl::Span<PjRtDevice* const> devices() const override { return devices_; }
  absl::Span<PjRtDevice* const> addressable_devices() const override {
    return addressable_devices_;
  }

  absl::StatusOr<PjRtDevice*> LookupDevice(
      GlobalDeviceId global_device_id) const override {
    auto it = id_to_device_.find(global_device_id);
    if (it != id_to_device_.end()) {
      return it->second;
    }
    return InvalidArgument("No matching device found for device_id %d",
                           global_device_id.value());
  }

  absl::StatusOr<PjRtDevice*> LookupAddressableDevice(
      LocalDeviceId local_device_id) const override;

  absl::Span<PjRtMemorySpace* const> memory_spaces() const override;

  PjRtPlatformId platform_id() const override { return platform_id_; }
  absl::string_view platform_name() const override { return platform_name_; }
  absl::string_view platform_version() const override {
    return platform_version_;
  }

  absl::StatusOr<const xla::PjRtTopologyDescription*> GetTopologyDescription()
      const override {
    return &topology();
  }

  const xla::PjRtTopologyDescription& topology() const { return *topology_; }

  std::optional<std::shared_ptr<KeyValueStoreInterface>> key_value_store()
      const override {
    if (!kv_store_) {
      return std::nullopt;
    }
    return kv_store_;
  }

  std::optional<PjRtPluginAttributes> plugin_attributes() const override {
    return plugin_attributes_;
  }

  void UpdateGlobalProcessInfo(
      absl::Span<xla::coordination::TaskInfo> infos) override {
    raw_client()->UpdateGlobalProcessInfo(infos);
  }

  absl::StatusOr<std::unique_ptr<PjRtRuntimeAbiVersion>> RuntimeAbiVersion()
      const override;

  // A thread pool for dispatching background work.
  AsyncWorkRunner* async_work_runner() const { return async_work_runner_; }

  PjRtRawClientInterface* absl_nonnull raw_client() const {
    return raw_client_.get();
  }

  LinearizeThrottler* linearize_throttler() const {
    return linearize_throttler_.get();
  }

  // Returns a multi-chunk TransposePlan with contiguous
  // `~chunked_transfer_target_bytes()` device chunks, or nullptr to use the
  // unchunked path.
  virtual std::shared_ptr<TransposePlan> CreateChunkedTransposePlan(
      bool is_h2d, const Shape& host_shape,
      std::optional<absl::Span<int64_t const>> host_byte_strides,
      const Shape& device_shape);

  // Returns the work runner for host<->device linearization/delinearization on
  // `memory_space`, routing to a per-NUMA-node worker pool when available and
  // falling back to `async_work_runner()` otherwise.
  AsyncWorkRunner* GetLinearizeWorkRunner(
      const PjRtMemorySpace* memory_space) const;

  int64_t chunked_transfer_target_bytes() const {
    return chunked_transfer_target_bytes_;
  }
  // TODO(parkers): Remove this setter and update the test once we have a
  // standalone function for e2e buffer linearization which takes an options
  // struct.
  void set_chunked_transfer_target_bytes(int64_t bytes) {
    chunked_transfer_target_bytes_ = bytes;
  }

  // Some clients do not support recursion eg: calling to_literal in host
  // callbacks. Those clients should return false here.
  bool allows_recursion() const { return allows_recursion_; }
  bool allows_execute_recursion() const { return allows_execute_recursion_; }
  bool allow_fallback_for_donation() const {
    return allow_fallback_for_donation_;
  }
  bool supports_two_phase_launch() const { return supports_two_phase_launch_; }
  bool dump_on_deserialize() const { return dump_on_deserialize_; }
  bool should_stage_host_to_device_transfers() const {
    return should_stage_host_to_device_transfers_;
  }
  bool executable_compatibility_check_on_deserialization() const {
    return executable_compatibility_check_on_deserialization_;
  }
  // What LoadSerializedExecutable keeps of the compiler metadata of the
  // executables it loads. Set from the "compiler_metadata_on_load" plugin
  // attribute, spelled as for AbslParseFlag(CompilerMetadataOnLoad).
  CompilerMetadataOnLoad compiler_metadata_on_load() const {
    return compiler_metadata_on_load_;
  }
  bool enable_async_compilation() const { return enable_async_compilation_; }
  // Returns true if we should skip the staging buffer during ToLiteral.
  bool ShouldDoDirectTransfer(const MutableLiteralBase& literal,
                              const Shape& shape,
                              PjRtMemorySpace* memory_space) const;

  tsl::AsyncValueRef<PjRtStagingBuffer> AllocateForDelinearizationAsync(
      size_t size, PjRtMemorySpace* memory_space);

  // Delinearizes `input_data`, which has the on-device layout of `shape`, into
  // `literal`.
  absl::Status Delinearize(absl::Span<const uint8_t> input_data,
                           const Shape& shape, MutableLiteralBase* literal,
                           PjRtMemorySpace* memory_space);

  // TODO(parkers): Properly support error buffers on GPU and CPU.
  bool include_raw_buffer_in_ready_event() const {
    return include_raw_buffer_in_ready_event_;
  }
  bool supports_predetermined_error() const {
    return supports_predetermined_error_;
  }
  bool SupportsPredeterminedError(PjRtMemorySpace* memory_space) const;
  // TODO(parkers): The xla::Shape should know how to update itself when we go
  // from a static to the runtime shape. This should not be runtime dependent.
  absl::StatusOr<xla::Shape> UpdateLayoutForDynamicShapes(
      int memory_space_kind_id, xla::Shape shape) const;

  // Backend specific handlers for when an oom is detected during execute.
  void CallOomHandlers() const { raw_client()->CallOomHandlers(); }

  PjRtDynamicShapeKind GetDynamicShapeKind(int memory_space_kind_id) const;

  void LaunchOnDevice(PjRtDevice* device,
                      absl::AnyInvocable<void() &&> execute_fn) const {
    raw_client()->LaunchOnDevice(device->local_device_id(),
                                 MakeOnceCallback(std::move(execute_fn)));
  }

  bool ShouldRetryOnOom(int attempts, PjRtDevice* device,
                        PjRtExecutableLoadStateInterface* load_state,
                        absl::Status prepare_status) {
    return raw_client()->ShouldRetryOnOom(attempts, device->local_device_id(),
                                          load_state,
                                          std::move(prepare_status));
  }

  absl::StatusOr<std::unique_ptr<HloCostAnalysis>> GetHloCostAnalysis()
      const override;

  // Computes the memory requirements for storing shape on memory_space.
  absl::StatusOr<int64_t> GetOnDeviceBytesCount(int memory_space_kind,
                                                const xla::Shape& shape) const;
  absl::StatusOr<int64_t> GetOnDeviceBytesCount(PjRtMemorySpace* memory_space,
                                                const xla::Shape& shape) const {
    return GetOnDeviceBytesCount(memory_space->kind_id(), shape);
  }

  // Computes the DMA transfer size for shape, omitting trailing 0-padding
  // beyond the DMA granule boundary when supported.
  absl::StatusOr<int64_t> GetDmaByteCount(const xla::Shape& shape) const;

  // Gets the memory_space_kind for a particular XLA layout.
  absl::StatusOr<int> GetMemorySpaceKindForShape(
      const xla::Shape& shape) const {
    ABSL_ASSIGN_OR_RETURN(auto* topology, GetTopologyDescription());
    return topology->GetMemorySpaceKindForShape(shape);
  }

  // Allocates a raw buffer of a particular size after an optional
  // allocate_after. Backends may support retrying allocation on oom which
  // can be controlled via retry_on_oom.
  absl::StatusOr<PjRtRawBufferRef> AllocateRawBuffer(
      PjRtMemorySpace* memory_space, size_t on_device_bytes_count,
      bool retry_on_oom, PjRtDeviceEventRef allocate_after) {
    return raw_client()->AllocateRawBuffer(memory_space->ToCApiPtr(),
                                           on_device_bytes_count, retry_on_oom,
                                           std::move(allocate_after));
  }

  HostMemoryAllocator* GetHostMemoryAllocator() const override;

  absl::Status DmaMap(void* data, size_t buffer_size) override;

  absl::Status DmaUnmap(void* data) override;

  // Allocates a raw buffer of a particular size. Backends may support retrying
  // allocation on oom which can be controlled via retry_on_oom.
  // This is separate from AllocateRawBuffer so that backends can specialize
  // allocating buffers used in the execute path.
  absl::StatusOr<PjRtRawBufferRef> AllocateRawBufferForExecute(
      PjRtMemorySpace* memory_space, size_t on_device_bytes_count,
      bool retry_on_oom) {
    return raw_client()->AllocateRawBufferForExecute(
        memory_space->ToCApiPtr(), on_device_bytes_count, retry_on_oom);
  }

  // Imports foreign memory as a raw buffer.
  absl::StatusOr<PjRtRawBufferRef> ImportForeignMemory(
      void* device_ptr, absl::AnyInvocable<void() &&> on_delete_callback,
      size_t on_device_bytes_count, PjRtMemorySpace* memory_space,
      bool is_mutable) {
    return raw_client()->ImportForeignMemory(
        memory_space->ToCApiPtr(), device_ptr, on_device_bytes_count,
        MakeOnceCallback(std::move(on_delete_callback)), is_mutable);
  }

  // Linearizes a literal into a raw buffer and returns a DeviceEvent
  // for when the linearization is complete.
  absl::StatusOr<PjRtDeviceEventRef> LinearizeInto(
      const LiteralSlice& literal, const xla::Shape& device_shape,
      HostBufferSemantics host_buffer_semantics, PjRtRawBufferRef raw_buffer);

  // Tests if a buffer is eligible for zero copy linearization.
  bool ShouldPerformZeroCopyLinearize(
      const void* data, const xla::Shape& device_shape, PrimitiveType type,
      absl::Span<int64_t const> dims,
      std::optional<absl::Span<int64_t const>> byte_strides,
      PjRtMemorySpace* memory_space);

  // Creates a staging buffer directly from host data for zero copy.
  tsl::AsyncValueRef<PjRtStagingBuffer> CreateStagingForZeroCopyLinearize(
      const void* data, const xla::Shape& device_shape,
      PjRtMemorySpace* memory_space,
      absl::AnyInvocable<void() &&> on_done_with_host_buffer);

  // Reserves a destination staging buffer for linearizing into.
  absl::StatusOr<LinearizeThrottler::StagingReservation> AllocateLinearizeDest(
      bool sync, size_t size, PjRtRawBufferRef dest_buffer);

  absl::StatusOr<LinearizeThrottler::StagingReservation> AllocateLinearizeDest(
      bool sync, const xla::Shape& device_shape,
      absl::Span<const int64_t> byte_strides, PjRtRawBufferRef dest_buffer);

  // Linearizes data into dest.
  absl::Status Linearize(absl::Span<uint8_t> dest, const void* data,
                         absl::Span<const int64_t> byte_strides,
                         const Shape& device_shape,
                         absl::Span<const uint32_t> dynamic_sizes,
                         PjRtMemorySpace* memory_space);

  absl::StatusOr<PjRtDeviceEventRef> LinearizeIntoImpl(
      const void* data, PrimitiveType type, absl::Span<int64_t const> dims,
      std::optional<absl::Span<int64_t const>> byte_strides,
      HostBufferSemantics host_buffer_semantics,
      absl::AnyInvocable<void() &&> on_done_with_host_buffer,
      const xla::Shape& device_shape, absl::Span<const uint32_t> dynamic_sizes,
      PjRtRawBufferRef raw_buffer);

  // Defines a pjrt buffer from a shape, raw_buffer and definition events.
  absl::StatusOr<std::unique_ptr<PjRtBuffer>> DefineBuffer(
      std::shared_ptr<const Shape> on_device_shape,
      PjRtMemorySpace* memory_space, PjRtRawBufferRef raw_buffer,
      absl::InlinedVector<PjRtDeviceEventRef, 2> definition_device_events);

  absl::StatusOr<std::unique_ptr<PjRtBuffer>> DefineBuffer(
      Shape on_device_shape, PjRtMemorySpace* memory_space,
      PjRtRawBufferRef raw_buffer,
      absl::InlinedVector<PjRtDeviceEventRef, 2> definition_device_events) {
    return DefineBuffer(
        std::make_shared<const Shape>(std::move(on_device_shape)), memory_space,
        std::move(raw_buffer), std::move(definition_device_events));
  }

  // Turns an existing buffer into an undonatable buffer. Consumes the input
  // buffer and returns an equivalent hold-free buffer aliasing the same device
  // memory.
  absl::StatusOr<std::unique_ptr<PjRtBuffer>> MakeUndonatable(
      std::unique_ptr<PjRtBuffer> buffer);

  PjRtEventTracker* event_tracker() const {
    return raw_client()->event_tracker();
  }

  // When calling APIs that take extra debug information, we may want
  // to omit this debug information if it is not going to be used.
  bool event_tracking_enabled() const { return event_tracker() != nullptr; }

  // Create a linked device-event and device-event-promise such that
  // setting an event into the event promise populates the device-event.
  absl::StatusOr<std::pair<PjRtDeviceEventPromiseRef, PjRtDeviceEventRef>>
  CreateLinkedEventPromise(PjRtMemorySpace* memory_space,
                           absl::string_view debug_info) {
    return raw_client()->CreateLinkedEventPromise(
        memory_space->devices()[0]->local_device_id(), memory_space->kind_id(),
        debug_info);
  }

  // Track a user-provided future with attached debug_info (if
  // event_tracking_enabled()).
  void TrackFuture(PjRtMemorySpace* memory_space, absl::string_view debug_info,
                   const Future<>& future) {
    if (event_tracker()) {
      event_tracker()->TrackFuture(memory_space->ToCApiPtr(), debug_info,
                                   future);
    }
  }

  // Creates a future from a user-provided future with profiling and
  // traceme scopes.
  Future<> CreateProfiledFuture(PjRtMemorySpace* memory_space,
                                const char* callee_type,
                                const char* callee_method, Future<> future);

  // Create a linked Future<> and Promise<> pair for operations on
  // buffers in memory_space which populates debug information like linked
  // tracmes.
  std::pair<Promise<>, Future<>> CreateLinkedUserPromise(
      PjRtMemorySpace* memory_space, const char* callee_type,
      const char* callee_method, absl::string_view debug_info);

  template <typename T>
    requires std::invocable<T>
  absl::StatusOr<std::pair<PjRtDeviceEventPromiseRef, PjRtDeviceEventRef>>
  CreateLinkedEventPromise(PjRtMemorySpace* memory_space, T&& debug_info_cb) {
    if (event_tracking_enabled()) {
      return CreateLinkedEventPromise(memory_space,
                                      std::forward<T>(debug_info_cb)());
    }
    return CreateLinkedEventPromise(memory_space, "CreateLinkedEventPromise");
  }

  tsl::Future<> MakeTrackedReadyFuture(PjRtDeviceEventPtr device_event,
                                       PjRtMemorySpace* memory_space,
                                       const char* callee_type,
                                       const char* callee_method);

  absl::StatusOr<PjRtDeviceEventRef> CreateDeviceEvent(
      PjRtMemorySpace* memory_space, Future<> dependency) {
    return raw_client()->CreateDeviceEvent(
        memory_space->devices()[0]->local_device_id(), memory_space->kind_id(),
        std::move(dependency));
  }

  using PjRtClient::CreateErrorBuffer;
  absl::StatusOr<std::unique_ptr<PjRtBuffer>> CreateErrorBuffer(
      absl::Status error, const Shape& shape, PjRtMemorySpace* memory,
      const Layout* layout) override;

  // Registers the necessary debug information for an allocation event.
  // TODO(parkers): Once everything is unified this should be controlled
  // by a non-device-specific config instead of delegating this control
  // to a device-specific config.
  tsl::AsyncValueRef<bool> CreateAllocationEventForTransfers(
      PjRtMemorySpace* memory_space,
      const std::optional<std::string>& debug_info) {
    if (raw_client()->ShouldCreateAsyncAllocationEvent(
            memory_space->kind_id())) {
      tsl::AsyncValueRef<bool> result =
          tsl::MakeConstructedAsyncValueRef<bool>();
      if (event_tracker()) {
        event_tracker()->TrackAllocationEvent(memory_space->ToCApiPtr(), result,
                                              debug_info);
      }
      return result;
    }
    return tsl::AsyncValueRef<bool>();
  }

  // Returns the shape+layout that would result from copying a buffer of
  // shape+layout shape from src_memory_space to dst_memory_space.
  absl::StatusOr<xla::Shape> GetCopyDestinationShape(
      const xla::Shape& shape, PjRtMemorySpace* src_memory_space,
      PjRtMemorySpace* dst_memory_space);

  bool IsOnCpu(PjRtMemorySpace* memory_space);
  bool use_stream_based_compaction() const {
    return use_stream_based_compaction_;
  }

  absl::StatusOr<std::unique_ptr<PjRtBuffer>> BufferFromHostBuffer(
      const void* data, PrimitiveType type, absl::Span<int64_t const> dims,
      std::optional<absl::Span<int64_t const>> byte_strides,
      HostBufferSemantics host_buffer_semantics,
      absl::AnyInvocable<void() &&> on_done_with_host_buffer,
      PjRtMemorySpace* memory_space, const Layout* device_layout) override;
  absl::StatusOr<std::unique_ptr<PjRtBuffer>> BufferFromHostBuffer(
      const void* data, PrimitiveType type, absl::Span<int64_t const> dims,
      std::optional<absl::Span<int64_t const>> byte_strides,
      HostBufferSemantics host_buffer_semantics,
      absl::AnyInvocable<void() &&> on_done_with_host_buffer,
      PjRtBuffer* donated_dst, const Layout* device_layout) override;

  using PjRtClient::BufferFromHostLiteral;
  absl::StatusOr<std::unique_ptr<PjRtBuffer>> BufferFromHostLiteral(
      const LiteralSlice& literal, PjRtMemorySpace* memory_space,
      const Layout* device_layout) override;

  absl::StatusOr<DeviceAssignment> GetDefaultDeviceAssignment(
      int num_replicas, int num_partitions) const override;

  absl::StatusOr<DeviceAssignment> GetDefaultDeviceAssignment(
      int num_replicas, std::optional<int> num_replicas_per_slice,
      int num_partitions,
      const MultiSliceConfigInterface* multi_slice_config) const override;

  absl::StatusOr<
      std::pair<std::unique_ptr<PjRtBuffer>, PjRtFulfillAliasBufferCallback>>
  CreateAliasBuffer(const Shape& shape, PjRtMemorySpace* memory_space) override;

  // RAII write handle for a destination buffer from `CreateCopyDestination`.
  //
  // Together with `CopySource`, provides a two-phase counterpart of
  // `DirectCopyToMemorySpace` so acquiring the source and creating the
  // destination can happen independently, in either order:
  //
  //   ABSL_ASSIGN_OR_RETURN(CopySource src, src_buf->CreateCopySource());
  //   ABSL_ASSIGN_OR_RETURN((auto [dst_buf, dst]),
  //                    client->CreateCopyDestination(shape, dst_mem, layout));
  //   std::move(src).CopyTo(std::move(dst));
  //
  // Performs a direct raw-buffer copy between memory spaces on the same client
  // with matching on-device shapes and layouts, ignoring layout memory space.
  // Unlike `CopyToMemorySpace`, it does not convert layouts or fall back
  // through a host literal or across clients.
  //
  // Pass the handle to `CopySource::CopyTo` to populate the buffer, or call
  // `SetError` to fail it. Dropping or move-assigning over an unconsumed handle
  // cancels its buffer. Consuming or dropping a handle may run event
  // continuations inline.
  //
  // Dispatch ordering: `CopySource` holds a usage event on the source buffer
  // and `CopyDestination` holds the definition event on the destination buffer
  // and any donated-buffer memory until the copy finishes or the handle is
  // resolved. Later allocations on either device, including
  // `CreateCopyDestination`, may block on those events to reclaim a deleted
  // source or donated destination under memory pressure or to drain dependent
  // in-flight operations during defragmentation. To avoid deadlock:
  // * Resolving a handle via `CopyTo`, `SetError`, or destruction must not wait
  //   on any later allocation or dependent operation on either device. For
  //   example, do not delete or donate a source buffer before calling
  //   `CreateCopyDestination` on the same device, and after dispatching a
  //   consumer of the destination buffer, do not allocate on that device until
  //   `CopyTo` is called.
  // * For cross-device copies, dispatch devices independently and issue paired
  //   handle creation, cross-device transfers, and collectives in a consistent
  //   global order across devices.
  class CopyDestination {
   public:
    CopyDestination(const CopyDestination&) = delete;
    CopyDestination(CopyDestination&&) = default;
    CopyDestination& operator=(const CopyDestination&) = delete;
    CopyDestination& operator=(CopyDestination&& other);

    ~CopyDestination();

    // Poisons the destination buffer with non-OK `error`, consuming this
    // handle.
    void SetError(absl::Status error) &&;

   private:
    friend class CommonPjRtClient;

    CopyDestination(std::shared_ptr<const Shape> on_device_shape,
                    PjRtMemorySpace* memory_space, PjRtRawBufferRef raw_buffer,
                    PjRtDeviceEventRefVector dependency_events,
                    PjRtDeviceEventRefVector control_deps,
                    PjRtDeviceEventPromiseRef definition_event_promise,
                    tsl::AsyncValueRef<bool> allocation_event)
        : on_device_shape_(std::move(on_device_shape)),
          memory_space_(memory_space),
          raw_buffer_(std::move(raw_buffer)),
          dependency_events_(std::move(dependency_events)),
          control_deps_(std::move(control_deps)),
          definition_event_promise_(std::move(definition_event_promise)),
          allocation_event_(std::move(allocation_event)) {
      CHECK(on_device_shape_ != nullptr);
      CHECK(memory_space_ != nullptr);
      CHECK(definition_event_promise_);
      DCHECK(raw_buffer_ == nullptr ||
             raw_buffer_->memory_space() == memory_space_);
    }

    std::shared_ptr<const Shape> on_device_shape_;
    PjRtMemorySpace* memory_space_ = nullptr;
    PjRtRawBufferRef raw_buffer_;
    PjRtDeviceEventRefVector dependency_events_;
    PjRtDeviceEventRefVector control_deps_;
    PjRtDeviceEventPromiseRef definition_event_promise_;
    tsl::AsyncValueRef<bool> allocation_event_;
  };

  // RAII read handle from `CommonPjRtBufferImpl::CreateCopySource`; see
  // `CopyDestination` for supported copies and dispatch ordering. Pass the
  // handle to `CopyTo` to start the copy. Dropping or move-assigning over an
  // unconsumed handle releases the hold without failing the source buffer.
  // Keeps the source buffer's memory alive until the copy finishes or the
  // handle is released. Consuming or dropping a handle may run event
  // continuations inline.
  class CopySource {
   public:
    CopySource(const CopySource&) = delete;
    CopySource(CopySource&&) = default;
    CopySource& operator=(const CopySource&) = delete;
    CopySource& operator=(CopySource&& other);

    ~CopySource();

    // Schedules an async direct raw-buffer copy into `dst`, consuming both
    // handles. Requires the same client and matching on-device shapes and
    // layouts, ignoring layout memory space, with no layout conversion or host
    // literal fallback. Compatibility errors poison `dst` and release the
    // source hold; otherwise error behavior matches `DirectCopyToMemorySpace`.
    void CopyTo(CopyDestination dst) &&;

   private:
    friend class CommonPjRtBufferImpl;

    CopySource(std::shared_ptr<const Shape> on_device_shape,
               PjRtMemorySpace* memory_space, PjRtRawBufferRef raw_buffer,
               PjRtDeviceEventRefVector definition_events,
               PjRtDeviceEventPromiseRef usage_event_promise)
        : on_device_shape_(std::move(on_device_shape)),
          memory_space_(memory_space),
          raw_buffer_(std::move(raw_buffer)),
          definition_events_(std::move(definition_events)),
          usage_event_promise_(std::move(usage_event_promise)) {
      CHECK(usage_event_promise_);
    }

    void Reset();

    std::shared_ptr<const Shape> on_device_shape_;
    PjRtMemorySpace* memory_space_ = nullptr;
    PjRtRawBufferRef raw_buffer_;
    PjRtDeviceEventRefVector definition_events_;
    PjRtDeviceEventPromiseRef usage_event_promise_;
  };

  // Allocates a destination buffer of `shape` in `memory_space` and returns it
  // with its `CopyDestination` handle; see `CopyDestination` for supported
  // copies and dispatch ordering. Allocation runs on the calling thread unless
  // transfer allocations are deferred for `memory_space`. If `layout` is null,
  // uses the default layout for `shape` and `memory_space`, ignoring any layout
  // on `shape`.
  absl::StatusOr<std::pair<std::unique_ptr<PjRtBuffer>, CopyDestination>>
  CreateCopyDestination(const Shape& shape, PjRtMemorySpace* memory_space,
                        const Layout* layout);

  // Consumes `donated_dst` and returns a destination buffer reusing its
  // underlying memory and on-device shape, together with its `CopyDestination`
  // handle; see `CopyDestination` for supported copies and dispatch ordering.
  // Requires a mutable `CommonPjRtBufferImpl` on this client; on error,
  // `donated_dst` is not consumed. A copy into the handle waits for
  // `donated_dst`'s outstanding definition and usage events (ignoring errors
  // from usage events) before overwriting its memory, or forwards its
  // definition error without allocating memory if `donated_dst` has no backing
  // raw buffer.
  absl::StatusOr<std::pair<std::unique_ptr<PjRtBuffer>, CopyDestination>>
  CreateCopyDestination(PjRtBuffer* donated_dst);

  // Creates a raw buffer channel. Returns a tuple containing:
  // 1.  A PjRtRawBufferRef which is an alias for a future
  //     raw buffer.
  // 2.  A PjRtFulfillAliasRawBufferCallbackRef to fulfill the alias.
  absl::StatusOr<
      std::pair<PjRtRawBufferRef, PjRtFulfillAliasRawBufferCallbackRef>>
  CreateRawBufferChannel(PjRtMemorySpace* memory_space,
                         size_t on_device_bytes_count) {
    return raw_client()->CreateRawBufferChannel(memory_space->ToCApiPtr(),
                                                on_device_bytes_count);
  }

  absl::StatusOr<std::unique_ptr<PjRtBuffer>> CreateUninitializedBuffer(
      const Shape& shape, PjRtMemorySpace* memory_space) override;

  absl::StatusOr<std::unique_ptr<PjRtBuffer>> CreateBufferFromExternalWrite(
      const Shape& shape, PjRtMemorySpace* memory_space,
      absl::FunctionRef<Future<>(PjRtRawBufferRef raw)> cb,
      const Layout* device_layout = nullptr) override;

  using PjRtClient::CreateViewOfDeviceBuffer;
  absl::StatusOr<std::unique_ptr<PjRtBuffer>> CreateViewOfDeviceBuffer(
      void* device_ptr, const Shape& shape, PjRtMemorySpace* memory_space,
      std::function<void()> on_delete_callback,
      std::optional<std::intptr_t> stream, bool is_mutable) override;

  // Applies memory-space normalization logic on top of
  // GetTopologyDescription()->GetDefaultLayout() to select the default
  // device layout (if not provided).
  absl::StatusOr<xla::Shape> MakeDefaultShapeForMemorySpace(
      PjRtMemorySpace* memory_space, xla::Shape shape,
      const xla::Layout* layout) const;

  absl::StatusOr<Layout> GetDefaultLayout(
      PrimitiveType element_type, absl::Span<const int64_t> dims) override;

  bool BufferFromHostBufferSupportsZeroCopy(
      const void* data, PrimitiveType type, absl::Span<int64_t const> dims,
      std::optional<absl::Span<int64_t const>> byte_strides, const Shape& shape,
      PjRtMemorySpace* memory_space, const Layout* device_layout) const;

  absl::StatusOr<PjRtDeviceEventRef> LinearizeHostBufferInto(
      const void* data, PrimitiveType type, absl::Span<int64_t const> dims,
      std::optional<absl::Span<int64_t const>> byte_strides,
      HostBufferSemantics host_buffer_semantics,
      absl::AnyInvocable<void() &&> on_done_with_host_buffer,
      const xla::Shape& device_shape, PjRtRawBufferRef raw_buffer);

  absl::StatusOr<std::shared_ptr<TransposePlan>> GetTransposePlan(
      const TransposePlan::Options& options);

  void ScheduleRemoteSend(PjRtMemorySpace* memory_space,
                          PjRtRawBufferRef raw_buffer,
                          PjRtDeviceEventRefVector definition_events,
                          PjRtDeviceEventPromiseRef usage_event_promise,
                          Future<std::string> serialized_descriptor,
                          PjRtBuffer::RemoteSendCallback on_done) {
    raw_client()->ScheduleRemoteSend(
        memory_space->devices()[0]->local_device_id(), memory_space->kind_id(),
        raw_buffer, definition_events, usage_event_promise,
        serialized_descriptor, std::move(on_done));
  }

  absl::StatusOr<std::vector<std::unique_ptr<PjRtBuffer>>>
  MakeCrossHostReceiveBuffers(absl::Span<const Shape> shapes,
                              PjRtDevice* absl_nonnull device,
                              PjRtCrossHostRecvNotifier notifier) override;

  absl::StatusOr<std::vector<std::unique_ptr<PjRtBuffer>>>
  MakeCrossHostReceiveBuffers(
      absl::Span<const Shape> shapes, PjRtDevice* absl_nonnull device,
      PjRtCrossHostRecvNotifier notifier,
      std::optional<absl::Span<const PjRtRawBufferRef>> donated_buffer_refs);

  // Similar to PjRtClient::MakeCrossHostReceiveBuffers, but uses PjRtRawBuffer
  // instead of PjRtBuffer.
  // Takes raw buffers, a notifier, and the transfer dependency AVs that must
  // be ready before the receive can complete. Returns a vector of definition
  // events that will be fulfilled once the receive operation completes.
  absl::StatusOr<PjRtDeviceEventRefVector> CrossHostReceiveBuffersInto(
      absl::Span<const PjRtRawBufferRef> buffers,
      PjRtCrossHostRecvNotifier notifier,
      PjRtDeviceEventSpan transfer_dependency_avs) {
    return raw_client()->CrossHostReceiveBuffersInto(
        buffers, std::move(notifier), transfer_dependency_avs);
  }

  // CrossHostSendBuffers and CrossHostReceiveBuffers are part of the second
  // cross-host transfers API.
  absl::StatusOr<std::vector<Future<>>> CrossHostSendBuffers(
      absl::Span<PjRtBuffer* const> buffers,
      absl::Span<const GlobalDeviceId> dst_global_device_ids,
      std::vector<CrossHostTransferKey> transfer_keys,
      absl::flat_hash_map<TaskId, IncarnationId> incarnations = {}) override;

  absl::StatusOr<std::vector<std::unique_ptr<PjRtBuffer>>>
  CrossHostReceiveBuffers(
      xla::PjRtDevice* device, absl::Span<const xla::Shape> shapes,
      absl::Span<const GlobalDeviceId> src_global_device_ids,
      std::vector<CrossHostTransferKey> transfer_keys,
      absl::flat_hash_map<TaskId, IncarnationId> incarnations = {}) override;

  using CrossHostTransferSpec = PjRtRawClientInterface::CrossHostTransferSpec;

  absl::StatusOr<PjRtDeviceEventRefVector> CrossHostTransferBuffers(
      PjRtDeviceEventRefVector transfer_dependencies,
      std::vector<CrossHostTransferSpec> transfer_specs) {
    return raw_client()->CrossHostTransferBuffers(
        std::move(transfer_dependencies), std::move(transfer_specs));
  }

  static absl::Status PrepareArguments(
      const ExecuteOptions& options,
      absl::Span<PjRtBuffer* const> argument_handles,
      absl::Span<int const> donated_params,
      PjRtDeviceEventRefVector& extra_deps,
      PjRtDeviceEventRefVector& control_deps,
      absl::InlinedVector<PjRtRawBufferRef, 4>& input_buffers,
      absl::InlinedVector<CommonPjRtBuffer::ScopedHold, 4>& device_buffers,
      PjRtDevice* device, int replica, int partition,
      absl::Span<const Shape> parameter_device_shapes, bool& is_error,
      bool allow_fallback_for_donation = false);

  struct PreparedOutputBuffers {
    absl::InlinedVector<PjRtRawBufferRef, 4> buffers;

    // Overrides the executable's result shape when a donated static input
    // is reused for an unbounded dynamic output.
    std::optional<Shape> output_device_shape_override;
  };

  absl::StatusOr<PreparedOutputBuffers> AllocateOutputBuffersWithInputReuse(
      const Shape& output_device_shape,
      absl::Span<const CommonPjRtBuffer::ScopedHold> input_device_buffer_holds,
      absl::Span<PjRtBuffer* const> argument_handles,
      const HloInputOutputAliasConfig& alias_config, PjRtDevice* device,
      absl::Span<const int> output_memory_space_kind_ids,
      const ExecuteOptions& options);

  // Creates output buffers using each result's definition event.
  std::vector<std::unique_ptr<PjRtBuffer>> CreateOutputs(
      const std::shared_ptr<const Shape>& output_device_shape,
      const PjRtRawLoadedExecutable::RawExecuteResult& execute_result,
      PjRtDevice* device, absl::Span<const int> output_memory_space_kind_ids,
      absl::InlinedVector<PjRtRawBufferRef, 4> output_leaf_buffers,
      bool is_predetermined_error);

  absl::Mutex& gang_scheduler() const { return gang_scheduler_mu_; }

  // Replaces the description of a previously tracked `device_event` when event
  // tracking is enabled. Ignored if `device_event` is already available.
  void SetEventDescription(PjRtMemorySpace* memory_space,
                           PjRtDeviceEventPtr device_event,
                           absl::string_view description) {
    CHECK(device_event);
    if (event_tracker()) {
      event_tracker()->SetEventDescription(memory_space->ToCApiPtr(),
                                           device_event, description);
    }
  }

  void AppendDescriptionToEvent(PjRtMemorySpace* memory_space,
                                PjRtDeviceEventPtr device_event,
                                absl::string_view description,
                                absl::Span<const PjRtDeviceEventPtr> waiters) {
    if (event_tracker()) {
      event_tracker()->AppendDescriptionToEvent(
          memory_space->ToCApiPtr(), device_event, description, waiters);
    }
  }

  void AddEventDependencies(PjRtMemorySpace* memory_space,
                            PjRtDeviceEventPtr device_event,
                            absl::Span<const PjRtDeviceEventRef> dependencies) {
    if (event_tracker()) {
      event_tracker()->AddEventDependencies(memory_space->ToCApiPtr(),
                                            device_event, dependencies);
    }
  }
  void AddEventDependencies(PjRtMemorySpace* memory_space,
                            PjRtDeviceEventPtr device_event,
                            PjRtDeviceEventSpan dependencies) {
    if (event_tracker()) {
      event_tracker()->AddEventDependencies(memory_space->ToCApiPtr(),
                                            device_event, dependencies);
    }
  }

  void RegisterClientThreadWait(PjRtMemorySpace* memory_space,
                                PjRtDeviceEventPtr device_event,
                                absl::string_view description) {
    if (event_tracker()) {
      event_tracker()->RegisterClientThreadWait(memory_space->ToCApiPtr(),
                                                device_event, description);
    }
  }

  using PjRtClient::CreateBuffersForAsyncHostToDevice;
  absl::StatusOr<std::unique_ptr<PjRtClient::AsyncHostToDeviceTransferManager>>
  CreateBuffersForAsyncHostToDevice(
      absl::Span<const PjRtClient::ShapeSpec> shape_specs,
      std::optional<absl::Span<const std::optional<Layout>>> device_layouts,
      PjRtMemorySpace* memory_space) override;

  absl::StatusOr<PjRtExecutableRef> Compile(const XlaComputation& computation,
                                            CompileOptions options) override;
  absl::StatusOr<std::unique_ptr<PjRtLoadedExecutable>> CompileAndLoad(
      const XlaComputation& computation, CompileOptions options) override;
  absl::StatusOr<PjRtExecutableRef> Compile(MaybeOwningMlirModule mlir_module,
                                            CompileOptions options) override;
  absl::StatusOr<std::unique_ptr<PjRtLoadedExecutable>> CompileAndLoad(
      MaybeOwningMlirModule mlir_module, CompileOptions options) override;

  absl::StatusOr<PjRtExecutableRef> DeserializeExecutable(
      absl::string_view serialized,
      std::optional<CompileOptions> options) override;
  absl::StatusOr<PjRtExecutableRef> DeserializeExecutable(
      const absl::Cord& serialized,
      std::optional<CompileOptions> options) override;

  absl::StatusOr<std::unique_ptr<PjRtLoadedExecutable>>
  LoadSerializedExecutable(absl::string_view serialized,
                           std::optional<CompileOptions> options,
                           const LoadOptions& load_options) override;

  absl::StatusOr<std::unique_ptr<PjRtLoadedExecutable>>
  LoadSerializedExecutable(const absl::Cord& serialized,
                           std::optional<CompileOptions> options,
                           const LoadOptions& load_options) override;

  absl::StatusOr<std::unique_ptr<PjRtLoadedExecutable>> Load(
      PjRtExecutableRef executable, const LoadOptions& load_options) override;

  absl::Status ResolveAddressableDevices(
      PjRtExecutableInterface* executable,
      const CompileOptions& compile_options,
      std::vector<PjRtLoadedExecutable::LogicalDeviceIds>&
          addressable_device_logical_ids,
      std::vector<PjRtDevice*>& addressable_devices,
      std::shared_ptr<DeviceAssignment>& device_assignment,
      const LoadOptions& load_options);

  void RegisterStatsReporter(std::shared_ptr<void> stats_reporter) {
    stats_reporters_.push_back(std::move(stats_reporter));
  }

 protected:
  absl::StatusOr<std::unique_ptr<PjRtLoadedExecutable>> LoadInternal(
      PjRtExecutableRef executable, CompileOptions&& compile_options,
      std::shared_ptr<DeviceAssignment> device_assignment,
      const LoadOptions& load_options, bool dump);

  absl::StatusOr<std::unique_ptr<PjRtLoadedExecutable>> LoadInternal(
      PjRtExecutableRef executable, const LoadOptions& load_options, bool dump);
  // Returns the required alignment for device memory addresses when slicing.
  absl::StatusOr<size_t> GetDeviceAddressAlignment() const {
    return raw_client()->GetDeviceAddressAlignment();
  }

  // Does the provided shape require runtime shape metadata when being
  // linearized into the provided memory space?
  bool RequiresRuntimeShapeMetadata(
      const xla::Shape& shape,
      const PjRtMemorySpace* absl_nonnull memory_space) const;

 private:
  friend class CommonPjRtBufferImpl;

  // Creates a destination buffer with an already-canonical `on_device_shape` in
  // `memory_space`, reusing `*donated_dst` when non-null or allocating
  // otherwise, and returns it with its `CopyDestination` handle.
  //
  // REQUIRES: `memory_space->client() == this`.
  absl::StatusOr<std::pair<std::unique_ptr<PjRtBuffer>, CopyDestination>>
  CreateCopyDestination(std::shared_ptr<const Shape> on_device_shape,
                        PjRtMemorySpace* memory_space,
                        std::optional<PjRtRawBufferRef> donated_dst);

  // Consumes `donated_dst` and returns a destination buffer with
  // `on_device_shape` reusing its raw buffer, together with its
  // `CopyDestination` handle.
  //
  // REQUIRES: `donated_dst->memory_space()->client() == this`.
  absl::StatusOr<std::pair<std::unique_ptr<PjRtBuffer>, CopyDestination>>
  CreateCopyDestination(CommonPjRtBuffer* donated_dst,
                        std::shared_ptr<const Shape> on_device_shape);

  // Applies compiler_metadata_on_load() only if `for_load`.
  absl::StatusOr<PjRtExecutableRef> DeserializeExecutableInternal(
      riegeli::Any<riegeli::Reader*> reader,
      std::optional<CompileOptions> options, bool for_load);

  mutable absl::Mutex gang_scheduler_mu_;
  absl::Mutex transpose_mu_;
  TransposePlanCache transpose_cache_ ABSL_GUARDED_BY(transpose_mu_) =
      TransposePlanCache(1024);
  std::optional<TiledLinearizer::ParallelismOptions> tiled_linearizer_options_;

  const PjRtPlatformId platform_id_;
  const std::string platform_name_;
  std::string platform_version_;
  std::shared_ptr<const xla::PjRtTopologyDescription> topology_;

  // Includes all devices, including non-local devices on multi-host platforms.
  std::vector<std::unique_ptr<PjRtDevice>> owned_devices_;
  // Pointers to `owned_devices_`.
  std::vector<PjRtDevice*> devices_;
  // Maps PjRtDevice::global_device_id() to the corresponding Device. Includes
  // all devices.
  absl::flat_hash_map<GlobalDeviceId, PjRtDevice*> id_to_device_;
  // Local devices indexed by local device ordinal.
  std::vector<PjRtDevice*> addressable_devices_;
  int process_index_;

  std::vector<std::unique_ptr<PjRtMemorySpace>> owned_memory_spaces_;
  // Pointers to `owned_memory_spaces_`.
  std::vector<PjRtMemorySpace*> memory_spaces_;

  std::optional<PjRtPluginAttributes> plugin_attributes_;

  std::shared_ptr<KeyValueStoreInterface> kv_store_;

  PjRtRawClientRef absl_nonnull raw_client_;
  std::unique_ptr<AsyncWorkRunner> owned_async_work_runner_;
  AsyncWorkRunner* async_work_runner_ = nullptr;
  std::unique_ptr<HostMemoryAllocator> owned_host_memory_allocator_;
  HostMemoryAllocator* host_memory_allocator_;
  std::vector<std::unique_ptr<AsyncWorkRunner>> linearize_work_runners_;
  std::unique_ptr<LinearizeThrottler> linearize_throttler_;

  bool allow_fallback_for_donation_ = false;
  bool supports_two_phase_launch_ = true;
  bool supports_predetermined_error_ = true;
  bool allows_recursion_ = true;
  bool allows_execute_recursion_;
  bool use_stream_based_compaction_ = false;
  bool dump_on_deserialize_ = false;
  bool should_stage_host_to_device_transfers_ = false;
  bool executable_compatibility_check_on_deserialization_ = true;
  CompilerMetadataOnLoad compiler_metadata_on_load_ =
      CompilerMetadataOnLoad::kKeep;
  bool enable_async_compilation_ = false;
  bool include_raw_buffer_in_ready_event_ = false;
  int64_t chunked_transfer_target_bytes_ = 0;

  std::vector<std::shared_ptr<void>> stats_reporters_;
};

class CommonPjRtLoadedExecutable : public PjRtLoadedExecutable {
 public:
  using DispatchInfo = PjRtLoadedExecutableDispatchInfo;

  CommonPjRtLoadedExecutable(CommonPjRtClient* client,
                             tsl::AsyncValueRef<PjRtExecutable> executable,
                             DispatchInfo info,
                             PjRtExecutableLoadStateRef load_state)
      : client_(client),
        parameter_device_shapes_(std::move(info.parameter_device_shapes)),
        parameters_that_may_be_donated_(
            std::move(info.parameters_that_may_be_donated)),
        output_device_shape_(std::move(info.output_device_shape)),
        parameter_memory_space_kind_ids_(
            std::move(info.parameter_memory_space_kind_ids)),
        output_memory_space_kind_ids_(
            std::move(info.output_memory_space_kind_ids)),
        input_buffer_sizes_in_bytes_(
            std::move(info.input_buffer_sizes_in_bytes)),
        addressable_devices_(std::move(info.addressable_devices)),
        addressable_device_logical_ids_(
            std::move(info.addressable_device_logical_ids)),
        device_assignment_(std::move(info.device_assignment)),
        extras_(std::move(info.extras)),
        input_hlo_snapshot_bits_(std::move(info.input_hlo_snapshot_bits)),
        dump_hlo_snapshots_(info.dump_hlo_snapshots),
        snapshot_debug_options_(std::move(info.snapshot_debug_options)),
        executable_(std::move(executable)),
        load_state_(std::move(load_state)) {}

  ~CommonPjRtLoadedExecutable() override { Delete(); }

  CommonPjRtClient* client() const override { return client_; }

  absl::Span<PjRtDevice* const> addressable_devices() const override {
    return addressable_devices_;
  }

  const DeviceAssignment& device_assignment() const override {
    return *device_assignment_;
  }

  absl::StatusOr<absl::Span<const LogicalDeviceIds>>
  addressable_device_logical_ids() const override {
    return addressable_device_logical_ids_;
  }

  void Delete() override {
    if (load_state_ != nullptr) {
      load_state_->Delete();
    }
  }

  bool IsDeleted() const override {
    return load_state_ != nullptr && load_state_->IsDeleted();
  }

  absl::Status ClearExecutionState() override {
    return load_state_ != nullptr ? load_state_->ClearExecutionState()
                                  : absl::OkStatus();
  }

  const PjRtExecutableLoadStateRef& load_state() const { return load_state_; }

  const tsl::AsyncValueRef<PjRtExecutable>& executable() const {
    return executable_;
  }

  PjRtExecutable* GetExecutable() const override {
    tsl::BlockUntilReady(executable_);
    if (auto* error = executable_.GetErrorIfPresent()) {
      CHECK_OK(*error);
    }
    return &executable_.get();
  }

  using PjRtLoadedExecutable::Execute;
  absl::StatusOr<std::vector<std::vector<std::unique_ptr<PjRtBuffer>>>> Execute(
      absl::Span<const std::vector<PjRtBuffer*>> argument_handles,
      const ExecuteOptions& options,
      std::optional<std::vector<tsl::Future<void>>>& returned_futures)
      const override;

  using PjRtLoadedExecutable::ExecuteSharded;
  absl::StatusOr<std::vector<std::unique_ptr<PjRtBuffer>>> ExecuteSharded(
      absl::Span<PjRtBuffer* const> argument_handles, PjRtDevice* device,
      const ExecuteOptions& options,
      std::optional<tsl::Future<void>>& returned_future,
      bool fill_future) const override;

  absl::StatusOr<ResultWithDonationRecovery> ExecuteShardedWithDonationRecovery(
      absl::Span<PjRtBuffer* const> argument_handles, PjRtDevice* device,
      const ExecuteOptions& options,
      std::optional<tsl::Future<void>>& returned_future) const override;

  using PjRtLoadedExecutable::ExecutePortable;
  absl::StatusOr<std::vector<std::unique_ptr<PjRtBuffer>>> ExecutePortable(
      absl::Span<PjRtBuffer* const> argument_handles, PjRtDevice* device,
      const ExecuteOptions& options,
      std::optional<tsl::Future<void>>& returned_future,
      bool fill_future) const override;

  absl::StatusOr<ResultWithDonationRecovery>
  ExecutePortableWithDonationRecovery(
      absl::Span<PjRtBuffer* const> argument_handles, PjRtDevice* device,
      const ExecuteOptions& options,
      std::optional<tsl::Future<void>>& returned_future) const override;

  DispatchInfo GetDispatchInfo() const {
    return {
        parameter_device_shapes_,
        output_device_shape_,
        parameter_memory_space_kind_ids_,
        output_memory_space_kind_ids_,
        addressable_devices_,
        addressable_device_logical_ids_,
        device_assignment_,
        parameters_that_may_be_donated_,
        input_buffer_sizes_in_bytes_,
    };
  }

  absl::string_view name() const override {
    if (extras_) {
      return extras_->name;
    }
    return GetExecutable()->name();
  }
  int num_partitions() const override {
    if (extras_) {
      return extras_->num_partitions;
    }
    return GetExecutable()->num_partitions();
  }
  int num_replicas() const override {
    if (extras_) {
      return extras_->num_replicas;
    }
    return GetExecutable()->num_replicas();
  }
  absl::StatusOr<std::vector<std::shared_ptr<const PjRtLayout>>>
  GetParameterLayouts() const override {
    if (extras_) {
      return extras_->parameter_layouts;
    }
    return GetExecutable()->GetParameterLayouts();
  }
  absl::StatusOr<std::vector<std::shared_ptr<const PjRtLayout>>>
  GetOutputLayouts() const override {
    if (extras_) {
      return extras_->output_layouts;
    }
    return GetExecutable()->GetOutputLayouts();
  }
  std::optional<std::vector<OpSharding>> GetOutputShardings() const override {
    if (extras_) {
      return extras_->output_shardings;
    }
    return GetExecutable()->GetOutputShardings();
  }
  std::optional<std::vector<OpSharding>> GetParameterShardings()
      const override {
    if (extras_) {
      return extras_->parameter_shardings;
    }
    return GetExecutable()->GetParameterShardings();
  }
  absl::StatusOr<std::vector<std::vector<absl::string_view>>>
  GetParameterMemoryKinds() const override {
    if (extras_) {
      return std::vector<std::vector<absl::string_view>>(
          {extras_->parameter_memory_kinds});
    }
    return GetExecutable()->GetParameterMemoryKinds();
  }
  absl::StatusOr<std::vector<std::vector<absl::string_view>>>
  GetOutputMemoryKinds() const override {
    if (extras_) {
      return std::vector<std::vector<absl::string_view>>(
          {extras_->output_memory_kinds});
    }
    return GetExecutable()->GetOutputMemoryKinds();
  }
  absl::StatusOr<std::string> FingerprintExecutable() const override {
    if (extras_) {
      return extras_->fingerprint;
    }
    return GetExecutable()->FingerprintExecutable();
  }

  // Invoked once per device at the top of ExecuteLaunch (phase 2 of the
  // two-phase launch). The hook must be thread-safe: it may be called
  // concurrently from per-device launch threads. Must not be set concurrently
  // with Execute. Intended for tests that need to observe which devices reach
  // phase 2.
  void SetExecuteLaunchHookForTesting(std::function<void(PjRtDevice*)> hook) {
    execute_launch_hook_ = std::move(hook);
  }

  absl::StatusOr<std::unique_ptr<PjRtExecutableAbiVersion>> GetAbiVersion()
      const override {
    return GetExecutable()->GetAbiVersion();
  }

  const DispatchInfo::InputHloSnapshotBits* input_hlo_snapshot_bits() const {
    return input_hlo_snapshot_bits_.get();
  }

 protected:
  // Execute is split into Prepare and Launch.
  // Prepare can fail and be retried, while Launch is guaranteed to succeed.
  struct ExecuteOptionsOverride {
    ExecuteOptions options;
    std::vector<std::vector<SendCallback>> send_callbacks;
    std::vector<std::vector<RecvCallback>> recv_callbacks;
  };

  struct ExecuteLaunchArgs {
    PjRtDevice* device;
    std::unique_ptr<PjRtRawLoadedExecutable> executable;
    absl::InlinedVector<PjRtRawBufferRef, 4> input_buffers;
    absl::InlinedVector<CommonPjRtBuffer::ScopedHold, 4> device_buffers;
    PjRtDeviceEventRefVector extra_deps;
    PjRtDeviceEventRefVector control_deps;
    absl::InlinedVector<PjRtRawBufferRef, 4> output_leaf_buffers;
    std::optional<Shape> output_device_shape_override;
    bool is_predetermined_error;
    const ExecuteOptions* options;
    std::unique_ptr<ExecuteOptionsOverride> options_override;
  };

  using DeviceAndAssignment = PjRtExecutableLoadState::DeviceAndAssignment;

  virtual absl::StatusOr<std::unique_ptr<PjRtRawLoadedExecutable>>
  LoadRawExecutable(const ExecuteOptions& options, size_t host_callback_idx,
                    xla::RunId run_id, DeviceAndAssignment device_and_assign,
                    int attempt) const {
    return load_state_->LoadRawExecutable(
        executable_, options, host_callback_idx, run_id,
        std::move(device_and_assign), attempt);
  }

  // Returns a sorted list of the parameters that may be donated as a
  // side-effect of the execution. Derived classes may use custom logic.
  absl::Span<int const> ParametersThatMayBeDonated() const;

  virtual const HloInputOutputAliasConfig& input_output_alias_config() const {
    if (extras_) {
      return extras_->input_output_alias_config;
    }
    auto hlo_module = GetExecutable()->GetHloModule();
    CHECK_OK(hlo_module.status());
    return (*hlo_module)->input_output_alias_config();
  }

  // Checks that the input buffers passed in by the user have the correct size
  // on device for the compiled program.
  absl::Status CheckBufferCompatibilities(
      const ExecuteOptions& options,
      absl::Span<const PjRtRawBufferRef> input_buffers,
      absl::Span<PjRtBuffer* const> argument_handles) const;

  absl::Status ExecutePrepare(ExecuteLaunchArgs& launch_args,
                              absl::Span<PjRtBuffer* const> argument_handles,
                              xla::RunId run_id, int replica, int partition,
                              const ExecuteOptions& options,
                              size_t host_callback_idx, PjRtDevice* device,
                              int attempt) const;

  // Run Prepare and Launch phases on a single device.
  absl::StatusOr<Result> ExecuteHelperOnSingleDevice(
      absl::Span<PjRtBuffer* const> argument_handles, xla::RunId run_id,
      int replica, int partition, const ExecuteOptions& options,
      bool fill_future, PjRtDevice* device,
      std::vector<CommonPjRtBuffer::DonatedBufferInfo>* donated_buffer_infos =
          nullptr) const;

  absl::Status ExecutePrepareWithOomRetries(
      std::optional<ExecuteLaunchArgs>& launch_args,
      absl::Span<PjRtBuffer* const> argument_handles, xla::RunId run_id,
      int replica, int partition, const ExecuteOptions& options,
      size_t host_callback_idx, PjRtDevice* device) const;

  absl::StatusOr<Result> ExecuteLaunch(
      ExecuteLaunchArgs& launch_args, bool fill_future,
      std::vector<CommonPjRtBuffer::DonatedBufferInfo>* donated_buffer_infos =
          nullptr) const;

  absl::StatusOr<std::vector<std::unique_ptr<PjRtBuffer>>> ExecuteShardedImpl(
      absl::Span<PjRtBuffer* const> argument_handles, PjRtDevice* device,
      const ExecuteOptions& options,
      std::optional<tsl::Future<void>>& returned_future, bool fill_future,
      std::vector<CommonPjRtBuffer::DonatedBufferInfo>* donated_buffer_infos =
          nullptr) const;

  absl::StatusOr<std::vector<std::unique_ptr<PjRtBuffer>>> ExecutePortableImpl(
      absl::Span<PjRtBuffer* const> argument_handles, PjRtDevice* device,
      const ExecuteOptions& options,
      std::optional<tsl::Future<void>>& returned_future, bool fill_future,
      std::vector<CommonPjRtBuffer::DonatedBufferInfo>* donated_buffer_infos =
          nullptr) const;

  // Wraps `output_buffers` into a `ResultWithDonationRecovery` whose
  // `recovery_future` is driven by `execution_future` (the completion future of
  // the launched execution) and `donated_buffer_infos`.
  ResultWithDonationRecovery MakeResultWithDonationRecovery(
      std::vector<std::unique_ptr<PjRtBuffer>> output_buffers,
      std::vector<CommonPjRtBuffer::DonatedBufferInfo> donated_buffer_infos,
      const tsl::Future<void>& execution_future) const;

  CommonPjRtClient* client_;
  // Parameter shapes.
  std::vector<Shape> parameter_device_shapes_;
  // A sorted vector of parameters that have any aliased buffers and thus may
  // be donated when executing the computation.
  std::vector<int> parameters_that_may_be_donated_;
  // Result layouts (device shapes).
  std::shared_ptr<const Shape> output_device_shape_;
  // memory_space()->kind_id() for each parameter buffer. May be empty for
  // executables that do not require strict memory space compatibility.
  std::vector<int> parameter_memory_space_kind_ids_;
  // memory_space()->kind_id() for each output buffer.
  std::vector<int> output_memory_space_kind_ids_;
  // Size on device of each leaf buffer of the compiled program, cached here
  // for performance reasons.
  std::vector<int64_t> input_buffer_sizes_in_bytes_;
  // addressable_devices_[i] is the Device to which
  // addressable_device_logical_ids_[i] is assigned. shared_ptrs instead of
  // unique_ptrs to play well with the Python bindings (see xla.cc).
  std::vector<PjRtDevice*> addressable_devices_;
  // The replica and partition indices of device_assignment_ to be run by this
  // client. On single-host platforms without partitioning, this is all
  // replicas (i.e. addressable_device_logical_ids_[i] = (i, 0)), but this may
  // not be the case on multi-host platforms. If there are 4 replicas and 2
  // partitions on a single host platform, size of
  // addressable_device_logical_ids_ is 4*2 = 8.
  std::vector<LogicalDeviceIds> addressable_device_logical_ids_;

  std::shared_ptr<DeviceAssignment> device_assignment_;

  std::unique_ptr<DispatchInfo::Extras> extras_;

  std::function<void(PjRtDevice*)> execute_launch_hook_;

  std::unique_ptr<DispatchInfo::InputHloSnapshotBits> input_hlo_snapshot_bits_;
  bool dump_hlo_snapshots_ = false;
  std::unique_ptr<DebugOptions> snapshot_debug_options_;

  tsl::AsyncValueRef<PjRtExecutable> executable_;
  PjRtExecutableLoadStateRef load_state_;
};

class CommonPjRtRawBufferImpl : public PjRtRawBuffer {
 public:
  struct HostToDeviceChunk {
    // Source bytes in host memory.
    absl::Span<const uint8_t> data;

    // Destination byte offset in this raw buffer.
    int64_t device_offset;
  };

  struct DeviceToHostChunk {
    // Destination bytes in host memory.
    absl::Span<uint8_t> data;

    // Source byte offset in this raw buffer.
    int64_t device_offset;
  };

  Future<> CopyRawHostToDevice(const void* src, int64_t offset,
                               int64_t transfer_size) override;

  Future<> CopyRawDeviceToHost(void* dst, int64_t offset,
                               int64_t transfer_size) override;

  // Copies host `chunks` into this buffer at each chunk's `device_offset`
  // after `dependencies` and `control_deps` become ready, or returns
  // `std::nullopt` if batched chunk copies are not supported. Errors in
  // `dependencies` fail the copy; errors in `control_deps` are ignored. Each
  // chunk's device range must be within bounds; device ranges may be in any
  // order and leave gaps, but must not overlap. The caller must keep the memory
  // referenced by `chunks` alive until the returned event completes.
  virtual std::optional<absl::StatusOr<PjRtDeviceEventRef>>
  CopyChunksFromHostToDeviceAndReturnEvent(
      absl::Span<const HostToDeviceChunk> chunks,
      PjRtDeviceEventRefVector dependencies,
      PjRtDeviceEventRefVector control_deps) {
    return std::nullopt;
  }

  // Copies from this buffer at each chunk's `device_offset` into host `chunks`
  // after `dependencies` and `control_deps` become ready, or returns
  // `std::nullopt` if batched chunk copies are not supported. Errors in
  // `dependencies` fail the copy; errors in `control_deps` are ignored. Each
  // chunk's device range must be within bounds; device ranges may be in any
  // order, leave gaps, and overlap, while destination host ranges must not
  // overlap. The caller must keep the memory referenced by `chunks` alive until
  // the returned event completes.
  virtual std::optional<absl::StatusOr<PjRtDeviceEventRef>>
  CopyChunksFromDeviceToHostAndReturnEvent(
      absl::Span<const DeviceToHostChunk> chunks,
      PjRtDeviceEventRefVector dependencies,
      PjRtDeviceEventRefVector control_deps) {
    return std::nullopt;
  }

  // Records any lazily created allocation event for this buffer on the calling
  // thread before deferring a transfer, so the deferred transfer does not pick
  // up a false dependency on work enqueued in the meantime.
  virtual void MaterializeAllocationEvent() {}

  void ScheduleCopyTo(
      PjRtDeviceEventRefVector transfer_dependency_events,
      PjRtDeviceEventRefVector control_deps, PjRtRawBufferRef dst_raw_buffer,
      PjRtDeviceEventPromiseRef definition_event_promise,
      PjRtDeviceEventPromiseRef src_usage_event_promise,
      absl::AnyInvocable<void(absl::Status) &&> allocation_event) override;

  void ScheduleCopySliceTo(
      PjRtDeviceEventRefVector transfer_dependency_events,
      const StridedGather& gather, PjRtRawBufferRef dst_raw_buffer,
      PjRtDeviceEventPromiseRef definition_event_promise,
      PjRtDeviceEventPromiseRef src_usage_event_promise,
      absl::AnyInvocable<void(absl::Status) &&> allocation_event) override;

  void ScheduleUpdateSlice(
      PjRtDeviceEventRefVector transfer_dependency_events,
      PjRtDeviceEventRefVector control_deps, const StridedGather& gather,
      PjRtRawBufferRef src_raw_buffer,
      PjRtDeviceEventPromiseRef definition_event_promise,
      PjRtDeviceEventPromiseRef src_usage_event_promise) override;
};

// TODO(parkers): Merge everything here into CommonPjRtBuffer.
class CommonPjRtBufferImpl : public CommonPjRtBuffer {
 public:
  CommonPjRtBufferImpl(
      std::shared_ptr<const Shape> on_device_shape,
      std::unique_ptr<AbstractTrackedDeviceBuffer> tracked_device_buffer,
      PjRtMemorySpace* memory_space);

  ~CommonPjRtBufferImpl() override;

  CommonPjRtBufferImpl(const CommonPjRtBufferImpl&) = delete;
  CommonPjRtBufferImpl(CommonPjRtBufferImpl&&) = delete;
  CommonPjRtBufferImpl& operator=(const CommonPjRtBufferImpl&) = delete;
  CommonPjRtBufferImpl& operator=(CommonPjRtBufferImpl&&) = delete;

  const Shape& on_device_shape() const override { return *on_device_shape_; }
  ABSL_DEPRECATED(
      "Buffers are associated with memories. Use memory_space() instead when "
      "possible.")
  PjRtDevice* device() const override;
  CommonPjRtClient* client() const override;
  PjRtMemorySpace* memory_space() const override { return memory_space_; }

  absl::StatusOr<size_t> GetOnDeviceSizeInBytes() const override;

  absl::StatusOr<std::unique_ptr<ExternalReference>>
  ReleaseDeviceMemoryOwnership(bool wait_for_operations_to_complete) override;

  absl::StatusOr<std::unique_ptr<PjRtBuffer>> DonateWithControlDependency(
      Future<> dependency) override;

  absl::StatusOr<std::unique_ptr<PjRtBuffer>> DonateToExternalWrite(
      absl::FunctionRef<Future<>(PjRtRawBufferRef raw, Future<> writable)> cb)
      override;

  Future<> GetReadyFuture() override;

  // The implementation of logical_on_device_shape may involve a blocking
  // device to host transfer to read the metadata of dynamic shape.
  absl::StatusOr<Shape> logical_on_device_shape() override;

  void CopyToRemoteDevice(Future<std::string> serialized_descriptor,
                          RemoteSendCallback on_done) override;

  absl::StatusOr<std::unique_ptr<PjRtBuffer>> Bitcast(
      xla::PrimitiveType element_type, absl::Span<const int64_t> dims,
      const Layout* device_layout) override;

  absl::StatusOr<std::unique_ptr<PjRtBuffer>> CopySlice(
      const StridedGather& gather, const xla::Shape& dst_shape,
      PjRtMemorySpace* dst_memory_space) override;

  absl::StatusOr<std::unique_ptr<PjRtBuffer>> UpdateSlice(
      const StridedGather& gather, PjRtBuffer* slice) override;

  absl::StatusOr<std::unique_ptr<PjRtBuffer>> CopyToMemorySpace(
      PjRtMemorySpace* dst_memory_space) override;
  absl::StatusOr<std::unique_ptr<PjRtBuffer>> CopyToMemorySpace(
      PjRtBuffer* donated_dst) override;
  absl::StatusOr<std::unique_ptr<PjRtBuffer>> CopyToMemorySpace(
      PjRtMemorySpace* dst_memory_space,
      std::optional<PjRtRawBufferRef> donated_dst);

  // Acquires a `CopySource` read handle for a direct same-client copy without
  // layout conversion or host literal fallback; see
  // `CommonPjRtClient::CopyDestination` for supported copies and dispatch
  // ordering. May be called multiple times; this buffer may then be used,
  // donated, or deleted without invalidating the handle.
  absl::StatusOr<CommonPjRtClient::CopySource> CreateCopySource();

  // This behaves like CopyToMemorySpace for same-client memory space pairs
  // which require no layout changes.
  absl::StatusOr<std::unique_ptr<PjRtBuffer>> DirectCopyToMemorySpace(
      PjRtMemorySpace* dst_memory_space,
      std::optional<PjRtRawBufferRef> donated_dst = std::nullopt);
  absl::StatusOr<std::unique_ptr<PjRtBuffer>> DirectCopyToMemorySpace(
      PjRtBuffer* donated_dst);

  absl::StatusOr<std::unique_ptr<PjRtBuffer>> CopyToCpuMemorySpace(
      xla::Shape shape, PjRtMemorySpace* dst_memory_space);

  absl::StatusOr<std::unique_ptr<PjRtBuffer>> CopyFromCpuToMemorySpace(
      xla::Shape shape, PjRtMemorySpace* dst_memory_space,
      PjRtBuffer* donated_dst = nullptr);

  absl::StatusOr<std::unique_ptr<PjRtBuffer>>
  CopyToMemorySpaceFallbackThroughLiteral(PjRtMemorySpace* dst_memory_space);

  absl::StatusOr<std::unique_ptr<PjRtBuffer>>
  CopyToMemorySpaceSyncThroughLiteral(PjRtMemorySpace* dst_memory_space);

  using PjRtBuffer::ToLiteralSync;
  Future<> ToLiteral(MutableLiteralBase* literal) override;
  Future<> LazyToLiteral(
      absl::AnyInvocable<Future<MutableLiteralBase*>() &&> generator) override;

  absl::StatusOr<PjRtRawBufferRef> CreateRawAliasOfBuffer();

  absl::StatusOr<std::unique_ptr<ExternalReference>> AcquireExternalReference()
      override;

  Future<> CopyRawToHost(void* dst, int64_t offset,
                         int64_t transfer_size) override;

  Future<> CopyRawToHostFuture(Future<void*> dst, int64_t offset,
                               int64_t transfer_size) override;

  absl::StatusOr<std::unique_ptr<RawBufferUsage>> AcquireRawBufferUsage()
      override;

  void Delete() override;

  bool IsOnCpu() const override;

 protected:
  // Shared implementation for ToLiteral and LazyToLiteral. If `literal` is
  // null, will call the function in the generator.
  Future<> ToLiteralImpl(
      MutableLiteralBase* literal,
      absl::AnyInvocable<Future<MutableLiteralBase*>() &&> generator);

 private:
  friend class CommonPjRtClient;

  std::shared_ptr<const Shape> on_device_shape_;
};

// A common base class for PjRtDevice implementations that delegate to
// CommonPjRtClient.
class CommonPjRtDevice : public PjRtDevice {
 public:
  CommonPjRtDevice() = default;
  CommonPjRtDevice(std::unique_ptr<PjRtDeviceDescription> description,
                   LocalDeviceId local_device_id = LocalDeviceId(-1),
                   LocalChipId local_hardware_id = LocalChipId(-1),
                   bool is_addressable = true,
                   CommonPjRtClient* client = nullptr)
      : client_(client),
        description_(std::move(description)),
        local_device_id_(local_device_id),
        local_hardware_id_(local_hardware_id),
        is_addressable_(is_addressable) {}

  explicit CommonPjRtDevice(CommonPjRtClient* client) : client_(client) {}
  ~CommonPjRtDevice() override = default;

  // Must set client exactly once.
  virtual void SetClient(PjRtClient* client);

  CommonPjRtClient* client() const override { return client_; }

  const PjRtDeviceDescription& description() const override {
    CHECK(description_ != nullptr);
    return *description_;
  }

  bool IsAddressable() const override { return is_addressable_; }

  LocalDeviceId local_device_id() const override { return local_device_id_; }

  LocalChipId local_hardware_id() const override { return local_hardware_id_; }

  const absl::flat_hash_map<std::string, PjRtDeviceAttribute>& Attributes()
      const override {
    if (!attributes_.empty()) {
      return attributes_;
    }
    return description().Attributes();
  }

  void SetAttributes(
      absl::flat_hash_map<std::string, PjRtDeviceAttribute> attributes) {
    attributes_ = std::move(attributes);
  }

  // Return `platform_id` from client.
  PjRtPlatformId platform_id() const;

  // Return `platform_name` from client.
  absl::string_view platform_name() const;

  absl::Status TransferToInfeed(const LiteralSlice& literal) override;

  absl::Status TransferFromOutfeed(MutableBorrowingLiteral literal) override;

  void AttachMemorySpace(PjRtMemorySpace* memory_space,
                         bool is_default = false);

  absl::Span<PjRtMemorySpace* const> memory_spaces() const override;

  absl::StatusOr<PjRtMemorySpace*> default_memory_space() const override;

  absl::StatusOr<PjRtMemorySpace*> memory_space_by_kind(
      absl::string_view memory_space_kind) const override;

  absl::StatusOr<PjRtMemorySpace*> memory_space_by_kind_id(int id) const;

  std::unique_ptr<ScopedAsyncTrackingEvent> CreateAsyncTrackingEvent(
      absl::string_view description) const override;

  absl::StatusOr<bool> PoisonExecution(int32_t launch_id,
                                       absl::Status error) override;

  absl::StatusOr<std::intptr_t> GetStreamForExternalReadyEvents()
      const override;

  absl::StatusOr<tsl::AllocatorStats> GetAllocatorStats() const override;

  absl::Status ClearMemoryStats() override;

 protected:
  PjRtDeviceDescription* description_ptr() { return description_.get(); }
  const PjRtDeviceDescription* description_ptr() const {
    return description_.get();
  }

 private:
  CommonPjRtClient* client_ = nullptr;
  std::unique_ptr<PjRtDeviceDescription> description_;
  LocalDeviceId local_device_id_ = LocalDeviceId(-1);
  LocalChipId local_hardware_id_ = LocalChipId(-1);
  bool is_addressable_ = false;
  absl::flat_hash_map<std::string, PjRtDeviceAttribute> attributes_;

  absl::InlinedVector<PjRtMemorySpace*, 1> memory_spaces_;
  absl::flat_hash_map<int, PjRtMemorySpace*> memory_spaces_by_id_;
  PjRtMemorySpace* default_memory_space_ = nullptr;
};

}  // namespace xla

#endif  // XLA_PJRT_COMMON_PJRT_CLIENT_H_
