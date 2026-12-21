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

#ifndef XLA_PJRT_RAW_PJRT_CLIENT_H_
#define XLA_PJRT_RAW_PJRT_CLIENT_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/container/inlined_vector.h"
#include "absl/functional/any_invocable.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/executable_run_options.h"
#include "xla/future.h"
#include "xla/literal.h"
#include "xla/pjrt/async_work_runner.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_raw_client.h"
#include "xla/pjrt/device_event.h"
#include "xla/pjrt/distributed/coordination/coordination_service.pb.h"
#include "xla/pjrt/host_memory_allocator.h"
#include "xla/pjrt/pjrt_abi_version.h"
#include "xla/pjrt/pjrt_common.h"
#include "xla/pjrt/pjrt_device_dimensions.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/raw_buffer.h"
#include "xla/pjrt/scoped_async_tracking_event.h"
#include "xla/runtime/device_id.h"
#include "xla/tsl/concurrency/async_value_ref.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/tsl/framework/allocator.h"
#include "tsl/platform/numa.h"

namespace xla {

// Tracks device and client events for profiling and debugging.
class PjRtEventTracker {
 public:
  virtual ~PjRtEventTracker() = default;

  virtual void TrackAllocationEvent(
      PJRT_Memory* memory_space, const tsl::AsyncValueRef<bool>& event,
      const std::optional<std::string>& debug_info) = 0;

  virtual void TrackFuture(PJRT_Memory* memory_space,
                           absl::string_view debug_info,
                           const Future<>& future) = 0;

  // Replaces the description of a previously tracked `device_event`. Ignored if
  // `device_event` is already available.
  virtual void SetEventDescription(PJRT_Memory* memory_space,
                                   PjRtDeviceEventPtr device_event,
                                   absl::string_view description) = 0;

  virtual void AppendDescriptionToEvent(
      PJRT_Memory* memory_space, PjRtDeviceEventPtr device_event,
      absl::string_view description,
      absl::Span<const PjRtDeviceEventPtr> waiters) = 0;

  virtual void AddEventDependencies(
      PJRT_Memory* memory_space, PjRtDeviceEventPtr device_event,
      absl::Span<const PjRtDeviceEventRef> dependencies) = 0;

  virtual void AddEventDependencies(PJRT_Memory* memory_space,
                                    PjRtDeviceEventPtr device_event,
                                    PjRtDeviceEventSpan dependencies) = 0;

  virtual void RegisterClientThreadWait(PJRT_Memory* memory_space,
                                        tsl::RCReference<tsl::AsyncValue> event,
                                        absl::string_view description) = 0;

  virtual void RegisterClientThreadWait(PJRT_Memory* memory_space,
                                        PjRtDeviceEventPtr device_event,
                                        absl::string_view description) = 0;
};

// Represents the launch state for a loaded executable. This state must be
// reconstructed each time we want to launch the executable.
class PjRtRawLoadedExecutable {
 public:
  virtual ~PjRtRawLoadedExecutable() = default;

  struct RawExecuteResult {
    // Returns the event that defines the result buffer at `result_index`. Raw
    // clients can provide an event for each result to make it available before
    // the executable finishes. Results without an individual event fall back to
    // `primary_execute_event`, which is sequenced after the whole executable.
    PjRtDeviceEventRef definition_event(size_t result_index) const {
      if (result_index < result_definition_events.size() &&
          result_definition_events[result_index]) {
        return result_definition_events[result_index];
      }
      return primary_execute_event;
    }

    std::optional<tsl::Future<>> future;
    PjRtDeviceEventRef primary_execute_event;
    std::vector<PjRtDeviceEventRef> result_definition_events;
    absl::Status inline_status;
  };

  virtual RawExecuteResult Execute(const ExecuteOptions& options,
                                   absl::Span<const PjRtRawBufferRef> inputs,
                                   absl::Span<const PjRtRawBufferRef> results,
                                   PjRtDeviceEventRefVector extra_deps,
                                   PjRtDeviceEventRefVector control_deps,
                                   bool is_predetermined_error,
                                   bool fill_future) && = 0;
};

// Represents state associated with a loaded executable that persists across
// raw executable launches.
class PjRtExecutableLoadStateInterface;
using PjRtExecutableLoadStateRef =
    tsl::RCReference<PjRtExecutableLoadStateInterface>;

class PjRtExecutableLoadStateInterface : public PJRT_ExecutableLoadState {
 public:
  struct DeviceAndAssignment {
    PJRT_Memory* default_memory_space = nullptr;
    LocalDeviceId local_device_id;
    GlobalDeviceId global_device_id;
    int process_index;
    std::optional<int32_t> slice_id;
    int replica;
    int partition;
  };

  void AddRef();
  void DropRef();

  void Delete();
  bool IsDeleted() const;
  absl::Status ClearExecutionState();

  absl::Status Preload(PjRtExecutableInterface* executable);
  absl::Status SetupMultiSliceConfig(
      PjRtExecutableInterface* executable,
      const MultiSliceConfigInterface* multi_slice_config) const;
  absl::StatusOr<std::unique_ptr<PjRtRawLoadedExecutable>> LoadRawExecutable(
      tsl::AsyncValueRef<PjRtExecutable> executable,
      const ExecuteOptions& options, size_t host_callback_idx,
      xla::RunId run_id, DeviceAndAssignment device_and_assign, int attempt);

  template <typename T>
  T* down_cast();

  template <typename T>
  const T* down_cast() const;
};

class PjRtExecutableLoadState
    : public PjRtExecutableLoadStateInterface,
      public tsl::ReferenceCounted<PjRtExecutableLoadState> {
 public:
  using tsl::ReferenceCounted<PjRtExecutableLoadState>::AddRef;
  using tsl::ReferenceCounted<PjRtExecutableLoadState>::DropRef;
  PjRtExecutableLoadState();
  virtual ~PjRtExecutableLoadState() = default;

  virtual void Delete() = 0;
  virtual bool IsDeleted() const = 0;

  virtual absl::Status ClearExecutionState() { return absl::OkStatus(); }

  virtual absl::Status Preload(PjRtExecutableInterface* executable) {
    return absl::OkStatus();
  }

  virtual absl::Status SetupMultiSliceConfig(
      PjRtExecutableInterface* executable,
      const MultiSliceConfigInterface* multi_slice_config) const {
    return absl::OkStatus();
  }

  virtual absl::StatusOr<std::unique_ptr<PjRtRawLoadedExecutable>>
  LoadRawExecutable(tsl::AsyncValueRef<PjRtExecutable> executable,
                    const ExecuteOptions& options, size_t host_callback_idx,
                    xla::RunId run_id, DeviceAndAssignment device_and_assign,
                    int attempt) = 0;

 private:
  friend class PjRtExecutableLoadStateInterface;
  static const PJRT_ExecutableLoadState_FunctionTable kLoadStateVtable;
};

class PjRtOnceCallbackInterface;

struct PjRtOnceCallbackDeleter {
  PjRtOnceCallbackDeleter() = default;
  template <typename T>
  PjRtOnceCallbackDeleter(  // NOLINT(google-explicit-constructor)
      std::default_delete<T>) {}
  void operator()(PjRtOnceCallbackInterface* cb) const;
};
using PjRtOnceCallbackRef =
    std::unique_ptr<PjRtOnceCallbackInterface, PjRtOnceCallbackDeleter>;

class PjRtOnceCallbackInterface : public PJRT_OnceCallback {
 public:
  static void Invoke(PjRtOnceCallbackRef cb);
};

PjRtOnceCallbackRef MakeOnceCallback(absl::AnyInvocable<void() &&> cb);
absl::AnyInvocable<void() &&> ToAnyInvocable(PjRtOnceCallbackRef cb);

class PjRtFulfillAliasRawBufferCallbackInterface;

struct PjRtFulfillAliasRawBufferCallbackDeleter {
  PjRtFulfillAliasRawBufferCallbackDeleter() = default;
  template <typename T>
  // NOLINTNEXTLINE(google-explicit-constructor)
  PjRtFulfillAliasRawBufferCallbackDeleter(std::default_delete<T>) {}
  void operator()(PjRtFulfillAliasRawBufferCallbackInterface* cb) const;
};
using PjRtFulfillAliasRawBufferCallbackRef =
    std::unique_ptr<PjRtFulfillAliasRawBufferCallbackInterface,
                    PjRtFulfillAliasRawBufferCallbackDeleter>;

class PjRtFulfillAliasRawBufferCallbackInterface
    : public PJRT_FulfillAliasRawBufferCallback {
 public:
  static absl::Status FulfillBuffer(PjRtFulfillAliasRawBufferCallbackRef cb,
                                    PjRtRawBufferRef buffer);
  static void FulfillError(PjRtFulfillAliasRawBufferCallbackRef cb,
                           absl::Status error);
};

PjRtFulfillAliasRawBufferCallbackRef MakeFulfillAliasRawBufferCallback(
    absl::AnyInvocable<absl::Status(absl::StatusOr<PjRtRawBufferRef>) &&> cb);

class PjRtAsyncWorkRunnerInterface;

struct PjRtAsyncWorkRunnerDeleter {
  PjRtAsyncWorkRunnerDeleter() = default;
  template <typename T>
  PjRtAsyncWorkRunnerDeleter(  // NOLINT(google-explicit-constructor)
      std::default_delete<T>) {}
  void operator()(PjRtAsyncWorkRunnerInterface* runner) const;
};
using PjRtAsyncWorkRunnerRef =
    std::unique_ptr<PjRtAsyncWorkRunnerInterface, PjRtAsyncWorkRunnerDeleter>;

class PjRtAsyncWorkRunnerInterface : public PJRT_AsyncWorkRunner {
 public:
  void Execute(PjRtOnceCallbackRef task);

  template <typename F,
            std::enable_if_t<
                !std::is_same_v<std::decay_t<F>, PjRtOnceCallbackRef>, int> = 0>
  void Execute(F&& task) {
    struct Holder : PjRtOnceCallbackInterface {
      explicit Holder(std::decay_t<F> fn) : fn(std::move(fn)) {}
      std::decay_t<F> fn;
    };
    static constexpr PJRT_OnceCallback_FunctionTable kVtable = {
        /*struct_size=*/PJRT_OnceCallback_FunctionTable_STRUCT_SIZE,
        /*instance_size=*/sizeof(Holder),
        /*extension_start=*/nullptr,
        /*invoke=*/
        +[](PJRT_OnceCallback* callback) {
          std::unique_ptr<Holder> holder(static_cast<Holder*>(callback));
          std::move(holder->fn)();
        },
        /*destroy=*/
        +[](PJRT_OnceCallback* callback) {
          delete static_cast<Holder*>(callback);
        },
    };
    auto holder = std::make_unique<Holder>(std::forward<F>(task));
    holder->vtable = &kVtable;
    Execute(PjRtOnceCallbackRef(std::move(holder)));
  }

  // Returns the underlying C++ AsyncWorkRunner* if this runner wraps one, or
  // nullptr if backed by a foreign C-API implementation.
  AsyncWorkRunner* AsAsyncWorkRunner() const;
};

PjRtAsyncWorkRunnerRef WrapAsyncWorkRunner(AsyncWorkRunner* runner);

class PjRtHostMemoryAllocatorInterface;

struct PjRtHostMemoryAllocatorDeleter {
  PjRtHostMemoryAllocatorDeleter() = default;
  template <typename T>
  PjRtHostMemoryAllocatorDeleter(  // NOLINT(google-explicit-constructor)
      std::default_delete<T>) {}
  void operator()(PjRtHostMemoryAllocatorInterface* allocator) const;
};
using PjRtHostMemoryAllocatorRef =
    std::unique_ptr<PjRtHostMemoryAllocatorInterface,
                    PjRtHostMemoryAllocatorDeleter>;

class PjRtHostMemoryAllocatorInterface : public PJRT_HostMemoryAllocator {
 public:
  HostMemoryAllocator::OwnedPtr Allocate(
      size_t size, const HostMemoryAllocator::AllocateOptions& options = {});

  // Returns the underlying C++ HostMemoryAllocator* if this allocator wraps
  // one, or nullptr if backed by a foreign C-API implementation.
  HostMemoryAllocator* AsHostMemoryAllocator() const;
};

PjRtHostMemoryAllocatorRef WrapHostMemoryAllocator(
    HostMemoryAllocator* allocator);

class PjRtRawClientInterface;

struct PjRtRawClientDeleter {
  PjRtRawClientDeleter() = default;
  template <typename T>
  PjRtRawClientDeleter(  // NOLINT(google-explicit-constructor)
      std::default_delete<T>) {}
  void operator()(PjRtRawClientInterface* client) const;
};
using PjRtRawClientRef =
    std::unique_ptr<PjRtRawClientInterface, PjRtRawClientDeleter>;

class PjRtRawClientInterface : public PJRT_RawClient {
 public:
  using PjRtFulfillAsyncExecutableCallback = absl::AnyInvocable<void(
      absl::StatusOr<tsl::AsyncValueRef<PjRtExecutable>>) &&>;

  struct CrossHostTransferSpec {
    GlobalDeviceId src_global_device_id;
    GlobalDeviceId dst_global_device_id;
    PjRtRawBufferRef raw_buffer;
    // Source and destination task incarnations, in that order. nullopt when
    // the caller has no GetAliveTasks snapshot.
    // TODO: Revisit making this non-optional once older jaxlib versions
    // are no longer supported and the missing-snapshot fallback in
    // CopyArraysForCrossHost is no longer needed.
    std::optional<std::array<IncarnationId, 2>> incarnations;
  };

  void Quiesce();

  PjRtAsyncWorkRunnerInterface* async_work_runner() const;

  PjRtEventTracker* event_tracker() const;

  bool ShouldCreateAsyncAllocationEvent(int memory_kind_id) const;

  absl::StatusOr<PjRtRawBufferRef> AllocateRawBuffer(
      PJRT_Memory* memory_space, size_t on_device_bytes_count,
      bool retry_on_oom, PjRtDeviceEventRef allocate_after);

  absl::StatusOr<PjRtRawBufferRef> AllocateRawBufferForExecute(
      PJRT_Memory* memory_space, size_t on_device_bytes_count,
      bool retry_on_oom);

  absl::StatusOr<absl::InlinedVector<PjRtRawBufferRef, 4>>
  AllocateRawBuffersForExecute(PJRT_Memory* memory_space,
                               absl::Span<const size_t> on_device_bytes_counts,
                               bool retry_on_oom);

  absl::StatusOr<
      std::pair<PjRtRawBufferRef, PjRtFulfillAliasRawBufferCallbackRef>>
  CreateRawBufferChannel(PJRT_Memory* memory_space,
                         size_t on_device_bytes_count);

  absl::StatusOr<std::pair<PjRtDeviceEventPromiseRef, PjRtDeviceEventRef>>
  CreateLinkedEventPromise(LocalDeviceId local_device_id, int memory_kind_id,
                           absl::string_view debug_info);

  absl::StatusOr<PjRtDeviceEventRef> CreateDeviceEvent(
      LocalDeviceId local_device_id, int memory_kind_id, Future<> dependency);

  absl::StatusOr<PjRtDeviceEventRef> CreateDeviceEventForStream(
      LocalDeviceId local_device_id, std::intptr_t stream);

  absl::Status DmaMap(void* data, size_t size);

  absl::Status DmaUnmap(void* data);

  bool IsDmaMapped(const void* data, int64_t transfer_size) const;

  PjRtHostMemoryAllocatorInterface* GetHostMemoryAllocator() const;

  int GetNumaNode(LocalDeviceId local_device_id) const;

  absl::StatusOr<size_t> GetDeviceAddressAlignment() const;

  size_t GetDmaHostAlignment() const;

  std::optional<size_t> GetDmaSizeAlignment() const;

  void LaunchOnDevice(LocalDeviceId device_id,
                      PjRtOnceCallbackRef execute_fn) const;

  void CallOomHandlers() const;

  bool ShouldRetryOnOom(int attempts, LocalDeviceId local_device_id,
                        PjRtExecutableLoadStateInterface* load_state,
                        absl::Status prepare_status);

  void UpdateGlobalProcessInfo(absl::Span<xla::coordination::TaskInfo> infos);

  void RecordMemoryStats();

  void RecordLinearizeBytes(bool is_h2d, size_t bytes);

  absl::StatusOr<PjRtRawBufferRef> ImportForeignMemory(
      PJRT_Memory* memory_space, void* device_ptr, size_t size,
      PjRtOnceCallbackRef on_delete_callback, bool is_mutable);

  absl::StatusOr<std::unique_ptr<PjRtRuntimeAbiVersion>> RuntimeAbiVersion()
      const;

  tsl::AsyncValueRef<PjRtExecutable> ToAsyncExecutable(
      PjRtExecutableRef executable) const;

  std::pair<tsl::AsyncValueRef<PjRtExecutable>,
            PjRtFulfillAsyncExecutableCallback>
  CreateLinkedExecutablePromise() const;

  absl::StatusOr<PjRtExecutableLoadStateRef> MakeLoadState(
      const LoadOptions& load_options);

  absl::StatusOr<GlobalDeviceId> TranslateSubsliceDeviceId(
      int64_t subslice_device_id, const PjRtExecutableInterface* executable,
      const PjRtDeviceDimensions& computation_origin) const;

  std::unique_ptr<ScopedAsyncTrackingEvent> CreateAsyncTrackingEvent(
      LocalDeviceId local_device_id, absl::string_view description) const;

  absl::StatusOr<bool> PoisonExecution(LocalDeviceId local_device_id,
                                       int32_t launch_id, absl::Status error);

  bool CanRecoverDonation(const absl::Status& status) const;

  absl::Status TransferToInfeed(LocalDeviceId local_device_id,
                                const LiteralSlice& literal);

  absl::Status TransferFromOutfeed(LocalDeviceId local_device_id,
                                   MutableBorrowingLiteral literal);

  absl::Status WaitOnStream(LocalDeviceId local_device_id,
                            PjRtDeviceEventRef event, std::intptr_t stream);

  absl::StatusOr<std::intptr_t> GetStreamForExternalReadyEvents(
      LocalDeviceId local_device_id) const;

  absl::StatusOr<tsl::AllocatorStats> GetAllocatorStats(
      LocalDeviceId local_device_id) const;

  absl::Status ClearMemoryStats(LocalDeviceId local_device_id);

  void ScheduleRemoteSend(LocalDeviceId local_device_id, int memory_kind_id,
                          PjRtRawBufferRef raw_buffer,
                          PjRtDeviceEventRefVector definition_events,
                          PjRtDeviceEventPromiseRef usage_event_promise,
                          Future<std::string> serialized_descriptor,
                          PjRtRawBufferInterface::RemoteSendCallback on_done);

  absl::StatusOr<PjRtDeviceEventRefVector> CrossHostReceiveBuffersInto(
      absl::Span<const PjRtRawBufferRef> buffers,
      PjRtCrossHostRecvNotifier notifier,
      PjRtDeviceEventSpan transfer_dependency_avs);

  absl::StatusOr<PjRtDeviceEventRefVector> CrossHostTransferBuffers(
      PjRtDeviceEventRefVector transfer_dependencies,
      std::vector<CrossHostTransferSpec> transfer_specs);

  template <typename T>
  T* down_cast();

  template <typename T>
  const T* down_cast() const;
};

// PjRtRawClient provides an interface for directly enqueuing fundamental
// operations (d2h, h2d, execute, allocation) in a platform agnostic way.
// These operations are all performed on raw buffers (PjRtRawBuffer) and
// chained through PjRtDeviceEvent dependencies.
class PjRtRawClient : public PjRtRawClientInterface {
 public:
  PjRtRawClient();
  virtual ~PjRtRawClient() = default;

  // Quiesces any background work that may reference the owning
  // CommonPjRtClient before CommonPjRtClient's members are destroyed.
  virtual void Quiesce() {}

  virtual PjRtAsyncWorkRunnerInterface* c_async_work_runner() const = 0;

  // Returns the event tracker for this client, or nullptr if event tracking
  // is not enabled.
  virtual PjRtEventTracker* event_tracker() const { return nullptr; }

  // Returns true if memory allocations for async transfers in `memory_space`
  // should be deferred behind an allocation event.
  virtual bool ShouldCreateAsyncAllocationEvent(int memory_kind_id) const {
    return false;
  }

  // Allocates a raw buffer of a particular size after an optional
  // allocate_after. Backends may support retrying allocation on oom which
  // can be controlled via retry_on_oom.
  virtual absl::StatusOr<PjRtRawBufferRef> AllocateRawBuffer(
      PJRT_Memory* memory_space, size_t on_device_bytes_count,
      bool retry_on_oom, PjRtDeviceEventRef allocate_after) = 0;

  // Allocates a raw buffer of a particular size. Backends may support retrying
  // allocation on oom which can be controlled via retry_on_oom.
  // This is separate from AllocateRawBuffer so that backends can specialize
  // allocating buffers used in the execute path.
  virtual absl::StatusOr<PjRtRawBufferRef> AllocateRawBufferForExecute(
      PJRT_Memory* memory_space, size_t on_device_bytes_count,
      bool retry_on_oom) {
    return AllocateRawBuffer(memory_space, on_device_bytes_count, retry_on_oom,
                             {});
  }

  // Allocates a batch of raw buffers in `memory_space` for the execute path.
  // Per-buffer shape metadata for memory profiling is read from
  // `ScopedMemoryDebugAnnotation::CurrentAnnotation().pending_shape_func(i)`.
  // Each returned buffer has an independent lifetime.
  virtual absl::StatusOr<absl::InlinedVector<PjRtRawBufferRef, 4>>
  AllocateRawBuffersForExecute(PJRT_Memory* memory_space,
                               absl::Span<const size_t> on_device_bytes_counts,
                               bool retry_on_oom);

  // Creates a raw buffer channel. Returns a tuple containing:
  // 1.  A PjRtRawBufferRef which is an alias for a future
  //     raw buffer.
  // 2.  A PjRtFulfillAliasRawBufferCallbackRef to fulfill the alias.
  virtual absl::StatusOr<
      std::pair<PjRtRawBufferRef, PjRtFulfillAliasRawBufferCallbackRef>>
  CreateRawBufferChannel(PJRT_Memory* memory_space,
                         size_t on_device_bytes_count) {
    return absl::UnimplementedError("CreateRawBufferChannel is not supported");
  }

  // Create a linked device-event and device-event-promise such that
  // setting an event into the event promise populates the device-event.
  virtual absl::StatusOr<
      std::pair<PjRtDeviceEventPromiseRef, PjRtDeviceEventRef>>
  CreateLinkedEventPromise(LocalDeviceId local_device_id, int memory_kind_id,
                           absl::string_view debug_info) {
    return absl::UnimplementedError(
        "CreateLinkedEventPromise is not supported");
  }

  // Creates a device event that signals completion of a dependency future.
  virtual absl::StatusOr<PjRtDeviceEventRef> CreateDeviceEvent(
      LocalDeviceId local_device_id, int memory_kind_id,
      Future<> dependency) = 0;

  // Creates a device event that signals completion of work on an external
  // stream.
  virtual absl::StatusOr<PjRtDeviceEventRef> CreateDeviceEventForStream(
      LocalDeviceId local_device_id, std::intptr_t stream) {
    return absl::UnimplementedError(
        "CreateDeviceEventForStream is not supported");
  }

  // Experimental: Maps memory for fast transfers. May have backend specific
  // alignment requirements (most backends will require at least a page).
  virtual absl::Status DmaMap(void* data, size_t size) {
    return absl::UnimplementedError("DmaMap is not supported.");
  }

  // Experimental: Unmaps memory for fast transfers. Caller is responsible to
  // ensure that all data transfers are complete before calling DmaUnmap.
  virtual absl::Status DmaUnmap(void* data) {
    return absl::UnimplementedError("DmaUnmap is not supported.");
  }

  // Returns true if the host memory range [data, data + transfer_size) is
  // already DMA-mapped (e.g. pinned on GPU or in a premapped buffer on TPU).
  virtual bool IsDmaMapped(const void* data, int64_t transfer_size) const {
    return false;
  }

  // Returns the host memory allocator for the client or null if not supported.
  virtual PjRtHostMemoryAllocatorInterface* c_host_memory_allocator() const {
    return nullptr;
  }

  virtual int GetNumaNode(LocalDeviceId local_device_id) const {
    return tsl::port::kNUMANoAffinity;
  }

  // Returns the required alignment for device memory addresses when slicing.
  virtual absl::StatusOr<size_t> GetDeviceAddressAlignment() const {
    return absl::UnimplementedError(
        "GetDeviceAddressAlignment is not implemented.");
  }

  // Returns the required byte alignment for host memory when performing DMA.
  virtual size_t GetDmaHostAlignment() const { return 1; }

  // Returns the required byte alignment for transfer sizes when performing DMA,
  // or nullopt if unpadded DMA transfers are not supported.
  virtual std::optional<size_t> GetDmaSizeAlignment() const { return 1; }

  virtual void LaunchOnDevice(LocalDeviceId device_id,
                              PjRtOnceCallbackRef execute_fn) const {
    c_async_work_runner()->Execute(std::move(execute_fn));
  }

  // Backend specific handlers for when an oom is detected during execute.
  virtual void CallOomHandlers() const {}

  virtual bool ShouldRetryOnOom(int attempts, LocalDeviceId local_device_id,
                                PjRtExecutableLoadStateInterface* load_state,
                                absl::Status prepare_status) {
    return false;
  }

  virtual void UpdateGlobalProcessInfo(
      absl::Span<xla::coordination::TaskInfo> infos) {
    LOG(WARNING) << "UpdateGlobalProcessInfo is not supported.";
  }

  virtual void RecordMemoryStats() {}

  virtual void RecordLinearizeBytes(bool is_h2d, size_t bytes) {}

  // Imports foreign memory as a raw buffer.
  virtual absl::StatusOr<PjRtRawBufferRef> ImportForeignMemory(
      PJRT_Memory* memory_space, void* device_ptr, size_t size,
      PjRtOnceCallbackRef on_delete_callback, bool is_mutable) = 0;

  virtual absl::StatusOr<std::unique_ptr<PjRtRuntimeAbiVersion>>
  RuntimeAbiVersion() const {
    return absl::UnimplementedError("RuntimeAbiVersion is not supported.");
  }

  virtual tsl::AsyncValueRef<PjRtExecutable> ToAsyncExecutable(
      PjRtExecutableRef executable) const = 0;

  // Downcasts `executable` to `T` and transfers its reference count into an
  // available `AsyncValueRef` that calls `DropRef()` on destruction. Returns
  // an `InvalidArgumentError` `AsyncValueRef` if `executable` is null or is not
  // an instance of `T` (dropping the reference on mismatch).
  template <typename T>
  static tsl::AsyncValueRef<PjRtExecutable> ToAsyncExecutableForType(
      PjRtExecutableRef executable, absl::string_view expected_type_name) {
    if (executable == nullptr) {
      return tsl::MakeErrorAsyncValueRef(absl::InvalidArgumentError(
          absl::StrCat("Expected ", expected_type_name, ".")));
    }
    T* ptr = executable->down_cast<T>();
    if (ptr == nullptr) {
      return tsl::MakeErrorAsyncValueRef(absl::InvalidArgumentError(
          absl::StrCat("Expected ", expected_type_name, ".")));
    }
    executable.release();
    return tsl::MakeAvailableAsyncValueRef(
        std::shared_ptr<T>(ptr, [](T* p) { p->DropRef(); }));
  }

  using PjRtFulfillAsyncExecutableCallback =
      PjRtRawClientInterface::PjRtFulfillAsyncExecutableCallback;

  virtual std::pair<tsl::AsyncValueRef<PjRtExecutable>,
                    PjRtFulfillAsyncExecutableCallback>
  CreateLinkedExecutablePromise() const = 0;

  template <typename T>
  static std::pair<tsl::AsyncValueRef<PjRtExecutable>,
                   PjRtFulfillAsyncExecutableCallback>
  CreateLinkedExecutablePromiseForType() {
    auto indirect = tsl::MakeIndirectAsyncValue<T>();
    auto fulfill_cb =
        [indirect](
            absl::StatusOr<tsl::AsyncValueRef<PjRtExecutable>> executable) {
          if (executable.ok()) {
            indirect->ForwardTo(executable->ReleaseRCRef());
          } else {
            indirect->SetError(executable.status());
          }
        };
    return {tsl::AsyncValueRef<T>(std::move(indirect)), std::move(fulfill_cb)};
  }

  virtual absl::StatusOr<PjRtExecutableLoadStateRef> MakeLoadState(
      const LoadOptions& load_options) = 0;

  // Translates a subslice-relative device ID from an executable compiled for a
  // subslice into a full-topology GlobalDeviceId given `computation_origin`.
  virtual absl::StatusOr<GlobalDeviceId> TranslateSubsliceDeviceId(
      int64_t subslice_device_id, const PjRtExecutableInterface* executable,
      const PjRtDeviceDimensions& computation_origin) const {
    return absl::UnimplementedError(
        "Subslice computation_origin is not supported.");
  }

  virtual std::unique_ptr<ScopedAsyncTrackingEvent> CreateAsyncTrackingEvent(
      LocalDeviceId local_device_id, absl::string_view description) const {
    return nullptr;
  }

  virtual absl::StatusOr<bool> PoisonExecution(LocalDeviceId local_device_id,
                                               int32_t launch_id,
                                               absl::Status error) {
    return absl::UnimplementedError("PoisonExecution is not supported");
  }

  virtual bool CanRecoverDonation(const absl::Status& status) const {
    return false;
  }

  virtual absl::Status TransferToInfeed(LocalDeviceId local_device_id,
                                        const LiteralSlice& literal) {
    return absl::UnimplementedError("TransferToInfeed is not supported");
  }

  virtual absl::Status TransferFromOutfeed(LocalDeviceId local_device_id,
                                           MutableBorrowingLiteral literal) {
    return absl::UnimplementedError("TransferToOutfeed is not supported");
  }

  virtual absl::Status WaitOnStream(LocalDeviceId local_device_id,
                                    PjRtDeviceEventRef event,
                                    std::intptr_t stream) {
    return absl::UnimplementedError(
        "WaitUntilBufferReadyOnStream is only implemented for GPU.");
  }

  virtual absl::StatusOr<std::intptr_t> GetStreamForExternalReadyEvents(
      LocalDeviceId local_device_id) const {
    return absl::UnimplementedError(
        "GetStreamForExternalReadyEvents is not supported.");
  }

  virtual absl::StatusOr<tsl::AllocatorStats> GetAllocatorStats(
      LocalDeviceId local_device_id) const {
    return absl::UnimplementedError("GetAllocatorStats is not supported.");
  }

  virtual absl::Status ClearMemoryStats(LocalDeviceId local_device_id) {
    return absl::UnimplementedError("ClearMemoryStats is not supported.");
  }

  virtual void ScheduleRemoteSend(
      LocalDeviceId local_device_id, int memory_kind_id,
      PjRtRawBufferRef raw_buffer, PjRtDeviceEventRefVector definition_events,
      PjRtDeviceEventPromiseRef usage_event_promise,
      Future<std::string> serialized_descriptor,
      PjRtRawBufferInterface::RemoteSendCallback on_done);

  // Similar to PjRtClient::MakeCrossHostReceiveBuffers, but uses PjRtRawBuffer
  // instead of PjRtBuffer.
  // Takes raw buffers, a notifier, and the transfer dependency AVs that must
  // be ready before the receive can complete. Returns a vector of definition
  // events that will be fulfilled once the receive operation completes.
  virtual absl::StatusOr<PjRtDeviceEventRefVector> CrossHostReceiveBuffersInto(
      absl::Span<const PjRtRawBufferRef> buffers,
      PjRtCrossHostRecvNotifier notifier,
      PjRtDeviceEventSpan transfer_dependency_avs) {
    return absl::UnimplementedError(
        "CrossHostReceiveBuffersInto is not implemented.");
  }

  // Similar to PjRtClient::CrossHost{Send/Receive}Buffers, but uses
  // PjRtRawBuffer instead of PjRtBuffer.
  // Takes in a vector of transfer dependencies and transfer specs, and launches
  // the data transfers specified by the transfer specs so that they occur after
  // all transfer dependencies are complete.
  using CrossHostTransferSpec = PjRtRawClientInterface::CrossHostTransferSpec;

  virtual absl::StatusOr<PjRtDeviceEventRefVector> CrossHostTransferBuffers(
      PjRtDeviceEventRefVector transfer_dependencies,
      std::vector<CrossHostTransferSpec> transfer_specs) {
    return absl::UnimplementedError(
        "CrossHostTransferBuffers is not implemented.");
  }

 private:
  friend class PjRtRawClientInterface;
  static const PJRT_RawClient_FunctionTable kRawClientVtable;
};

template <typename T>
T* PjRtRawClientInterface::down_cast() {
  if (vtable != &PjRtRawClient::kRawClientVtable) {
    return nullptr;
  }
  auto* cpp_client =
      static_cast<PjRtRawClient*>(static_cast<PJRT_RawClient*>(this));
  return dynamic_cast<T*>(cpp_client);
}

template <typename T>
const T* PjRtRawClientInterface::down_cast() const {
  if (vtable != &PjRtRawClient::kRawClientVtable) {
    return nullptr;
  }
  auto* cpp_client = static_cast<const PjRtRawClient*>(
      static_cast<const PJRT_RawClient*>(this));
  return dynamic_cast<const T*>(cpp_client);
}

template <typename T>
T* PjRtExecutableLoadStateInterface::down_cast() {
  if (vtable != &PjRtExecutableLoadState::kLoadStateVtable) {
    return nullptr;
  }
  auto* cpp_state = static_cast<PjRtExecutableLoadState*>(
      static_cast<PJRT_ExecutableLoadState*>(this));
  return dynamic_cast<T*>(cpp_state);
}

template <typename T>
const T* PjRtExecutableLoadStateInterface::down_cast() const {
  if (vtable != &PjRtExecutableLoadState::kLoadStateVtable) {
    return nullptr;
  }
  auto* cpp_state = static_cast<const PjRtExecutableLoadState*>(
      static_cast<const PJRT_ExecutableLoadState*>(this));
  return dynamic_cast<const T*>(cpp_state);
}

}  // namespace xla

#endif  // XLA_PJRT_RAW_PJRT_CLIENT_H_
