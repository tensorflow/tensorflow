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

#ifndef XLA_PJRT_RAW_BUFFER_H_
#define XLA_PJRT_RAW_BUFFER_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <type_traits>
#include <typeinfo>
#include <vector>

#include "absl/base/optimization.h"
#include "absl/functional/any_invocable.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/future.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_raw_buffer_extension.h"
#include "xla/pjrt/device_event.h"
#include "xla/pjrt/staging_buffer.h"
#include "xla/pjrt/strided_gather.h"
#include "xla/tsl/concurrency/async_value_ref.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/tsl/util/no_cfi_call.h"

namespace xla {

class PjRtMemorySpace;
class PjRtBuffer;
class PjRtRawBufferInterface;
using PjRtRawBufferRef = tsl::RCReference<PjRtRawBufferInterface>;

class PjRtRawBufferInterface : public PJRT_RawBuffer {
 public:
  using RemoteSendCallback =
      std::function<void(absl::Status status, bool sends_were_enqueued)>;
  void AddRef();
  void DropRef();

  PjRtMemorySpace* memory_space() const;
  PJRT_Memory* c_memory_space() const;
  void* GetHostPointer() const;
  size_t GetOnDeviceSizeInBytes() const;

  Future<> CopyRawHostToDevice(const void* src, int64_t offset,
                               int64_t transfer_size);
  Future<> CopyRawDeviceToHost(void* dst, int64_t offset,
                               int64_t transfer_size);

  absl::StatusOr<PjRtDeviceEventRef> CopyRawHostToDeviceAndReturnEvent(
      const void* src, int64_t offset, int64_t transfer_size,
      PjRtDeviceEventRefVector dependencies = {});
  absl::StatusOr<PjRtDeviceEventRef> CopyRawDeviceToHostAndReturnEvent(
      void* dst, int64_t offset, int64_t transfer_size,
      PjRtDeviceEventRefVector dependencies = {});

  void* OpaqueDeviceMemoryDataPointer() const;

  bool is_mutable() const;
  absl::StatusOr<PjRtDeviceEventRef> MakeAllocationReadyEvent();
  PjRtDeviceEventPtr GetRawBufferAsyncValue();

  absl::StatusOr<PjRtRawBufferRef> Slice(int64_t offset, int64_t size);

  struct SliceInfo {
    int64_t offset;
    int64_t size;
  };
  absl::StatusOr<std::vector<PjRtRawBufferRef>> MultiSlice(
      absl::Span<const SliceInfo> slices);

  // Location of a raw buffer inside a Linux dma-buf, for external DMA engines
  // (e.g. NICs). `offset` is measured from the start of the dma-buf, including
  // for raw buffers created with Slice(). The backend owns `fd`. `region_id` is
  // an in-process identifier distinguishing distinct dma-buf export instances
  // for a given `fd` from the same backend (0 if not assigned): two accesses
  // backed by the same export share the same non-zero `region_id`, and a new
  // export created after closing a previous `fd` receives a different non-zero
  // `region_id`, allowing callers caching registrations by `fd` to detect fd
  // recycling without syscalls.
  struct ExternalDmaInfo {
    int fd = -1;
    uint64_t offset = 0;
    uint64_t size = 0;
    uint64_t region_id = 0;
  };

  // One access to this buffer by an external DMA engine. PJRT cannot observe
  // when such an engine is finished, so the access lasts as long as it is
  // referenced: the memory stays at `info()` until the last reference is
  // dropped. Backends subclass this and end the access in the destructor.
  class ExternalDmaAccess {
   public:
    explicit ExternalDmaAccess(ExternalDmaInfo info) : info_(info) {}
    virtual ~ExternalDmaAccess() = default;

    // Copying would slice off the backend's release logic.
    ExternalDmaAccess(const ExternalDmaAccess&) = delete;
    ExternalDmaAccess& operator=(const ExternalDmaAccess&) = delete;

    const ExternalDmaInfo& info() const { return info_; }

   private:
    ExternalDmaInfo info_;
  };

  // Starts one external DMA access. This is the only way to get the buffer's
  // dma-buf location. The result becomes available once the buffer is
  // allocated, its address is final, and the device work that used this memory
  // before the allocation has finished (the allocator can hand out memory that
  // an earlier computation still uses). It does not wait for the work that
  // defines the buffer's contents, so a reader must still wait for the buffer's
  // definition event before it starts the engine. The result carries an error
  // if the buffer cannot be reached by external DMA (Unimplemented when the
  // backend does not expose device memory as a dma-buf). Drop the reference as
  // soon as the engine is finished; holding it keeps the memory in place.
  tsl::AsyncValueRef<ExternalDmaAccess> AcquireExternalDmaAccess();

  void CopyTo(PjRtRawBufferRef dst_raw_buffer,
              PjRtDeviceEventPromiseRef definition_event_promise,
              PjRtDeviceEventPromiseRef src_usage_event_promise,
              absl::AnyInvocable<void(absl::Status) &&> allocation_event);

  void ScheduleCopyTo(
      PjRtDeviceEventRefVector transfer_dependency_events,
      PjRtDeviceEventRefVector control_deps, PjRtRawBufferRef dst_raw_buffer,
      PjRtDeviceEventPromiseRef definition_event_promise,
      PjRtDeviceEventPromiseRef src_usage_event_promise,
      absl::AnyInvocable<void(absl::Status) &&> allocation_event);

  void ScheduleCopySliceTo(
      PjRtDeviceEventRefVector transfer_dependency_events,
      const StridedGather& gather, PjRtRawBufferRef dst_raw_buffer,
      PjRtDeviceEventPromiseRef definition_event_promise,
      PjRtDeviceEventPromiseRef src_usage_event_promise,
      absl::AnyInvocable<void(absl::Status) &&> allocation_event);

  void ScheduleUpdateSlice(PjRtDeviceEventRefVector transfer_dependency_events,
                           PjRtDeviceEventRefVector control_deps,
                           const StridedGather& gather,
                           PjRtRawBufferRef src_raw_buffer,
                           PjRtDeviceEventPromiseRef definition_event_promise,
                           PjRtDeviceEventPromiseRef src_usage_event_promise);

  void DecrefAfter(PjRtDeviceEventRefVector avs);

  template <typename T>
  T* down_cast();

  template <typename T>
  const T* down_cast() const;
};

// Experimental. Don't use unless you know what you're doing.
// A raw buffer is an unsafe API for directly transferring into device
// memory while existing processes are consuming or mutating the same buffer.
class PjRtRawBuffer : public PjRtRawBufferInterface,
                      public tsl::ReferenceCounted<PjRtRawBuffer> {
 public:
  using tsl::ReferenceCounted<PjRtRawBuffer>::AddRef;
  using tsl::ReferenceCounted<PjRtRawBuffer>::DropRef;
  PjRtRawBuffer();
  virtual ~PjRtRawBuffer() = default;

  static absl::StatusOr<PjRtRawBufferRef> CreateRawAliasOfBuffer(
      PjRtBuffer* buffer);

  // Memory space that the raw buffer lives on.
  virtual PJRT_Memory* c_memory_space() const = 0;

  // If visible to the host, returns the base pointer for direct access.
  virtual void* GetHostPointer() const { return nullptr; }

  // Returns the number of bytes of the buffer storage on the device.
  virtual size_t GetOnDeviceSizeInBytes() const = 0;

  // Transfers the buffer to a sub-range of the on-device representation.
  // offset+transfer_size must be less than GetOnDeviceSizeInBytes. The
  // returned future transitions to ready on error, or after the transfer has
  // completed.
  //
  // Note that the underlying driver may have requirements
  // on the alignment of `src` and `offset` as well. Look at implementations of
  // this method for specific alignment requirements.
  virtual Future<> CopyRawHostToDevice(const void* src, int64_t offset,
                                       int64_t transfer_size) = 0;

  // Transfers a sub-range of the on-device representation of the buffer.
  // offset+transfer_size must be less than GetOnDeviceSizeInBytes. The
  // returned future transitions to ready on error, or after the transfer has
  // completed.
  //
  // Note that the underlying driver may have requirements
  // on the alignment of `dst` and `offset` as well. Look at implementations of
  // this method for specific alignment requirements.
  virtual Future<> CopyRawDeviceToHost(void* dst, int64_t offset,
                                       int64_t transfer_size) = 0;

  // Return opaque device memory pointer to the underlying memory.
  virtual void* OpaqueDeviceMemoryDataPointer() const = 0;

  // Transfers the buffer to a sub-range of the on-device representation.
  // offset+transfer_size must be less than GetOnDeviceSizeInBytes. The
  // returned event transitions to ready on error, or after the transfer has
  // completed.
  //
  // Note that the underlying driver may have requirements
  // on the alignment of `src` and `offset` as well. Look at implementations of
  // this method for specific alignment requirements.
  virtual absl::StatusOr<PjRtDeviceEventRef> CopyRawHostToDeviceAndReturnEvent(
      const void* src, int64_t offset, int64_t transfer_size,
      PjRtDeviceEventRefVector dependencies) = 0;

  // Transfers a sub-range of the on-device representation of the buffer.
  // offset+transfer_size must be less than GetOnDeviceSizeInBytes. The
  // returned event transitions to ready on error, or after the transfer has
  // completed.
  //
  // Note that the underlying driver may have requirements
  // on the alignment of `dst` and `offset` as well. Look at implementations of
  // this method for specific alignment requirements.
  virtual absl::StatusOr<PjRtDeviceEventRef> CopyRawDeviceToHostAndReturnEvent(
      void* dst, int64_t offset, int64_t transfer_size,
      PjRtDeviceEventRefVector dependencies) = 0;

  // A sliced buffer is a view into the offset and range of this buffer.
  //
  // Note that the underlying driver may have requirements
  // on the alignment of `offset`. Look at implementations of
  // this method for specific alignment requirements.
  virtual absl::StatusOr<PjRtRawBufferRef> Slice(int64_t offset,
                                                 int64_t size) = 0;

  using SliceInfo = PjRtRawBufferInterface::SliceInfo;

  // Batched version of Slice(). May be faster on some implementations.
  virtual absl::StatusOr<std::vector<PjRtRawBufferRef>> MultiSlice(
      absl::Span<const SliceInfo> slices);

  // Creates an event which signals when the allocation is complete.
  virtual absl::StatusOr<PjRtDeviceEventRef> MakeAllocationReadyEvent() = 0;

  // Starts one external DMA access; see PjRtRawBufferInterface. Backends whose
  // device memory can move must keep this buffer in place from the moment the
  // access is available until it is destroyed. Backends whose allocator can
  // hand out memory that an earlier computation still uses must not make the
  // access available before that computation has finished.
  virtual tsl::AsyncValueRef<ExternalDmaAccess> AcquireExternalDmaAccess();

  // Copies directly into dst_raw_buffer. Must set definition_event_promise,
  // when dst_raw_buffer is ready, allocation_event before using dst_raw_buffer
  // and src_usage_event_promise when done using this buffer.
  virtual void CopyTo(
      PjRtRawBufferRef dst_raw_buffer,
      PjRtDeviceEventPromiseRef definition_event_promise,
      PjRtDeviceEventPromiseRef src_usage_event_promise,
      absl::AnyInvocable<void(absl::Status) &&> allocation_event) = 0;

  // Blocks on a list of dependencies and then copies directly into
  // dst_raw_buffer. Errors in `transfer_dependency_events` fail the copy;
  // `control_deps` are waited on for ordering only and their errors are
  // ignored. Must set definition_event_promise when dst_raw_buffer is ready,
  // allocation_event before using dst_raw_buffer, and src_usage_event_promise
  // when done using this buffer.
  virtual void ScheduleCopyTo(
      PjRtDeviceEventRefVector transfer_dependency_events,
      PjRtDeviceEventRefVector control_deps, PjRtRawBufferRef dst_raw_buffer,
      PjRtDeviceEventPromiseRef definition_event_promise,
      PjRtDeviceEventPromiseRef src_usage_event_promise,
      absl::AnyInvocable<void(absl::Status) &&> allocation_event) = 0;

  // Blocks on a list of dependencies and then copies a strided slice of
  // this buffer directly into dst_raw_buffer. Must set
  // definition_event_promise when dst_raw_buffer is ready,
  // allocation_event before using dst_raw_buffer, and
  // src_usage_event_promise when done using this buffer.
  virtual void ScheduleCopySliceTo(
      PjRtDeviceEventRefVector transfer_dependency_events,
      const StridedGather& gather, PjRtRawBufferRef dst_raw_buffer,
      PjRtDeviceEventPromiseRef definition_event_promise,
      PjRtDeviceEventPromiseRef src_usage_event_promise,
      absl::AnyInvocable<void(absl::Status) &&> allocation_event);

  // Blocks on a list of dependencies and then updates a strided slice of
  // this buffer with the contents of src_raw_buffer. Errors in
  // `transfer_dependency_events` fail the update; `control_deps` are waited on
  // for ordering only and their errors are ignored. Must set
  // definition_event_promise when this buffer is ready, and
  // src_usage_event_promise when done using src_raw_buffer.
  virtual void ScheduleUpdateSlice(
      PjRtDeviceEventRefVector transfer_dependency_events,
      PjRtDeviceEventRefVector control_deps, const StridedGather& gather,
      PjRtRawBufferRef src_raw_buffer,
      PjRtDeviceEventPromiseRef definition_event_promise,
      PjRtDeviceEventPromiseRef src_usage_event_promise);

  // Returns the async value associated with the buffer.
  virtual PjRtDeviceEventPtr GetRawBufferAsyncValue() = 0;

  virtual bool is_mutable() const { return true; }

  // TODO(parkers): This should not be needed, but some backends
  // require deleting after all events.
  virtual void DecrefAfter(PjRtDeviceEventRefVector avs);

 private:
  friend class PjRtRawBufferInterface;
  static const PJRT_RawBuffer_FunctionTable kRawBufferVtable;
};

inline void PjRtRawBufferInterface::AddRef() {
  if (ABSL_PREDICT_TRUE(vtable == &PjRtRawBuffer::kRawBufferVtable)) {
    static_cast<PjRtRawBuffer*>(static_cast<PJRT_RawBuffer*>(this))->AddRef();
    return;
  }
  tsl::NoCfiCall(vtable->inc_ref, this);
}

inline void PjRtRawBufferInterface::DropRef() {
  if (ABSL_PREDICT_TRUE(vtable == &PjRtRawBuffer::kRawBufferVtable)) {
    static_cast<PjRtRawBuffer*>(static_cast<PJRT_RawBuffer*>(this))->DropRef();
    return;
  }
  tsl::NoCfiCall(vtable->dec_ref, this);
}

inline PJRT_Memory* PjRtRawBufferInterface::c_memory_space() const {
  if (ABSL_PREDICT_TRUE(vtable == &PjRtRawBuffer::kRawBufferVtable)) {
    return static_cast<const PjRtRawBuffer*>(
               static_cast<const PJRT_RawBuffer*>(this))
        ->c_memory_space();
  }
  return tsl::NoCfiCall(vtable->get_memory_space, this);
}

inline size_t PjRtRawBufferInterface::GetOnDeviceSizeInBytes() const {
  if (ABSL_PREDICT_TRUE(vtable == &PjRtRawBuffer::kRawBufferVtable)) {
    return static_cast<const PjRtRawBuffer*>(
               static_cast<const PJRT_RawBuffer*>(this))
        ->GetOnDeviceSizeInBytes();
  }
  return tsl::NoCfiCall(vtable->get_on_device_size_in_bytes, this);
}

inline bool PjRtRawBufferInterface::is_mutable() const {
  if (ABSL_PREDICT_TRUE(vtable == &PjRtRawBuffer::kRawBufferVtable)) {
    return static_cast<const PjRtRawBuffer*>(
               static_cast<const PJRT_RawBuffer*>(this))
        ->is_mutable();
  }
  return tsl::NoCfiCall(vtable->is_mutable, this);
}

inline void* PjRtRawBufferInterface::OpaqueDeviceMemoryDataPointer() const {
  if (ABSL_PREDICT_TRUE(vtable == &PjRtRawBuffer::kRawBufferVtable)) {
    return static_cast<const PjRtRawBuffer*>(
               static_cast<const PJRT_RawBuffer*>(this))
        ->OpaqueDeviceMemoryDataPointer();
  }
  return tsl::NoCfiCall(vtable->opaque_device_memory_data_pointer, this);
}

template <typename T>
T* PjRtRawBufferInterface::down_cast() {
  if (ABSL_PREDICT_FALSE(vtable != &PjRtRawBuffer::kRawBufferVtable)) {
    return nullptr;
  }
  auto* cpp_buf =
      static_cast<PjRtRawBuffer*>(static_cast<PJRT_RawBuffer*>(this));
  using RawT = std::remove_cv_t<T>;
  if constexpr (std::is_same_v<RawT, PjRtRawBuffer>) {
    return cpp_buf;
  } else if constexpr (std::is_final_v<RawT> &&
                       std::is_base_of_v<PjRtRawBuffer, RawT>) {
    if (ABSL_PREDICT_TRUE(typeid(*cpp_buf) == typeid(RawT))) {
      return static_cast<T*>(cpp_buf);
    }
    return nullptr;
  } else {
    return dynamic_cast<T*>(cpp_buf);
  }
}

template <typename T>
const T* PjRtRawBufferInterface::down_cast() const {
  if (ABSL_PREDICT_FALSE(vtable != &PjRtRawBuffer::kRawBufferVtable)) {
    return nullptr;
  }
  auto* cpp_buf = static_cast<const PjRtRawBuffer*>(
      static_cast<const PJRT_RawBuffer*>(this));
  using RawT = std::remove_cv_t<T>;
  if constexpr (std::is_same_v<RawT, PjRtRawBuffer>) {
    return cpp_buf;
  } else if constexpr (std::is_final_v<RawT> &&
                       std::is_base_of_v<PjRtRawBuffer, RawT>) {
    if (ABSL_PREDICT_TRUE(typeid(*cpp_buf) == typeid(RawT))) {
      return static_cast<const T*>(cpp_buf);
    }
    return nullptr;
  } else {
    return dynamic_cast<const T*>(cpp_buf);
  }
}

tsl::AsyncValueRef<PjRtStagingBuffer> ToStagingBuffer(
    PjRtRawBufferRef raw_buffer, PjRtDeviceEventPromiseRef usage_promise,
    absl::FunctionRef<tsl::AsyncValueRef<PjRtStagingBuffer>(size_t,
                                                            PjRtMemorySpace*)>
        allocate_staging_buffer);

class RegisterRawBufferFactory {
 public:
  using FactoryFuncT =
      std::optional<absl::StatusOr<PjRtRawBufferRef>> (*)(PjRtBuffer* buffer);
  explicit RegisterRawBufferFactory(FactoryFuncT func);
};

#define REGISTER_PJRT_RAW_BUFFER_FACTORY(func) \
  static ::xla::RegisterRawBufferFactory __raw_buffer_factory(func)

}  // namespace xla

#endif  // XLA_PJRT_RAW_BUFFER_H_
