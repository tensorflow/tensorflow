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

#include "xla/pjrt/raw_buffer.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/functional/any_invocable.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "xla/future.h"
#include "xla/pjrt/async_work_runner.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_device_event.h"
#include "xla/pjrt/c/pjrt_c_api_raw_buffer_extension.h"
#include "xla/pjrt/c/pjrt_c_api_status_utils.h"
#include "xla/pjrt/device_event.h"
#include "xla/pjrt/device_event_utils.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/staging_buffer.h"
#include "xla/pjrt/strided_gather.h"
#include "xla/shape.h"
#include "xla/tsl/concurrency/async_value.h"
#include "xla/tsl/concurrency/async_value_ref.h"
#include "xla/tsl/concurrency/ref_count.h"

namespace xla {

namespace {

// C function table of an external DMA access whose `access` is one of our own
// tsl::AsyncValue<ExternalDmaAccess>.
tsl::AsyncValue* BuiltinAccessValue(const PJRT_ExternalDmaAccess* access) {
  return static_cast<tsl::AsyncValue*>(access->access);
}

const PJRT_ExternalDmaAccess_FunctionTable kBuiltinExternalDmaAccessVtable = {
    /*struct_size=*/PJRT_ExternalDmaAccess_FunctionTable_STRUCT_SIZE,
    /*extension_start=*/nullptr,
    /*destroy=*/
    +[](PJRT_ExternalDmaAccess* access) {
      BuiltinAccessValue(access)->DropRef();
    },
    /*get_event=*/
    +[](const PJRT_ExternalDmaAccess* access) -> PJRT_DeviceEvent {
      return PjRtDeviceEventPtr::FromAsyncValue(BuiltinAccessValue(access))
          .ToC();
    },
    /*get_info=*/
    +[](const PJRT_ExternalDmaAccess* access, int* fd, uint64_t* offset,
        uint64_t* size) -> PJRT_Error* {
      tsl::AsyncValue* value = BuiltinAccessValue(access);
      if (value->IsError()) {
        return pjrt::StatusToPjRtError(value->GetError());
      }
      if (!value->IsConcrete()) {
        return pjrt::StatusToPjRtError(absl::FailedPreconditionError(
            "PJRT_ExternalDmaAccess get_info called before its event is "
            "ready."));
      }
      const PjRtRawBufferInterface::ExternalDmaInfo& info =
          value->get<PjRtRawBufferInterface::ExternalDmaAccess>().info();
      *fd = info.fd;
      *offset = info.offset;
      *size = info.size;
      return nullptr;
    },
    /*get_region_id=*/
    +[](const PJRT_ExternalDmaAccess* access,
        uint64_t* region_id) -> PJRT_Error* {
      tsl::AsyncValue* value = BuiltinAccessValue(access);
      if (value->IsError()) {
        return pjrt::StatusToPjRtError(value->GetError());
      }
      if (!value->IsConcrete()) {
        return pjrt::StatusToPjRtError(absl::FailedPreconditionError(
            "PJRT_ExternalDmaAccess get_region_id called before its event is "
            "ready."));
      }
      *region_id = value->get<PjRtRawBufferInterface::ExternalDmaAccess>()
                       .info()
                       .region_id;
      return nullptr;
    },
};

ABSL_ATTRIBUTE_NO_SANITIZE_CFI void DestroyCApiExternalDmaAccess(
    PJRT_ExternalDmaAccess* access) {
  access->vtable->destroy(access);
}

ABSL_ATTRIBUTE_NO_SANITIZE_CFI PJRT_Error* GetCApiExternalDmaAccessInfo(
    const PJRT_ExternalDmaAccess* access, int* fd, uint64_t* offset,
    uint64_t* size) {
  return access->vtable->get_info(access, fd, offset, size);
}

ABSL_ATTRIBUTE_NO_SANITIZE_CFI PJRT_Error* GetCApiExternalDmaAccessRegionId(
    const PJRT_ExternalDmaAccess* access, uint64_t* region_id) {
  return access->vtable->get_region_id(access, region_id);
}

ABSL_ATTRIBUTE_NO_SANITIZE_CFI void InvokeAllocationEventCallback(
    void (*callback)(PJRT_Error*, void*), PJRT_Error* status, void* user_data) {
  callback(status, user_data);
}

// An external DMA access obtained from a plugin through the C function table.
class CApiExternalDmaAccess : public PjRtRawBufferInterface::ExternalDmaAccess {
 public:
  CApiExternalDmaAccess(PjRtRawBufferInterface::ExternalDmaInfo info,
                        PJRT_ExternalDmaAccess access)
      : ExternalDmaAccess(info), access_(access) {}
  ABSL_ATTRIBUTE_NO_SANITIZE_CFI ~CApiExternalDmaAccess() override {
    access_.vtable->destroy(&access_);
  }

 private:
  PJRT_ExternalDmaAccess access_;
};

class HostRawBufferPjRtStagingBuffer : public PjRtStagingBuffer {
 public:
  HostRawBufferPjRtStagingBuffer(absl::Span<uint8_t> data,
                                 PjRtDeviceEventPromiseRef usage_promise,
                                 PjRtRawBufferRef raw_buffer)
      : data_(data),
        usage_promise_(std::move(usage_promise)),
        raw_buffer_(std::move(raw_buffer)) {}

  ~HostRawBufferPjRtStagingBuffer() override { usage_promise_.SetReady(); }

  absl::Span<uint8_t> data() override { return data_; }
  absl::Span<const uint8_t> const_data() const override { return data_; }

 private:
  absl::Span<uint8_t> data_;
  PjRtDeviceEventPromiseRef usage_promise_;
  PjRtRawBufferRef raw_buffer_;
};

class WrappedPjRtStagingBuffer : public PjRtStagingBuffer {
 public:
  explicit WrappedPjRtStagingBuffer(
      tsl::AsyncValueRef<PjRtStagingBuffer> real_buffer)
      : real_buffer_(std::move(real_buffer)) {}

  absl::Span<uint8_t> data() override { return (*real_buffer_).data(); }
  absl::Span<const uint8_t> const_data() const override {
    return (*real_buffer_).const_data();
  }

 private:
  tsl::AsyncValueRef<PjRtStagingBuffer> real_buffer_;
};

Future<> ConvertEventToFuture(PjRtDeviceEventRef event) {
  auto [promise, future] = tsl::MakePromise<void>();
  event.AndThen([promise = std::move(promise), event]() mutable {
    auto error = event.GetErrorIfPresent();
    if (error.has_value() && !error->ok()) {
      promise.Set(*error);
    } else {
      promise.Set();
    }
  });
  return std::move(future);
}
}  // namespace

std::vector<RegisterRawBufferFactory::FactoryFuncT>& GetFactoryFuncs() {
  static auto* const funcs =
      new std::vector<RegisterRawBufferFactory::FactoryFuncT>;
  return *funcs;
}

absl::StatusOr<std::vector<PjRtRawBufferRef>> PjRtRawBuffer::MultiSlice(
    absl::Span<const SliceInfo> slices) {
  std::vector<PjRtRawBufferRef> results;
  results.reserve(slices.size());
  for (const auto& slice : slices) {
    ABSL_ASSIGN_OR_RETURN(auto sub_slice, Slice(slice.offset, slice.size));
    results.push_back(std::move(sub_slice));
  }
  return results;
}

void PjRtRawBuffer::DecrefAfter(PjRtDeviceEventRefVector events) {
  xla::RunWhenReady(events, [this]() { DropRef(); });
}

void PjRtRawBuffer::ScheduleCopySliceTo(
    PjRtDeviceEventRefVector transfer_dependency_events,
    const StridedGather& gather, PjRtRawBufferRef dst_raw_buffer,
    PjRtDeviceEventPromiseRef definition_event_promise,
    PjRtDeviceEventPromiseRef src_usage_event_promise,
    absl::AnyInvocable<void(absl::Status) &&> allocation_event) {
  absl::Status status =
      absl::UnimplementedError("ScheduleCopySliceTo is not supported.");
  if (allocation_event) {
    std::move(allocation_event)(status);
  }
  if (definition_event_promise) {
    definition_event_promise.SetError(status);
  }
  if (src_usage_event_promise) {
    src_usage_event_promise.SetError(status);
  }
}

void PjRtRawBuffer::ScheduleUpdateSlice(
    PjRtDeviceEventRefVector transfer_dependency_events,
    const StridedGather& gather, PjRtRawBufferRef src_raw_buffer,
    PjRtDeviceEventPromiseRef definition_event_promise,
    PjRtDeviceEventPromiseRef src_usage_event_promise) {
  absl::Status status =
      absl::UnimplementedError("ScheduleUpdateSlice is not supported.");
  if (definition_event_promise) {
    definition_event_promise.SetError(status);
  }
  if (src_usage_event_promise) {
    src_usage_event_promise.SetError(status);
  }
}

absl::StatusOr<PjRtRawBufferRef> PjRtRawBuffer::CreateRawAliasOfBuffer(
    PjRtBuffer* buffer) {
  for (auto* func : GetFactoryFuncs()) {
    auto res = (*func)(buffer);
    if (res.has_value()) {
      return *res;
    }
  }
  if (buffer == nullptr) {
    return absl::InvalidArgumentError("Cannot create view of null buffer.");
  }
  return absl::UnimplementedError(
      absl::StrCat("CreateRawAliasOfBuffer not implemented for: ",
                   buffer->client()->platform_version()));
}

RegisterRawBufferFactory::RegisterRawBufferFactory(
    RegisterRawBufferFactory::FactoryFuncT func) {
  GetFactoryFuncs().push_back(func);
}

tsl::AsyncValueRef<PjRtStagingBuffer> ToStagingBuffer(
    PjRtRawBufferRef raw_buffer, PjRtDeviceEventPromiseRef usage_promise,
    absl::FunctionRef<tsl::AsyncValueRef<PjRtStagingBuffer>(size_t,
                                                            PjRtMemorySpace*)>
        allocate_staging_buffer) {
  void* host_ptr = raw_buffer->GetHostPointer();
  if (host_ptr != nullptr) {
    size_t size = raw_buffer->GetOnDeviceSizeInBytes();
    absl::Span<uint8_t> data_span(static_cast<uint8_t*>(host_ptr), size);

    auto staging_buffer =
        tsl::MakeAvailableAsyncValueRef<HostRawBufferPjRtStagingBuffer>(
            data_span, std::move(usage_promise), std::move(raw_buffer));

    return tsl::AsyncValueRef<PjRtStagingBuffer>(std::move(staging_buffer));
  } else {
    auto returned_staging_buffer_av =
        tsl::MakeUnconstructedAsyncValueRef<WrappedPjRtStagingBuffer>();

    size_t size = raw_buffer->GetOnDeviceSizeInBytes();
    auto real_staging_buffer_av =
        allocate_staging_buffer(size, raw_buffer->memory_space());

    real_staging_buffer_av.AndThen([raw_buffer, usage_promise,
                                    real_staging_buffer_av,
                                    returned_staging_buffer_av,
                                    size]() mutable {
      if (real_staging_buffer_av.IsError()) {
        returned_staging_buffer_av.SetError(real_staging_buffer_av.GetError());
        usage_promise.SetError(real_staging_buffer_av.GetError());
        return;
      }

      auto real_staging_buffer = real_staging_buffer_av.AsPtr();
      void* dst = real_staging_buffer->data().data();
      auto copy_status_or_event =
          raw_buffer->CopyRawDeviceToHostAndReturnEvent(dst, 0, size);
      if (!copy_status_or_event.ok()) {
        returned_staging_buffer_av.SetError(copy_status_or_event.status());
        usage_promise.SetError(copy_status_or_event.status());
        return;
      }

      auto copy_event = *copy_status_or_event;
      usage_promise.Set(copy_event);

      copy_event.AndThen([returned_staging_buffer_av, real_staging_buffer_av,
                          copy_event, raw_buffer]() mutable {
        if (auto error = copy_event.GetErrorIfPresent()) {
          returned_staging_buffer_av.SetError(*error);
        } else {
          returned_staging_buffer_av.emplace(std::move(real_staging_buffer_av));
        }
      });
    });

    return tsl::AsyncValueRef<PjRtStagingBuffer>(
        std::move(returned_staging_buffer_av));
  }
}

const PJRT_RawBuffer_FunctionTable PjRtRawBuffer::kRawBufferVtable = {
    /*struct_size=*/PJRT_RawBuffer_FunctionTable_STRUCT_SIZE,
    /*instance_size=*/PJRT_RawBuffer_STRUCT_SIZE,
    /*extension_start=*/nullptr,
    /*inc_ref=*/
    +[](PJRT_RawBuffer* raw_buffer) {
      static_cast<PjRtRawBuffer*>(raw_buffer)->AddRef();
    },
    /*dec_ref=*/
    +[](PJRT_RawBuffer* raw_buffer) {
      static_cast<PjRtRawBuffer*>(raw_buffer)->DropRef();
    },
    /*get_on_device_size_in_bytes=*/
    +[](const PJRT_RawBuffer* raw_buffer) -> size_t {
      return static_cast<const PjRtRawBuffer*>(raw_buffer)
          ->GetOnDeviceSizeInBytes();
    },
    /*get_memory_space=*/
    +[](const PJRT_RawBuffer* raw_buffer) -> PJRT_Memory* {
      return static_cast<const PjRtRawBuffer*>(raw_buffer)->c_memory_space();
    },
    /*get_host_pointer=*/
    +[](const PJRT_RawBuffer* raw_buffer) -> void* {
      return static_cast<const PjRtRawBuffer*>(raw_buffer)->GetHostPointer();
    },
    /*copy_raw_host_to_device_and_return_event=*/
    +[](PJRT_RawBuffer* raw_buffer, const void* src, int64_t offset,
        int64_t transfer_size, PJRT_DeviceEventVector* dependencies,
        PJRT_DeviceEvent* event) -> PJRT_Error* {
      PjRtDeviceEventRefVector cpp_deps;
      if (dependencies != nullptr) {
        cpp_deps = PjRtDeviceEventRefVector::MoveFromC(dependencies);
      }
      auto result = static_cast<PjRtRawBuffer*>(raw_buffer)
                        ->CopyRawHostToDeviceAndReturnEvent(
                            src, offset, transfer_size, std::move(cpp_deps));
      if (!result.ok()) {
        return pjrt::StatusToPjRtError(result.status());
      }
      *event = std::move(*result).release().ToC();
      return nullptr;
    },
    /*copy_raw_device_to_host_and_return_event=*/
    +[](PJRT_RawBuffer* raw_buffer, void* dst, int64_t offset,
        int64_t transfer_size, PJRT_DeviceEventVector* dependencies,
        PJRT_DeviceEvent* event) -> PJRT_Error* {
      PjRtDeviceEventRefVector cpp_deps;
      if (dependencies != nullptr) {
        cpp_deps = PjRtDeviceEventRefVector::MoveFromC(dependencies);
      }
      auto result = static_cast<PjRtRawBuffer*>(raw_buffer)
                        ->CopyRawDeviceToHostAndReturnEvent(
                            dst, offset, transfer_size, std::move(cpp_deps));
      if (!result.ok()) {
        return pjrt::StatusToPjRtError(result.status());
      }
      *event = std::move(*result).release().ToC();
      return nullptr;
    },
    /*opaque_device_memory_data_pointer=*/
    +[](const PJRT_RawBuffer* raw_buffer) -> void* {
      return static_cast<const PjRtRawBuffer*>(raw_buffer)
          ->OpaqueDeviceMemoryDataPointer();
    },
    /*make_allocation_ready_event=*/
    +[](PJRT_RawBuffer* raw_buffer, PJRT_DeviceEvent* event) -> PJRT_Error* {
      auto result =
          static_cast<PjRtRawBuffer*>(raw_buffer)->MakeAllocationReadyEvent();
      if (!result.ok()) {
        return pjrt::StatusToPjRtError(result.status());
      }
      *event = std::move(*result).release().ToC();
      return nullptr;
    },
    /*get_raw_buffer_async_value=*/
    +[](PJRT_RawBuffer* raw_buffer, PJRT_DeviceEvent* event) -> PJRT_Error* {
      auto result =
          static_cast<PjRtRawBuffer*>(raw_buffer)->GetRawBufferAsyncValue();
      *event = result.ToC();
      return nullptr;
    },
    /*is_mutable=*/
    +[](const PJRT_RawBuffer* raw_buffer) -> bool {
      return static_cast<const PjRtRawBuffer*>(raw_buffer)->is_mutable();
    },
    /*slice=*/
    +[](PJRT_RawBuffer* raw_buffer, int64_t offset, int64_t slice_size,
        PJRT_RawBuffer** sliced_buffer) -> PJRT_Error* {
      auto result =
          static_cast<PjRtRawBuffer*>(raw_buffer)->Slice(offset, slice_size);
      if (!result.ok()) {
        return pjrt::StatusToPjRtError(result.status());
      }
      *sliced_buffer = std::move(*result).release();
      return nullptr;
    },
    /*schedule_copy_to=*/
    +[](PJRT_RawBuffer* src_buffer,
        PJRT_DeviceEventVector* transfer_dependency_events,
        PJRT_RawBuffer* dst_buffer,
        PJRT_DeviceEventPromise* definition_event_promise,
        PJRT_DeviceEventPromise* src_usage_event_promise,
        void (*allocation_event_callback)(PJRT_Error* status, void* user_data),
        void* allocation_event_user_data) -> void {
      PjRtRawBuffer* cpp_src = static_cast<PjRtRawBuffer*>(src_buffer);
      PjRtRawBuffer* cpp_dst = static_cast<PjRtRawBuffer*>(dst_buffer);

      PjRtDeviceEventPromiseRef cpp_def_promise =
          PjRtDeviceEventPromiseRef::TakeRef(definition_event_promise);
      PjRtDeviceEventPromiseRef cpp_usage_promise =
          PjRtDeviceEventPromiseRef::TakeRef(src_usage_event_promise);

      absl::AnyInvocable<void(absl::Status) &&> cpp_allocation_event =
          !allocation_event_callback
              ? absl::AnyInvocable<void(absl::Status) &&>()
              : [allocation_event_callback,
                 allocation_event_user_data](absl::Status status) {
                  InvokeAllocationEventCallback(allocation_event_callback,
                                                pjrt::StatusToPjRtError(status),
                                                allocation_event_user_data);
                };

      if (transfer_dependency_events != nullptr) {
        PjRtDeviceEventRefVector cpp_deps =
            PjRtDeviceEventRefVector::MoveFromC(transfer_dependency_events);
        cpp_src->ScheduleCopyTo(std::move(cpp_deps), tsl::FormRef(cpp_dst),
                                std::move(cpp_def_promise),
                                std::move(cpp_usage_promise),
                                std::move(cpp_allocation_event));
      } else {
        cpp_src->CopyTo(tsl::FormRef(cpp_dst), std::move(cpp_def_promise),
                        std::move(cpp_usage_promise),
                        std::move(cpp_allocation_event));
      }
    },
    /*acquire_external_dma_access=*/
    +[](PJRT_RawBuffer* raw_buffer,
        PJRT_ExternalDmaAccess* access) -> PJRT_Error* {
      tsl::AsyncValueRef<PjRtRawBufferInterface::ExternalDmaAccess> cpp_access =
          static_cast<PjRtRawBuffer*>(raw_buffer)->AcquireExternalDmaAccess();
      CHECK(cpp_access) << "AcquireExternalDmaAccess returned a null ref.";
      // The async value itself is the C handle; the caller takes our reference.
      *access = {&kBuiltinExternalDmaAccessVtable, cpp_access.release()};
      return nullptr;
    },
};

PjRtRawBuffer::PjRtRawBuffer() { vtable = &kRawBufferVtable; }

tsl::AsyncValueRef<PjRtRawBufferInterface::ExternalDmaAccess>
PjRtRawBuffer::AcquireExternalDmaAccess() {
  return tsl::MakeErrorAsyncValueRef(absl::UnimplementedError(
      "External DMA is not supported by this PjRtRawBuffer."));
}

ABSL_ATTRIBUTE_NO_SANITIZE_CFI absl::StatusOr<PjRtDeviceEventRef>
PjRtRawBufferInterface::CopyRawHostToDeviceAndReturnEvent(
    const void* src, int64_t offset, int64_t transfer_size,
    PjRtDeviceEventRefVector dependencies) {
  PJRT_DeviceEvent device_event;
  PJRT_Error* error = vtable->copy_raw_host_to_device_and_return_event(
      this, src, offset, transfer_size, &dependencies.ToC(), &device_event);
  if (error != nullptr) {
    return pjrt::PjrtErrorToStatus(error);
  }
  return PjRtDeviceEventRef::TakeRef(PjRtDeviceEventPtr(device_event));
}

ABSL_ATTRIBUTE_NO_SANITIZE_CFI absl::StatusOr<PjRtDeviceEventRef>
PjRtRawBufferInterface::CopyRawDeviceToHostAndReturnEvent(
    void* dst, int64_t offset, int64_t transfer_size,
    PjRtDeviceEventRefVector dependencies) {
  PJRT_DeviceEvent device_event;
  PJRT_Error* error = vtable->copy_raw_device_to_host_and_return_event(
      this, dst, offset, transfer_size, &dependencies.ToC(), &device_event);
  if (error != nullptr) {
    return pjrt::PjrtErrorToStatus(error);
  }
  return PjRtDeviceEventRef::TakeRef(PjRtDeviceEventPtr(device_event));
}

ABSL_ATTRIBUTE_NO_SANITIZE_CFI void*
PjRtRawBufferInterface::OpaqueDeviceMemoryDataPointer() const {
  return vtable->opaque_device_memory_data_pointer(this);
}

ABSL_ATTRIBUTE_NO_SANITIZE_CFI void PjRtRawBufferInterface::AddRef() {
  vtable->inc_ref(this);
}

ABSL_ATTRIBUTE_NO_SANITIZE_CFI void PjRtRawBufferInterface::DropRef() {
  vtable->dec_ref(this);
}

ABSL_ATTRIBUTE_NO_SANITIZE_CFI PjRtMemorySpace*
PjRtRawBufferInterface::memory_space() const {
  return PjRtMemorySpace::FromC(vtable->get_memory_space(this));
}

ABSL_ATTRIBUTE_NO_SANITIZE_CFI void* PjRtRawBufferInterface::GetHostPointer()
    const {
  return vtable->get_host_pointer(this);
}

ABSL_ATTRIBUTE_NO_SANITIZE_CFI size_t
PjRtRawBufferInterface::GetOnDeviceSizeInBytes() const {
  return vtable->get_on_device_size_in_bytes(this);
}

Future<> PjRtRawBufferInterface::CopyRawHostToDevice(const void* src,
                                                     int64_t offset,
                                                     int64_t transfer_size) {
  ABSL_ASSIGN_OR_RETURN(auto event, CopyRawHostToDeviceAndReturnEvent(
                                   src, offset, transfer_size));
  return ConvertEventToFuture(std::move(event));
}

Future<> PjRtRawBufferInterface::CopyRawDeviceToHost(void* dst, int64_t offset,
                                                     int64_t transfer_size) {
  ABSL_ASSIGN_OR_RETURN(auto event, CopyRawDeviceToHostAndReturnEvent(
                                   dst, offset, transfer_size));
  return ConvertEventToFuture(std::move(event));
}

ABSL_ATTRIBUTE_NO_SANITIZE_CFI bool PjRtRawBufferInterface::is_mutable() const {
  return vtable->is_mutable(this);
}

ABSL_ATTRIBUTE_NO_SANITIZE_CFI absl::StatusOr<PjRtDeviceEventRef>
PjRtRawBufferInterface::MakeAllocationReadyEvent() {
  PJRT_DeviceEvent device_event;
  PJRT_Error* error = vtable->make_allocation_ready_event(this, &device_event);
  if (error != nullptr) {
    return pjrt::PjrtErrorToStatus(error);
  }
  return PjRtDeviceEventRef::TakeRef(PjRtDeviceEventPtr(device_event));
}

ABSL_ATTRIBUTE_NO_SANITIZE_CFI PjRtDeviceEventPtr
PjRtRawBufferInterface::GetRawBufferAsyncValue() {
  PJRT_DeviceEvent device_event;
  PJRT_Error* error = vtable->get_raw_buffer_async_value(this, &device_event);
  if (error != nullptr) {
    LOG(FATAL) << "Failed to get raw buffer async value: "
               << pjrt::PjrtErrorToStatus(error);
  }
  return PjRtDeviceEventPtr(device_event);
}

ABSL_ATTRIBUTE_NO_SANITIZE_CFI absl::StatusOr<PjRtRawBufferRef>
PjRtRawBufferInterface::Slice(int64_t offset, int64_t size) {
  PJRT_RawBuffer* sliced_c_buffer;
  PJRT_Error* error = vtable->slice(this, offset, size, &sliced_c_buffer);
  if (error != nullptr) {
    return pjrt::PjrtErrorToStatus(error);
  }
  if (sliced_c_buffer->vtable != &PjRtRawBuffer::kRawBufferVtable) {
    tsl::TakeRef(static_cast<PjRtRawBufferInterface*>(sliced_c_buffer));
    return absl::UnimplementedError("Slice not supported");
  }
  return tsl::TakeRef(static_cast<PjRtRawBuffer*>(sliced_c_buffer));
}

ABSL_ATTRIBUTE_NO_SANITIZE_CFI
tsl::AsyncValueRef<PjRtRawBufferInterface::ExternalDmaAccess>
PjRtRawBufferInterface::AcquireExternalDmaAccess() {
  // Plugins built before this slot was appended have a shorter table.
  if (vtable->struct_size < PJRT_STRUCT_SIZE(PJRT_RawBuffer_FunctionTable,
                                             acquire_external_dma_access) ||
      vtable->acquire_external_dma_access == nullptr) {
    return tsl::MakeErrorAsyncValueRef(absl::UnimplementedError(
        "External DMA is not supported by this PJRT plugin."));
  }
  PJRT_ExternalDmaAccess c_access;
  PJRT_Error* error = vtable->acquire_external_dma_access(this, &c_access);
  if (error != nullptr) {
    return tsl::MakeErrorAsyncValueRef(pjrt::PjrtErrorToStatus(error));
  }
  // Same binary: the plugin's async value is already an ExternalDmaAccess.
  if (c_access.vtable == &kBuiltinExternalDmaAccessVtable) {
    return tsl::AsyncValueRef<ExternalDmaAccess>(
        tsl::TakeRef(BuiltinAccessValue(&c_access)));
  }

  // The access is destroyed exactly once: right away on error, otherwise when
  // the last reference to `result` is dropped.
  PjRtDeviceEventPtr event(c_access.vtable->get_event(&c_access));
  auto result = tsl::MakeUnconstructedAsyncValueRef<CApiExternalDmaAccess>();
  event.AndThen([result, c_access, event]() mutable {
    if (auto error = event.GetErrorIfPresent();
        error.has_value() && !error->ok()) {
      DestroyCApiExternalDmaAccess(&c_access);
      result.SetError(*error);
      return;
    }
    ExternalDmaInfo info;
    if (PJRT_Error* error = GetCApiExternalDmaAccessInfo(
            &c_access, &info.fd, &info.offset, &info.size);
        error != nullptr) {
      DestroyCApiExternalDmaAccess(&c_access);
      result.SetError(pjrt::PjrtErrorToStatus(error));
      return;
    }
    if (c_access.vtable->struct_size >=
            PJRT_STRUCT_SIZE(PJRT_ExternalDmaAccess_FunctionTable,
                             get_region_id) &&
        c_access.vtable->get_region_id != nullptr) {
      if (PJRT_Error* error =
              GetCApiExternalDmaAccessRegionId(&c_access, &info.region_id);
          error != nullptr) {
        DestroyCApiExternalDmaAccess(&c_access);
        result.SetError(pjrt::PjrtErrorToStatus(error));
        return;
      }
    }
    result.emplace(info, c_access);
  });
  return result;
}

absl::StatusOr<std::vector<PjRtRawBufferRef>>
PjRtRawBufferInterface::MultiSlice(absl::Span<const SliceInfo> slices) {
  if (auto* cpp_buf = down_cast<PjRtRawBuffer>()) {
    return cpp_buf->MultiSlice(slices);
  }
  std::vector<PjRtRawBufferRef> results;
  results.reserve(slices.size());
  for (const auto& slice : slices) {
    ABSL_ASSIGN_OR_RETURN(auto sub_slice, Slice(slice.offset, slice.size));
    results.push_back(std::move(sub_slice));
  }
  return results;
}

ABSL_ATTRIBUTE_NO_SANITIZE_CFI static void
RawBufferInterfaceScheduleCopyToHelper(
    PjRtRawBufferInterface* src, PJRT_DeviceEventVector* c_deps,
    PjRtRawBufferRef dst_raw_buffer,
    PjRtDeviceEventPromiseRef definition_event_promise,
    PjRtDeviceEventPromiseRef src_usage_event_promise,
    absl::AnyInvocable<void(absl::Status) &&> allocation_event) {
  const PJRT_RawBuffer_FunctionTable* vtable = src->vtable;
  PJRT_RawBuffer* c_dst = dst_raw_buffer.get();

  PJRT_DeviceEventPromise* c_def_promise = definition_event_promise.get();
  c_def_promise->vtable->inc_ref(c_def_promise);

  PJRT_DeviceEventPromise* c_usage_promise = src_usage_event_promise.get();
  c_usage_promise->vtable->inc_ref(c_usage_promise);

  absl::AnyInvocable<void(absl::Status) &&>* cb = nullptr;
  void (*c_callback)(PJRT_Error*, void*) = nullptr;

  if (allocation_event) {
    cb = new absl::AnyInvocable<void(absl::Status) &&>(
        std::move(allocation_event));
    c_callback = +[](PJRT_Error* error, void* user_data) {
      auto* cb =
          static_cast<absl::AnyInvocable<void(absl::Status) &&>*>(user_data);
      absl::Status status = pjrt::PjrtErrorToStatus(error);
      if (*cb) {
        std::move (*cb)(status);
      }
      delete cb;
    };
  }

  vtable->schedule_copy_to(src, c_deps, c_dst, c_def_promise, c_usage_promise,
                           c_callback, cb);
}

void PjRtRawBufferInterface::CopyTo(
    PjRtRawBufferRef dst_raw_buffer,
    PjRtDeviceEventPromiseRef definition_event_promise,
    PjRtDeviceEventPromiseRef src_usage_event_promise,
    absl::AnyInvocable<void(absl::Status) &&> allocation_event) {
  RawBufferInterfaceScheduleCopyToHelper(
      this, /*c_deps=*/nullptr, std::move(dst_raw_buffer),
      std::move(definition_event_promise), std::move(src_usage_event_promise),
      std::move(allocation_event));
}

void PjRtRawBufferInterface::ScheduleCopyTo(
    PjRtDeviceEventRefVector transfer_dependency_events,
    PjRtRawBufferRef dst_raw_buffer,
    PjRtDeviceEventPromiseRef definition_event_promise,
    PjRtDeviceEventPromiseRef src_usage_event_promise,
    absl::AnyInvocable<void(absl::Status) &&> allocation_event) {
  RawBufferInterfaceScheduleCopyToHelper(
      this, &transfer_dependency_events.ToC(), std::move(dst_raw_buffer),
      std::move(definition_event_promise), std::move(src_usage_event_promise),
      std::move(allocation_event));
}

void PjRtRawBufferInterface::DecrefAfter(PjRtDeviceEventRefVector events) {
  if (auto* cpp_buf = down_cast<PjRtRawBuffer>()) {
    cpp_buf->DecrefAfter(std::move(events));
  } else {
    xla::RunWhenReady(events, [this]() { DropRef(); });
  }
}

void PjRtRawBufferInterface::ScheduleCopySliceTo(
    PjRtDeviceEventRefVector transfer_dependency_events,
    const StridedGather& gather, PjRtRawBufferRef dst_raw_buffer,
    PjRtDeviceEventPromiseRef definition_event_promise,
    PjRtDeviceEventPromiseRef src_usage_event_promise,
    absl::AnyInvocable<void(absl::Status) &&> allocation_event) {
  if (auto* cpp_buf = down_cast<PjRtRawBuffer>()) {
    cpp_buf->ScheduleCopySliceTo(
        std::move(transfer_dependency_events), gather,
        std::move(dst_raw_buffer), std::move(definition_event_promise),
        std::move(src_usage_event_promise), std::move(allocation_event));
    return;
  }
  absl::Status status =
      absl::UnimplementedError("ScheduleCopySliceTo is not supported.");
  if (allocation_event) {
    std::move(allocation_event)(status);
  }
  if (definition_event_promise) {
    definition_event_promise.SetError(status);
  }
  if (src_usage_event_promise) {
    src_usage_event_promise.SetError(status);
  }
}

void PjRtRawBufferInterface::ScheduleUpdateSlice(
    PjRtDeviceEventRefVector transfer_dependency_events,
    const StridedGather& gather, PjRtRawBufferRef src_raw_buffer,
    PjRtDeviceEventPromiseRef definition_event_promise,
    PjRtDeviceEventPromiseRef src_usage_event_promise) {
  if (auto* cpp_buf = down_cast<PjRtRawBuffer>()) {
    cpp_buf->ScheduleUpdateSlice(std::move(transfer_dependency_events), gather,
                                 std::move(src_raw_buffer),
                                 std::move(definition_event_promise),
                                 std::move(src_usage_event_promise));
    return;
  }
  absl::Status status =
      absl::UnimplementedError("ScheduleUpdateSlice is not supported.");
  if (definition_event_promise) {
    definition_event_promise.SetError(status);
  }
  if (src_usage_event_promise) {
    src_usage_event_promise.SetError(status);
  }
}

}  // namespace xla
