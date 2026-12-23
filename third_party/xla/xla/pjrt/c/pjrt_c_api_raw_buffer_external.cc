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

#include "xla/pjrt/c/pjrt_c_api_raw_buffer_external.h"

#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <optional>
#include <utility>

#include "absl/base/casts.h"
#include "absl/functional/any_invocable.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "xla/future.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_helpers.h"
#include "xla/pjrt/c/pjrt_c_api_raw_buffer_extension.h"
#include "xla/pjrt/c/pjrt_c_api_status_utils.h"
#include "xla/pjrt/c_api_client/pjrt_c_api_client.h"
#include "xla/pjrt/device_event.h"
#include "xla/pjrt/raw_buffer.h"
#include "xla/tsl/concurrency/async_value_ref.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/tsl/platform/statusor.h"
#include "tsl/platform/casts.h"

#define PJRT_RETURN_FUTURE_IF_ERROR(expr, c_api)                         \
  do {                                                                   \
    PJRT_Error* error = (expr);                                          \
    std::unique_ptr<PJRT_Error, pjrt::PJRT_ErrorDeleter> _error(         \
        error, pjrt::MakeErrorDeleter(c_api));                           \
    absl::Status _status = pjrt::PjrtErrorToStatus(_error.get(), c_api); \
    if (!_status.ok()) {                                                 \
      return xla::Future<>(_status);                                     \
    }                                                                    \
  } while (false)

namespace pjrt {

void PjRtCApiRawBuffer_Destroy(const PJRT_Api* c_api,
                               const PJRT_RawBuffer_Extension* extension,
                               PJRT_RawBuffer* buffer) {
  PJRT_RawBuffer_Destroy_Args args;
  args.struct_size = PJRT_RawBuffer_Destroy_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.buffer = buffer;
  pjrt::LogFatalIfPjrtError(extension->PJRT_RawBuffer_Destroy(&args), c_api);
}

PJRT_Memory* PjRtCApiRawBuffer_GetMemorySpace(
    const PJRT_Api* c_api, const PJRT_RawBuffer_Extension* extension,
    PJRT_RawBuffer* buffer) {
  PJRT_RawBuffer_GetMemorySpace_Args args;
  args.struct_size = PJRT_RawBuffer_GetMemorySpace_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.buffer = buffer;
  args.memory_space = nullptr;
  pjrt::LogFatalIfPjrtError(extension->PJRT_RawBuffer_GetMemorySpace(&args),
                            c_api);
  return args.memory_space;
}

void* PjRtCApiRawBuffer_GetHostPointer(
    const PJRT_Api* c_api, const PJRT_RawBuffer_Extension* extension,
    PJRT_RawBuffer* buffer) {
  PJRT_RawBuffer_GetHostPointer_Args args;
  args.struct_size = PJRT_RawBuffer_GetHostPointer_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.buffer = buffer;
  pjrt::LogFatalIfPjrtError(extension->PJRT_RawBuffer_GetHostPointer(&args),
                            c_api);
  return args.host_pointer;
}

size_t PjRtCApiRawBuffer_GetOnDeviceSizeInBytes(
    const PJRT_Api* c_api, const PJRT_RawBuffer_Extension* extension,
    PJRT_RawBuffer* buffer) {
  PJRT_RawBuffer_GetOnDeviceSizeInBytes_Args args;
  args.struct_size = PJRT_RawBuffer_GetOnDeviceSizeInBytes_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.buffer = buffer;
  pjrt::LogFatalIfPjrtError(
      extension->PJRT_RawBuffer_GetOnDeviceSizeInBytes(&args), c_api);
  return args.on_device_size_in_bytes;
}

xla::Future<> PjRtCApiRawBuffer_CopyRawHostToDevice(
    const PJRT_Api* c_api, const PJRT_RawBuffer_Extension* extension,
    PJRT_RawBuffer* buffer, const void* src, int64_t offset,
    int64_t transfer_size) {
  PJRT_RawBuffer_CopyRawHostToDevice_Args args;
  args.struct_size = PJRT_RawBuffer_CopyRawHostToDevice_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.buffer = buffer;
  args.src = src;
  args.offset = offset;
  args.transfer_size = transfer_size;
  args.event = nullptr;
  PJRT_RETURN_FUTURE_IF_ERROR(
      extension->PJRT_RawBuffer_CopyRawHostToDevice(&args), c_api);
  return pjrt::ConvertCEventToCppFuture(args.event, c_api);
}

xla::Future<> PjRtCApiRawBuffer_CopyRawDeviceToHost(
    const PJRT_Api* c_api, const PJRT_RawBuffer_Extension* extension,
    PJRT_RawBuffer* buffer, void* dst, int64_t offset, int64_t transfer_size) {
  PJRT_RawBuffer_CopyRawDeviceToHost_Args args;
  args.struct_size = PJRT_RawBuffer_CopyRawDeviceToHost_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.buffer = buffer;
  args.dst = dst;
  args.offset = offset;
  args.transfer_size = transfer_size;
  args.event = nullptr;
  PJRT_RETURN_FUTURE_IF_ERROR(
      extension->PJRT_RawBuffer_CopyRawDeviceToHost(&args), c_api);
  return pjrt::ConvertCEventToCppFuture(args.event, c_api);
}

absl::StatusOr<PJRT_RawBuffer*> PjRtCApiBuffer_CreateRawAliasOfBuffer(
    const PJRT_Api* c_api, const PJRT_RawBuffer_Extension* extension,
    PJRT_Buffer* buffer) {
  PJRT_RawBuffer_CreateRawAliasOfBuffer_Args args;
  args.struct_size = PJRT_RawBuffer_CreateRawAliasOfBuffer_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.buffer = buffer;
  args.raw_buffer = nullptr;
  RETURN_STATUS_IF_PJRT_ERROR(
      extension->PJRT_RawBuffer_CreateRawAliasOfBuffer(&args), c_api);
  return args.raw_buffer;
}

}  // namespace pjrt

namespace xla {

PjRtCApiRawBuffer::~PjRtCApiRawBuffer() {
  pjrt::PjRtCApiRawBuffer_Destroy(c_api_, c_extension_, c_buffer_);
}

PJRT_Memory* PjRtCApiRawBuffer::c_memory_space() const {
  return pjrt::PjRtCApiRawBuffer_GetMemorySpace(c_api_, c_extension_,
                                                c_buffer_);
}

void* PjRtCApiRawBuffer::GetHostPointer() const {
  return pjrt::PjRtCApiRawBuffer_GetHostPointer(c_api_, c_extension_,
                                                c_buffer_);
}

size_t PjRtCApiRawBuffer::GetOnDeviceSizeInBytes() const {
  return pjrt::PjRtCApiRawBuffer_GetOnDeviceSizeInBytes(c_api_, c_extension_,
                                                        c_buffer_);
}

Future<> PjRtCApiRawBuffer::CopyRawHostToDevice(const void* src, int64_t offset,
                                                int64_t transfer_size) {
  return pjrt::PjRtCApiRawBuffer_CopyRawHostToDevice(
      c_api_, c_extension_, c_buffer_, src, offset, transfer_size);
}

Future<> PjRtCApiRawBuffer::CopyRawDeviceToHost(void* dst, int64_t offset,
                                                int64_t transfer_size) {
  return pjrt::PjRtCApiRawBuffer_CopyRawDeviceToHost(
      c_api_, c_extension_, c_buffer_, dst, offset, transfer_size);
}

absl::StatusOr<PjRtDeviceEventRef>
PjRtCApiRawBuffer::CopyRawHostToDeviceAndReturnEvent(
    const void* src, int64_t offset, int64_t transfer_size,
    PjRtDeviceEventRefVector dependencies) {
  return static_cast<PjRtRawBufferInterface*>(c_buffer_)
      ->CopyRawHostToDeviceAndReturnEvent(src, offset, transfer_size,
                                          std::move(dependencies));
}

absl::StatusOr<PjRtDeviceEventRef>
PjRtCApiRawBuffer::CopyRawDeviceToHostAndReturnEvent(
    void* dst, int64_t offset, int64_t transfer_size,
    PjRtDeviceEventRefVector dependencies) {
  return static_cast<PjRtRawBufferInterface*>(c_buffer_)
      ->CopyRawDeviceToHostAndReturnEvent(dst, offset, transfer_size,
                                          std::move(dependencies));
}

void* PjRtCApiRawBuffer::OpaqueDeviceMemoryDataPointer() const {
  return static_cast<PjRtRawBufferInterface*>(c_buffer_)
      ->OpaqueDeviceMemoryDataPointer();
}

absl::StatusOr<PjRtRawBufferRef> PjRtCApiRawBuffer::Slice(int64_t offset,
                                                          int64_t size) {
  ABSL_ASSIGN_OR_RETURN(
      auto result,
      static_cast<PjRtRawBufferInterface*>(c_buffer_)->Slice(offset, size));
  return tsl::MakeRef<PjRtCApiRawBuffer>(result.release(), client_, c_api_,
                                         c_extension_);
}

absl::StatusOr<PjRtDeviceEventRef>
PjRtCApiRawBuffer::MakeAllocationReadyEvent() {
  return static_cast<PjRtRawBufferInterface*>(c_buffer_)
      ->MakeAllocationReadyEvent();
}

tsl::AsyncValueRef<PjRtRawBufferInterface::ExternalDmaAccess>
PjRtCApiRawBuffer::AcquireExternalDmaAccess() {
  return static_cast<PjRtRawBufferInterface*>(c_buffer_)
      ->AcquireExternalDmaAccess();
}

void PjRtCApiRawBuffer::CopyTo(
    PjRtRawBufferRef dst_raw_buffer,
    PjRtDeviceEventPromiseRef definition_event_promise,
    PjRtDeviceEventPromiseRef src_usage_event_promise,
    absl::AnyInvocable<void(absl::Status) &&> allocation_event) {
  if (auto* capi_dst = dst_raw_buffer->down_cast<PjRtCApiRawBuffer>()) {
    dst_raw_buffer =
        tsl::FormRef(static_cast<PjRtRawBufferInterface*>(capi_dst->c_buffer_));
  }

  static_cast<PjRtRawBufferInterface*>(c_buffer_)->CopyTo(
      std::move(dst_raw_buffer), std::move(definition_event_promise),
      std::move(src_usage_event_promise), std::move(allocation_event));
}

void PjRtCApiRawBuffer::ScheduleCopyTo(
    PjRtDeviceEventRefVector transfer_dependency_events,
    PjRtDeviceEventRefVector control_deps, PjRtRawBufferRef dst_raw_buffer,
    PjRtDeviceEventPromiseRef definition_event_promise,
    PjRtDeviceEventPromiseRef src_usage_event_promise,
    absl::AnyInvocable<void(absl::Status) &&> allocation_event) {
  if (auto* capi_dst = dst_raw_buffer->down_cast<PjRtCApiRawBuffer>()) {
    dst_raw_buffer =
        tsl::FormRef(static_cast<PjRtRawBufferInterface*>(capi_dst->c_buffer_));
  }

  static_cast<PjRtRawBufferInterface*>(c_buffer_)->ScheduleCopyTo(
      std::move(transfer_dependency_events), std::move(control_deps),
      std::move(dst_raw_buffer), std::move(definition_event_promise),
      std::move(src_usage_event_promise), std::move(allocation_event));
}

PjRtDeviceEventPtr PjRtCApiRawBuffer::GetRawBufferAsyncValue() {
  return static_cast<PjRtRawBufferInterface*>(c_buffer_)
      ->GetRawBufferAsyncValue();
}

bool PjRtCApiRawBuffer::is_mutable() const {
  return static_cast<const PjRtRawBufferInterface*>(c_buffer_)->is_mutable();
}

static std::optional<absl::StatusOr<PjRtRawBufferRef>>
PjRtCApiBuffer_CreateRawAliasOfBuffer_Factory(PjRtBuffer* buffer) {
  if (auto* c_api_buffer = dynamic_cast<xla::PjRtCApiBuffer*>(buffer)) {
    auto* c_api = c_api_buffer->pjrt_c_api();
    PJRT_RawBuffer_Extension* extension =
        pjrt::FindExtension<PJRT_RawBuffer_Extension>(
            c_api, PJRT_Extension_Type::PJRT_Extension_Type_RawBuffer);
    if (!extension) {
      return absl::UnimplementedError(
          "RawBuffer extension not implemented in this PJRT plugin.");
    }
    ABSL_ASSIGN_OR_RETURN(PJRT_RawBuffer * raw_buffer,
                     pjrt::PjRtCApiBuffer_CreateRawAliasOfBuffer(
                         c_api, extension, c_api_buffer->c_buffer()));
    if (raw_buffer == nullptr) {
      return PjRtRawBufferRef();
    }
    return tsl::MakeRef<PjRtCApiRawBuffer>(
        raw_buffer, absl::down_cast<PjRtCApiClient*>(c_api_buffer->client()),
        c_api, extension);
  }
  return std::nullopt;
}

REGISTER_PJRT_RAW_BUFFER_FACTORY(PjRtCApiBuffer_CreateRawAliasOfBuffer_Factory);

}  // namespace xla
