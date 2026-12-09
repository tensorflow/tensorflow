/* Copyright 2022 The OpenXLA Authors.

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

#include "xla/pjrt/c/pjrt_c_api_helpers.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "stablehlo/dialect/Version.h"
#include "xla/future.h"
#include "xla/layout.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_layouts_extension.h"
#include "xla/pjrt/c/pjrt_c_api_memory_descriptions_extension.h"
#include "xla/pjrt/c/pjrt_c_api_profiler_extension.h"
#include "xla/pjrt/c/pjrt_c_api_status_utils.h"
#include "xla/pjrt/compiled_memory_stats.h"
#include "xla/pjrt/distributed/coordination/coordination_service.pb.h"
#include "xla/pjrt/distributed/key_value_store_interface.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_common.h"
#include "xla/pjrt/pjrt_device_description.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/primitive_util.h"
#include "xla/shape_util.h"
#include "xla/tsl/framework/allocator.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/protobuf/error_codes.pb.h"
#include "xla/tsl/util/no_cfi_call.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"
#include "tsl/profiler/lib/connected_traceme.h"
#include "tsl/profiler/lib/context_types.h"

namespace pjrt {

constinit const absl::string_view kHloFormat = "hlo";
constinit const absl::string_view kMlirFormat = "mlir";
constinit const absl::string_view kHloWithConfigFormat = "hlo_with_config";

PJRT_ClientDeleter MakeClientDeleter(const PJRT_Api* api) {
  return [api](PJRT_Client* client) -> void {
    PJRT_Client_Destroy_Args destroy_args;
    destroy_args.struct_size = PJRT_Client_Destroy_Args_STRUCT_SIZE;
    destroy_args.extension_start = nullptr;
    destroy_args.client = client;

    pjrt::LogFatalIfPjrtError(
        tsl::NoCfiCall(api->PJRT_Client_Destroy, &destroy_args), api);
  };
}

PJRT_AsyncHostToDeviceTransferManagerDeleter
MakeAsyncHostToDeviceTransferManagerDeleter(const PJRT_Api* api) {
  return [api](
             PJRT_AsyncHostToDeviceTransferManager* transfer_manager) -> void {
    PJRT_AsyncHostToDeviceTransferManager_Destroy_Args destroy_args;
    destroy_args.struct_size =
        PJRT_AsyncHostToDeviceTransferManager_Destroy_Args_STRUCT_SIZE;
    destroy_args.extension_start = nullptr;
    destroy_args.transfer_manager = transfer_manager;
    pjrt::LogFatalIfPjrtError(
        tsl::NoCfiCall(api->PJRT_AsyncHostToDeviceTransferManager_Destroy,
                       &destroy_args),
        api);
  };
}

PJRT_BufferDeleter MakeBufferDeleter(const PJRT_Api* api) {
  return [api](PJRT_Buffer* buffer) -> void {
    PJRT_Buffer_Destroy_Args destroy_args;
    destroy_args.struct_size = PJRT_Buffer_Destroy_Args_STRUCT_SIZE;
    destroy_args.extension_start = nullptr;
    destroy_args.buffer = buffer;

    pjrt::LogFatalIfPjrtError(
        tsl::NoCfiCall(api->PJRT_Buffer_Destroy, &destroy_args), api);
  };
}

PJRT_ExecutableDeleter MakeExecutableDeleter(const PJRT_Api* api) {
  return [api](PJRT_Executable* executable) -> void {
    PJRT_Executable_Destroy_Args args;
    args.struct_size = PJRT_Executable_Destroy_Args_STRUCT_SIZE;
    args.extension_start = nullptr;
    args.executable = executable;
    pjrt::LogFatalIfPjrtError(
        tsl::NoCfiCall(api->PJRT_Executable_Destroy, &args), api);
  };
}

PJRT_LoadedExecutableDeleter MakeLoadedExecutableDeleter(const PJRT_Api* api) {
  return [api](PJRT_LoadedExecutable* executable) -> void {
    PJRT_LoadedExecutable_Destroy_Args args;
    args.struct_size = PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE;
    args.extension_start = nullptr;
    args.executable = executable;
    pjrt::LogFatalIfPjrtError(
        tsl::NoCfiCall(api->PJRT_LoadedExecutable_Destroy, &args), api);
  };
}

PJRT_TopologyDescriptionDeleter MakeTopologyDescriptionDeleter(
    const PJRT_Api* api) {
  return [api](PJRT_TopologyDescription* topology) -> void {
    PJRT_TopologyDescription_Destroy_Args destroy_args;
    destroy_args.struct_size =
        PJRT_TopologyDescription_Destroy_Args_STRUCT_SIZE;
    destroy_args.extension_start = nullptr;
    destroy_args.topology = topology;

    pjrt::LogFatalIfPjrtError(
        tsl::NoCfiCall(api->PJRT_TopologyDescription_Destroy, &destroy_args),
        api);
  };
}

PJRT_Layouts_MemoryLayoutDeleter MakeMemoryLayoutDeleter(const PJRT_Api* api) {
  PJRT_Layouts_Extension* ext_api =
      FindExtension<PJRT_Layouts_Extension>(api, PJRT_Extension_Type_Layouts);
  CHECK_NE(ext_api, nullptr) << "MakeMemoryLayoutDeleter passed PJRT_Api that "
                                "doesn't support layouts extension";
  return [api, ext_api](PJRT_Layouts_MemoryLayout* layout) -> void {
    PJRT_Layouts_MemoryLayout_Destroy_Args args;
    args.struct_size = PJRT_Layouts_MemoryLayout_Destroy_Args_STRUCT_SIZE;
    args.extension_start = nullptr;
    args.layout = layout;
    pjrt::LogFatalIfPjrtError(
        tsl::NoCfiCall(ext_api->PJRT_Layouts_MemoryLayout_Destroy, &args), api);
  };
}

PJRT_EventDeleter MakeEventDeleter(const PJRT_Api* api) {
  CHECK(api != nullptr);
  return [api](PJRT_Event* managed) {
    PJRT_Event_Destroy_Args args;
    args.struct_size = PJRT_Event_Destroy_Args_STRUCT_SIZE;
    args.extension_start = nullptr;
    args.event = managed;

    LogFatalIfPjrtError(tsl::NoCfiCall(api->PJRT_Event_Destroy, &args), api);
  };
}

PJRT_Buffer_Type ConvertToPjRtBufferType(xla::PrimitiveType type) {
  switch (type) {
    case xla::PrimitiveType::PRIMITIVE_TYPE_INVALID:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_INVALID;
    case xla::PrimitiveType::PRED:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_PRED;
    case xla::PrimitiveType::TOKEN:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_TOKEN;
    case xla::PrimitiveType::S1:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_S1;
    case xla::PrimitiveType::S2:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_S2;
    case xla::PrimitiveType::S4:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_S4;
    case xla::PrimitiveType::S8:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_S8;
    case xla::PrimitiveType::S16:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_S16;
    case xla::PrimitiveType::S32:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_S32;
    case xla::PrimitiveType::S64:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_S64;
    case xla::PrimitiveType::U1:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_U1;
    case xla::PrimitiveType::U2:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_U2;
    case xla::PrimitiveType::U4:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_U4;
    case xla::PrimitiveType::U8:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_U8;
    case xla::PrimitiveType::U16:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_U16;
    case xla::PrimitiveType::U32:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_U32;
    case xla::PrimitiveType::U64:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_U64;
    case xla::PrimitiveType::F16:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_F16;
    case xla::PrimitiveType::F32:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_F32;
    case xla::PrimitiveType::BF16:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_BF16;
    case xla::PrimitiveType::F64:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_F64;
    case xla::PrimitiveType::F4E2M1FN:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_F4E2M1FN;
    case xla::PrimitiveType::F6E2M3FN:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_F6E2M3FN;
    case xla::PrimitiveType::F6E3M2FN:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_F6E3M2FN;
    case xla::PrimitiveType::F8E5M2:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_F8E5M2;
    case xla::PrimitiveType::F8E4M3:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_F8E4M3;
    case xla::PrimitiveType::F8E4M3FN:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_F8E4M3FN;
    case xla::PrimitiveType::F8E4M3B11FNUZ:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_F8E4M3B11FNUZ;
    case xla::PrimitiveType::F8E5M2FNUZ:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_F8E5M2FNUZ;
    case xla::PrimitiveType::F8E4M3FNUZ:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_F8E4M3FNUZ;
    case xla::PrimitiveType::F8E3M4:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_F8E3M4;
    case xla::PrimitiveType::F8E5M3FNU:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_F8E5M3FNU;
    case xla::PrimitiveType::F8E8M0FNU:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_F8E8M0FNU;
    case xla::PrimitiveType::C64:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_C64;
    case xla::PrimitiveType::C128:
      return PJRT_Buffer_Type::PJRT_Buffer_Type_C128;
    default:
      CHECK(false)
          << "Element type of the shape is not supported in C API layer: "
          << xla::primitive_util::LowercasePrimitiveTypeName(type);
  }
}

xla::PrimitiveType ConvertFromPjRtBufferType(PJRT_Buffer_Type type) {
  switch (type) {
    case PJRT_Buffer_Type::PJRT_Buffer_Type_PRED:
      return xla::PrimitiveType::PRED;
    case PJRT_Buffer_Type::PJRT_Buffer_Type_TOKEN:
      return xla::PrimitiveType::TOKEN;
    case PJRT_Buffer_Type::PJRT_Buffer_Type_S1:
      return xla::PrimitiveType::S1;
    case PJRT_Buffer_Type::PJRT_Buffer_Type_S2:
      return xla::PrimitiveType::S2;
    case PJRT_Buffer_Type::PJRT_Buffer_Type_S4:
      return xla::PrimitiveType::S4;
    case PJRT_Buffer_Type::PJRT_Buffer_Type_S8:
      return xla::PrimitiveType::S8;
    case PJRT_Buffer_Type::PJRT_Buffer_Type_S16:
      return xla::PrimitiveType::S16;
    case PJRT_Buffer_Type::PJRT_Buffer_Type_S32:
      return xla::PrimitiveType::S32;
    case PJRT_Buffer_Type::PJRT_Buffer_Type_S64:
      return xla::PrimitiveType::S64;
    case PJRT_Buffer_Type::PJRT_Buffer_Type_U1:
      return xla::PrimitiveType::U1;
    case PJRT_Buffer_Type::PJRT_Buffer_Type_U2:
      return xla::PrimitiveType::U2;
    case PJRT_Buffer_Type::PJRT_Buffer_Type_U4:
      return xla::PrimitiveType::U4;
    case PJRT_Buffer_Type::PJRT_Buffer_Type_U8:
      return xla::PrimitiveType::U8;
    case PJRT_Buffer_Type::PJRT_Buffer_Type_U16:
      return xla::PrimitiveType::U16;
    case PJRT_Buffer_Type::PJRT_Buffer_Type_U32:
      return xla::PrimitiveType::U32;
    case PJRT_Buffer_Type::PJRT_Buffer_Type_U64:
      return xla::PrimitiveType::U64;
    case PJRT_Buffer_Type::PJRT_Buffer_Type_F16:
      return xla::PrimitiveType::F16;
    case PJRT_Buffer_Type::PJRT_Buffer_Type_F32:
      return xla::PrimitiveType::F32;
    case PJRT_Buffer_Type::PJRT_Buffer_Type_BF16:
      return xla::PrimitiveType::BF16;
    case PJRT_Buffer_Type::PJRT_Buffer_Type_F64:
      return xla::PrimitiveType::F64;
    case PJRT_Buffer_Type::PJRT_Buffer_Type_C64:
      return xla::PrimitiveType::C64;
    case PJRT_Buffer_Type::PJRT_Buffer_Type_C128:
      return xla::PrimitiveType::C128;
    case PJRT_Buffer_Type::PJRT_Buffer_Type_F4E2M1FN:
      return xla::PrimitiveType::F4E2M1FN;
    case PJRT_Buffer_Type::PJRT_Buffer_Type_F6E2M3FN:
      return xla::PrimitiveType::F6E2M3FN;
    case PJRT_Buffer_Type::PJRT_Buffer_Type_F6E3M2FN:
      return xla::PrimitiveType::F6E3M2FN;
    case PJRT_Buffer_Type::PJRT_Buffer_Type_F8E5M2:
      return xla::PrimitiveType::F8E5M2;
    case PJRT_Buffer_Type::PJRT_Buffer_Type_F8E4M3:
      return xla::PrimitiveType::F8E4M3;
    case PJRT_Buffer_Type::PJRT_Buffer_Type_F8E4M3FN:
      return xla::PrimitiveType::F8E4M3FN;
    case PJRT_Buffer_Type::PJRT_Buffer_Type_F8E4M3B11FNUZ:
      return xla::PrimitiveType::F8E4M3B11FNUZ;
    case PJRT_Buffer_Type::PJRT_Buffer_Type_F8E5M2FNUZ:
      return xla::PrimitiveType::F8E5M2FNUZ;
    case PJRT_Buffer_Type::PJRT_Buffer_Type_F8E4M3FNUZ:
      return xla::PrimitiveType::F8E4M3FNUZ;
    case PJRT_Buffer_Type::PJRT_Buffer_Type_F8E3M4:
      return xla::PrimitiveType::F8E3M4;
    case PJRT_Buffer_Type::PJRT_Buffer_Type_F8E5M3FNU:
      return xla::PrimitiveType::F8E5M3FNU;
    case PJRT_Buffer_Type::PJRT_Buffer_Type_F8E8M0FNU:
      return xla::PrimitiveType::F8E8M0FNU;
    default:
      CHECK(false) << "Buffer type is not supported in C API layer.";
  }
}

const char* HostBufferSemanticsToString(
    xla::PjRtClient::HostBufferSemantics h) {
  switch (h) {
    case xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall:
      return "xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall";
    case xla::PjRtClient::HostBufferSemantics::kImmutableZeroCopy:
      return "xla::PjRtClient::HostBufferSemantics::kImmutableZeroCopy";
    case xla::PjRtClient::HostBufferSemantics::kMutableZeroCopy:
      return "xla::PjRtClient::HostBufferSemantics::kMutableZeroCopy";
    case xla::PjRtClient::HostBufferSemantics::kImmutableUntilTransferCompletes:
      return "xla::PjRtClient::HostBufferSemantics::"
             "kImmutableUntilTransferCompletes";
  }
}

PJRT_HostBufferSemantics ConvertToPjRtHostBufferSemantics(
    xla::PjRtClient::HostBufferSemantics buffer_semantics) {
  switch (buffer_semantics) {
    case xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall:
      return PJRT_HostBufferSemantics::
          PJRT_HostBufferSemantics_kImmutableOnlyDuringCall;
    case xla::PjRtClient::HostBufferSemantics::kImmutableUntilTransferCompletes:
      return PJRT_HostBufferSemantics::
          PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes;
    case xla::PjRtClient::HostBufferSemantics::kImmutableZeroCopy:
      return PJRT_HostBufferSemantics::
          PJRT_HostBufferSemantics_kImmutableZeroCopy;
    case xla::PjRtClient::HostBufferSemantics::kMutableZeroCopy:
      return PJRT_HostBufferSemantics::
          PJRT_HostBufferSemantics_kMutableZeroCopy;
    default:
      CHECK(false)
          << "Input host buffer semantics is not supported in C API layer: "
          << HostBufferSemanticsToString(buffer_semantics);
  }
}

xla::PjRtClient::HostBufferSemantics ConvertFromPjRtHostBufferSemantics(
    PJRT_HostBufferSemantics buffer_semantics) {
  switch (buffer_semantics) {
    case PJRT_HostBufferSemantics::
        PJRT_HostBufferSemantics_kImmutableOnlyDuringCall:
      return xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall;
    case PJRT_HostBufferSemantics::
        PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes:
      return xla::PjRtClient::HostBufferSemantics::
          kImmutableUntilTransferCompletes;
    case PJRT_HostBufferSemantics::PJRT_HostBufferSemantics_kImmutableZeroCopy:
      return xla::PjRtClient::HostBufferSemantics::kImmutableZeroCopy;
    case PJRT_HostBufferSemantics::PJRT_HostBufferSemantics_kMutableZeroCopy:
      return xla::PjRtClient::HostBufferSemantics::kMutableZeroCopy;
  }
}

xla::Future<> ConvertCEventToCppFuture(PJRT_Event* c_event,
                                       const PJRT_Api* c_api) {
  PJRT_Event_OnReady_Args event_onready_args;
  event_onready_args.struct_size = PJRT_Event_OnReady_Args_STRUCT_SIZE;
  event_onready_args.extension_start = nullptr;
  event_onready_args.event = c_event;

  auto [promise, future] = xla::MakePromise();
  event_onready_args.user_arg = new std::function<void(PJRT_Error*)>(
      [promise = std::move(promise).ToShared(), c_event,
       c_api](PJRT_Error* error) mutable {
        if (error != nullptr) {
          promise->Set(::pjrt::PjrtErrorToStatus(error, c_api));
          ::pjrt::MakeErrorDeleter(c_api)(error);
        } else {
          promise->Set();
        }
        ::pjrt::MakeEventDeleter(c_api)(c_event);
      });
  event_onready_args.callback = [](PJRT_Error* error, void* arg) {
    std::function<void(PJRT_Error*)>* set_future =
        reinterpret_cast<std::function<void(PJRT_Error*)>*>(arg);
    (*set_future)(error);
    delete set_future;
  };

  PJRT_Error* error =
      tsl::NoCfiCall(c_api->PJRT_Event_OnReady, &event_onready_args);
  if (error != nullptr) {
    return xla::Future<>(::pjrt::PjrtErrorToStatus(error, c_api));
  }
  return std::move(future);
}

static absl::StatusOr<PJRT_NamedValue> ConvertToPjRtNamedValue(
    const std::string& name, const xla::PjRtValueType& value) {
  PJRT_NamedValue c_value;
  c_value.struct_size = PJRT_NamedValue_STRUCT_SIZE;
  c_value.extension_start = nullptr;
  c_value.name = name.c_str();
  c_value.name_size = name.size();

  if (std::holds_alternative<std::string>(value)) {
    c_value.type = PJRT_NamedValue_Type::PJRT_NamedValue_kString;
    const std::string& option_string_value = std::get<std::string>(value);
    c_value.string_value = option_string_value.c_str();
    c_value.value_size = option_string_value.size();
  } else if (std::holds_alternative<int64_t>(value)) {
    c_value.type = PJRT_NamedValue_Type::PJRT_NamedValue_kInt64;
    c_value.int64_value = std::get<int64_t>(value);
    c_value.value_size = 1;
  } else if (std::holds_alternative<std::vector<int64_t>>(value)) {
    c_value.type = PJRT_NamedValue_Type::PJRT_NamedValue_kInt64List;
    const std::vector<int64_t>& option_int_list_value =
        std::get<std::vector<int64_t>>(value);
    c_value.int64_array_value = option_int_list_value.data();
    c_value.value_size = option_int_list_value.size();
  } else if (std::holds_alternative<float>(value)) {
    c_value.type = PJRT_NamedValue_Type::PJRT_NamedValue_kFloat;
    c_value.float_value = std::get<float>(value);
    c_value.value_size = 1;
  } else if (std::holds_alternative<bool>(value)) {
    c_value.type = PJRT_NamedValue_Type::PJRT_NamedValue_kBool;
    c_value.bool_value = std::get<bool>(value);
    c_value.value_size = 1;
  } else {
    return absl::InvalidArgumentError(absl::StrCat(
        "Unexpected PjRtValueType: '", value.index(), " with name: ", name));
  }

  return c_value;
}

absl::StatusOr<std::vector<PJRT_NamedValue>> ConvertToPjRtNamedValueList(
    const absl::flat_hash_map<std::string, xla::PjRtValueType>& cpp_value_map) {
  std::vector<PJRT_NamedValue> c_value_list;
  c_value_list.reserve(cpp_value_map.size());
  for (const auto& [name, value] : cpp_value_map) {
    ABSL_ASSIGN_OR_RETURN(PJRT_NamedValue c_value,
                     ConvertToPjRtNamedValue(name, value));
    c_value_list.push_back(c_value);
  }
  return c_value_list;
}

absl::flat_hash_map<std::string, xla::PjRtValueType>
ConvertFromPjRtNamedValueList(const PJRT_NamedValue* c_value_list,
                              size_t list_size) {
  absl::flat_hash_map<std::string, xla::PjRtValueType> cpp_value_map;
  for (int i = 0; i < list_size; ++i) {
    const PJRT_NamedValue& c_value = c_value_list[i];
    absl::string_view name = absl::string_view(c_value.name, c_value.name_size);
    switch (c_value.type) {
      case PJRT_NamedValue_Type::PJRT_NamedValue_kString: {
        std::string string_value(c_value.string_value, c_value.value_size);
        cpp_value_map[name] = xla::PjRtValueType(string_value);
        break;
      }
      case PJRT_NamedValue_Type::PJRT_NamedValue_kInt64: {
        cpp_value_map[name] = xla::PjRtValueType(c_value.int64_value);
        break;
      }
      case PJRT_NamedValue_Type::PJRT_NamedValue_kInt64List: {
        const int64_t* array_ptr(c_value.int64_array_value);
        std::vector<int64_t> int64_array(array_ptr,
                                         array_ptr + c_value.value_size);
        cpp_value_map[name] = xla::PjRtValueType(int64_array);
        break;
      }
      case PJRT_NamedValue_Type::PJRT_NamedValue_kFloat: {
        cpp_value_map[name] = xla::PjRtValueType(c_value.float_value);
        break;
      }
      case PJRT_NamedValue_Type::PJRT_NamedValue_kBool: {
        cpp_value_map[name] = xla::PjRtValueType(c_value.bool_value);
        break;
      }
      default: {
        LOG(FATAL) << "Unexpected PJRT_NamedValue type: " << c_value.type
                   << " with name: " << name;
        break;
      }
    }
  }
  return cpp_value_map;
}

static absl::StatusOr<PJRT_NamedValue_Type> GetPjrtNamedValueType(
    xla::PjRtValueType cpp_value) {
  if (std::holds_alternative<std::string>(cpp_value)) {
    return PJRT_NamedValue_Type::PJRT_NamedValue_kString;
  }
  if (std::holds_alternative<int64_t>(cpp_value)) {
    return PJRT_NamedValue_Type::PJRT_NamedValue_kInt64;
  }
  if (std::holds_alternative<std::vector<int64_t>>(cpp_value)) {
    return PJRT_NamedValue_Type::PJRT_NamedValue_kInt64List;
  }
  if (std::holds_alternative<float>(cpp_value)) {
    return PJRT_NamedValue_Type::PJRT_NamedValue_kFloat;
  }
  if (std::holds_alternative<bool>(cpp_value)) {
    return PJRT_NamedValue_Type::PJRT_NamedValue_kBool;
  }
  return absl::InvalidArgumentError(
      absl::StrCat("Unexpected PjRtValueType with index", cpp_value.index()));
}

absl::Status ValidateCreateOptions(
    const absl::flat_hash_map<std::string, xla::PjRtValueType>& value_map,
    const absl::flat_hash_map<std::string, PJRT_NamedValue_Type>&
        expected_name_and_types) {
  for (const auto& [name, value] : value_map) {
    auto it = expected_name_and_types.find(name);
    if (it == expected_name_and_types.end()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Unexpected option name passed to PJRT_Client_Create: ", name));
    }
    ABSL_ASSIGN_OR_RETURN(PJRT_NamedValue_Type type, GetPjrtNamedValueType(value));
    if (type != it->second) {
      return absl::InvalidArgumentError(
          absl::StrCat("Option passed to PJRT_Client_Create with name ", name,
                       " has type index ", value.index(),
                       " but expected type index is ", it->second));
    }
  }
  return absl::OkStatus();
}

static PJRT_NamedValue XlaVersion(absl::string_view name) {
  PJRT_NamedValue c_value;
  c_value.struct_size = PJRT_NamedValue_STRUCT_SIZE;
  c_value.extension_start = nullptr;
  c_value.name = name.data();
  c_value.name_size = name.size();
  c_value.type = PJRT_NamedValue_Type::PJRT_NamedValue_kInt64;
  // TODO(b/327203806): figure out where to keep the xla_version.
  c_value.int64_value = 2;
  c_value.value_size = 1;
  return c_value;
}

template <int storage_slot>
static PJRT_NamedValue StableHloVersion(absl::string_view name,
                                        mlir::vhlo::Version version) {
  PJRT_NamedValue c_value;
  c_value.struct_size = PJRT_NamedValue_STRUCT_SIZE;
  c_value.extension_start = nullptr;
  c_value.name = name.data();
  c_value.name_size = name.size();
  c_value.type = PJRT_NamedValue_Type::PJRT_NamedValue_kInt64List;
  static int64_t triple[3] = {version.getMajor(), version.getMinor(),
                              version.getPatch()};
  c_value.int64_array_value = triple;
  c_value.value_size = 3;
  return c_value;
}

const std::vector<PJRT_NamedValue>& GetXlaPluginCAttributes() {
  static const std::vector<PJRT_NamedValue>* c_values =
      new std::vector<PJRT_NamedValue>({
          XlaVersion("xla_version"),
          StableHloVersion<0>("stablehlo_current_version",
                              mlir::vhlo::Version::getCurrentVersion()),
          StableHloVersion<1>("stablehlo_minimum_version",
                              mlir::vhlo::Version::getMinimumVersion()),
      });
  return *c_values;
}

static std::string StructSizeErrorMsg(absl::string_view struct_name,
                                      size_t expected_size,
                                      size_t actual_size) {
  std::string error_msg = absl::StrCat(
      "Unexpected ", struct_name, " size: expected ", expected_size, ", got ",
      actual_size,
      ". The plugin is likely built with a later version than the framework.");
#if defined(PJRT_API_MAJOR)
  absl::StrAppend(&error_msg, " This plugin is built with PJRT API version ",
                  PJRT_API_MAJOR, ".", PJRT_API_MINOR, ".");
#endif  // PJRT_API_MAJOR
  return error_msg;
}

absl::Status ActualStructSizeIsGreaterOrEqual(absl::string_view struct_name,
                                              size_t expected_size,
                                              size_t actual_size) {
  if (actual_size < expected_size) {
    return absl::InvalidArgumentError(
        StructSizeErrorMsg(struct_name, expected_size, actual_size));
  }
  if (actual_size > expected_size) {
    VLOG(2) << StructSizeErrorMsg(struct_name, expected_size, actual_size);
  }
  return absl::OkStatus();
}

absl::string_view GetPlatformVersion(PJRT_Client* client, const PJRT_Api* api) {
  PJRT_Client_PlatformVersion_Args args;
  args.struct_size = PJRT_Client_PlatformVersion_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.client = client;
  LogFatalIfPjrtError(tsl::NoCfiCall(api->PJRT_Client_PlatformVersion, &args),
                      api);

  absl::string_view platform_version(args.platform_version,
                                     args.platform_version_size);
  return platform_version;
}

absl::string_view GetPlatformVersion(PJRT_TopologyDescription* c_topology,
                                     const PJRT_Api* api) {
  PJRT_TopologyDescription_PlatformVersion_Args args;
  args.struct_size = PJRT_TopologyDescription_PlatformVersion_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.topology = c_topology;
  pjrt::LogFatalIfPjrtError(
      tsl::NoCfiCall(api->PJRT_TopologyDescription_PlatformVersion, &args),
      api);
  return absl::string_view(args.platform_version, args.platform_version_size);
}

absl::string_view GetPlatformName(PJRT_Client* client, const PJRT_Api* api) {
  PJRT_Client_PlatformName_Args args;
  args.client = client;
  args.struct_size = PJRT_Client_PlatformName_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  pjrt::LogFatalIfPjrtError(
      tsl::NoCfiCall(api->PJRT_Client_PlatformName, &args), api);

  absl::string_view platform_name(args.platform_name, args.platform_name_size);
  return platform_name;
}

absl::StatusOr<PJRT_TopologyDescription*> GetTopologyDescription(
    PJRT_Client* client, const PJRT_Api* api) {
  PJRT_Client_TopologyDescription_Args args;
  args.struct_size = PJRT_Client_TopologyDescription_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.client = client;
  RETURN_STATUS_IF_PJRT_ERROR(
      tsl::NoCfiCall(api->PJRT_Client_TopologyDescription, &args), api);
  return args.topology;
}

PJRT_Chunk ConvertFromCppChunk(xla::PjRtChunk chunk) {
  // `deleter_arg` holds a copy of the original xla::PjRtChunk
  // deleter. The original xla::PjRtChunk `input` releases its ownership
  // of data, which will subsequently be managed by `deleter` along with
  // `deleter_arg`.
  PJRT_Chunk c_chunk;
  c_chunk.data = chunk.data();
  c_chunk.size = static_cast<size_t>(chunk.size());
  c_chunk.deleter_arg = new std::function(chunk.deleter());
  c_chunk.deleter = [](void* data, void* deleter_arg) {
    auto* deleter = reinterpret_cast<std::function<void(void*)>*>(deleter_arg);
    (*deleter)(data);
    delete deleter;
  };

  // Release the ownership of `chunk.data()`, so it can be managed by `c_chunk`.
  chunk.release();

  return c_chunk;
}

xla::PjRtChunk ConvertToCppChunk(const PJRT_Chunk& chunk) {
  struct Deleter {
    void* deleter_arg;
    decltype(chunk.deleter) deleter;
    ABSL_ATTRIBUTE_NO_SANITIZE_CFI void operator()(void* data) const {
      deleter(data, deleter_arg);
    }
  };
  return xla::PjRtChunk(chunk.data, chunk.size,
                        Deleter{chunk.deleter_arg, chunk.deleter});
}

PJRT_DeviceDescription* GetDeviceDescription(const PJRT_Api* api,
                                             PJRT_Device* device) {
  PJRT_Device_GetDescription_Args args;
  args.struct_size = PJRT_Device_GetDescription_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.device = device;
  pjrt::LogFatalIfPjrtError(
      tsl::NoCfiCall(api->PJRT_Device_GetDescription, &args), api);
  return args.device_description;
}

absl::Span<PJRT_Memory* const> GetAddressableMemories(const PJRT_Api* api,
                                                      PJRT_Device* device) {
  PJRT_Device_AddressableMemories_Args args;
  args.struct_size = PJRT_Device_AddressableMemories_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.device = device;
  pjrt::LogFatalIfPjrtError(
      tsl::NoCfiCall(api->PJRT_Device_AddressableMemories, &args), api);
  return absl::MakeSpan(args.memories, args.num_memories);
}

int GetId(const PJRT_Api* api, PJRT_DeviceDescription* device_desc) {
  PJRT_DeviceDescription_Id_Args args = PJRT_DeviceDescription_Id_Args{
      PJRT_DeviceDescription_Id_Args_STRUCT_SIZE, nullptr, device_desc};
  pjrt::LogFatalIfPjrtError(
      tsl::NoCfiCall(api->PJRT_DeviceDescription_Id, &args), api);
  return args.id;
}

static void PjRtValueDeleterCallback(char* value) { delete[] value; }

static PJRT_KeyValueGetCFunc ToKVGetCFunc(
    xla::KeyValueStoreInterface* kv_store) {
  return [kv_store](PJRT_KeyValueGetCallback_Args* args) -> PJRT_Error* {
    absl::StatusOr<std::string> output =
        kv_store->Get(absl::string_view(args->key, args->key_size),
                      absl::Milliseconds(args->timeout_in_ms));
    if (!output.ok()) {
      absl::string_view message = output.status().message();
      return tsl::NoCfiCall(*args->callback_error,
                            StatusCodeToPjrtErrorCode(output.status().code()),
                            message.data(), message.size());
    }
    args->value = new char[output->size()];
    std::copy(output->begin(), output->end(), args->value);
    args->value_size = output->size();
    args->value_deleter_callback = &PjRtValueDeleterCallback;
    return nullptr;
  };
}

static PJRT_KeyValueTryGetCFunc ToKVTryGetCFunc(
    xla::KeyValueStoreInterface* kv_store) {
  return [kv_store](PJRT_KeyValueTryGetCallback_Args* args) -> PJRT_Error* {
    absl::StatusOr<std::string> output =
        kv_store->TryGet(absl::string_view(args->key, args->key_size));
    if (!output.ok()) {
      absl::string_view message = output.status().message();
      return tsl::NoCfiCall(*args->callback_error,
                            StatusCodeToPjrtErrorCode(output.status().code()),
                            message.data(), message.size());
    }
    args->value = new char[output->size()];
    std::copy(output->begin(), output->end(), args->value);
    args->value_size = output->size();
    args->value_deleter_callback = &PjRtValueDeleterCallback;
    return nullptr;
  };
}

static PJRT_KeyValuePutCFunc ToKVPutCFunc(
    xla::KeyValueStoreInterface* kv_store) {
  return [kv_store](PJRT_KeyValuePutCallback_Args* args) -> PJRT_Error* {
    absl::Status status =
        kv_store->Set(absl::string_view(args->key, args->key_size),
                      absl::string_view(args->value, args->value_size));
    if (!status.ok()) {
      absl::string_view message = status.message();
      return tsl::NoCfiCall(*args->callback_error,
                            StatusCodeToPjrtErrorCode(status.code()),
                            message.data(), message.size());
    }
    return nullptr;
  };
}

static PJRT_KeyValueGetCallback ToCKVGetCallback(
    PJRT_KeyValueGetCFunc* kv_get_c_func) {
  return [](PJRT_KeyValueGetCallback_Args* args) -> PJRT_Error* {
    PJRT_KeyValueGetCFunc* kv_get_c_func =
        reinterpret_cast<PJRT_KeyValueGetCFunc*>(args->user_arg);
    if (kv_get_c_func == nullptr) {
      absl::Status status = xla::InvalidArgument(
          "got nullptr for PJRT_KeyValueGet_Args.user_arg");
      return tsl::NoCfiCall(*args->callback_error,
                            StatusCodeToPjrtErrorCode(status.code()),
                            status.message().data(), status.message().size());
    }
    return (*kv_get_c_func)(args);
  };
}

static PJRT_KeyValueTryGetCallback ToCKVTryGetCallback(
    PJRT_KeyValueTryGetCFunc* kv_try_get_c_func) {
  return [](PJRT_KeyValueTryGetCallback_Args* args) -> PJRT_Error* {
    PJRT_KeyValueTryGetCFunc* kv_try_get_c_func =
        reinterpret_cast<PJRT_KeyValueTryGetCFunc*>(args->user_arg);
    if (kv_try_get_c_func == nullptr) {
      absl::Status status = xla::InvalidArgument(
          "got nullptr for PJRT_KeyValueTryGet_Args.user_arg");
      return tsl::NoCfiCall(*args->callback_error,
                            StatusCodeToPjrtErrorCode(status.code()),
                            status.message().data(), status.message().size());
    }
    return (*kv_try_get_c_func)(args);
  };
}

static PJRT_KeyValuePutCallback ToCKVPutCallback(
    PJRT_KeyValuePutCFunc* kv_put_c_func) {
  return [](PJRT_KeyValuePutCallback_Args* args) -> PJRT_Error* {
    PJRT_KeyValuePutCFunc* kv_put_c_func =
        reinterpret_cast<PJRT_KeyValuePutCFunc*>(args->user_arg);
    if (kv_put_c_func == nullptr) {
      absl::Status status = xla::InvalidArgument(
          "got nullptr for PJRT_KeyValuePut_Args.user_arg");
      return tsl::NoCfiCall(*args->callback_error,
                            StatusCodeToPjrtErrorCode(status.code()),
                            status.message().data(), status.message().size());
    }
    return (*kv_put_c_func)(args);
  };
}

std::unique_ptr<PJRT_KeyValueCallbackData> ConvertToCKeyValueCallbacks(
    std::shared_ptr<xla::KeyValueStoreInterface> kv_store) {
  auto kv_callback_data = std::make_unique<PJRT_KeyValueCallbackData>();
  kv_callback_data->kv_get_c_func = ToKVGetCFunc(kv_store.get());
  kv_callback_data->kv_try_get_c_func = ToKVTryGetCFunc(kv_store.get());
  kv_callback_data->kv_put_c_func = ToKVPutCFunc(kv_store.get());
  kv_callback_data->c_kv_get =
      ToCKVGetCallback(&kv_callback_data->kv_get_c_func);
  kv_callback_data->c_kv_try_get =
      ToCKVTryGetCallback(&kv_callback_data->kv_try_get_c_func);
  kv_callback_data->c_kv_put =
      ToCKVPutCallback(&kv_callback_data->kv_put_c_func);
  kv_callback_data->kv_store = std::move(kv_store);
  return kv_callback_data;
}

PJRT_SendCallbackInfo CppSendCallbackToCSendCallback(
    xla::SendCallback cpp_send_callback,
    PJRT_SendCallbackFunction* send_callback_function) {
  return PJRT_SendCallbackInfo{
      cpp_send_callback.channel_id,
      // this is the void* user_arg to capture `cpp_send_callback.callback`
      send_callback_function,
      // this is the function pointer, PJRT_SendCallback
      [](PJRT_Chunk* chunk, PJRT_CallbackError* callback_error,
         size_t total_size_in_bytes, bool done, void* user_arg) -> PJRT_Error* {
        // PJRT_SendCallback, `send_callback` is internal C interface callback
        // representation that cpatures the client C++ callback in void*
        // `user_arg` and reinterprets in the lower-level runtime for execution.
        // `user_arg` captures `send_callback_function` which is
        // SendCallbackFunction*.
        PJRT_SendCallbackFunction* send_callback =
            reinterpret_cast<PJRT_SendCallbackFunction*>(user_arg);
        return (*send_callback)(chunk, callback_error, total_size_in_bytes,
                                done);
      }};
}

PJRT_RecvCallbackInfo CppRecvCallbackToCRecvCallback(
    xla::RecvCallback cpp_recv_callback,
    PJRT_RecvCallbackFunction* recv_callback_function) {
  return PJRT_RecvCallbackInfo{
      cpp_recv_callback.channel_id,
      // this is the void* user_arg to capture `cpp_recv_callback.callback`
      recv_callback_function,
      // this is the function pointer, PJRT_RecvCallback
      [](PJRT_CopyToDeviceStream* stream, void* user_arg) {
        // PJRT_RecvCallback, `recv_callback` is internal C interface callback
        // representation that cpatures the client C++ callback in void*
        // `user_arg` and reinterprets in the lower-level runtime for execution.
        // `user_arg` captures `recv_callback_function` which is
        // RecvCallbackFunction*.
        auto* recv_callback =
            reinterpret_cast<std::function<void(PJRT_CopyToDeviceStream*)>*>(
                user_arg);
        (*recv_callback)(stream);
      }};
}

absl::StatusOr<BufferMemoryLayoutData> ConvertToBufferMemoryLayoutData(
    const xla::Layout& cpp_layout) {
  BufferMemoryLayoutData layout_data;
  layout_data.c_layout.type =
      PJRT_Buffer_MemoryLayout_Type::PJRT_Buffer_MemoryLayout_Type_Tiled;

  PJRT_Buffer_MemoryLayout_Tiled c_tiled;
  layout_data.minor_to_major.assign(cpp_layout.minor_to_major().begin(),
                                    cpp_layout.minor_to_major().end());
  c_tiled.minor_to_major = layout_data.minor_to_major.data();
  c_tiled.minor_to_major_size = layout_data.minor_to_major.size();
  c_tiled.num_tiles = cpp_layout.tiles().size();
  if (c_tiled.num_tiles >= 0) {
    layout_data.tile_dim_sizes.reserve(c_tiled.num_tiles);
    for (int i = 0; i < c_tiled.num_tiles; ++i) {
      absl::Span<const int64_t> tile_dim = cpp_layout.tiles()[i].dimensions();
      layout_data.tile_dims.insert(layout_data.tile_dims.end(),
                                   tile_dim.begin(), tile_dim.end());
      layout_data.tile_dim_sizes.push_back(tile_dim.size());
    }
    c_tiled.tile_dims = layout_data.tile_dims.data();
    c_tiled.tile_dim_sizes = layout_data.tile_dim_sizes.data();
  }
  layout_data.c_layout.tiled = c_tiled;
  return layout_data;
}

absl::StatusOr<BufferMemoryLayoutData> ConvertToBufferMemoryLayoutData(
    absl::Span<int64_t const> byte_strides) {
  BufferMemoryLayoutData layout_data;
  layout_data.c_layout.type =
      PJRT_Buffer_MemoryLayout_Type::PJRT_Buffer_MemoryLayout_Type_Strides;
  layout_data.c_layout.strides.byte_strides = byte_strides.data();
  layout_data.c_layout.strides.num_byte_strides = byte_strides.size();
  return layout_data;
}

absl::StatusOr<xla::Layout> ConvertToLayout(
    const PJRT_Buffer_MemoryLayout_Tiled& c_tiled) {
  absl::Span<const int64_t> minor_to_major(c_tiled.minor_to_major,
                                           c_tiled.minor_to_major_size);
  absl::InlinedVector<xla::Tile, 1> tiles;
  tiles.reserve(c_tiled.num_tiles);
  const int64_t* current_tile = c_tiled.tile_dims;
  for (int i = 0; i < c_tiled.num_tiles; ++i) {
    tiles.push_back(xla::Tile(
        absl::Span<const int64_t>(current_tile, c_tiled.tile_dim_sizes[i])));
    current_tile += c_tiled.tile_dim_sizes[i];
  }
  xla::Layout layout = xla::Layout(minor_to_major);
  layout.mutable_tiles()->assign(tiles.begin(), tiles.end());
  return layout;
}

PJRT_Buffer_Type GetElementType(const PJRT_Api* api, PJRT_Buffer* buffer) {
  PJRT_Buffer_ElementType_Args args;
  args.struct_size = PJRT_Buffer_ElementType_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.buffer = buffer;
  LogFatalIfPjrtError(tsl::NoCfiCall(api->PJRT_Buffer_ElementType, &args), api);
  return args.type;
}

absl::Span<const int64_t> GetDimensions(const PJRT_Api* api,
                                        PJRT_Buffer* buffer) {
  PJRT_Buffer_Dimensions_Args args;
  args.struct_size = PJRT_Buffer_Dimensions_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.buffer = buffer;
  LogFatalIfPjrtError(tsl::NoCfiCall(api->PJRT_Buffer_Dimensions, &args), api);
  return {args.dims, args.num_dims};
}

std::unique_ptr<PJRT_Layouts_MemoryLayout, PJRT_Layouts_MemoryLayoutDeleter>
GetMemoryLayout(const PJRT_Api* api, PJRT_Buffer* buffer) {
  PJRT_Layouts_PJRT_Buffer_MemoryLayout_Args args;
  args.struct_size = PJRT_Layouts_PJRT_Buffer_MemoryLayout_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.buffer = buffer;
  PJRT_Layouts_Extension* ext_api =
      FindExtension<PJRT_Layouts_Extension>(api, PJRT_Extension_Type_Layouts);
  CHECK_NE(ext_api, nullptr) << "GetMemoryLayout called with PJRT_Api that "
                                "doesn't support layouts extension";
  LogFatalIfPjrtError(
      tsl::NoCfiCall(ext_api->PJRT_Layouts_PJRT_Buffer_MemoryLayout, &args),
      api);
  return std::unique_ptr<PJRT_Layouts_MemoryLayout,
                         PJRT_Layouts_MemoryLayoutDeleter>(
      args.layout, MakeMemoryLayoutDeleter(api));
}

absl::StatusOr<xla::Shape> BuildXlaShapeFromC(
    PJRT_Buffer_Type element_type, const int64_t* dims, size_t num_dims,
    PJRT_Buffer_MemoryLayout* layout) {
  xla::PrimitiveType cpp_element_type = ConvertFromPjRtBufferType(element_type);
  xla::Shape shape;
  if (cpp_element_type == xla::TOKEN) {
    shape = xla::ShapeUtil::MakeTokenShape();
  } else {
    shape = xla::ShapeUtil::MakeShape(
        cpp_element_type, absl::Span<const int64_t>(dims, num_dims));
    if (layout != nullptr) {
      xla::Layout cpp_layout;
      switch (layout->type) {
        case PJRT_Buffer_MemoryLayout_Type::
            PJRT_Buffer_MemoryLayout_Type_Tiled: {
          ABSL_ASSIGN_OR_RETURN(cpp_layout, ConvertToLayout(layout->tiled));
          break;
        }
        case PJRT_Buffer_MemoryLayout_Type::
            PJRT_Buffer_MemoryLayout_Type_Strides: {
          ABSL_RETURN_IF_ERROR(absl::InvalidArgumentError(
              "PJRT_Buffer_MemoryLayout_Type_Strides is not supported to be "
              "converted to a xla::Shape"));
          break;
        }
        default: {
          ABSL_RETURN_IF_ERROR(absl::InvalidArgumentError(
              absl::StrCat("Unexpected PJRT_Buffer_MemoryLayout_Type type: ",
                           layout->type)));
        }
      }
      *shape.mutable_layout() = cpp_layout;
    } else {
      shape.clear_layout();
    }
  }
  return shape;
}

absl::string_view PlatformName(const PJRT_Api* api,
                               const PJRT_TopologyDescription* topo_desc) {
  PJRT_TopologyDescription_PlatformName_Args args;
  args.struct_size = PJRT_TopologyDescription_PlatformName_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.topology = topo_desc;
  LogFatalIfPjrtError(
      tsl::NoCfiCall(api->PJRT_TopologyDescription_PlatformName, &args), api);
  return {args.platform_name, args.platform_name_size};
}

absl::Span<PJRT_DeviceDescription* const> DeviceDescriptions(
    const PJRT_Api* api, const PJRT_TopologyDescription* topo_desc) {
  PJRT_TopologyDescription_GetDeviceDescriptions_Args args;
  args.struct_size =
      PJRT_TopologyDescription_GetDeviceDescriptions_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.topology = topo_desc;
  LogFatalIfPjrtError(
      tsl::NoCfiCall(api->PJRT_TopologyDescription_GetDeviceDescriptions,
                     &args),
      api);
  return {args.descriptions, args.num_descriptions};
}

absl::StatusOr<xla::CompiledMemoryStats> GetCompiledMemoryStats(
    const PJRT_Api* api, PJRT_Executable* executable) {
  PJRT_Executable_GetCompiledMemoryStats_Args args;
  args.struct_size = PJRT_Executable_GetCompiledMemoryStats_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.executable = executable;
  args.peak_memory_in_bytes = 0;
  args.total_size_in_bytes = 0;

  RETURN_STATUS_IF_PJRT_ERROR(
      tsl::NoCfiCall(api->PJRT_Executable_GetCompiledMemoryStats, &args), api);
  xla::CompiledMemoryStats results;
  results.generated_code_size_in_bytes = args.generated_code_size_in_bytes;
  results.argument_size_in_bytes = args.argument_size_in_bytes;
  results.output_size_in_bytes = args.output_size_in_bytes;
  results.alias_size_in_bytes = args.alias_size_in_bytes;
  results.temp_size_in_bytes = args.temp_size_in_bytes;
  results.host_generated_code_size_in_bytes =
      args.host_generated_code_size_in_bytes;
  results.host_argument_size_in_bytes = args.host_argument_size_in_bytes;
  results.host_output_size_in_bytes = args.host_output_size_in_bytes;
  results.host_alias_size_in_bytes = args.host_alias_size_in_bytes;
  results.host_temp_size_in_bytes = args.host_temp_size_in_bytes;
  results.peak_memory_in_bytes = args.peak_memory_in_bytes;
  results.total_size_in_bytes = args.total_size_in_bytes;
  results.total_allocation_bytes = args.total_allocation_bytes;
  results.indefinite_allocations = args.indefinite_allocations;
  results.peak_unpadded_heap_bytes = args.peak_unpadded_heap_bytes;
  return results;
}

PJRT_Profiler_Extension CreatePjrtProfilerExtension(
    absl::string_view traceme_name) {
  tsl::profiler::TraceMeProducer producer(
      traceme_name, tsl::profiler::ContextType::kPjrtLibraryCall);
  int64_t traceme_context_id = producer.GetContextId();
  PJRT_Profiler_Extension profiler_extension{
      PJRT_Extension_Base{
          /*struct_size=*/PJRT_Profiler_Extension_STRUCT_SIZE,
          /*type=*/PJRT_Extension_Type::PJRT_Extension_Type_Profiler,
          /*next=*/nullptr,
      },
      /*profiler_api=*/nullptr,
      /*traceme_context_id=*/traceme_context_id,
  };
  return profiler_extension;
}

PJRT_ShapeSpec ConvertToPjRtShapeSpec(
    const xla::PjRtClient::ShapeSpec& shape_spec) {
  PJRT_ShapeSpec c_shape_spec;
  c_shape_spec.struct_size = PJRT_ShapeSpec_STRUCT_SIZE;
  c_shape_spec.extension_start = nullptr;
  c_shape_spec.element_type =
      pjrt::ConvertToPjRtBufferType(shape_spec.element_type);
  c_shape_spec.dims = shape_spec.dims.data();
  c_shape_spec.num_dims = shape_spec.dims.size();
  return c_shape_spec;
}

xla::PjRtClient::ShapeSpec ConvertFromPjrtShapeSpec(
    PJRT_ShapeSpec c_shape_spec) {
  xla::PjRtClient::ShapeSpec shape_spec;
  shape_spec.element_type =
      pjrt::ConvertFromPjRtBufferType(c_shape_spec.element_type);

  shape_spec.dims = xla::DimensionVector(
      c_shape_spec.dims, c_shape_spec.dims + c_shape_spec.num_dims);
  return shape_spec;
}

std::vector<xla::PjRtMemorySpaceDescription> GetMemorySpaceDescriptions(
    PJRT_DeviceDescription* device_description, const PJRT_Api* c_api,
    absl::StatusOr<xla::PjRtMemorySpaceDescription*>* default_memory) {
  const PJRT_MemoryDescriptions_Extension* extension =
      pjrt::FindExtension<PJRT_MemoryDescriptions_Extension>(
          c_api, PJRT_Extension_Type::PJRT_Extension_Type_MemoryDescriptions);
  if (!extension) return {};

  PJRT_DeviceDescription_MemoryDescriptions_Args mem_desc_args;
  mem_desc_args.struct_size =
      PJRT_DeviceDescription_MemoryDescriptions_Args_STRUCT_SIZE;
  mem_desc_args.extension_start = nullptr;
  mem_desc_args.device_description = device_description;
  pjrt::LogFatalIfPjrtError(
      tsl::NoCfiCall(extension->PJRT_DeviceDescription_MemoryDescriptions,
                     &mem_desc_args),
      c_api);

  std::vector<xla::PjRtMemorySpaceDescription> memory_space_descriptions;
  for (int i = 0; i < mem_desc_args.num_memory_descriptions; i++) {
    PJRT_MemoryDescription_Kind_Args kind_args;
    kind_args.struct_size = PJRT_MemoryDescription_Kind_Args_STRUCT_SIZE;
    kind_args.extension_start = nullptr;
    kind_args.memory_description = mem_desc_args.memory_descriptions[i];
    pjrt::LogFatalIfPjrtError(
        tsl::NoCfiCall(extension->PJRT_MemoryDescription_Kind, &kind_args),
        c_api);
    xla::PjRtMemorySpaceDescription description(
        std::string(kind_args.kind, kind_args.kind_size), kind_args.kind_id);
    memory_space_descriptions.push_back(description);
  }
  *default_memory = {};
  for (int i = 0; i < mem_desc_args.num_memory_descriptions; i++) {
    if (mem_desc_args.default_memory_index == i && default_memory) {
      *default_memory = &memory_space_descriptions[i];
    }
  }
  return memory_space_descriptions;
}
PJRT_Error* InvokePjRtEventWhenReady(
    const PJRT_Api* api, PJRT_Event* event,
    absl::AnyInvocable<void() &&> on_done_with_event) {
  if (on_done_with_event) {
    PJRT_Event_OnReady_Args event_args;
    event_args.struct_size = PJRT_Event_OnReady_Args_STRUCT_SIZE;
    event_args.extension_start = nullptr;
    event_args.event = event;
    event_args.user_arg = new absl::AnyInvocable<void(PJRT_Error*)>(
        [on_done_with_event = std::move(on_done_with_event),
         c_api = api](PJRT_Error* error) mutable {
          if (error) {
            ::pjrt::MakeErrorDeleter(c_api)(error);
          }
          std::move(on_done_with_event)();
        });
    event_args.callback = [](PJRT_Error* error, void* args) {
      auto* on_done_with_event =
          reinterpret_cast<absl::AnyInvocable<void(PJRT_Error*)>*>(args);
      (*on_done_with_event)(error);
      delete on_done_with_event;
    };
    return tsl::NoCfiCall(api->PJRT_Event_OnReady, &event_args);
  }
  return nullptr;
}

PJRT_ProcessState TaskStateToPjRtProcessState(
    xla::coordination::TaskState state) {
  switch (state) {
    case xla::coordination::TaskState::UNSPECIFIED:
      return PJRT_ProcessState_kUnspecified;
    case xla::coordination::TaskState::UNINITIALIZED:
      return PJRT_ProcessState_kUninitialized;
    case xla::coordination::TaskState::DISCONNECTED:
      return PJRT_ProcessState_kDisconnected;
    case xla::coordination::TaskState::CONNECTED:
      return PJRT_ProcessState_kConnected;
    case xla::coordination::TaskState::ERROR:
      return PJRT_ProcessState_kError;
    default:
      LOG(FATAL) << "Unexpected TaskState " << state;
  }
}

xla::coordination::TaskState PjRtProcessStateToTaskState(
    PJRT_ProcessState state) {
  switch (state) {
    case PJRT_ProcessState_kUnspecified:
      return xla::coordination::TaskState::UNSPECIFIED;
    case PJRT_ProcessState_kUninitialized:
      return xla::coordination::TaskState::UNINITIALIZED;
    case PJRT_ProcessState_kDisconnected:
      return xla::coordination::TaskState::DISCONNECTED;
    case PJRT_ProcessState_kConnected:
      return xla::coordination::TaskState::CONNECTED;
    case PJRT_ProcessState_kError:
      return xla::coordination::TaskState::ERROR;
  }
  LOG(FATAL) << "Unexpected PJRT_ProcessState " << state;
}

void PopulatePjRtDeviceMemoryStats(const tsl::AllocatorStats& stats,
                                   PJRT_Device_MemoryStats_Args* args) {
  args->bytes_in_use = stats.bytes_in_use;

  args->peak_bytes_in_use_is_set = true;
  args->peak_bytes_in_use = stats.peak_bytes_in_use;
  args->num_allocs_is_set = true;
  args->num_allocs = stats.num_allocs;
  args->largest_alloc_size_is_set = true;
  args->largest_alloc_size = stats.largest_alloc_size;

  args->bytes_limit_is_set = stats.bytes_limit.has_value();
  if (stats.bytes_limit) {
    args->bytes_limit = *stats.bytes_limit;
  }

  args->bytes_reserved_is_set = true;
  args->bytes_reserved = stats.bytes_reserved;
  args->peak_bytes_reserved_is_set = true;
  args->peak_bytes_reserved = stats.peak_bytes_reserved;

  args->bytes_reservable_limit_is_set =
      stats.bytes_reservable_limit.has_value();
  if (stats.bytes_reservable_limit) {
    args->bytes_reservable_limit = *stats.bytes_reservable_limit;
  }

  args->largest_free_block_bytes_is_set = true;
  args->largest_free_block_bytes = stats.largest_free_block_bytes;

  args->pool_bytes_is_set = stats.pool_bytes.has_value();
  if (stats.pool_bytes) {
    args->pool_bytes = *stats.pool_bytes;
  }

  args->peak_pool_bytes_is_set = stats.peak_pool_bytes.has_value();
  if (stats.peak_pool_bytes) {
    args->peak_pool_bytes = *stats.peak_pool_bytes;
  }

  if (args->struct_size >= PJRT_STRUCT_SIZE(PJRT_Device_MemoryStats_Args,
                                            peak_allocated_bytes_is_set)) {
    args->peak_allocated_bytes_is_set = true;
    args->peak_allocated_bytes = stats.peak_allocated_bytes;
  }
}

tsl::AllocatorStats ConvertFromPjRtDeviceMemoryStats(
    const PJRT_Device_MemoryStats_Args& args) {
  tsl::AllocatorStats result;
  result.bytes_in_use = args.bytes_in_use;

  // The PJRT C API supports optionally returning most fields, but only some
  // fields in tsl::AllocatorStats are optional. Return -1 for unset,
  // non-optional fields.
  result.peak_bytes_in_use =
      args.peak_bytes_in_use_is_set ? args.peak_bytes_in_use : -1;
  result.num_allocs = args.num_allocs_is_set ? args.num_allocs : -1;
  result.largest_alloc_size =
      args.largest_alloc_size_is_set ? args.largest_alloc_size : -1;
  if (args.bytes_limit_is_set) {
    result.bytes_limit = args.bytes_limit;
  }
  result.bytes_reserved = args.bytes_reserved_is_set ? args.bytes_reserved : -1;
  result.peak_bytes_reserved =
      args.peak_bytes_reserved_is_set ? args.peak_bytes_reserved : -1;
  if (args.struct_size >= PJRT_STRUCT_SIZE(PJRT_Device_MemoryStats_Args,
                                           peak_allocated_bytes_is_set) &&
      args.peak_allocated_bytes_is_set) {
    result.peak_allocated_bytes = args.peak_allocated_bytes;
  } else {
    result.peak_allocated_bytes = -1;
  }
  if (args.bytes_reservable_limit_is_set) {
    result.bytes_reservable_limit = args.bytes_reservable_limit;
  }
  result.largest_free_block_bytes =
      args.largest_free_block_bytes_is_set ? args.largest_free_block_bytes : -1;
  if (args.pool_bytes_is_set) {
    result.pool_bytes = args.pool_bytes;
  }
  if (args.peak_pool_bytes_is_set) {
    result.peak_pool_bytes = args.peak_pool_bytes;
  }
  return result;
}

}  // namespace pjrt
