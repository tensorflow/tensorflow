/* Copyright 2023 The OpenXLA Authors.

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
#include "xla/backends/profiler/plugin/plugin_tracer.h"

#include <any>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/strings/string_view.h"
#include "xla/backends/profiler/plugin/profiler_c_api.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/util/no_cfi_call.h"
#include "tsl/profiler/lib/profiler_interface.h"
#include "tsl/profiler/protobuf/profiler_options.pb.h"
#include "tsl/profiler/protobuf/xplane.pb.h"

namespace xla {
namespace profiler {

using tensorflow::profiler::XPlane;
using tensorflow::profiler::XSpace;

namespace {

#define RETURN_STATUS_IF_PLUGIN_PROFILER_ERROR(expr, c_api)                  \
  do {                                                                       \
    PLUGIN_Profiler_Error* error = (expr);                                   \
    std::unique_ptr<PLUGIN_Profiler_Error,                                   \
                    std::function<void(PLUGIN_Profiler_Error*)>>             \
        _error(error, MakeErrorDeleter(c_api));                              \
    absl::Status _status = PluginProfilerErrorToStatus(_error.get(), c_api); \
    if (!_status.ok()) {                                                     \
      return _status;                                                        \
    }                                                                        \
  } while (false)

std::function<void(PLUGIN_Profiler_Error*)> MakeErrorDeleter(
    const PLUGIN_Profiler_Api* api) {
  return [api](PLUGIN_Profiler_Error* error) -> void {
    PLUGIN_Profiler_Error_Destroy_Args destroy_args;
    destroy_args.struct_size = PLUGIN_Profiler_Error_Destroy_Args_STRUCT_SIZE;
    destroy_args.priv = nullptr;
    destroy_args.error = error;

    tsl::NoCfiCall(api->error_destroy, &destroy_args);
  };
}

absl::string_view GetPluginProfilerErrorMessage(
    const PLUGIN_Profiler_Error* error, const PLUGIN_Profiler_Api* api) {
  PLUGIN_Profiler_Error_Message_Args message_args;
  message_args.struct_size = PLUGIN_Profiler_Error_Message_Args_STRUCT_SIZE;
  message_args.priv = nullptr;
  message_args.error = error;
  tsl::NoCfiCall(api->error_message, &message_args);
  return absl::string_view(message_args.message, message_args.message_size);
}

absl::StatusCode PluginProfilerErrorToStatusCode(
    const PLUGIN_Profiler_Error* error, const PLUGIN_Profiler_Api* api) {
  PLUGIN_Profiler_Error_GetCode_Args args;
  args.struct_size = PLUGIN_Profiler_Error_GetCode_Args_STRUCT_SIZE;
  args.priv = nullptr;
  args.error = error;
  PLUGIN_Profiler_Error* get_code_error =
      tsl::NoCfiCall(api->error_get_code, &args);
  if (get_code_error != nullptr) {
    std::unique_ptr<PLUGIN_Profiler_Error,
                    std::function<void(PLUGIN_Profiler_Error*)>>
        error_ptr(get_code_error, MakeErrorDeleter(api));
    LOG(FATAL) << GetPluginProfilerErrorMessage(error_ptr.get(), api);
  }
  return static_cast<absl::StatusCode>(args.code);
}

absl::Status PluginProfilerErrorToStatus(const PLUGIN_Profiler_Error* error,
                                         const PLUGIN_Profiler_Api* api) {
  if (error == nullptr) {
    return absl::OkStatus();
  }
  return absl::Status(PluginProfilerErrorToStatusCode(error, api),
                      GetPluginProfilerErrorMessage(error, api));
}

}  // namespace

PluginTracer::PluginTracer(const PLUGIN_Profiler_Api* profiler_api,
                           const tensorflow::ProfileOptions& options) {
  if (profiler_api == nullptr) {
    LOG(ERROR) << "The plugin does not implement a profiler interface. This "
                  "could restrict the profiling capabilities.";
    return;
  }
  if (profiler_api->struct_size <
      PROFILER_STRUCT_SIZE(PLUGIN_Profiler_Api, collect_data)) {
    LOG(ERROR) << "Unexpected PLUGIN_Profiler_Api size: expected at least "
               << PROFILER_STRUCT_SIZE(PLUGIN_Profiler_Api, collect_data)
               << ", got " << profiler_api->struct_size
               << ". Check installed software versions.";
    return;
  }
  profiler_api_ = profiler_api;

  PLUGIN_Profiler_Create_Args args;
  std::string options_str = options.SerializeAsString();
  args.options = options_str.c_str();
  args.options_size = options_str.size();
  PLUGIN_Profiler_Error* error = tsl::NoCfiCall(profiler_api_->create, &args);
  if (error != nullptr) {
    std::unique_ptr<PLUGIN_Profiler_Error,
                    std::function<void(PLUGIN_Profiler_Error*)>>
        error_ptr(error, MakeErrorDeleter(profiler_api_));
    LOG(ERROR) << GetPluginProfilerErrorMessage(error_ptr.get(), profiler_api_);
    return;
  }

  profiler_ = args.profiler;
}

PluginTracer::~PluginTracer() {
  if (profiler_api_ == nullptr || profiler_ == nullptr) {
    return;
  }
  PLUGIN_Profiler_Destroy_Args args;
  args.profiler = profiler_;
  PLUGIN_Profiler_Error* error = tsl::NoCfiCall(profiler_api_->destroy, &args);
  if (error != nullptr) {
    std::unique_ptr<PLUGIN_Profiler_Error,
                    std::function<void(PLUGIN_Profiler_Error*)>>
        error_ptr(error, MakeErrorDeleter(profiler_api_));
    LOG(ERROR) << GetPluginProfilerErrorMessage(error_ptr.get(), profiler_api_);
    return;
  }
}

absl::Status PluginTracer::Start() {
  PLUGIN_Profiler_Start_Args args;
  args.profiler = profiler_;
  RETURN_STATUS_IF_PLUGIN_PROFILER_ERROR(
      tsl::NoCfiCall(profiler_api_->start, &args), profiler_api_);
  return absl::OkStatus();
}

absl::Status PluginTracer::Stop() {
  PLUGIN_Profiler_Stop_Args args;
  args.profiler = profiler_;
  RETURN_STATUS_IF_PLUGIN_PROFILER_ERROR(
      tsl::NoCfiCall(profiler_api_->stop, &args), profiler_api_);
  return absl::OkStatus();
}

absl::Status PluginTracer::CollectData(XSpace* space) {
  PLUGIN_Profiler_CollectData_Args args;
  args.profiler = profiler_;
  args.buffer = nullptr;
  RETURN_STATUS_IF_PLUGIN_PROFILER_ERROR(
      tsl::NoCfiCall(profiler_api_->collect_data, &args), profiler_api_);
  if (args.buffer_size_in_bytes > 0) {
    std::vector<uint8_t> buffer(args.buffer_size_in_bytes);
    XSpace xspace;
    xspace.ParseFromArray(args.buffer, args.buffer_size_in_bytes);
    for (XPlane& tpu_plane : *xspace.mutable_planes()) {
      XPlane* plane = space->add_planes();
      plane->Swap(&tpu_plane);
    }
    space->mutable_errors()->MergeFrom(xspace.errors());
    space->mutable_warnings()->MergeFrom(xspace.warnings());
  }
  return absl::OkStatus();
}

absl::StatusOr<tsl::profiler::ConsumeResult> PluginTracer::Consume() {
  if (profiler_api_->struct_size <
          PROFILER_STRUCT_SIZE(PLUGIN_Profiler_Api, consume_result_destroy) ||
      !profiler_api_->consume) {
    return absl::UnimplementedError("consume not implemented by plugin");
  }
  PLUGIN_Profiler_Consume_Args args;
  args.struct_size = PLUGIN_Profiler_Consume_Args_STRUCT_SIZE;
  args.profiler = profiler_;
  args.result = nullptr;

  PLUGIN_Profiler_Error* error = tsl::NoCfiCall(profiler_api_->consume, &args);
  if (error != nullptr) {
    std::unique_ptr<PLUGIN_Profiler_Error,
                    std::function<void(PLUGIN_Profiler_Error*)>>
        error_ptr(error, MakeErrorDeleter(profiler_api_));
    return PluginProfilerErrorToStatus(error_ptr.get(), profiler_api_);
  }

  // To support std::any, we wrap the raw pointer inside a shared_ptr with a
  // custom deleter
  auto deleter = [profiler_api =
                      profiler_api_](PLUGIN_Profiler_ConsumeResult* res) {
    if (res && profiler_api->consume_result_destroy) {
      PLUGIN_Profiler_ConsumeResult_Destroy_Args destroy_args;
      destroy_args.struct_size =
          PLUGIN_Profiler_ConsumeResult_Destroy_Args_STRUCT_SIZE;
      destroy_args.consume_result = res;
      tsl::NoCfiCall(profiler_api->consume_result_destroy, &destroy_args);
    }
  };
  std::shared_ptr<PLUGIN_Profiler_ConsumeResult> handle(args.result, deleter);

  tsl::profiler::ConsumeResult result;
  result.data = std::move(handle);
  return result;
}

absl::Status PluginTracer::Serialize(std::any data,
                                     tensorflow::profiler::XSpace* space) {
  if (profiler_api_->struct_size <
          PROFILER_STRUCT_SIZE(PLUGIN_Profiler_Api, serialize) ||
      !profiler_api_->serialize) {
    return absl::UnimplementedError("serialize not implemented by plugin");
  }

  if (data.type() != typeid(std::shared_ptr<PLUGIN_Profiler_ConsumeResult>)) {
    return absl::InvalidArgumentError(
        "Invalid data type passed to PluginTracer::Serialize");
  }
  auto handle =
      std::any_cast<std::shared_ptr<PLUGIN_Profiler_ConsumeResult>>(data);

  PLUGIN_Profiler_Serialize_Args args;
  args.struct_size = PLUGIN_Profiler_Serialize_Args_STRUCT_SIZE;
  args.profiler = profiler_;
  args.consume_result = handle.get();
  args.serialized_bytes = nullptr;
  args.serialized_size = 0;

  PLUGIN_Profiler_Error* error =
      tsl::NoCfiCall(profiler_api_->serialize, &args);
  if (error != nullptr) {
    std::unique_ptr<PLUGIN_Profiler_Error,
                    std::function<void(PLUGIN_Profiler_Error*)>>
        error_ptr(error, MakeErrorDeleter(profiler_api_));
    return PluginProfilerErrorToStatus(error_ptr.get(), profiler_api_);
  }

  if (args.serialized_bytes && args.serialized_size > 0) {
    tensorflow::profiler::XSpace plugin_space;
    if (plugin_space.ParseFromArray(args.serialized_bytes,
                                    args.serialized_size)) {
      for (tensorflow::profiler::XPlane& tpu_plane :
           *plugin_space.mutable_planes()) {
        tensorflow::profiler::XPlane* plane = space->add_planes();
        plane->Swap(&tpu_plane);
      }
      space->mutable_errors()->MergeFrom(plugin_space.errors());
      space->mutable_warnings()->MergeFrom(plugin_space.warnings());
    } else {
      return absl::InternalError(
          "Failed to parse XSpace from plugin serialized bytes");
    }
  }

  return absl::OkStatus();
}

}  // namespace profiler
}  // namespace xla
