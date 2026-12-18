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

#include "xla/pjrt/c/pjrt_c_api_wrapper_impl.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/base/call_once.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/any_invocable.h"
#include "absl/functional/overload.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/cord.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "xla/custom_options.h"
#include "xla/future.h"
#include "xla/hlo/builder/xla_computation.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_helpers.h"
#include "xla/pjrt/c/pjrt_c_api_layouts_extension.h"
#include "xla/pjrt/c/pjrt_c_api_memory_descriptions_extension.h"
#include "xla/pjrt/c/pjrt_c_api_shardings_extension.h"
#include "xla/pjrt/c/pjrt_c_api_status_utils.h"
#include "xla/pjrt/distributed/coordination/coordination_service.pb.h"
#include "xla/pjrt/distributed/key_value_store_interface.h"
#include "xla/pjrt/maybe_owning_mlir_module.h"
#include "xla/pjrt/mlir_to_hlo.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_common.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_device_description.h"
#include "xla/pjrt/pjrt_device_dimensions.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/pjrt_layout.h"
#include "xla/pjrt/proto/compile_options.pb.h"
#include "xla/pjrt/proto/topology_description.pb.h"
#include "xla/pjrt/raw_buffer.h"
#include "xla/pjrt/scoped_async_tracking_event.h"
#include "xla/runtime/device_id.h"
#include "xla/service/device_assignment.h"
#include "xla/service/hlo.pb.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/tsl/distributed_runtime/call_options.h"
#include "xla/tsl/distributed_runtime/coordination/coordination_service_agent.h"
#include "xla/tsl/framework/allocator.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/util/no_cfi_call.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/profiler/lib/connected_traceme.h"
#include "tsl/profiler/lib/context_types.h"
#include "tsl/profiler/lib/traceme.h"

namespace pjrt {

std::string ProgramFormatErrorMsg(absl::string_view program_format) {
  return absl::StrCat("Unknown program format '", program_format, "'.");
}

// Returns C device from wrapped C++ device.
static PJRT_Device* GetCDevice(const PJRT_Client* client,
                               const xla::PjRtDevice* device) {
  auto c_device_map = client->c_device_from_cpp_device;
  auto iter = c_device_map.find(device);
  CHECK(iter != c_device_map.end());
  return iter->second;
}
static char kLocalStateKey = 0;

static PJRT_Memory_LocalState* GetLocalState(PJRT_Memory* memory) {
  if (!memory || !memory->vtable || !memory->vtable->get_user_data) {
    return nullptr;
  }
  return static_cast<PJRT_Memory_LocalState*>(
      memory->vtable->get_user_data(memory, &kLocalStateKey));
}

static char kExecutableLocalStateKey = 0;

static PJRT_Executable_LocalState* GetExecutableLocalState(
    PJRT_Executable* executable) {
  return static_cast<PJRT_Executable_LocalState*>(tsl::NoCfiCall(
      executable->vtable->get_or_create_user_data, executable,
      &kExecutableLocalStateKey,
      +[](PJRT_Executable* exec) -> void* {
        return new PJRT_Executable_LocalState();
      },
      +[](void* data) {
        delete static_cast<PJRT_Executable_LocalState*>(data);
      }));
}

// Performs one-time cost-analysis on an executable, and populates its cost
// analysis properties. After this returns successfully, cost analysis
// properties of the executable can be accessed without mutex.
static absl::Status PopulateExecutableCostAnalysis(
    PJRT_Executable* executable) {
  // Call GetCostAnalysis in the underlying PjRtExecutable
  using PropertiesMapType =
      absl::flat_hash_map<std::string, xla::PjRtValueType>;
  ABSL_ASSIGN_OR_RETURN(
      const PropertiesMapType properties,
      xla::PjRtExecutableInterface::FromC(executable)->GetCostAnalysis());
  // If no output, return empty result
  if (properties.empty()) {
    return absl::OkStatus();
  }

  // Copy each returned property to cost analysis vectors in PJRT_Executable
  PJRT_Executable_LocalState* state = GetExecutableLocalState(executable);
  std::vector<PJRT_NamedValue>& cost_analysis_properties =
      state->cost_analysis_properties;
  cost_analysis_properties.resize((properties.size()));
  std::vector<std::string>& cost_analysis_names = state->cost_analysis_names;
  cost_analysis_names.resize(properties.size());
  size_t i = 0;
  for (const auto& property : properties) {
    PJRT_NamedValue& cost_analysis_property = cost_analysis_properties[i];
    std::string& property_name = cost_analysis_names[i];

    cost_analysis_property.struct_size = PJRT_NamedValue_STRUCT_SIZE;
    cost_analysis_property.extension_start = nullptr;

    property_name = property.first;
    cost_analysis_property.name = property_name.c_str();
    cost_analysis_property.name_size = property_name.size();

    const xla::PjRtValueType& property_value = property.second;
    CHECK(std::holds_alternative<float>(property_value))
        << property_value.index();
    cost_analysis_property.type = PJRT_NamedValue_Type::PJRT_NamedValue_kFloat;
    cost_analysis_property.float_value = std::get<float>(property_value);
    cost_analysis_property.value_size = 1;

    ++i;
  }

  return absl::OkStatus();
}

static absl::Status PopulateExecutableParameterShardings(
    PJRT_Executable* executable) {
  xla::PjRtExecutableInterface* cpp_executable =
      xla::PjRtExecutableInterface::FromC(executable);
  PJRT_Executable_LocalState* state = GetExecutableLocalState(executable);
  std::optional<std::vector<xla::OpSharding>> shardings =
      cpp_executable->GetParameterShardings();
  if (!shardings.has_value()) {
    state->has_parameter_shardings = false;
    return absl::OkStatus();
  }
  state->has_parameter_shardings = true;

  state->parameter_shardings.reserve(shardings->size());
  state->parameter_sharding_ptrs.reserve(shardings->size());
  state->parameter_sharding_sizes.reserve(shardings->size());
  for (const auto& sharding : *shardings) {
    std::string serialized;
    if (!sharding.SerializeToString(&serialized)) {
      return xla::InvalidArgument(
          "OpSharding serialization failed for executable %s.",
          cpp_executable->name());
    }
    state->parameter_shardings.push_back(std::move(serialized));
  }
  for (const auto& sharding_str : state->parameter_shardings) {
    state->parameter_sharding_ptrs.push_back(sharding_str.data());
    state->parameter_sharding_sizes.push_back(sharding_str.size());
  }

  return absl::OkStatus();
}

static absl::Status EnsureExecutableParameterShardingsPopulated(
    PJRT_Executable* executable) {
  PJRT_Executable_LocalState* state = GetExecutableLocalState(executable);
  absl::MutexLock lock(state->mutex);
  if (!state->parameter_shardings_ran) {
    ABSL_RETURN_IF_ERROR(PopulateExecutableParameterShardings(executable));
    state->parameter_shardings_ran = true;
  }
  return absl::OkStatus();
}

static absl::Status PopulateExecutableOutputElementTypes(
    PJRT_Executable* executable) {
  xla::PjRtExecutableInterface* cpp_executable =
      xla::PjRtExecutableInterface::FromC(executable);
  ABSL_ASSIGN_OR_RETURN(auto output_types, cpp_executable->GetOutputElementTypes());
  if (output_types.empty()) {
    return xla::InvalidArgument(
        "Can't get output element types, the list is empty for executable "
        "%s.",
        cpp_executable->name());
  }
  if (output_types.size() != 1) {
    return xla::Unimplemented(
        "MPMD execution not supported by PJRT C API (in function "
        "PJRT_Executable_OutputElementTypes).");
  }

  PJRT_Executable_LocalState* state = GetExecutableLocalState(executable);
  std::vector<xla::PrimitiveType>& inner_output_types = output_types[0];
  std::vector<PJRT_Buffer_Type>& out_types = state->out_types;
  out_types.reserve(inner_output_types.size());
  for (const auto& element_type : inner_output_types) {
    out_types.push_back(ConvertToPjRtBufferType(element_type));
  }

  return absl::OkStatus();
}

static absl::Status PopulateExecutableOutputDimensions(
    PJRT_Executable* executable) {
  xla::PjRtExecutableInterface* cpp_executable =
      xla::PjRtExecutableInterface::FromC(executable);
  ABSL_ASSIGN_OR_RETURN(auto output_dims, cpp_executable->GetOutputDimensions());
  if (output_dims.empty()) {
    return xla::InvalidArgument(
        "Can't get output dimensions, the list is empty for executable %s.",
        cpp_executable->name());
  }
  if (output_dims.size() != 1) {
    return xla::Unimplemented(
        "MPMD execution not supported by PJRT C API (in function "
        "PJRT_Executable_OutputDimensions).");
  }

  PJRT_Executable_LocalState* state = GetExecutableLocalState(executable);
  std::vector<xla::DimensionVector>& inner_output_dims = output_dims[0];
  std::vector<size_t>& out_dimension_sizes = state->out_dimension_sizes;
  out_dimension_sizes.reserve(inner_output_dims.size());
  size_t total_size = 0;
  for (const auto& dimension_vector : inner_output_dims) {
    out_dimension_sizes.push_back(dimension_vector.size());
    total_size += dimension_vector.size();
  }
  std::vector<int64_t>& out_dimensions = state->out_dimensions;
  out_dimensions.reserve(total_size);
  for (const auto& dimension_vector : inner_output_dims) {
    for (int i = 0; i < dimension_vector.size(); ++i) {
      out_dimensions.push_back(dimension_vector[i]);
    }
  }

  return absl::OkStatus();
}

static absl::Status EnsureExecutableOutputDimensionsPopulated(
    PJRT_Executable* executable) {
  PJRT_Executable_LocalState* state = GetExecutableLocalState(executable);
  absl::MutexLock lock(state->mutex);
  if (!state->out_dimension_ran) {
    ABSL_RETURN_IF_ERROR(PopulateExecutableOutputDimensions(executable));
    state->out_dimension_ran = true;
  }
  return absl::OkStatus();
}

static absl::Status PopulateExecutableParameterLayouts(
    PJRT_Executable* executable) {
  ABSL_ASSIGN_OR_RETURN(
      std::vector<std::shared_ptr<const xla::PjRtLayout>> cpp_parameter_layouts,
      xla::PjRtExecutableInterface::FromC(executable)->GetParameterLayouts());
  PJRT_Executable_LocalState* state = GetExecutableLocalState(executable);
  state->parameter_layouts.reserve(cpp_parameter_layouts.size());
  state->parameter_layouts_pointers.reserve(cpp_parameter_layouts.size());
  for (std::shared_ptr<const xla::PjRtLayout>& layout : cpp_parameter_layouts) {
    state->parameter_layouts.push_back(
        PJRT_Layouts_MemoryLayout{std::move(layout)});
  }
  for (PJRT_Layouts_MemoryLayout& layout : state->parameter_layouts) {
    state->parameter_layouts_pointers.push_back(&layout);
  }
  return absl::OkStatus();
}

static absl::Status EnsureExecutableParameterLayoutsPopulated(
    PJRT_Executable* executable) {
  PJRT_Executable_LocalState* state = GetExecutableLocalState(executable);
  absl::MutexLock lock(state->mutex);
  if (!state->parameter_layouts_ran) {
    ABSL_RETURN_IF_ERROR(PopulateExecutableParameterLayouts(executable));
    state->parameter_layouts_ran = true;
  }
  return absl::OkStatus();
}

static absl::Status PopulateExecutableOutputLayouts(
    PJRT_Executable* executable) {
  ABSL_ASSIGN_OR_RETURN(
      std::vector<std::shared_ptr<const xla::PjRtLayout>> cpp_out_layouts,
      xla::PjRtExecutableInterface::FromC(executable)->GetOutputLayouts());
  PJRT_Executable_LocalState* state = GetExecutableLocalState(executable);
  state->out_layouts.reserve(cpp_out_layouts.size());
  state->out_layouts_pointers.reserve(cpp_out_layouts.size());
  for (std::shared_ptr<const xla::PjRtLayout>& layout : cpp_out_layouts) {
    state->out_layouts.push_back(PJRT_Layouts_MemoryLayout{std::move(layout)});
  }
  for (PJRT_Layouts_MemoryLayout& layout : state->out_layouts) {
    state->out_layouts_pointers.push_back(&layout);
  }
  return absl::OkStatus();
}

static absl::Status EnsureExecutableOutputLayoutsPopulated(
    PJRT_Executable* executable) {
  PJRT_Executable_LocalState* state = GetExecutableLocalState(executable);
  absl::MutexLock lock(state->mutex);
  if (!state->out_layouts_ran) {
    ABSL_RETURN_IF_ERROR(PopulateExecutableOutputLayouts(executable));
    state->out_layouts_ran = true;
  }
  return absl::OkStatus();
}

static absl::Status PopulateExecutableOutputShardings(
    PJRT_Executable* executable) {
  xla::PjRtExecutableInterface* cpp_executable =
      xla::PjRtExecutableInterface::FromC(executable);
  PJRT_Executable_LocalState* state = GetExecutableLocalState(executable);
  std::optional<std::vector<xla::OpSharding>> shardings =
      cpp_executable->GetOutputShardings();
  if (!shardings.has_value()) {
    state->has_output_shardings = false;
    return absl::OkStatus();
  }
  state->has_output_shardings = true;

  state->output_shardings.reserve(shardings->size());
  state->output_sharding_ptrs.reserve(shardings->size());
  state->output_sharding_sizes.reserve(shardings->size());
  for (const auto& sharding : *shardings) {
    std::string serialized;
    if (!sharding.SerializeToString(&serialized)) {
      return xla::InvalidArgument(
          "OpSharding serialization failed for executable %s.",
          cpp_executable->name());
    }
    state->output_shardings.push_back(std::move(serialized));
  }
  for (const auto& sharding_str : state->output_shardings) {
    state->output_sharding_ptrs.push_back(sharding_str.data());
    state->output_sharding_sizes.push_back(sharding_str.size());
  }

  return absl::OkStatus();
}

static absl::Status EnsureExecutableOutputShardingsPopulated(
    PJRT_Executable* executable) {
  PJRT_Executable_LocalState* state = GetExecutableLocalState(executable);
  absl::MutexLock lock(state->mutex);
  if (!state->output_shardings_ran) {
    ABSL_RETURN_IF_ERROR(PopulateExecutableOutputShardings(executable));
    state->output_shardings_ran = true;
  }
  return absl::OkStatus();
}

static absl::Status PopulateExecutableParameterMemoryKinds(
    PJRT_Executable* executable) {
  xla::PjRtExecutableInterface* cpp_executable =
      xla::PjRtExecutableInterface::FromC(executable);
  ABSL_ASSIGN_OR_RETURN(
      std::vector<std::vector<absl::string_view>> parameter_memories,
      cpp_executable->GetParameterMemoryKinds());
  if (parameter_memories.empty()) {
    return xla::InvalidArgument(
        "Can't get parameter memory kinds, the list is empty for executable "
        "%s.",
        cpp_executable->name());
  }
  if (parameter_memories.size() != 1) {
    return xla::Unimplemented(
        "MPMD execution not supported by PJRT C API (in "
        "function PJRT_Executable_ParameterMemoryKinds).");
  }

  PJRT_Executable_LocalState* state = GetExecutableLocalState(executable);
  std::vector<absl::string_view>& inner_parameter_memories =
      parameter_memories[0];
  std::vector<const char*>& parameter_memory_kinds =
      state->parameter_memory_kinds;
  std::vector<size_t>& parameter_memory_kind_sizes =
      state->parameter_memory_kind_sizes;
  parameter_memory_kinds.reserve(inner_parameter_memories.size());
  parameter_memory_kind_sizes.reserve(inner_parameter_memories.size());
  for (absl::string_view memory : inner_parameter_memories) {
    parameter_memory_kinds.push_back(memory.data());
    parameter_memory_kind_sizes.push_back(memory.size());
  }

  return absl::OkStatus();
}

static absl::Status PopulateExecutableOutputMemoryKinds(
    PJRT_Executable* executable) {
  xla::PjRtExecutableInterface* cpp_executable =
      xla::PjRtExecutableInterface::FromC(executable);
  ABSL_ASSIGN_OR_RETURN(std::vector<std::vector<absl::string_view>> output_memories,
                   cpp_executable->GetOutputMemoryKinds());
  if (output_memories.empty()) {
    return xla::InvalidArgument(
        "Can't get output memory kinds, the list is empty for executable %s.",
        cpp_executable->name());
  }
  if (output_memories.size() != 1) {
    return xla::Unimplemented(
        "MPMD execution not supported by PJRT C API (in "
        "function PJRT_Executable_GetOutputMemoryKinds).");
  }

  PJRT_Executable_LocalState* state = GetExecutableLocalState(executable);
  std::vector<absl::string_view>& inner_output_memories = output_memories[0];
  std::vector<const char*>& output_memory_kinds = state->output_memory_kinds;
  std::vector<size_t>& output_memory_kind_sizes =
      state->output_memory_kind_sizes;
  output_memory_kinds.reserve(inner_output_memories.size());
  output_memory_kind_sizes.reserve(inner_output_memories.size());
  for (absl::string_view memory : inner_output_memories) {
    output_memory_kinds.push_back(memory.data());
    output_memory_kind_sizes.push_back(memory.size());
  }

  return absl::OkStatus();
}

class CApiKeyValueStore : public xla::KeyValueStoreInterface {
 public:
  CApiKeyValueStore(PJRT_KeyValueGetCallback c_get_callback, void* get_user_arg,
                    PJRT_KeyValueTryGetCallback c_try_get_callback,
                    void* try_get_user_arg,
                    PJRT_KeyValuePutCallback c_put_callback, void* put_user_arg)
      : c_get_callback_(c_get_callback),
        get_user_arg_(get_user_arg),
        c_try_get_callback_(c_try_get_callback),
        try_get_user_arg_(try_get_user_arg),
        c_put_callback_(c_put_callback),
        put_user_arg_(put_user_arg) {}

  absl::StatusOr<std::string> Get(absl::string_view key,
                                  absl::Duration timeout) override {
    PJRT_CallbackError callback_error =
        [](PJRT_Error_Code code, const char* message, size_t message_size) {
          return StatusToPjRtError(
              absl::Status(static_cast<absl::StatusCode>(code),
                           std::string(message, message_size)));
        };
    PJRT_KeyValueGetCallback_Args args;
    args.key = key.data();
    args.key_size = key.size();
    args.timeout_in_ms = timeout / absl::Milliseconds(1);
    args.callback_error = &callback_error;
    args.user_arg = get_user_arg_;
    PJRT_Error* error = tsl::NoCfiCall(c_get_callback_, &args);
    if (error != nullptr) {
      return PjrtErrorToStatus(error);
    }
    auto result = std::string(args.value, args.value_size);
    tsl::NoCfiCall(args.value_deleter_callback, args.value);
    return result;
  }

  absl::StatusOr<std::string> TryGet(absl::string_view key) override {
    PJRT_CallbackError callback_error =
        [](PJRT_Error_Code code, const char* message, size_t message_size) {
          return StatusToPjRtError(
              absl::Status(static_cast<absl::StatusCode>(code),
                           std::string(message, message_size)));
        };
    PJRT_KeyValueTryGetCallback_Args args;
    args.key = key.data();
    args.key_size = key.size();
    args.callback_error = &callback_error;
    args.user_arg = try_get_user_arg_;
    PJRT_Error* error = tsl::NoCfiCall(c_try_get_callback_, &args);
    if (error != nullptr) {
      return PjrtErrorToStatus(error);
    }
    auto result = std::string(args.value, args.value_size);
    tsl::NoCfiCall(args.value_deleter_callback, args.value);
    return result;
  }

  std::shared_ptr<tsl::CallOptions> AsyncGet(
      absl::string_view key,
      tsl::CoordinationServiceAgent::StatusOrValueCallback done) override {
    absl::Status status = absl::UnimplementedError(
        "AsyncGet is not supported in CApiKeyValueStore.");
    done(status);
    return nullptr;
  }

  absl::Status Set(absl::string_view key, absl::string_view value) override {
    PJRT_CallbackError callback_error =
        [](PJRT_Error_Code code, const char* message, size_t message_size) {
          return StatusToPjRtError(
              absl::Status(static_cast<absl::StatusCode>(code),
                           std::string(message, message_size)));
        };
    PJRT_KeyValuePutCallback_Args args;
    args.key = key.data();
    args.key_size = key.size();
    args.value = value.data();
    args.value_size = value.size();
    args.callback_error = &callback_error;
    args.user_arg = put_user_arg_;
    PJRT_Error* error = tsl::NoCfiCall(c_put_callback_, &args);
    if (error != nullptr) {
      return PjrtErrorToStatus(error);
    }
    return absl::OkStatus();
  }

  absl::Status Delete(absl::string_view key) override {
    return absl::UnimplementedError(
        "Delete is not supported in CApiKeyValueStore.");
  }

 private:
  PJRT_KeyValueGetCallback c_get_callback_;
  void* get_user_arg_;
  PJRT_KeyValueTryGetCallback c_try_get_callback_;
  void* try_get_user_arg_;
  PJRT_KeyValuePutCallback c_put_callback_;
  void* put_user_arg_;
};

std::shared_ptr<xla::KeyValueStoreInterface> ToCppKeyValueStore(
    PJRT_KeyValueGetCallback c_get_callback, void* get_user_arg,
    PJRT_KeyValueTryGetCallback c_try_get_callback, void* try_get_user_arg,
    PJRT_KeyValuePutCallback c_put_callback, void* put_user_arg) {
  if (c_get_callback == nullptr || c_try_get_callback == nullptr ||
      c_put_callback == nullptr) {
    return nullptr;
  }
  return std::make_shared<CApiKeyValueStore>(
      c_get_callback, get_user_arg, c_try_get_callback, try_get_user_arg,
      c_put_callback, put_user_arg);
}

// ---------------------------------- Errors -----------------------------------

void PJRT_Error_Destroy(PJRT_Error_Destroy_Args* args) {
  absl::Status struct_size_check = ActualStructSizeIsGreaterOrEqual(
      "PJRT_Error_Destroy_Args", PJRT_Error_Destroy_Args_STRUCT_SIZE,
      args->struct_size);
  if (!struct_size_check.ok()) {
    LOG(ERROR) << struct_size_check.message();
  }
  if (args->struct_size >= PJRT_STRUCT_SIZE(PJRT_Error_Destroy_Args, error) &&
      args->error != nullptr) {
    args->error->vtable->destroy(args->error);
  }
}

void PJRT_Error_Message(PJRT_Error_Message_Args* args) {
  absl::Status struct_size_check = ActualStructSizeIsGreaterOrEqual(
      "PJRT_Error_Message_Args", PJRT_Error_Message_Args_STRUCT_SIZE,
      args->struct_size);
  if (!struct_size_check.ok()) {
    LOG(ERROR) << struct_size_check.message();
  }
  if (args->struct_size >= PJRT_STRUCT_SIZE(PJRT_Error_Message_Args, error)) {
    args->error->vtable->message(args->error, &args->message,
                                 &args->message_size);
  }
}

PJRT_Error* PJRT_Error_GetCode(PJRT_Error_GetCode_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Error_GetCode_Args", PJRT_Error_GetCode_Args_STRUCT_SIZE,
      args->struct_size));
  args->code = args->error->vtable->get_code(args->error);
  return nullptr;
}

PJRT_Error* PJRT_Error_ForEachPayload(PJRT_Error_ForEachPayload_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Error_ForEachPayload_Args",
      PJRT_Error_ForEachPayload_Args_STRUCT_SIZE, args->struct_size));
  if (!args->visitor) {
    return StatusToPjRtError(
        absl::InvalidArgumentError("Visitor can not be null."));
  }
  args->error->vtable->for_each_payload(args->error, args->visitor,
                                        args->user_arg);
  return nullptr;
}

// ---------------------------------- Plugin -----------------------------------

PJRT_Error* PJRT_Plugin_Attributes_Empty(PJRT_Plugin_Attributes_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Plugin_Attributes_Args", PJRT_Plugin_Attributes_Args_STRUCT_SIZE,
      args->struct_size));
  args->num_attributes = 0;
  args->attributes = nullptr;
  return nullptr;
}

PJRT_Error* PJRT_Plugin_Attributes_Xla(PJRT_Plugin_Attributes_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Plugin_Attributes_Args", PJRT_Plugin_Attributes_Args_STRUCT_SIZE,
      args->struct_size));
  const std::vector<PJRT_NamedValue>& attributes =
      pjrt::GetXlaPluginCAttributes();
  args->num_attributes = attributes.size();
  args->attributes = attributes.data();
  return nullptr;
}

PJRT_Error* PJRT_Plugin_Initialize_NoOp(PJRT_Plugin_Initialize_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Plugin_Initialize_Args", PJRT_Plugin_Initialize_Args_STRUCT_SIZE,
      args->struct_size));
  return nullptr;
}

// ---------------------------------- Client -----------------------------------

PJRT_Error* PJRT_Client_Destroy(PJRT_Client_Destroy_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Client_Destroy_Args", PJRT_Client_Destroy_Args_STRUCT_SIZE,
      args->struct_size));
  delete args->client;
  return nullptr;
}

PJRT_Error* PJRT_Client_ProcessIndex(PJRT_Client_ProcessIndex_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_CLient_ProcessIndex_Args",
      PJRT_Client_ProcessIndex_Args_STRUCT_SIZE, args->struct_size));
  args->process_index = args->client->client->process_index();
  return nullptr;
}

PJRT_Error* PJRT_Client_PlatformName(PJRT_Client_PlatformName_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Client_PlatformName_Args",
      PJRT_Client_PlatformName_Args_STRUCT_SIZE, args->struct_size));
  absl::string_view platform_name = args->client->client->platform_name();
  args->platform_name = platform_name.data();
  args->platform_name_size = platform_name.size();
  return nullptr;
}

PJRT_Error* PJRT_Client_PlatformVersion(
    PJRT_Client_PlatformVersion_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_CLient_PlatformVersion_Args",
      PJRT_Client_PlatformVersion_Args_STRUCT_SIZE, args->struct_size));
  absl::string_view platform_version = args->client->client->platform_version();
  args->platform_version = platform_version.data();
  args->platform_version_size = platform_version.size();
  return nullptr;
}

PJRT_Error* PJRT_Client_TopologyDescription(
    PJRT_Client_TopologyDescription_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Client_TopologyDescription_Args",
      PJRT_Client_TopologyDescription_Args_STRUCT_SIZE, args->struct_size));

  PJRT_RETURN_IF_ERROR(args->client->topology.status());
  args->topology = args->client->topology->get();
  return nullptr;
}

PJRT_Error* PJRT_Client_Devices(PJRT_Client_Devices_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Client_Devices_Args", PJRT_Client_Devices_Args_STRUCT_SIZE,
      args->struct_size));
  args->num_devices = args->client->devices.size();
  args->devices = args->client->devices.data();
  return nullptr;
}

PJRT_Error* PJRT_Client_AddressableDevices(
    PJRT_Client_AddressableDevices_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Client_AddressableDevices_Args",
      PJRT_Client_AddressableDevices_Args_STRUCT_SIZE, args->struct_size));
  args->num_addressable_devices = args->client->addressable_devices.size();
  args->addressable_devices = args->client->addressable_devices.data();
  return nullptr;
}

PJRT_Error* PJRT_Client_LookupDevice(PJRT_Client_LookupDevice_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Client_LookupDevice_Args",
      PJRT_Client_LookupDevice_Args_STRUCT_SIZE, args->struct_size));
  PJRT_ASSIGN_OR_RETURN(
      xla::PjRtDevice * device,
      args->client->client->LookupDevice(xla::GlobalDeviceId(args->id)));
  args->device = GetCDevice(args->client, device);
  return nullptr;
}

PJRT_Error* PJRT_Client_LookupAddressableDevice(
    PJRT_Client_LookupAddressableDevice_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Client_LookupAddressableDevice_Args",
      PJRT_Client_LookupAddressableDevice_Args_STRUCT_SIZE, args->struct_size));
  PJRT_ASSIGN_OR_RETURN(xla::PjRtDevice * addressable_device,
                        args->client->client->LookupAddressableDevice(
                            xla::LocalDeviceId(args->local_hardware_id)));
  args->addressable_device = GetCDevice(args->client, addressable_device);
  return nullptr;
}

PJRT_Error* PJRT_Client_UpdateGlobalProcessInfo(
    PJRT_Client_UpdateGlobalProcessInfo_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Client_UpdateGlobalProcessInfo_Args",
      PJRT_Client_UpdateGlobalProcessInfo_Args_STRUCT_SIZE, args->struct_size));

  std::vector<xla::coordination::TaskInfo> infos;
  for (int i = 0; i < args->num_process_infos; ++i) {
    PJRT_ProcessInfo* p = &args->process_infos[i];
    xla::coordination::TaskInfo info;
    info.set_task_id(p->task_id);
    info.set_incarnation(p->incarnation_id);
    info.set_state(pjrt::PjRtProcessStateToTaskState(p->state));
    info.set_error_code(p->error_code);
    info.set_error_message(
        absl::string_view(p->error_message, p->error_message_size));
    infos.push_back(std::move(info));
  }
  args->client->client->UpdateGlobalProcessInfo(absl::MakeSpan(infos));
  return nullptr;
}

// TODO: b/306669267 - this method is deprecated. Return unimplemented error,
// until the next major version upgrade.
PJRT_Error* PJRT_LoadedExecutable_Fingerprint(
    PJRT_LoadedExecutable_Fingerprint_Args* args) {
  return StatusToPjRtError(
      xla::Unimplemented("PJRT_LoadedExecutable_Fingerprint is deprecated, use "
                         "PJRT_Executable_Fingerprint instead."));
}

PJRT_Error* PJRT_Client_AddressableMemories(
    PJRT_Client_AddressableMemories_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Client_AddressableMemories_Args",
      PJRT_Client_AddressableMemories_Args_STRUCT_SIZE, args->struct_size));
  args->num_addressable_memories = args->client->addressable_memories.size();
  args->addressable_memories = args->client->addressable_memories.data();
  return nullptr;
}

PJRT_Error* PJRT_Client_CreateBuffersForAsyncHostToDevice(
    PJRT_Client_CreateBuffersForAsyncHostToDevice_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Client_CreateBuffersForAsyncHostToDevice_Args",
      PJRT_Client_CreateBuffersForAsyncHostToDevice_Args_STRUCT_SIZE,
      args->struct_size));
  std::vector<std::optional<xla::Layout>> device_layouts;
  absl::InlinedVector<xla::PjRtClient::ShapeSpec, 4> shape_specs;
  shape_specs.reserve(args->num_shape_specs);
  for (int i = 0; i < args->num_shape_specs; ++i) {
    shape_specs.push_back(pjrt::ConvertFromPjrtShapeSpec(args->shape_specs[i]));
  }
  std::optional<absl::Span<const std::optional<xla::Layout>>>
      arg_device_layouts;
  if (args->num_device_layouts == 0) {
    arg_device_layouts = std::nullopt;
  } else {
    device_layouts.reserve(args->num_device_layouts);
    for (int i = 0; i < args->num_device_layouts; ++i) {
      std::optional<xla::Layout> optional_layout;
      if (args->device_layouts[i] != nullptr) {
        xla::Layout cpp_layout;
        PJRT_Buffer_MemoryLayout* layout = args->device_layouts[i];
        switch (layout->type) {
          case PJRT_Buffer_MemoryLayout_Type::
              PJRT_Buffer_MemoryLayout_Type_Tiled: {
            PJRT_ASSIGN_OR_RETURN(cpp_layout, ConvertToLayout(layout->tiled));
            break;
          }
          case PJRT_Buffer_MemoryLayout_Type::
              PJRT_Buffer_MemoryLayout_Type_Strides: {
            PJRT_RETURN_IF_ERROR(absl::InvalidArgumentError(
                "PJRT_Buffer_MemoryLayout_Type_Strides is not supported to be "
                "converted to a xla::Layout."));
            break;
          }
          default: {
            PJRT_RETURN_IF_ERROR(absl::InvalidArgumentError(
                absl::StrCat("Unexpected PJRT_Buffer_MemoryLayout_Type type: ",
                             layout->type)));
          }
        }
        device_layouts.push_back(cpp_layout);
      } else {
        device_layouts.push_back(std::nullopt);
      }
    }
    arg_device_layouts = absl::MakeSpan(device_layouts);
  }

  PJRT_ASSIGN_OR_RETURN(
      std::unique_ptr<xla::PjRtClient::AsyncHostToDeviceTransferManager>
          transfer_manager,
      args->client->client->CreateBuffersForAsyncHostToDevice(
          absl::MakeSpan(shape_specs), arg_device_layouts,
          xla::PjRtMemorySpace::FromC(args->memory)));
  args->transfer_manager = new PJRT_AsyncHostToDeviceTransferManager{
      std::move(transfer_manager), args->client};
  return nullptr;
}

PJRT_Error* PJRT_Client_DmaMap(PJRT_Client_DmaMap_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Client_DmaMap_Args", PJRT_Client_DmaMap_Args_STRUCT_SIZE,
      args->struct_size));
  PJRT_RETURN_IF_ERROR(args->client->client->DmaMap(args->data, args->size));
  return nullptr;
}

PJRT_Error* PJRT_Client_DmaUnmap(PJRT_Client_DmaUnmap_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Client_DmaUnmap_Args", PJRT_Client_DmaUnmap_Args_STRUCT_SIZE,
      args->struct_size));
  PJRT_RETURN_IF_ERROR(args->client->client->DmaUnmap(args->data));
  return nullptr;
}

// Searches `device_list` for a PJRT_Device* that wraps a provided
// `xla::PjRtDevice *` (`cpp_device`). If a match is found, that PJRT_Device*
// is returned. Otherwise, returns nullptr.
static PJRT_Device* FindDeviceWrapper(
    xla::PjRtDevice* cpp_device, absl::Span<PJRT_Device* const> device_list) {
  for (PJRT_Device* device : device_list) {
    if (device->device == cpp_device) {
      return device;
    }
  }
  return nullptr;
}

PJRT_Memory* PJRT_Client_FindMemoryWrapper(xla::PjRtMemorySpace* cpp_memory,
                                           PJRT_Client* client) {
  for (PJRT_Memory* memory : client->addressable_memories) {
    if (xla::PjRtMemorySpace::FromC(memory) == cpp_memory) {
      return memory;
    }
  }
  return nullptr;
}

static void PopulatePjrtExecutableAddressableDevices(
    PJRT_LoadedExecutable* executable) {
  CHECK(executable->client != nullptr) << ": client was null";
  absl::Span<xla::PjRtDevice* const> cpp_devices =
      executable->get()->addressable_devices();
  const size_t num_addressable_devices = cpp_devices.size();
  std::vector<PJRT_Device*>& exec_devices = executable->addressable_devices;
  exec_devices.reserve(num_addressable_devices);

  const std::vector<PJRT_Device*>& client_devices =
      executable->client->addressable_devices;

  CHECK_GE(client_devices.size(), num_addressable_devices);

  for (int i = 0; i < num_addressable_devices; ++i) {
    xla::PjRtDevice* cpp_device = cpp_devices[i];
    PJRT_Device* device = FindDeviceWrapper(cpp_device, client_devices);
    CHECK(device != nullptr)
        << ": No PJRT_Device* found in client->addressable_devices"
        << " that wraps executable->addressable_devices()[" << i << "] ("
        << cpp_devices[i] << ")";
    exec_devices.push_back(device);
  }
}

//-------------------- AsyncHostToDeviceTransferManager ---------------------

PJRT_Error* PJRT_AsyncHostToDeviceTransferManager_Destroy(
    PJRT_AsyncHostToDeviceTransferManager_Destroy_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_AsyncHostToDeviceTransferManager_Destroy_Args",
      PJRT_AsyncHostToDeviceTransferManager_Destroy_Args_STRUCT_SIZE,
      args->struct_size));
  delete args->transfer_manager;
  return nullptr;
}

PJRT_Error* PJRT_AsyncHostToDeviceTransferManager_TransferData(
    PJRT_AsyncHostToDeviceTransferManager_TransferData_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_AsyncHostToDeviceTransferManager_TransferData_Args",
      PJRT_AsyncHostToDeviceTransferManager_TransferData_Args_STRUCT_SIZE,
      args->struct_size));
  auto [promise, future] = xla::MakePromise();
  absl::AnyInvocable<void() &&> on_done_with_d2h_transfer =
      [promise = std::move(promise)]() mutable { promise.Set(); };
  PJRT_RETURN_IF_ERROR(
      args->transfer_manager->transfer_manager->TransferRawDataToSubBuffer(
          args->buffer_index, args->data, args->offset, args->transfer_size,
          args->is_last_transfer, std::move(on_done_with_d2h_transfer)));
  args->done_with_h2d_transfer = new PJRT_Event{std::move(future)};
  return nullptr;
}

PJRT_Error* PJRT_AsyncHostToDeviceTransferManager_TransferLiteral(
    PJRT_AsyncHostToDeviceTransferManager_TransferLiteral_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_AsyncHostToDeviceTransferManager_TransferLiteral_Args",
      PJRT_AsyncHostToDeviceTransferManager_TransferLiteral_Args_STRUCT_SIZE,
      args->struct_size));

  PJRT_ASSIGN_OR_RETURN(
      xla::Shape shape,
      pjrt::BuildXlaShapeFromC(args->shape_element_type, args->shape_dims,
                               args->shape_num_dims, args->shape_layout));

  std::unique_ptr<xla::LiteralBase> literal;
  if (shape.IsToken()) {
    literal = std::make_unique<xla::Literal>(shape);
  } else {
    literal = std::make_unique<xla::BorrowingLiteral>(
        static_cast<const char*>(args->data), shape);
  }
  xla::LiteralBase* literal_ptr = literal.get();

  auto [promise, future] = xla::MakePromise();
  absl::AnyInvocable<void() &&> on_done_with_d2h_transfer =
      [promise = std::move(promise), literal = std::move(literal)]() mutable {
        promise.Set();
      };

  PJRT_RETURN_IF_ERROR(
      args->transfer_manager->transfer_manager->TransferLiteralToBuffer(
          args->buffer_index, *literal_ptr,
          std::move(on_done_with_d2h_transfer)));
  args->done_with_h2d_transfer = new PJRT_Event{std::move(future)};
  return nullptr;
}

PJRT_Error* PJRT_Device_ClearMemoryStats(
    PJRT_Device_ClearMemoryStats_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Device_ClearMemoryStats_Args",
      PJRT_Device_ClearMemoryStats_Args_STRUCT_SIZE, args->struct_size));
  PJRT_RETURN_IF_ERROR(args->device->device->ClearMemoryStats());
  return nullptr;
}

PJRT_Error* PJRT_Device_PoisonExecution(
    PJRT_Device_PoisonExecution_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Device_PoisonExecution_Args",
      PJRT_Device_PoisonExecution_Args_STRUCT_SIZE, args->struct_size));

  absl::Status error = absl::Status(
      pjrt::PjrtErrorCodeToStatusCode(args->error_code),
      absl::string_view(args->error_message, args->error_message_size));
  absl::flat_hash_map<std::string, xla::PjRtValueType> payload_map =
      pjrt::ConvertFromPjRtNamedValueList(args->payload, args->num_payload);
  // Populateing error payload map, iteration order not important.
  for (auto& [name, value] : payload_map) {  // NOLINT
    if (auto* string_value = std::get_if<std::string>(&value);
        string_value != nullptr) {
      error.SetPayload(name, absl::Cord(std::move(*string_value)));
    } else {
      return StatusToPjRtError(absl::InvalidArgumentError(
          absl::StrCat("PJRT_Device_PoisonExecution error ", args->error_code,
                       " payload is not a string")));
    }
  }

  PJRT_ASSIGN_OR_RETURN(args->poisoned, args->device->device->PoisonExecution(
                                            args->launch_id, error));
  return nullptr;
}

PJRT_Error* PJRT_Device_CreateAsyncTrackingEvent(
    PJRT_Device_CreateAsyncTrackingEvent_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Device_CreateAsyncTrackingEvent_Args",
      PJRT_Device_CreateAsyncTrackingEvent_Args_STRUCT_SIZE,
      args->struct_size));

  absl::string_view description(args->description, args->description_size);
  std::unique_ptr<xla::ScopedAsyncTrackingEvent> event =
      args->device->device->CreateAsyncTrackingEvent(description);
  if (event == nullptr) {
    args->event = nullptr;
  } else {
    args->event = new PJRT_AsyncTrackingEvent{std::move(event)};
  }
  return nullptr;
}

PJRT_Error* PJRT_AsyncTrackingEvent_Destroy(
    PJRT_AsyncTrackingEvent_Destroy_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_AsyncTrackingEvent_Destroy_Args",
      PJRT_AsyncTrackingEvent_Destroy_Args_STRUCT_SIZE, args->struct_size));
  delete args->event;
  return nullptr;
}

PJRT_Error* PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer(
    PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer_Args",
      PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer_Args_STRUCT_SIZE,
      args->struct_size));
  std::unique_ptr<xla::PjRtBuffer> buffer_out =
      args->transfer_manager->transfer_manager->RetrieveBuffer(
          args->buffer_index);
  args->buffer_out =
      new PJRT_Buffer{std::move(buffer_out), args->transfer_manager->client};
  return nullptr;
}

PJRT_Error* PJRT_AsyncHostToDeviceTransferManager_Device(
    PJRT_AsyncHostToDeviceTransferManager_Device_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_AsyncHostToDeviceTransferManager_Device_Args",
      PJRT_AsyncHostToDeviceTransferManager_Device_Args_STRUCT_SIZE,
      args->struct_size));
  args->device_out =
      FindDeviceWrapper(args->transfer_manager->transfer_manager->device(),
                        args->transfer_manager->client->addressable_devices);
  CHECK(args->device_out != nullptr)
      << "No PJRT_Device* found in the client's `addressable_devices` that "
         "wraps this "
      << args->transfer_manager->transfer_manager->device()->DebugString();
  return nullptr;
}

PJRT_Error* PJRT_AsyncHostToDeviceTransferManager_BufferCount(
    PJRT_AsyncHostToDeviceTransferManager_BufferCount_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_AsyncHostToDeviceTransferManager_BufferCount_Args",
      PJRT_AsyncHostToDeviceTransferManager_BufferCount_Args_STRUCT_SIZE,
      args->struct_size));
  args->buffer_count = args->transfer_manager->transfer_manager->buffer_count();
  return nullptr;
}

PJRT_Error* PJRT_AsyncHostToDeviceTransferManager_BufferSize(
    PJRT_AsyncHostToDeviceTransferManager_BufferSize_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_AsyncHostToDeviceTransferManager_BufferSize_Args",
      PJRT_AsyncHostToDeviceTransferManager_BufferSize_Args_STRUCT_SIZE,
      args->struct_size));
  args->buffer_size =
      args->transfer_manager->transfer_manager->buffer_size(args->buffer_index);
  return nullptr;
}

PJRT_Error* PJRT_AsyncHostToDeviceTransferManager_SetBufferError(
    PJRT_AsyncHostToDeviceTransferManager_SetBufferError_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_AsyncHostToDeviceTransferManager_SetBufferError_Args",
      PJRT_AsyncHostToDeviceTransferManager_SetBufferError_Args_STRUCT_SIZE,
      args->struct_size));
  auto error_message =
      absl::string_view(args->error_message, args->error_message_size);
  auto error = absl::Status(pjrt::PjrtErrorCodeToStatusCode(args->error_code),
                            error_message);
  args->transfer_manager->transfer_manager->SetBufferError(args->buffer_index,
                                                           error);
  return nullptr;
}

PJRT_Error* PJRT_AsyncHostToDeviceTransferManager_AddMetadata(
    PJRT_AsyncHostToDeviceTransferManager_AddMetadata_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_AsyncHostToDeviceTransferManager_AddMetadata_Args",
      PJRT_AsyncHostToDeviceTransferManager_AddMetadata_Args_STRUCT_SIZE,
      args->struct_size));

  auto pjrt_metadata = ConvertFromPjRtNamedValueList(args->transfer_metadata,
                                                     args->num_metadata);
  absl::flat_hash_map<std::string, std::string> metadata;
  for (const auto& [key, value] : pjrt_metadata) {
    metadata[key] = std::get<std::string>(value);
  }
  args->transfer_manager->transfer_manager->AddTransferMetadata(metadata);
  return nullptr;
}

namespace {

absl::StatusOr<xla::CompileOptions> ParseCompileOptions(
    absl::string_view options_str) {
  xla::CompileOptionsProto options_proto;
  // Open source ParseFromString doesn't support string_view.
  if (!options_proto.ParseFromString(options_str)) {
    return absl::InvalidArgumentError(
        "PJRT_Client_Compile: failed to deserialize CompileOptionsProto");
  }
  return xla::CompileOptions::FromProto(options_proto);
}

using ProgramVariant =
    std::variant<xla::MaybeOwningMlirModule, xla::XlaComputation>;
absl::StatusOr<ProgramVariant> ParsePjrtProgram(const PJRT_Program* program) {
  auto format_str = absl::string_view(program->format, program->format_size);
  auto module_str = absl::string_view(program->code, program->code_size);

  if (format_str == pjrt::kMlirFormat) {
    auto context = std::make_unique<mlir::MLIRContext>();
    ABSL_ASSIGN_OR_RETURN(mlir::OwningOpRef<mlir::ModuleOp> module,
                     xla::ParseMlirModuleString(module_str, *context));
    return ProgramVariant(
        xla::MaybeOwningMlirModule(std::move(context), std::move(module)));
  }
  if (format_str == pjrt::kHloFormat) {
    xla::HloModuleProto module_proto;
    // Open source ParseFromString doesn't support string_view.
    if (!module_proto.ParseFromString(module_str)) {
      return absl::InvalidArgumentError(
          "PJRT_Client_Compile: failed to deserialize HloModuleProto");
    }
    return ProgramVariant(xla::XlaComputation(module_proto));
  }
  return absl::InvalidArgumentError(ProgramFormatErrorMsg(format_str));
}
}  // namespace

PJRT_Error* PJRT_Client_Compile(PJRT_Client_Compile_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Client_Compile_Args", PJRT_Client_Compile_Args_STRUCT_SIZE,
      args->struct_size));
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Program", PJRT_Program_STRUCT_SIZE, args->program->struct_size));

  int64_t traceme_context_id = pjrt::GetTracemeContextId(args);
  tsl::profiler::TraceMeConsumer consumer(
      "PJRT_Client_Compile", tsl::profiler::ContextType::kPjrtLibraryCall,
      traceme_context_id);

  xla::CompileOptions options;
  ProgramVariant module_or_hlo;
  {
    tsl::profiler::TraceMe traceme("PJRT_Client_Compile::Deserialize");
    PJRT_ASSIGN_OR_RETURN(
        options, ParseCompileOptions(absl::string_view(
                     args->compile_options, args->compile_options_size)));

    PJRT_ASSIGN_OR_RETURN(module_or_hlo, ParsePjrtProgram(args->program));
  }
  PJRT_ASSIGN_OR_RETURN(
      std::unique_ptr<xla::PjRtLoadedExecutable> executable,
      std::visit(absl::Overload{
                     [args, &options](xla::MaybeOwningMlirModule module) {
                       return args->client->client->CompileAndLoad(
                           std::move(module), options);
                     },
                     [args, &options](xla::XlaComputation program) {
                       return args->client->client->CompileAndLoad(program,
                                                                   options);
                     },
                 },
                 std::move(module_or_hlo)));

  args->executable =
      new PJRT_LoadedExecutable(std::move(executable), args->client);
  return nullptr;
}

PJRT_Error* PJRT_Client_Load(PJRT_Client_Load_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Client_Load_Args", PJRT_Client_Load_Args_STRUCT_SIZE,
      args->struct_size));
  if (args->executable == nullptr) {
    absl::Status status =
        absl::InvalidArgumentError("Missing executable in the input.");
    return StatusToPjRtError(status);
  }

  std::optional<xla::CompileOptions> options;
  if (args->compile_options && args->compile_options_size > 0) {
    PJRT_ASSIGN_OR_RETURN(
        options, ParseCompileOptions(absl::string_view(
                     args->compile_options, args->compile_options_size)));
  }

  PJRT_ASSIGN_OR_RETURN(
      std::unique_ptr<xla::PjRtLoadedExecutable> loaded,
      args->client->client->Load(
          tsl::FormRef(xla::PjRtExecutableInterface::FromC(args->executable)),
          xla::LoadOptions()));
  args->loaded_executable =
      new PJRT_LoadedExecutable(std::move(loaded), args->client);
  return nullptr;
}

PJRT_Error* PJRT_Buffer_Bitcast(PJRT_Buffer_Bitcast_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Buffer_Bitcast_Args", PJRT_Buffer_Bitcast_Args_STRUCT_SIZE,
      args->struct_size));
  xla::PrimitiveType element_type =
      pjrt::ConvertFromPjRtBufferType(args->element_type);
  absl::Span<const int64_t> dims =
      absl::Span<const int64_t>(args->dims, args->num_dims);
  std::optional<xla::Layout> cpp_layout;
  xla::Layout* device_layout = nullptr;
  if (args->device_layout != nullptr) {
    PJRT_Buffer_MemoryLayout* layout = args->device_layout;
    switch (layout->type) {
      case PJRT_Buffer_MemoryLayout_Type::PJRT_Buffer_MemoryLayout_Type_Tiled: {
        PJRT_ASSIGN_OR_RETURN(cpp_layout, ConvertToLayout(layout->tiled));
        break;
      }
      case PJRT_Buffer_MemoryLayout_Type::
          PJRT_Buffer_MemoryLayout_Type_Strides: {
        PJRT_RETURN_IF_ERROR(absl::InvalidArgumentError(
            "PJRT_Buffer_MemoryLayout_Type_Strides is not supported to be "
            "converted to a xla::Layout."));
        break;
      }
      default: {
        PJRT_RETURN_IF_ERROR(absl::InvalidArgumentError(absl::StrCat(
            "Unexpected PJRT_Buffer_MemoryLayout_Type type: ", layout->type)));
      }
    }
    device_layout = &*cpp_layout;
  }

  PJRT_ASSIGN_OR_RETURN(
      std::unique_ptr<xla::PjRtBuffer> bitcast_buffer,
      args->buffer->buffer->Bitcast(element_type, dims, device_layout));
  args->out_buffer =
      new PJRT_Buffer{std::move(bitcast_buffer), args->buffer->client};
  return nullptr;
}

static void PopulateDeviceAssignment(int* const device_assignment_buffer,
                                     int num_replicas, int num_partitions,
                                     xla::DeviceAssignment device_assignment) {
  int* iterator = device_assignment_buffer;
  for (int replica = 0; replica < num_replicas; ++replica) {
    for (int partition = 0; partition < num_partitions; ++partition) {
      *(iterator++) = device_assignment(replica, partition);
    }
  }
}

PJRT_Error* PJRT_Client_DefaultDeviceAssignment(
    PJRT_Client_DefaultDeviceAssignment_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Client_DefaultAssignment_Args",
      PJRT_Client_DefaultDeviceAssignment_Args_STRUCT_SIZE, args->struct_size));

  if (args->num_replicas <= 0 || args->num_partitions <= 0) {
    absl::Status status = absl::InvalidArgumentError(
        absl::StrCat(__func__,
                     ": `num_replicas` and `num_partitions` must be "
                     "positive, got ",
                     args->num_replicas, " and ", args->num_partitions));
    return StatusToPjRtError(status);
  }

  const size_t replicas = args->num_replicas;
  const size_t partitions = args->num_partitions;
  const size_t buffer_size = args->default_assignment_size;
  if (buffer_size < replicas * partitions) {
    absl::Status status = absl::FailedPreconditionError(
        absl::StrCat(__func__, ": `default_assignment_size` ", buffer_size,
                     " < `num_replicas * num_partitions`, ", replicas, " * ",
                     partitions, " = ", replicas * partitions));
    return StatusToPjRtError(status);
  }

  PJRT_ASSIGN_OR_RETURN(
      xla::DeviceAssignment device_assignment,
      args->client->client->GetDefaultDeviceAssignment(replicas, partitions));

  PopulateDeviceAssignment(args->default_assignment, replicas, partitions,
                           std::move(device_assignment));
  return nullptr;
}

PJRT_Error* PJRT_Client_CreateUninitializedBuffer(
    PJRT_Client_CreateUninitializedBuffer_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Client_CreateUninitializedBuffer_Args",
      PJRT_Client_CreateUninitializedBuffer_Args_STRUCT_SIZE,
      args->struct_size));

  PJRT_ASSIGN_OR_RETURN(
      xla::Shape shape,
      pjrt::BuildXlaShapeFromC(args->shape_element_type, args->shape_dims,
                               args->shape_num_dims, args->shape_layout));

  xla::PjRtMemorySpace* memory_space;
  if (args->device) {
    PJRT_ASSIGN_OR_RETURN(memory_space,
                          args->device->device->default_memory_space());
  } else {
    memory_space = xla::PjRtMemorySpace::FromC(args->memory);
  }

  std::unique_ptr<xla::PjRtBuffer> buffer;
  PJRT_ASSIGN_OR_RETURN(buffer, args->client->client->CreateUninitializedBuffer(
                                    shape, memory_space));

  args->buffer = new PJRT_Buffer{std::move(buffer), args->client};
  return nullptr;
}

PJRT_Error* PJRT_Client_CreateErrorBuffer(
    PJRT_Client_CreateErrorBuffer_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Client_CreateErrorBuffer_Args",
      PJRT_STRUCT_SIZE(PJRT_Client_CreateErrorBuffer_Args, num_payload),
      args->struct_size));

  absl::Status error = absl::Status(
      pjrt::PjrtErrorCodeToStatusCode(args->error_code),
      absl::string_view(args->error_message, args->error_message_size));

  absl::flat_hash_map<std::string, xla::PjRtValueType> payload_map =
      pjrt::ConvertFromPjRtNamedValueList(args->payload, args->num_payload);
  // Populating error payload map, iteration order not important.
  for (auto& [name, value] : payload_map) {  // NOLINT
    if (auto* string_value = std::get_if<std::string>(&value);
        string_value != nullptr) {
      error.SetPayload(name, absl::Cord(std::move(*string_value)));
    } else {
      return StatusToPjRtError(absl::InvalidArgumentError(
          absl::StrCat("PJRT_Client_CreateErrorBuffer error ", args->error_code,
                       " payload is not a string")));
    }
  }

  PJRT_ASSIGN_OR_RETURN(
      xla::Shape shape,
      pjrt::BuildXlaShapeFromC(args->shape_element_type, args->shape_dims,
                               args->shape_num_dims, /*layout=*/nullptr));
  xla::LayoutUtil::SetToDefaultLayout(&shape);

  std::optional<xla::Layout> cpp_layout;
  const xla::Layout* device_layout = nullptr;
  if (args->struct_size >=
          PJRT_STRUCT_SIZE(PJRT_Client_CreateErrorBuffer_Args, device_layout) &&
      args->device_layout != nullptr) {
    switch (args->device_layout->type) {
      case PJRT_Buffer_MemoryLayout_Type::PJRT_Buffer_MemoryLayout_Type_Tiled: {
        PJRT_ASSIGN_OR_RETURN(cpp_layout,
                              ConvertToLayout(args->device_layout->tiled));
        break;
      }
      case PJRT_Buffer_MemoryLayout_Type::
          PJRT_Buffer_MemoryLayout_Type_Strides: {
        PJRT_RETURN_IF_ERROR(absl::InvalidArgumentError(
            "PJRT_Buffer_MemoryLayout_Type_Strides is not supported to be "
            "converted to a xla::Layout."));
        break;
      }
      default: {
        PJRT_RETURN_IF_ERROR(absl::InvalidArgumentError(
            absl::StrCat("Unexpected PJRT_Buffer_MemoryLayout_Type type: ",
                         args->device_layout->type)));
      }
    }
    device_layout = &*cpp_layout;
  }

  PJRT_ASSIGN_OR_RETURN(
      auto error_buffer,
      args->client->client->CreateErrorBuffer(
          error, shape, xla::PjRtMemorySpace::FromC(args->memory),
          device_layout));

  args->buffer = new PJRT_Buffer{std::move(error_buffer), args->client};
  return nullptr;
}

PJRT_Error* PJRT_Client_CreateAliasBuffer(
    PJRT_Client_CreateAliasBuffer_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Client_CreateAliasBuffer_Args",
      PJRT_Client_CreateAliasBuffer_Args_STRUCT_SIZE, args->struct_size));
  int64_t traceme_context_id = pjrt::GetTracemeContextId(args);
  tsl::profiler::TraceMeConsumer consumer(
      "PJRT_Client_CreateBufferAlias",
      tsl::profiler::ContextType::kPjrtLibraryCall, traceme_context_id);

  PJRT_ASSIGN_OR_RETURN(
      xla::Shape shape,
      pjrt::BuildXlaShapeFromC(args->shape_element_type, args->shape_dims,
                               args->shape_num_dims, args->shape_layout));

  PJRT_ASSIGN_OR_RETURN(auto alias_buffer,
                        args->client->client->CreateAliasBuffer(
                            shape, xla::PjRtMemorySpace::FromC(args->memory)));

  args->fulfill_alias_buffer_cb =
      new PJRT_FulfillAliasBufferCallback{std::move(alias_buffer.second)};
  args->alias_buffer =
      new PJRT_Buffer{std::move(alias_buffer.first), args->client};
  return nullptr;
}

PJRT_Error* PJRT_Client_FulfillAliasBuffer(
    PJRT_Client_FulfillAliasBuffer_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Client_FulfillAliasBuffer_Args",
      PJRT_Client_FulfillAliasBuffer_Args_STRUCT_SIZE, args->struct_size));
  if (args->fulfill_alias_buffer_cb == nullptr) {
    return StatusToPjRtError(absl::InvalidArgumentError(
        "PJRT_Client_FulfillAliasBuffer_Args.fulfill_alias_buffer_cb is null"));
  }
  std::unique_ptr<PJRT_FulfillAliasBufferCallback>
      fulfill_alias_buffer_cb_owner(args->fulfill_alias_buffer_cb);
  xla::PjRtFulfillAliasBufferCallback fulfill_alias_buffer_cb =
      std::move(fulfill_alias_buffer_cb_owner->fulfill_alias_buffer_cb);

  absl::StatusOr<xla::PjRtBuffer*> real_buffer_or;
  if (args->status_code == 0) {  // PJRT_Error_Code_OK
    if (args->buffer == nullptr) {
      return StatusToPjRtError(absl::InvalidArgumentError(
          "Buffer passed to fulfillment callback is null"));
    }
    real_buffer_or = args->buffer->buffer.get();
  } else {
    real_buffer_or = absl::Status(
        pjrt::PjrtErrorCodeToStatusCode(args->status_code),
        absl::string_view(args->error_message, args->error_message_size));
  }

  absl::Status status = std::move(fulfill_alias_buffer_cb)(real_buffer_or);
  if (!status.ok()) {
    LOG(ERROR) << "PJRT_Client_FulfillAliasBuffer: Callback returned error: "
               << status;
    return StatusToPjRtError(status);
  }
  return nullptr;
}

PJRT_Error* PJRT_Client_BufferFromHostBuffer(
    PJRT_Client_BufferFromHostBuffer_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Client_BufferFromHostBuffer_Args",
      PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE, args->struct_size));

  absl::Span<const int64_t> dims =
      absl::Span<const int64_t>(args->dims, args->num_dims);

  std::optional<absl::Span<int64_t const>> byte_strides = std::nullopt;
  if (args->byte_strides != nullptr) {
    byte_strides =
        absl::Span<const int64_t>(args->byte_strides, args->num_byte_strides);
  }
  std::optional<xla::Layout> layout = std::nullopt;
  if (args->device_layout != nullptr) {
    switch (args->device_layout->type) {
      case PJRT_Buffer_MemoryLayout_Type::PJRT_Buffer_MemoryLayout_Type_Tiled: {
        PJRT_ASSIGN_OR_RETURN(layout,
                              ConvertToLayout(args->device_layout->tiled));
        break;
      }
      case PJRT_Buffer_MemoryLayout_Type::
          PJRT_Buffer_MemoryLayout_Type_Strides: {
        PJRT_RETURN_IF_ERROR(absl::InvalidArgumentError(absl::StrCat(
            "PJRT_Buffer_MemoryLayout_Type_Strides in device_layout is not "
            "supported in  PJRT_Client_BufferFromHostBuffer for platform ",
            args->client->client->platform_name())));
        break;
      }
      default: {
        PJRT_RETURN_IF_ERROR(absl::InvalidArgumentError(
            absl::StrCat("Unexpected PJRT_Buffer_MemoryLayout_Type type: ",
                         args->device_layout->type)));
      }
    }
  }

  auto [promise, future] = xla::MakePromise();

  absl::AnyInvocable<void() &&> on_done_with_host_buffer =
      [promise = std::move(promise)]() mutable { promise.Set(); };

  std::unique_ptr<xla::PjRtBuffer> buffer;
  bool has_layout_and_memory = layout.has_value() && args->memory != nullptr;
  bool has_layout_and_no_memory = layout.has_value() && args->memory == nullptr;
  bool has_memory_and_no_layout =
      !layout.has_value() && args->memory != nullptr;
  if (has_layout_and_memory) {
    PJRT_ASSIGN_OR_RETURN(
        buffer,
        args->client->client->BufferFromHostBuffer(
            args->data, ::pjrt::ConvertFromPjRtBufferType(args->type), dims,
            byte_strides,
            ::pjrt::ConvertFromPjRtHostBufferSemantics(
                args->host_buffer_semantics),
            std::move(on_done_with_host_buffer),
            xla::PjRtMemorySpace::FromC(args->memory), &layout.value()));
  } else if (has_layout_and_no_memory) {
    PJRT_ASSIGN_OR_RETURN(xla::PjRtMemorySpace * memory_space,
                          args->device->device->default_memory_space());
    PJRT_ASSIGN_OR_RETURN(
        buffer, args->client->client->BufferFromHostBuffer(
                    args->data, ::pjrt::ConvertFromPjRtBufferType(args->type),
                    dims, byte_strides,
                    ::pjrt::ConvertFromPjRtHostBufferSemantics(
                        args->host_buffer_semantics),
                    std::move(on_done_with_host_buffer), memory_space,
                    &layout.value()));
  } else if (has_memory_and_no_layout) {
    PJRT_ASSIGN_OR_RETURN(
        buffer, args->client->client->BufferFromHostBuffer(
                    args->data, ::pjrt::ConvertFromPjRtBufferType(args->type),
                    dims, byte_strides,
                    ::pjrt::ConvertFromPjRtHostBufferSemantics(
                        args->host_buffer_semantics),
                    std::move(on_done_with_host_buffer),
                    xla::PjRtMemorySpace::FromC(args->memory),
                    /*device_layout=*/nullptr));
  } else {
    PJRT_ASSIGN_OR_RETURN(xla::PjRtMemorySpace * memory_space,
                          args->device->device->default_memory_space());
    PJRT_ASSIGN_OR_RETURN(
        buffer, args->client->client->BufferFromHostBuffer(
                    args->data, ::pjrt::ConvertFromPjRtBufferType(args->type),
                    dims, byte_strides,
                    ::pjrt::ConvertFromPjRtHostBufferSemantics(
                        args->host_buffer_semantics),
                    std::move(on_done_with_host_buffer), memory_space,
                    /*device_layout=*/nullptr));
  }

  args->buffer = new PJRT_Buffer{std::move(buffer), args->client};
  args->done_with_host_buffer = new PJRT_Event{std::move(future)};

  return nullptr;
}

PJRT_Error* PJRT_Client_CreateViewOfDeviceBuffer(
    PJRT_Client_CreateViewOfDeviceBuffer_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Client_CreateViewOfDeviceBuffer_Args",
      PJRT_STRUCT_SIZE(PJRT_Client_CreateViewOfDeviceBuffer_Args, buffer),
      args->struct_size));
  PJRT_ASSIGN_OR_RETURN(xla::Shape shape,
                        pjrt::BuildXlaShapeFromC(args->element_type, args->dims,
                                                 args->num_dims, args->layout));
  std::function<void()> on_delete_callback;
  if (args->on_delete_callback != nullptr) {
    struct OnDeleteCallback {
      decltype(args->on_delete_callback) callback;
      void* user_arg;
      void* device_buffer_ptr;
      void operator()() const {
        tsl::NoCfiCall(callback, device_buffer_ptr, user_arg);
      }
    };
    on_delete_callback =
        OnDeleteCallback{args->on_delete_callback, args->on_delete_callback_arg,
                         args->device_buffer_ptr};
  }
  std::optional<std::intptr_t> stream = std::nullopt;
  if (reinterpret_cast<void*>(args->stream) != nullptr) {
    stream = args->stream;
  }
  std::unique_ptr<xla::PjRtBuffer> buffer;
  bool has_memory_space =
      args->struct_size >=
      PJRT_STRUCT_SIZE(PJRT_Client_CreateViewOfDeviceBuffer_Args, memory);
  xla::PjRtMemorySpace* memory_space = nullptr;
  if (has_memory_space && args->memory != nullptr) {
    memory_space = xla::PjRtMemorySpace::FromC(args->memory);
  } else if (args->device != nullptr) {
    PJRT_ASSIGN_OR_RETURN(memory_space,
                          args->device->device->default_memory_space());
  } else {
    return StatusToPjRtError(
        absl::InvalidArgumentError("PJRT_Client_CreateViewOfDeviceBuffer "
                                   "requires either a device or a memory"));
  }
  bool is_mutable =
      args->struct_size >=
          PJRT_STRUCT_SIZE(PJRT_Client_CreateViewOfDeviceBuffer_Args,
                           is_mutable) &&
      args->is_mutable;
  if (is_mutable) {
    PJRT_ASSIGN_OR_RETURN(buffer,
                          args->client->client->CreateViewOfDeviceBuffer(
                              args->device_buffer_ptr, shape, memory_space,
                              std::move(on_delete_callback), stream,
                              /*is_mutable=*/true));
  } else {
    PJRT_ASSIGN_OR_RETURN(buffer,
                          args->client->client->CreateViewOfDeviceBuffer(
                              args->device_buffer_ptr, shape, memory_space,
                              std::move(on_delete_callback), stream));
  }
  args->buffer = new PJRT_Buffer{std::move(buffer), args->client};
  return nullptr;
}

// --------------------------------- Devices -----------------------------------

PJRT_Error* PJRT_DeviceDescription_Id(PJRT_DeviceDescription_Id_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_DeviceDescription_Id_Args",
      PJRT_DeviceDescription_Id_Args_STRUCT_SIZE, args->struct_size));

  args->id = args->device_description->device_description->id();
  return nullptr;
}

PJRT_Error* PJRT_DeviceDescription_ProcessIndex(
    PJRT_DeviceDescription_ProcessIndex_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_DeviceDescription_ProcessIndex_Args",
      PJRT_DeviceDescription_ProcessIndex_Args_STRUCT_SIZE, args->struct_size));
  args->process_index =
      args->device_description->device_description->process_index();
  return nullptr;
}

PJRT_Error* PJRT_DeviceDescription_Attributes(
    PJRT_DeviceDescription_Attributes_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_DeviceDescription_Attributes_Args",
      PJRT_DeviceDescription_Attributes_Args_STRUCT_SIZE, args->struct_size));

  // Returns the attributes that were initialized during PJRT_Device creation.
  args->num_attributes = args->device_description->attributes.size();
  args->attributes = args->device_description->attributes.data();

  return nullptr;
}

PJRT_Error* PJRT_DeviceDescription_Kind(
    PJRT_DeviceDescription_Kind_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_DeviceDescription_Kind_Args",
      PJRT_DeviceDescription_Kind_Args_STRUCT_SIZE, args->struct_size));

  args->device_kind =
      args->device_description->device_description->device_kind().data();
  args->device_kind_size =
      args->device_description->device_description->device_kind().size();
  return nullptr;
}

PJRT_Error* PJRT_DeviceDescription_DebugString(
    PJRT_DeviceDescription_DebugString_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_DeviceDescription_DebugString_Args",
      PJRT_DeviceDescription_DebugString_Args_STRUCT_SIZE, args->struct_size));

  args->debug_string =
      args->device_description->device_description->DebugString().data();
  args->debug_string_size =
      args->device_description->device_description->DebugString().size();
  return nullptr;
}

PJRT_Error* PJRT_DeviceDescription_MemoryDescriptions(
    PJRT_DeviceDescription_MemoryDescriptions_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_DeviceDescription_MemoryDescriptions_Args",
      PJRT_DeviceDescription_MemoryDescriptions_Args_STRUCT_SIZE,
      args->struct_size));

  absl::Span<const xla::PjRtMemorySpaceDescription* const> memory_spaces =
      args->device_description->device_description->memory_spaces();

  // We pass each xla::PjRtMemorySpaceDescriptions to the caller through an
  // opaque pointer.
  args->memory_descriptions =
      reinterpret_cast<const PJRT_MemoryDescription* const*>(
          memory_spaces.data());

  absl::StatusOr<const xla::PjRtMemorySpaceDescription*> default_memory =
      args->device_description->device_description->default_memory_space();
  args->default_memory_index = -1;
  for (int i = 0; i < memory_spaces.size(); i++) {
    if (default_memory.ok() && *default_memory == memory_spaces[i]) {
      args->default_memory_index = i;
    }
  }

  args->num_memory_descriptions = memory_spaces.size();
  return nullptr;
}

PJRT_Error* PJRT_DeviceDescription_ToString(
    PJRT_DeviceDescription_ToString_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_DeviceDescription_ToString_Args",
      PJRT_DeviceDescription_ToString_Args_STRUCT_SIZE, args->struct_size));
  args->to_string =
      args->device_description->device_description->ToString().data();
  args->to_string_size =
      args->device_description->device_description->ToString().size();
  return nullptr;
}

PJRT_Error* PJRT_MemoryDescription_Kind(
    PJRT_MemoryDescription_Kind_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_MemoryDescription_Kind_Args",
      PJRT_MemoryDescription_Kind_Args_STRUCT_SIZE, args->struct_size));
  absl::string_view kind =
      args->memory_description->memory_space_description.kind();
  args->kind = kind.data();
  args->kind_size = kind.size();
  args->kind_id = args->memory_description->memory_space_description.kind_id();
  return nullptr;
}

PJRT_Error* PJRT_Device_GetDescription(PJRT_Device_GetDescription_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Device_GetDescription_Args",
      PJRT_Device_GetDescription_Args_STRUCT_SIZE, args->struct_size));
  args->device_description = &args->device->description;
  return nullptr;
}

PJRT_Error* PJRT_Device_IsAddressable(PJRT_Device_IsAddressable_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Device_IsAddressable_Args",
      PJRT_Device_IsAddressable_Args_STRUCT_SIZE, args->struct_size));
  args->is_addressable = args->device->device->IsAddressable();
  return nullptr;
}

PJRT_Error* PJRT_Device_LocalHardwareId(
    PJRT_Device_LocalHardwareId_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Device_LocalHardwareId_Args",
      PJRT_Device_LocalHardwareId_Args_STRUCT_SIZE, args->struct_size));
  args->local_hardware_id = args->device->device->local_hardware_id().value();
  return nullptr;
}

PJRT_Error* PJRT_Device_AddressableMemories(
    PJRT_Device_AddressableMemories_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Device_AddressableMemories_Args",
      PJRT_Device_AddressableMemories_Args_STRUCT_SIZE, args->struct_size));
  args->memories = args->device->addressable_memories.data();
  args->num_memories = args->device->addressable_memories.size();
  return nullptr;
}

PJRT_Error* PJRT_Device_DefaultMemory(PJRT_Device_DefaultMemory_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Device_DefaultMemory_Args",
      PJRT_Device_DefaultMemory_Args_STRUCT_SIZE, args->struct_size));
  PJRT_ASSIGN_OR_RETURN(xla::PjRtMemorySpace * memory_space,
                        args->device->device->default_memory_space());
  args->memory = memory_space->ToCApiPtr();
  return nullptr;
}

PJRT_Error* PJRT_Device_MemoryStats(PJRT_Device_MemoryStats_Args* args) {
  // TODO(b/374463795): Update the field in the struct after backward
  // compatibility window.
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Device_MemoryStats_Args",
      PJRT_STRUCT_SIZE(PJRT_Device_MemoryStats_Args, peak_pool_bytes_is_set),
      args->struct_size));
  PJRT_ASSIGN_OR_RETURN(tsl::AllocatorStats stats,
                        args->device->device->GetAllocatorStats());
  pjrt::PopulatePjRtDeviceMemoryStats(stats, args);
  return nullptr;
}

// ------------------------------- Memory --------------------------------------

PJRT_Error* PJRT_Memory_Id(PJRT_Memory_Id_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Memory_Id_Args", PJRT_Memory_Id_Args_STRUCT_SIZE,
      args->struct_size));

  auto* state = xla::PjRtMemorySpace::FromC(args->memory);
  args->id = state->id();
  return nullptr;
}

PJRT_Error* PJRT_Memory_Kind(PJRT_Memory_Kind_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Memory_Kind_Args", PJRT_Memory_Kind_Args_STRUCT_SIZE,
      args->struct_size));
  auto* state = xla::PjRtMemorySpace::FromC(args->memory);
  args->kind = state->kind().data();
  args->kind_size = state->kind().size();
  return nullptr;
}

PJRT_Error* PJRT_Memory_Kind_Id(PJRT_Memory_Kind_Id_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Memory_Kind_Id_Args", PJRT_Memory_Kind_Id_Args_STRUCT_SIZE,
      args->struct_size));
  auto* state = xla::PjRtMemorySpace::FromC(args->memory);
  args->kind_id = state->kind_id();
  return nullptr;
}

PJRT_Error* PJRT_Memory_DebugString(PJRT_Memory_DebugString_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Memory_DebugString_Args", PJRT_Memory_DebugString_Args_STRUCT_SIZE,
      args->struct_size));

  auto* state = xla::PjRtMemorySpace::FromC(args->memory);
  args->debug_string = state->DebugString().data();
  args->debug_string_size = state->DebugString().size();
  return nullptr;
}

PJRT_Error* PJRT_Memory_ToString(PJRT_Memory_ToString_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Memory_ToString_Args", PJRT_Memory_ToString_Args_STRUCT_SIZE,
      args->struct_size));

  auto* state = xla::PjRtMemorySpace::FromC(args->memory);
  args->to_string = state->ToString().data();
  args->to_string_size = state->ToString().size();
  return nullptr;
}

PJRT_Error* PJRT_Memory_AddressableByDevices(
    PJRT_Memory_AddressableByDevices_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Memory_AddressableByDevices_Args",
      PJRT_Memory_AddressableByDevices_Args_STRUCT_SIZE, args->struct_size));
  auto* state = GetLocalState(args->memory);
  args->devices = state->devices.data();
  args->num_devices = state->devices.size();
  return nullptr;
}

// ------------------------------- Execute Context -----------------------------

PJRT_Error* PJRT_ExecuteContext_Destroy(
    PJRT_ExecuteContext_Destroy_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_ExecuteContext_Destroy_Args",
      PJRT_ExecuteContext_Destroy_Args_STRUCT_SIZE, args->struct_size));
  delete args->context;
  return nullptr;
}

// ------------------------------- Executables ---------------------------------

PJRT_Error* PJRT_Executable_Destroy(PJRT_Executable_Destroy_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Executable_Destroy_Args", PJRT_Executable_Destroy_Args_STRUCT_SIZE,
      args->struct_size));
  if (args->executable != nullptr) {
    xla::PjRtExecutableInterface::FromC(args->executable)->DropRef();
  }
  return nullptr;
}

PJRT_Error* PJRT_LoadedExecutable_Destroy(
    PJRT_LoadedExecutable_Destroy_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_LoadedExecutable_Destroy_Args",
      PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE, args->struct_size));
  delete args->executable;
  return nullptr;
}

PJRT_Error* PJRT_Executable_Name(PJRT_Executable_Name_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Executable_Name_Args", PJRT_Executable_Name_Args_STRUCT_SIZE,
      args->struct_size));
  absl::string_view executable_name =
      xla::PjRtExecutableInterface::FromC(args->executable)->name();
  args->executable_name = executable_name.data();
  args->executable_name_size = executable_name.size();
  return nullptr;
}

PJRT_Error* PJRT_Executable_NumReplicas(
    PJRT_Executable_NumReplicas_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Executable_NumReplicas_Args",
      PJRT_Executable_NumReplicas_Args_STRUCT_SIZE, args->struct_size));
  args->num_replicas =
      xla::PjRtExecutableInterface::FromC(args->executable)->num_replicas();
  return nullptr;
}

PJRT_Error* PJRT_Executable_NumPartitions(
    PJRT_Executable_NumPartitions_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Executable_NumPartitions_Args",
      PJRT_Executable_NumPartitions_Args_STRUCT_SIZE, args->struct_size));
  args->num_partitions =
      xla::PjRtExecutableInterface::FromC(args->executable)->num_partitions();
  return nullptr;
}

PJRT_Error* PJRT_LoadedExecutable_AddressableDevices(
    PJRT_LoadedExecutable_AddressableDevices_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_LoadedExecutable_AddressableDevices_Args",
      PJRT_LoadedExecutable_AddressableDevices_Args_STRUCT_SIZE,
      args->struct_size));

  args->num_addressable_devices = args->executable->addressable_devices.size();
  args->addressable_devices = args->executable->addressable_devices.data();
  return nullptr;
}

PJRT_Error* PJRT_LoadedExecutable_AddressableDeviceLogicalIds(
    PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args",
      PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args_STRUCT_SIZE,
      args->struct_size));

  PJRT_RETURN_IF_ERROR(
      args->executable->addressable_device_logical_ids.status());
  args->num_addressable_device_logical_ids =
      args->executable->addressable_device_logical_ids->size();
  args->addressable_device_logical_ids =
      args->executable->addressable_device_logical_ids->data();
  return nullptr;
}

PJRT_Error* PJRT_Executable_NumOutputs(PJRT_Executable_NumOutputs_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Executable_NumOutputs_Args",
      PJRT_Executable_NumOutputs_Args_STRUCT_SIZE, args->struct_size));
  PJRT_RETURN_IF_ERROR(
      EnsureExecutableOutputDimensionsPopulated(args->executable));
  PJRT_Executable_LocalState* state = GetExecutableLocalState(args->executable);
  args->num_outputs = state->out_dimension_sizes.size();
  return nullptr;
}

PJRT_Error* PJRT_Executable_SizeOfGeneratedCodeInBytes(
    PJRT_Executable_SizeOfGeneratedCodeInBytes_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Executable_SizeOfGeneratedCodeInBytes_Args",
      PJRT_Executable_SizeOfGeneratedCodeInBytes_Args_STRUCT_SIZE,
      args->struct_size));

  args->size_in_bytes = xla::PjRtExecutableInterface::FromC(args->executable)
                            ->SizeOfGeneratedCodeInBytes();
  return nullptr;
}

static absl::Status VerifyOptimizedProgramArgs(
    PJRT_Executable_OptimizedProgram_Args* args) {
  ABSL_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Executable_OptimizedProgram_Args",
      PJRT_Executable_OptimizedProgram_Args_STRUCT_SIZE, args->struct_size));
  ABSL_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Program", PJRT_Program_STRUCT_SIZE, args->program->struct_size));
  return absl::OkStatus();
}

static absl::StatusOr<std::shared_ptr<xla::HloModule>>
GetOptimizedProgramModule(const PJRT_Executable_OptimizedProgram_Args* args) {
  xla::PjRtExecutableInterface* cpp_executable =
      xla::PjRtExecutableInterface::FromC(args->executable);
  ABSL_ASSIGN_OR_RETURN(std::vector<std::shared_ptr<xla::HloModule>> hlo_modules,
                   cpp_executable->GetHloModules());
  if (hlo_modules.empty()) {
    return xla::InvalidArgument(
        "Can't get the optimized program for executable "
        "`%s`: HLO modules is empty.",
        cpp_executable->name());
  }
  if (hlo_modules.size() > 1) {
    return xla::Unimplemented(
        "Can't get the optimized program for executable "
        "`%s`: MPMD execution is not supported by PJRT C API",
        cpp_executable->name());
  }
  return std::move(hlo_modules[0]);
}

PJRT_Error* PJRT_Executable_OptimizedProgram(
    PJRT_Executable_OptimizedProgram_Args* args) {
  PJRT_RETURN_IF_ERROR(VerifyOptimizedProgramArgs(args));
  PJRT_Program* program = args->program;
  program->format = kHloWithConfigFormat.data();
  program->format_size = kHloWithConfigFormat.size();
  PJRT_ASSIGN_OR_RETURN(std::shared_ptr<xla::HloModule> hlo_module,
                        GetOptimizedProgramModule(args));
  xla::HloModuleProtoWithConfig proto = hlo_module->ToProtoWithConfig();
  if (program->code == nullptr) {
    program->code_size = proto.ByteSizeLong();
    if (program->code_size >= 2ull * 1024 * 1024 * 1024) {
      return StatusToPjRtError(xla::ResourceExhausted(
          "HLO program serialization would require more than the max "
          "supported protobuff size of 2 GiB."));
    }
    return nullptr;
  } else {
    if (program->code_size < proto.ByteSizeLong()) {
      return StatusToPjRtError(
          xla::InvalidArgument("`program->code_size` %d < required bytes %d",
                               program->code_size, proto.ByteSizeLong()));
    }
    bool succeeded = proto.SerializeToArray(program->code, program->code_size);
    if (!succeeded) {
      return StatusToPjRtError(
          xla::ResourceExhausted("HLO program serialization exceeds max "
                                 "supported protobuff size of 2 GiB."));
    }
    return nullptr;
  }
}

PJRT_Error* PJRT_Executable_Fingerprint(
    PJRT_Executable_Fingerprint_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Executable_Fingerprint_Args",
      PJRT_Executable_Fingerprint_Args_STRUCT_SIZE, args->struct_size));
  PJRT_Executable_LocalState* state = GetExecutableLocalState(args->executable);
  {
    absl::MutexLock lock(state->mutex);
    if (!state->fingerprint_ran) {
      state->fingerprint = xla::PjRtExecutableInterface::FromC(args->executable)
                               ->FingerprintExecutable();
      state->fingerprint_ran = true;
    }
  }
  PJRT_RETURN_IF_ERROR(state->fingerprint.status());
  args->executable_fingerprint = state->fingerprint.value().c_str();
  args->executable_fingerprint_size = state->fingerprint.value().size();
  return nullptr;
}

PJRT_Error* PJRT_Executable_GetCostAnalysis(
    PJRT_Executable_GetCostAnalysis_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Executable_GetCostAnalysis_Args",
      PJRT_Executable_GetCostAnalysis_Args_STRUCT_SIZE, args->struct_size));

  PJRT_Executable_LocalState* state = GetExecutableLocalState(args->executable);
  {
    absl::MutexLock lock(state->mutex);
    if (!state->cost_analysis_ran) {
      PJRT_RETURN_IF_ERROR(PopulateExecutableCostAnalysis(args->executable));
      state->cost_analysis_ran = true;
    }
  }

  // Output cost analysis data in PJRT_Executable
  args->num_properties = state->cost_analysis_properties.size();
  if (args->num_properties > 0) {
    args->properties = state->cost_analysis_properties.data();
  } else {
    args->properties = nullptr;
  }
  return nullptr;
}

PJRT_Error* PJRT_Shardings_PJRT_Executable_ParameterShardings(
    PJRT_Shardings_PJRT_Executable_ParameterShardings_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Shardings_PJRT_Executable_ParameterShardings_Args",
      PJRT_Shardings_PJRT_Executable_ParameterShardings_Args_STRUCT_SIZE,
      args->struct_size));

  PJRT_RETURN_IF_ERROR(
      EnsureExecutableParameterShardingsPopulated(args->executable));

  PJRT_Executable_LocalState* state = GetExecutableLocalState(args->executable);
  if (!state->has_parameter_shardings) {
    args->num_parameters = 0;
    args->shardings = nullptr;
    args->sharding_sizes = nullptr;
    return nullptr;
  }

  args->num_parameters = state->parameter_sharding_ptrs.size();
  args->shardings = state->parameter_sharding_ptrs.data();
  args->sharding_sizes = state->parameter_sharding_sizes.data();
  return nullptr;
}

PJRT_Error* PJRT_Executable_OutputElementTypes(
    PJRT_Executable_OutputElementTypes_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Executable_OutputElementTypes_Args",
      PJRT_Executable_OutputElementTypes_Args_STRUCT_SIZE, args->struct_size));

  PJRT_Executable_LocalState* state = GetExecutableLocalState(args->executable);
  {
    absl::MutexLock lock(state->mutex);
    if (!state->out_type_ran) {
      PJRT_RETURN_IF_ERROR(
          PopulateExecutableOutputElementTypes(args->executable));
      state->out_type_ran = true;
    }
  }

  args->num_output_types = state->out_types.size();
  args->output_types = state->out_types.data();
  return nullptr;
}

PJRT_Error* PJRT_Executable_OutputDimensions(
    PJRT_Executable_OutputDimensions_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Executable_OutputDimensions_Args",
      PJRT_Executable_OutputDimensions_Args_STRUCT_SIZE, args->struct_size));

  PJRT_RETURN_IF_ERROR(
      EnsureExecutableOutputDimensionsPopulated(args->executable));

  PJRT_Executable_LocalState* state = GetExecutableLocalState(args->executable);
  args->num_outputs = state->out_dimension_sizes.size();
  args->dim_sizes = state->out_dimension_sizes.data();
  args->dims = state->out_dimensions.data();
  return nullptr;
}

PJRT_Error* PJRT_Shardings_PJRT_Executable_OutputShardings(
    PJRT_Shardings_PJRT_Executable_OutputShardings_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Shardings_PJRT_Executable_OutputShardings_Args",
      PJRT_Shardings_PJRT_Executable_OutputShardings_Args_STRUCT_SIZE,
      args->struct_size));

  PJRT_RETURN_IF_ERROR(
      EnsureExecutableOutputShardingsPopulated(args->executable));

  PJRT_Executable_LocalState* state = GetExecutableLocalState(args->executable);
  if (!state->has_output_shardings) {
    args->num_outputs = 0;
    args->shardings = nullptr;
    args->sharding_sizes = nullptr;
    return nullptr;
  }

  args->num_outputs = state->output_sharding_ptrs.size();
  args->shardings = state->output_sharding_ptrs.data();
  args->sharding_sizes = state->output_sharding_sizes.data();
  return nullptr;
}

PJRT_Error* PJRT_Executable_ParameterMemoryKinds(
    PJRT_Executable_ParameterMemoryKinds_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Executable_ParameterMemoryKinds_Args",
      PJRT_Executable_ParameterMemoryKinds_Args_STRUCT_SIZE,
      args->struct_size));

  PJRT_Executable_LocalState* state = GetExecutableLocalState(args->executable);
  {
    absl::MutexLock lock(state->mutex);
    if (!state->parameter_memory_kind_ran) {
      PJRT_RETURN_IF_ERROR(
          PopulateExecutableParameterMemoryKinds(args->executable));
      state->parameter_memory_kind_ran = true;
    }
  }

  args->num_parameters = state->parameter_memory_kinds.size();
  args->memory_kinds = state->parameter_memory_kinds.data();
  args->memory_kind_sizes = state->parameter_memory_kind_sizes.data();
  return nullptr;
}

PJRT_Error* PJRT_Executable_OutputMemoryKinds(
    PJRT_Executable_OutputMemoryKinds_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Executable_OutputMemoryKinds_Args",
      PJRT_Executable_OutputMemoryKinds_Args_STRUCT_SIZE, args->struct_size));

  PJRT_Executable_LocalState* state = GetExecutableLocalState(args->executable);
  {
    absl::MutexLock lock(state->mutex);
    if (!state->output_memory_kind_ran) {
      PJRT_RETURN_IF_ERROR(
          PopulateExecutableOutputMemoryKinds(args->executable));
      state->output_memory_kind_ran = true;
    }
  }

  args->num_outputs = state->output_memory_kinds.size();
  args->memory_kinds = state->output_memory_kinds.data();
  args->memory_kind_sizes = state->output_memory_kind_sizes.data();
  return nullptr;
}

PJRT_Error* PJRT_LoadedExecutable_Delete(
    PJRT_LoadedExecutable_Delete_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_LoadedExecutable_Delete_Args",
      PJRT_LoadedExecutable_Delete_Args_STRUCT_SIZE, args->struct_size));
  args->executable->get()->Delete();
  return nullptr;
}

PJRT_Error* PJRT_LoadedExecutable_IsDeleted(
    PJRT_LoadedExecutable_IsDeleted_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_LoadedExecutable_IsDeleted_Args",
      PJRT_LoadedExecutable_IsDeleted_Args_STRUCT_SIZE, args->struct_size));
  args->is_deleted = args->executable->get()->IsDeleted();
  return nullptr;
}

static xla::SendCallback CSendCallbackToCpp(
    const PJRT_SendCallbackInfo& c_callback) {
  struct SendCallback {
    void* user_arg;
    decltype(c_callback.send_callback) callback;
    absl::Status operator()(const xla::PjRtTransferMetadata& unused_metadata,
                            xla::PjRtChunk input, size_t total_size_in_bytes,
                            bool done) const {
      PJRT_Chunk c_chunk = ConvertFromCppChunk(std::move(input));
      // PJRT_CallbackError creates PJRT_Error in the implementation, but
      // using the caller's callback status code & message. This way, the
      // caller avoids creating PJRT_Error itself, and the PJRT_Error is
      // fully managed in the implementation layer.
      PJRT_CallbackError c_callback_error =
          [](PJRT_Error_Code code, const char* message, size_t message_size) {
            return StatusToPjRtError(
                absl::Status(static_cast<absl::StatusCode>(code),
                             std::string(message, message_size)));
          };

      return PjrtErrorToStatus(
          tsl::NoCfiCall(callback, &c_chunk, &c_callback_error,
                         total_size_in_bytes, done, user_arg));
    }
  };
  return xla::SendCallback{
      c_callback.channel_id,
      // Transfer metadata is unused because PJRT C API doesn't support
      // use_major_to_minor_data_layout_for_callbacks = false
      SendCallback{c_callback.user_arg, c_callback.send_callback}};
}

// Create new libtpu C++ callbacks that calls C API callback with converted
// arguments.
static void CSendCallbackListsToCpp(
    PJRT_SendCallbackInfo** c_lists, size_t outer_size, size_t inner_size,
    std::vector<std::vector<xla::SendCallback>>& cpp_lists) {
  cpp_lists.reserve(outer_size);
  for (int i = 0; i < outer_size; ++i) {
    std::vector<xla::SendCallback>& cpp_list = cpp_lists.emplace_back();
    cpp_list.reserve(inner_size);
    for (int j = 0; j < inner_size; ++j) {
      cpp_list.push_back(CSendCallbackToCpp(c_lists[i][j]));
    }
  }
}

static xla::RecvCallback CRecvCallbackToCpp(
    const PJRT_RecvCallbackInfo& c_callback) {
  struct RecvCallback {
    void* user_arg;
    decltype(c_callback.recv_callback) callback;
    void operator()(const xla::PjRtTransferMetadata& unused_metadata,
                    std::unique_ptr<xla::CopyToDeviceStream> stream) const {
      auto c_stream = std::make_unique<PJRT_CopyToDeviceStream>();
      c_stream->stream = std::move(stream);
      // The callback takes the ownership of the stream and will be
      // responsible for calling its deleter.
      tsl::NoCfiCall(callback, c_stream.release(), user_arg);
    }
  };
  return xla::RecvCallback{
      c_callback.channel_id,
      // Transfer metadata is unused because PJRT C API doesn't support
      // use_major_to_minor_data_layout_for_callbacks = false
      RecvCallback{c_callback.user_arg, c_callback.recv_callback}};
}

static void CRecvCallbackListsToCpp(
    PJRT_RecvCallbackInfo** c_lists, size_t outer_size, size_t inner_size,
    std::vector<std::vector<xla::RecvCallback>>& cpp_lists) {
  cpp_lists.reserve(outer_size);
  for (int i = 0; i < outer_size; ++i) {
    auto& cpp_list = cpp_lists.emplace_back();
    cpp_list.reserve(inner_size);
    for (int j = 0; j < inner_size; ++j) {
      cpp_list.push_back(CRecvCallbackToCpp(c_lists[i][j]));
    }
  }
}

static xla::HloOutputCallback CHloOutputCallbackToCpp(
    const PJRT_HloOutputCallbackInfo& c_callback) {
  struct HloOutputCallback {
    void* user_arg;
    decltype(c_callback.callback) callback;
    void operator()(
        int64_t replica_id, int64_t partition_id,
        absl::Span<std::shared_ptr<const xla::Literal> const> literals) const {
      for (int i = 0; i < literals.size(); ++i) {
        const auto lit = literals[i];
        if (lit != nullptr) {
          absl::Span<const int64_t> dims = lit->shape().dimensions();
          tsl::NoCfiCall(
              callback, replica_id, partition_id, lit->untyped_data(),
              dims.data(), dims.size(),
              pjrt::ConvertToPjRtBufferType(lit->shape().element_type()), i,
              user_arg);
        } else {
          tsl::NoCfiCall(callback, replica_id, partition_id, nullptr, nullptr,
                         0, PJRT_Buffer_Type::PJRT_Buffer_Type_INVALID, i,
                         user_arg);
        }
      }
    }
  };
  xla::HloOutputCallback cb;
  cb.callback_id = c_callback.callback_id;
  cb.num_operands = c_callback.num_operands;
  cb.callback = HloOutputCallback{c_callback.user_arg, c_callback.callback};
  return cb;
}

static void CHloOutputCallbacksToCpp(
    PJRT_HloOutputCallbackInfo* c_list, size_t num_callbacks,
    std::vector<xla::HloOutputCallback>& cpp_list) {
  cpp_list.reserve(num_callbacks);
  for (int i = 0; i < num_callbacks; ++i) {
    cpp_list.push_back(CHloOutputCallbackToCpp(c_list[i]));
  }
}

// Populates per-device C++ argument buffer lists in place inside an
// InlinedVector so multi-device launches up to 8 devices avoid an outer
// std::vector heap allocation.
static void Populate2DCppBuffers(
    PJRT_Buffer* const* const* c_lists, size_t outer_size, size_t inner_size,
    absl::InlinedVector<std::vector<xla::PjRtBuffer*>, 8>& cpp_lists) {
  cpp_lists.reserve(outer_size);
  for (size_t i = 0; i < outer_size; ++i) {
    // Since this function gets called very frequently, we initialize the inner
    // vector with the correct size to avoid resizing and maximize performance.
    auto& inner_list = cpp_lists.emplace_back(inner_size);
    if (inner_size == 0 || c_lists == nullptr) {
      continue;
    }
    PJRT_Buffer* const* c_list = c_lists[i];
    for (size_t j = 0; j < inner_size; ++j) {
      inner_list[j] = c_list[j]->buffer.get();
    }
  }
}

// Unpacks single-device C buffer pointers directly into a flat 16-element
// InlinedVector for the execute_device path.
static void Populate1DCppBuffers(
    PJRT_Buffer* const* const* c_lists, size_t num_args,
    absl::InlinedVector<xla::PjRtBuffer*, 16>& cpp_list) {
  if (num_args == 0 || c_lists == nullptr) {
    return;
  }
  cpp_list.resize(num_args);
  PJRT_Buffer* const* c_list = c_lists[0];
  for (size_t i = 0; i < num_args; ++i) {
    cpp_list[i] = c_list[i]->buffer.get();
  }
}

PJRT_Error* PJRT_LoadedExecutable_Execute(
    PJRT_LoadedExecutable_Execute_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_LoadedExecutable_Execute_Args",
      PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE, args->struct_size));
  // TODO(b/485591964): Make this check stricter after 12week compatibility
  // window.
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_ExecuteOptions",
      PJRT_STRUCT_SIZE(PJRT_ExecuteOptions, incarnation_ids),
      args->options->struct_size));

  int64_t traceme_context_id = pjrt::GetTracemeContextId(args);
  tsl::profiler::TraceMeConsumer consumer(
      "PJRT_LoadedExecutable_Execute",
      tsl::profiler::ContextType::kPjrtLibraryCall, traceme_context_id);

  xla::ExecuteOptions options;
  options.launch_id = args->options->launch_id;
  if (args->options->call_location) {
    options.call_location = std::string(args->options->call_location);
  }
  std::shared_ptr<xla::ExecuteContext> execute_context;
  if (args->options->context) {
    execute_context = args->options->context->execute_context;
  }
  options.context = execute_context.get();

  // Custom options are owned by the caller only for the duration of the C API
  // call, so we copy them.
  if (args->options->struct_size >=
          PJRT_STRUCT_SIZE(PJRT_ExecuteOptions, num_custom_options) &&
      args->options->num_custom_options > 0) {
    options.custom_options = std::make_shared<const xla::CustomOptions>(
        ConvertFromPjRtNamedValueList(args->options->custom_options,
                                      args->options->num_custom_options));
  }

  options.multi_slice_config = nullptr;
  // TODO(b/485591964): Remove this check after 12week compatibility window.
  if (args->options->struct_size >=
          PJRT_STRUCT_SIZE(PJRT_ExecuteOptions, multi_slice_config) &&
      args->options->multi_slice_config != nullptr) {
    options.multi_slice_config =
        xla::MultiSliceConfigInterface::FromC(args->options->multi_slice_config)
            ->down_cast<xla::MultiSliceConfig>();
    if (options.multi_slice_config == nullptr) {
      return StatusToPjRtError(absl::UnimplementedError(
          "Foreign PJRT_MultiSlice_Config is not yet supported."));
    }
  }
  options.use_major_to_minor_data_layout_for_callbacks = true;
  if (args->options->struct_size >=
      PJRT_STRUCT_SIZE(PJRT_ExecuteOptions,
                       use_major_to_minor_data_layout_for_callbacks)) {
    options.use_major_to_minor_data_layout_for_callbacks =
        args->options->use_major_to_minor_data_layout_for_callbacks;
  }
  if (args->options->num_non_donatable_input_indices > 0) {
    options.non_donatable_input_indices.reserve(
        args->options->num_non_donatable_input_indices);
    for (int i = 0; i < args->options->num_non_donatable_input_indices; ++i) {
      options.non_donatable_input_indices.insert(
          args->options->non_donatable_input_indices[i]);
    }
  }

  for (size_t i = 0; i < args->options->num_tasks; ++i) {
    int task_id = args->options->task_ids[i];
    int64_t incarnation_id = args->options->incarnation_ids[i];
    options.incarnations.insert({task_id, xla::IncarnationId(incarnation_id)});
  }

  // Set send/recv/hlo_output callbacks in ExecuteOptions. The shared_ptrs are
  // only allocated when the corresponding callbacks are present, avoiding three
  // heap allocations per execute call in the common case without callbacks.
  std::shared_ptr<std::vector<std::vector<xla::SendCallback>>>
      cpp_send_callbacks = nullptr;
  if (args->options->num_send_ops > 0) {
    cpp_send_callbacks =
        std::make_shared<std::vector<std::vector<xla::SendCallback>>>();
    CSendCallbackListsToCpp(args->options->send_callbacks, args->num_devices,
                            args->options->num_send_ops, *cpp_send_callbacks);
    options.send_callbacks = *cpp_send_callbacks;
    CHECK_EQ(options.send_callbacks.size(), args->num_devices);
  }

  std::shared_ptr<std::vector<std::vector<xla::RecvCallback>>>
      cpp_recv_callbacks = nullptr;
  if (args->options->num_recv_ops > 0) {
    cpp_recv_callbacks =
        std::make_shared<std::vector<std::vector<xla::RecvCallback>>>();
    CRecvCallbackListsToCpp(args->options->recv_callbacks, args->num_devices,
                            args->options->num_recv_ops, *cpp_recv_callbacks);
    options.recv_callbacks = *cpp_recv_callbacks;
    CHECK_EQ(options.recv_callbacks.size(), args->num_devices);
  }

  std::shared_ptr<std::vector<xla::HloOutputCallback>>
      cpp_hlo_output_callbacks = nullptr;
  if (args->options->struct_size >=
      PJRT_STRUCT_SIZE(PJRT_ExecuteOptions, num_hlo_output_callbacks)) {
    if (args->options->num_hlo_output_callbacks > 0) {
      cpp_hlo_output_callbacks =
          std::make_shared<std::vector<xla::HloOutputCallback>>();
      CHloOutputCallbacksToCpp(args->options->hlo_output_callbacks,
                               args->options->num_hlo_output_callbacks,
                               *cpp_hlo_output_callbacks);
      options.hlo_output_callbacks = *cpp_hlo_output_callbacks;
    }
  }

  if (args->execute_device == nullptr) {
    absl::InlinedVector<std::vector<xla::PjRtBuffer*>, 8> cpp_argument_lists;
    Populate2DCppBuffers(args->argument_lists, args->num_devices,
                         args->num_args, cpp_argument_lists);
    std::vector<std::vector<std::unique_ptr<xla::PjRtBuffer>>> cpp_buffer_lists;
    if (args->device_complete_events != nullptr ||
        cpp_send_callbacks != nullptr || cpp_recv_callbacks != nullptr ||
        cpp_hlo_output_callbacks != nullptr || execute_context != nullptr) {
      std::optional<std::vector<xla::Future<>>> returned_futures;
      returned_futures.emplace();
      PJRT_ASSIGN_OR_RETURN(cpp_buffer_lists,
                            args->executable->get()->Execute(
                                cpp_argument_lists, options, returned_futures));
      CHECK_EQ(returned_futures->size(), args->num_devices);

      // We assume that these OnReady callbacks will fire even if
      // returned_futures is destroyed first. This is true for the
      // AsyncValue-based implementation of Future.
      if (cpp_send_callbacks != nullptr || cpp_recv_callbacks != nullptr ||
          cpp_hlo_output_callbacks != nullptr || options.context != nullptr) {
        for (int i = 0; i < returned_futures->size(); ++i) {
          (*returned_futures)[i].OnReady(
              [cpp_send_callbacks, cpp_recv_callbacks, cpp_hlo_output_callbacks,
               execute_context](absl::Status status) {
                // Keeps C++ callbacks alive until execution completes on all
                // devices.
              });
        }
      }

      if (args->device_complete_events != nullptr) {
        for (int i = 0; i < returned_futures->size(); ++i) {
          args->device_complete_events[i] =
              new PJRT_Event{std::move((*returned_futures)[i])};
        }
      }
    } else {
      PJRT_ASSIGN_OR_RETURN(cpp_buffer_lists, args->executable->get()->Execute(
                                                  cpp_argument_lists, options));
    }

    for (int i = 0; i < cpp_buffer_lists.size(); ++i) {
      for (int j = 0; j < cpp_buffer_lists[i].size(); ++j) {
        args->output_lists[i][j] = new PJRT_Buffer{
            std::move(cpp_buffer_lists[i][j]), args->executable->client};
      }
    }
  } else {
    if (args->num_devices != 1) {
      return StatusToPjRtError(xla::InvalidArgument(
          "num_devices and corresponding output list sizes must be 1 when "
          "calling PJRT_LoadedExecutable_Execute with non-null "
          "execute_device. "
          "Got "
          "num_devices=%i",
          args->num_devices));
    }
    if (cpp_send_callbacks != nullptr || cpp_recv_callbacks != nullptr) {
      return StatusToPjRtError(xla::Unimplemented(
          "PJRT_Executable_Execute doesn't support using send/recv callbacks "
          "with `execute_device`."));
    }

    absl::InlinedVector<xla::PjRtBuffer*, 16> cpp_argument_list;
    Populate1DCppBuffers(args->argument_lists, args->num_args,
                         cpp_argument_list);

    std::vector<std::unique_ptr<xla::PjRtBuffer>> cpp_buffer_list;
    std::optional<xla::Future<>> returned_future;
    bool fill_future = args->device_complete_events != nullptr ||
                       cpp_hlo_output_callbacks != nullptr ||
                       execute_context != nullptr;
    PJRT_ASSIGN_OR_RETURN(bool is_portable, args->executable->IsPortable());
    if (is_portable) {
      PJRT_ASSIGN_OR_RETURN(cpp_buffer_list,
                            args->executable->get()->ExecutePortable(
                                cpp_argument_list, args->execute_device->device,
                                options, returned_future, fill_future));
    } else {
      PJRT_ASSIGN_OR_RETURN(cpp_buffer_list,
                            args->executable->get()->ExecuteSharded(
                                cpp_argument_list, args->execute_device->device,
                                options, returned_future, fill_future));
    }
    for (int i = 0; i < cpp_buffer_list.size(); ++i) {
      args->output_lists[0][i] = new PJRT_Buffer{std::move(cpp_buffer_list[i]),
                                                 args->executable->client};
    }
    if (cpp_hlo_output_callbacks != nullptr || execute_context != nullptr) {
      returned_future->OnReady(
          [cpp_hlo_output_callbacks, execute_context](absl::Status status) {
            // Keep C++ callbacks and execute context alive until execution
            // completes on the device.
          });
    }
    if (args->device_complete_events != nullptr) {
      args->device_complete_events[0] =
          new PJRT_Event{std::move((*returned_future))};
    }
  }

  return nullptr;
}

PJRT_Error* PJRT_Executable_Serialize(PJRT_Executable_Serialize_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Executable_Serialize_Args",
      PJRT_Executable_Serialize_Args_STRUCT_SIZE, args->struct_size));
  std::string serialization;
  PJRT_ASSIGN_OR_RETURN(serialization,
                        xla::PjRtExecutableInterface::FromC(args->executable)
                            ->SerializeExecutable());

  PJRT_SerializedExecutable* serialized_exec = new PJRT_SerializedExecutable;
  if (serialized_exec == nullptr) {
    return StatusToPjRtError(xla::ResourceExhausted(
        "Out of memory for `PJRT_Executable_Serialize()`"));
  }
  serialized_exec->serialized = std::move(serialization);
  args->serialized_executable = serialized_exec;
  args->serialized_bytes = serialized_exec->serialized.data();
  args->serialized_bytes_size = serialized_exec->serialized.size();
  args->serialized_executable_deleter =
      +[](PJRT_SerializedExecutable* serialized_executable) {
        delete serialized_executable;
      };
  return nullptr;
}

PJRT_Error* PJRT_Executable_GetCompileOptions(
    PJRT_Executable_GetCompileOptions_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Executable_GetCompileOptions_Args",
      PJRT_Executable_GetCompileOptions_Args_STRUCT_SIZE, args->struct_size));
  PJRT_ASSIGN_OR_RETURN(xla::CompileOptions options,
                        xla::PjRtExecutableInterface::FromC(args->executable)
                            ->GetCompileOptions());
  PJRT_ASSIGN_OR_RETURN(xla::CompileOptionsProto options_proto,
                        options.ToProto());
  std::string serialized = options_proto.SerializeAsString();

  PJRT_SerializedCompileOptions* serialized_options =
      new PJRT_SerializedCompileOptions;
  serialized_options->serialized = std::move(serialized);
  args->serialized_compile_options = serialized_options;
  args->serialized_bytes = serialized_options->serialized.data();
  args->serialized_bytes_size = serialized_options->serialized.size();
  args->serialized_compile_options_deleter =
      +[](PJRT_SerializedCompileOptions* options) { delete options; };
  return nullptr;
}

PJRT_Error* PJRT_Executable_GetCompiledMemoryStats(
    PJRT_Executable_GetCompiledMemoryStats_Args* args) {
  // TODO(b/475848769): Make this check stricter after 12week compatibility
  // window is over.
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Executable_GetCompiledMemoryStats_Args",
      PJRT_STRUCT_SIZE(PJRT_Executable_GetCompiledMemoryStats_Args,
                       peak_memory_in_bytes),
      args->struct_size));
  PJRT_ASSIGN_OR_RETURN(auto memory_stats,
                        xla::PjRtExecutableInterface::FromC(args->executable)
                            ->GetCompiledMemoryStats());
  args->generated_code_size_in_bytes =
      memory_stats.generated_code_size_in_bytes;
  args->argument_size_in_bytes = memory_stats.argument_size_in_bytes;
  args->output_size_in_bytes = memory_stats.output_size_in_bytes;
  args->alias_size_in_bytes = memory_stats.alias_size_in_bytes;
  args->temp_size_in_bytes = memory_stats.temp_size_in_bytes;
  args->host_generated_code_size_in_bytes =
      memory_stats.host_generated_code_size_in_bytes;
  args->host_argument_size_in_bytes = memory_stats.host_argument_size_in_bytes;
  args->host_output_size_in_bytes = memory_stats.host_output_size_in_bytes;
  args->host_alias_size_in_bytes = memory_stats.host_alias_size_in_bytes;
  args->host_temp_size_in_bytes = memory_stats.host_temp_size_in_bytes;
  args->peak_memory_in_bytes = memory_stats.peak_memory_in_bytes;
  // TODO(b/475848769): Remove after 12week compatibility window is over.
  // Only fill the new field if the caller's struct is large enough.
  if (args->struct_size >=
      PJRT_STRUCT_SIZE(PJRT_Executable_GetCompiledMemoryStats_Args,
                       total_size_in_bytes)) {
    args->total_size_in_bytes = memory_stats.total_size_in_bytes;
  }

  if (args->struct_size >=
      PJRT_STRUCT_SIZE(PJRT_Executable_GetCompiledMemoryStats_Args,
                       peak_unpadded_heap_bytes)) {
    args->total_allocation_bytes = memory_stats.total_allocation_bytes;
    args->indefinite_allocations = memory_stats.indefinite_allocations;
    args->peak_unpadded_heap_bytes = memory_stats.peak_unpadded_heap_bytes;
  }
  return nullptr;
}

ABSL_ATTRIBUTE_NOINLINE
absl::StatusOr<std::unique_ptr<std::optional<xla::CompileOptions>>>
ParseOptionalCompileOptions(absl::string_view options_str) {
  if (options_str.empty() || !options_str.data()) {
    return std::make_unique<std::optional<xla::CompileOptions>>(std::nullopt);
  }
  ABSL_ASSIGN_OR_RETURN(auto options, ParseCompileOptions(options_str));
  return std::make_unique<std::optional<xla::CompileOptions>>(
      std::move(options));
}

PJRT_Error* PJRT_Executable_DeserializeAndLoad(
    PJRT_Executable_DeserializeAndLoad_Args* args) {
  // TODO: b/516902012 - Make this check stricter after 12week compatibility
  // window.
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Executable_DeserializeAndLoad_Args",
      PJRT_STRUCT_SIZE(PJRT_Executable_DeserializeAndLoad_Args,
                       overridden_serialized_compile_options_size),
      args->struct_size));
  absl::string_view serialized(args->serialized_executable,
                               args->serialized_executable_size);

  PJRT_ASSIGN_OR_RETURN(
      std::unique_ptr<std::optional<xla::CompileOptions>> overridden_options,
      ParseOptionalCompileOptions(
          absl::string_view(args->overridden_serialized_compile_options,
                            args->overridden_serialized_compile_options_size)));

  xla::LoadOptions load_options;
  if (args->struct_size >=
      PJRT_STRUCT_SIZE(PJRT_Executable_DeserializeAndLoad_Args, load_options)) {
    if (args->load_options != nullptr) {
      PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
          "PJRT_LoadOptions", PJRT_LoadOptions_STRUCT_SIZE,
          args->load_options->struct_size));

      if (args->load_options->computation_origin != nullptr) {
        load_options.computation_origin = xla::PjRtDeviceDimensions(
            absl::MakeSpan(args->load_options->computation_origin,
                           args->load_options->computation_origin_size));
      }

      if (args->load_options->multi_slice_config != nullptr) {
        load_options.multi_slice_config =
            xla::MultiSliceConfigInterface::FromC(
                args->load_options->multi_slice_config)
                ->down_cast<xla::MultiSliceConfig>();
        if (load_options.multi_slice_config == nullptr) {
          return StatusToPjRtError(absl::UnimplementedError(
              "Foreign PJRT_MultiSlice_Config is not yet supported."));
        }
      }
    }
  }

  PJRT_ASSIGN_OR_RETURN(
      std::unique_ptr<xla::PjRtLoadedExecutable> executable,
      args->client->client->LoadSerializedExecutable(
          serialized, std::move(*overridden_options), load_options));

  args->loaded_executable =
      new PJRT_LoadedExecutable(std::move(executable), args->client);
  return nullptr;
}

PJRT_Error* PJRT_LoadedExecutable_GetExecutable(
    PJRT_LoadedExecutable_GetExecutable_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_LoadedExecutable_GetExecutable_Args",
      PJRT_LoadedExecutable_GetExecutable_Args_STRUCT_SIZE, args->struct_size));
  auto* exec = args->loaded_executable->executable->GetExecutable();
  if (exec == nullptr) {
    return StatusToPjRtError(
        absl::FailedPreconditionError("Executable is not available."));
  }
  exec->AddRef();
  args->executable = exec->ToCApiPtr();
  return nullptr;
}

// ---------------------------------- Buffers ----------------------------------

PJRT_Error* PJRT_Buffer_Destroy(PJRT_Buffer_Destroy_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Buffer_Destroy_Args", PJRT_Buffer_Destroy_Args_STRUCT_SIZE,
      args->struct_size));
  delete args->buffer;
  return nullptr;
}

PJRT_Error* PJRT_Buffer_ElementType(PJRT_Buffer_ElementType_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Buffer_ElementType_Args", PJRT_Buffer_ElementType_Args_STRUCT_SIZE,
      args->struct_size));
  args->type = ConvertToPjRtBufferType(args->buffer->buffer->element_type());
  return nullptr;
}

PJRT_Error* PJRT_Buffer_Dimensions(PJRT_Buffer_Dimensions_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Buffer_Dimensions_Args", PJRT_Buffer_Dimensions_Args_STRUCT_SIZE,
      args->struct_size));
  args->dims = args->buffer->buffer->dimensions().data();
  args->num_dims = args->buffer->buffer->dimensions().size();
  return nullptr;
}

PJRT_Error* PJRT_Buffer_UnpaddedDimensions(
    PJRT_Buffer_UnpaddedDimensions_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Buffer_UnpaddedDimensions_Args",
      PJRT_Buffer_UnpaddedDimensions_Args_STRUCT_SIZE, args->struct_size));

  std::optional<std::vector<int64_t>>& unpadded_dims =
      args->buffer->unpadded_dims;
  {
    absl::MutexLock lock(args->buffer->mu);
    if (!unpadded_dims.has_value()) {
      PJRT_ASSIGN_OR_RETURN(std::vector<int64_t> dims,
                            args->buffer->buffer->logical_dimensions());
      unpadded_dims.emplace(std::move(dims));
    }
  }
  args->unpadded_dims = unpadded_dims->data();
  args->num_dims = unpadded_dims->size();
  return nullptr;
}

PJRT_Error* PJRT_Buffer_DynamicDimensionIndices(
    PJRT_Buffer_DynamicDimensionIndices_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Buffer_DynamicDimensionIndices_Args",
      PJRT_Buffer_DynamicDimensionIndices_Args_STRUCT_SIZE, args->struct_size));
  absl::Span<const bool> is_dyn_dim =
      args->buffer->buffer->is_dynamic_dimension();
  std::optional<std::vector<size_t>>& dyn_dim_indices =
      args->buffer->dynamic_dim_indices;
  {
    absl::MutexLock lock(args->buffer->mu);
    if (!dyn_dim_indices.has_value()) {
      std::vector<size_t>& dyn_dim_indices_value = dyn_dim_indices.emplace();
      for (int i = 0; i < is_dyn_dim.size(); ++i) {
        if (is_dyn_dim[i]) {
          dyn_dim_indices_value.push_back(i);
        }
      }
    }
  }
  args->dynamic_dim_indices = dyn_dim_indices->data();
  args->num_dynamic_dims = dyn_dim_indices->size();
  return nullptr;
}

PJRT_Error* PJRT_Buffer_GetMemoryLayout(
    PJRT_Buffer_GetMemoryLayout_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Buffer_GetMemoryLayout_Args",
      PJRT_Buffer_GetMemoryLayout_Args_STRUCT_SIZE, args->struct_size));

  std::optional<BufferMemoryLayoutData>& layout_data =
      args->buffer->layout_data;
  {
    absl::MutexLock lock(args->buffer->mu);
    if (!layout_data.has_value()) {
      // TODO(skyewm): change PJRT C API to also use opaque layout type
      std::shared_ptr<const xla::PjRtLayout> pjrt_layout =
          args->buffer->buffer->layout();
      const xla::Layout& xla_layout = pjrt_layout->xla_layout();

      PJRT_ASSIGN_OR_RETURN(BufferMemoryLayoutData data,
                            ConvertToBufferMemoryLayoutData(xla_layout));
      layout_data.emplace(std::move(data));
    }
  }
  args->layout = layout_data->c_layout;
  return nullptr;
}

PJRT_Error* PJRT_Buffer_OnDeviceSizeInBytes(
    PJRT_Buffer_OnDeviceSizeInBytes_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Buffer_OnDeviceSizeInBytes_Args",
      PJRT_Buffer_OnDeviceSizeInBytes_Args_STRUCT_SIZE, args->struct_size));
  PJRT_ASSIGN_OR_RETURN(args->on_device_size_in_bytes,
                        args->buffer->buffer->GetOnDeviceSizeInBytes());
  return nullptr;
}

PJRT_Error* PJRT_Buffer_Device(PJRT_Buffer_Device_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Buffer_Device_Args", PJRT_Buffer_Device_Args_STRUCT_SIZE,
      args->struct_size));
  args->device = FindDeviceWrapper(args->buffer->buffer->device(),
                                   args->buffer->client->addressable_devices);
  CHECK(args->device != nullptr)
      << "No PJRT_Device* found in the client's `addressable_devices` that "
         "wraps this "
      << args->buffer->buffer->device()->DebugString();
  return nullptr;
}

PJRT_Error* PJRT_Buffer_Memory(PJRT_Buffer_Memory_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Buffer_Memory_Args", PJRT_Buffer_Memory_Args_STRUCT_SIZE,
      args->struct_size));
  args->memory = PJRT_Client_FindMemoryWrapper(
      args->buffer->buffer->memory_space(), args->buffer->client);
  if (args->memory == nullptr) {
    return StatusToPjRtError(xla::Unimplemented(
        "PJRT_Buffer_Memory not implemented for platform '%s'",
        args->buffer->client->client->platform_name()));
  }
  return nullptr;
}

PJRT_Error* PJRT_Buffer_Delete(PJRT_Buffer_Delete_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Buffer_Delete_Args", PJRT_Buffer_Delete_Args_STRUCT_SIZE,
      args->struct_size));
  args->buffer->buffer->Delete();
  return nullptr;
}

PJRT_Error* PJRT_Buffer_IsDeleted(PJRT_Buffer_IsDeleted_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Buffer_IsDeleted_Args", PJRT_Buffer_IsDeleted_Args_STRUCT_SIZE,
      args->struct_size));
  args->is_deleted = args->buffer->buffer->IsDeleted();
  return nullptr;
}

PJRT_Error* PJRT_Buffer_CopyRawToHost(PJRT_Buffer_CopyRawToHost_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Buffer_CopyRawToHost_Args",
      PJRT_Buffer_CopyRawToHost_Args_STRUCT_SIZE, args->struct_size));
  xla::Future<> wrapped_promise = args->buffer->buffer->CopyRawToHost(
      args->dst, args->offset, args->transfer_size);
  args->event = new PJRT_Event{std::move(wrapped_promise)};
  return nullptr;
}

PJRT_Error* PJRT_Buffer_CopyRawToHostFuture(
    PJRT_Buffer_CopyRawToHostFuture_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Buffer_CopyRawToHostFuture_Args",
      PJRT_Buffer_CopyRawToHostFuture_Args_STRUCT_SIZE, args->struct_size));

  auto [promise, future] = xla::MakePromise<void*>();
  xla::Future<> wrapped_promise = args->buffer->buffer->CopyRawToHostFuture(
      future, args->offset, args->transfer_size);
  args->event = new PJRT_Event{std::move(wrapped_promise)};

  typedef absl::AnyInvocable<void(
      PJRT_Buffer_CopyRawToHostFuture_Callback_Args*) &&>
      Callback;
  auto callback = new Callback(
      [promise = std::move(promise)](
          PJRT_Buffer_CopyRawToHostFuture_Callback_Args* args) mutable {
        absl::Status status = ActualStructSizeIsGreaterOrEqual(
            "PJRT_Buffer_CopyRawToHostFuture_Callback_Args",
            PJRT_Buffer_CopyRawToHostFuture_Callback_Args_STRUCT_SIZE,
            args->struct_size);
        if (!status.ok()) {
          promise.Set(status);
          return;
        }
        if (args->error_code != PJRT_Error_Code_OK) {
          absl::Status error = absl::Status(
              pjrt::PjrtErrorCodeToStatusCode(args->error_code),
              absl::string_view(args->error_message, args->error_message_size));
          promise.Set(std::move(error));
          return;
        }
        promise.Set(args->dst);
      });
  args->callback_data = callback;
  args->future_ready_callback =
      +[](PJRT_Buffer_CopyRawToHostFuture_Callback_Args* args) {
        auto* callback = reinterpret_cast<Callback*>(args->callback_data);
        std::move (*callback)(args);
        delete callback;
      };
  return nullptr;
}

PJRT_Error* PJRT_Buffer_CopyToDevice(PJRT_Buffer_CopyToDevice_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Buffer_CopyToDevice_Args",
      PJRT_Buffer_CopyToDevice_Args_STRUCT_SIZE, args->struct_size));
  PJRT_ASSIGN_OR_RETURN(xla::PjRtMemorySpace * memory_space,
                        args->dst_device->device->default_memory_space());
  PJRT_ASSIGN_OR_RETURN(std::unique_ptr<xla::PjRtBuffer> dst_buffer,
                        args->buffer->buffer->CopyToMemorySpace(memory_space));
  args->dst_buffer =
      new PJRT_Buffer{std::move(dst_buffer), args->dst_device->client};
  return nullptr;
}

PJRT_Error* PJRT_Buffer_CopyToMemory(PJRT_Buffer_CopyToMemory_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Buffer_CopyToMemory_Args",
      PJRT_Buffer_CopyToMemory_Args_STRUCT_SIZE, args->struct_size));
  auto* state = GetLocalState(args->dst_memory);
  PJRT_ASSIGN_OR_RETURN(std::unique_ptr<xla::PjRtBuffer> dst_buffer,
                        args->buffer->buffer->CopyToMemorySpace(
                            xla::PjRtMemorySpace::FromC(args->dst_memory)));
  args->dst_buffer = new PJRT_Buffer{std::move(dst_buffer), state->client};
  return nullptr;
}

PJRT_Error* PJRT_Buffer_ToHostBuffer(PJRT_Buffer_ToHostBuffer_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Buffer_ToHostBuffer_Args",
      PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE, args->struct_size));

  xla::Shape device_shape;
  if (args->src->buffer->on_device_shape().is_dynamic()) {
    PJRT_ASSIGN_OR_RETURN(device_shape,
                          args->src->buffer->logical_on_device_shape());
  } else {
    device_shape = args->src->buffer->on_device_shape();
  }
  xla::Shape host_shape = xla::ShapeUtil::DeviceShapeToHostShape(device_shape);
  if (args->host_layout != nullptr) {
    if (args->host_layout->type ==
        PJRT_Buffer_MemoryLayout_Type::PJRT_Buffer_MemoryLayout_Type_Strides) {
      PJRT_RETURN_IF_ERROR(absl::InvalidArgumentError(
          absl::StrCat("PJRT_Buffer_ToHostBuffer does not support host_layout "
                       "with strides for platform ",
                       args->src->buffer->client()->platform_name())));
    }
    if (args->host_layout->tiled.num_tiles > 0) {
      PJRT_RETURN_IF_ERROR(absl::InvalidArgumentError(
          absl::StrCat("PJRT_Buffer_ToHostBuffer does not support host_layout "
                       "with tiled dimension for platform ",
                       args->src->buffer->client()->platform_name())));
    }
    PJRT_ASSIGN_OR_RETURN(*host_shape.mutable_layout(),
                          ConvertToLayout(args->host_layout->tiled));
  }

  size_t host_buffer_size = xla::ShapeUtil::ByteSizeOfElements(host_shape);

  if (args->dst == nullptr) {
    args->dst_size = host_buffer_size;
    args->event = nullptr;
    return nullptr;
  }

  if (args->dst_size < host_buffer_size) {
    return StatusToPjRtError(
        xla::InvalidArgument("`dst_size` must be >= %zu, got %zu.",
                             host_buffer_size, args->dst_size));
  }

  auto literal = std::make_unique<xla::MutableBorrowingLiteral>(
      static_cast<char*>(args->dst), host_shape);
  xla::Future<> future = args->src->buffer->ToLiteral(literal.get());

  args->event = new PJRT_Event{std::move(future)};
  args->event->future.OnReady(
      [literal{std::move(literal)}](absl::Status status) {
        /* To keep literal alive */
      });

  return nullptr;
}

PJRT_Error* PJRT_Buffer_IsOnCpu(PJRT_Buffer_IsOnCpu_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Buffer_IsOnCpu_Args", PJRT_Buffer_IsOnCpu_Args_STRUCT_SIZE,
      args->struct_size));
  args->is_on_cpu = args->buffer->buffer->IsOnCpu();
  return nullptr;
}

PJRT_Error* PJRT_Buffer_ReadyEvent(PJRT_Buffer_ReadyEvent_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Buffer_ReadyEvent_Args", PJRT_Buffer_ReadyEvent_Args_STRUCT_SIZE,
      args->struct_size));
  xla::Future<> wrapped_promise = args->buffer->buffer->GetReadyFuture();
  args->event = new PJRT_Event{std::move(wrapped_promise)};
  return nullptr;
}

PJRT_Error* PJRT_Buffer_UnsafePointer(PJRT_Buffer_UnsafePointer_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Buffer_UnsafePointer_Args",
      PJRT_Buffer_UnsafePointer_Args_STRUCT_SIZE, args->struct_size));

  PJRT_ASSIGN_OR_RETURN(args->buffer_pointer,
                        args->buffer->client->client->UnsafeBufferPointer(
                            args->buffer->buffer.get()));
  return nullptr;
}

PJRT_Error* PJRT_Buffer_IncreaseExternalReferenceCount(
    PJRT_Buffer_IncreaseExternalReferenceCount_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Buffer_IncreaseExternalReferenceCount_Args",
      PJRT_Buffer_IncreaseExternalReferenceCount_Args_STRUCT_SIZE,
      args->struct_size));
  PJRT_ASSIGN_OR_RETURN(
      std::unique_ptr<xla::PjRtBuffer::ExternalReference> external_reference,
      args->buffer->buffer->AcquireExternalReference());
  absl::MutexLock lock(args->buffer->mu);
  args->buffer->external_references.push_back(std::move(external_reference));
  return nullptr;
}

PJRT_Error* PJRT_Buffer_DecreaseExternalReferenceCount(
    PJRT_Buffer_DecreaseExternalReferenceCount_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Buffer_DecreaseExternalReferenceCount_Args",
      PJRT_Buffer_DecreaseExternalReferenceCount_Args_STRUCT_SIZE,
      args->struct_size));

  // Destroy external_reference outside args->buffer->mu to avoid holding it
  // while acquiring the underlying buffer lock.
  std::unique_ptr<xla::PjRtBuffer::ExternalReference> external_reference;
  {
    absl::MutexLock lock(args->buffer->mu);
    if (args->buffer->external_references.empty()) {
      absl::Status status = xla::InvalidArgument(
          "Attempting to decrease reference on a buffer with zero reference "
          "count.");
      return StatusToPjRtError(std::move(status));
    }
    external_reference = std::move(args->buffer->external_references.back());
    args->buffer->external_references.pop_back();
  }
  return nullptr;
}

PJRT_Error* PJRT_Buffer_OpaqueDeviceMemoryDataPointer(
    PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args",
      PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args_STRUCT_SIZE,
      args->struct_size));
  PJRT_ASSIGN_OR_RETURN(
      std::unique_ptr<xla::PjRtBuffer::ExternalReference> external_reference,
      args->buffer->buffer->AcquireExternalReference());
  args->device_memory_ptr = external_reference->OpaqueDeviceMemoryDataPointer();
  return nullptr;
}

PJRT_Error* PJRT_Buffer_DonateWithControlDependency(
    PJRT_Buffer_DonateWithControlDependency_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Buffer_DonateWithControlDependency_Args",
      PJRT_Buffer_DonateWithControlDependency_Args_STRUCT_SIZE,
      args->struct_size));

  auto [promise, future] = xla::MakePromise();
  PJRT_ASSIGN_OR_RETURN(
      std::unique_ptr<xla::PjRtBuffer> out_buffer,
      args->buffer->buffer->DonateWithControlDependency(std::move(future)));

  struct CallbackData {
    xla::Promise<> promise;
  };
  args->out_buffer =
      new PJRT_Buffer{std::move(out_buffer), args->buffer->client};
  args->callback_data = new CallbackData{std::move(promise)};
  args->dependency_ready_callback =
      [](PJRT_Buffer_DonateWithControlDependency_Callback_Args* args) {
        auto* data = static_cast<CallbackData*>(args->callback_data);
        if (args->error_code == PJRT_Error_Code_OK) {
          data->promise.Set();
        } else {
          absl::Status status(
              pjrt::PjrtErrorCodeToStatusCode(args->error_code),
              absl::string_view(args->error_message, args->error_message_size));
          data->promise.Set(std::move(status));
        }
        delete data;
      };
  return nullptr;
}

// ---------------------------- CopyToDeviceStream -----------------------------

PJRT_Error* PJRT_CopyToDeviceStream_Destroy(
    PJRT_CopyToDeviceStream_Destroy_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_CopyToDeviceStream_Destroy",
      PJRT_CopyToDeviceStream_Destroy_Args_STRUCT_SIZE, args->struct_size));

  delete args->stream;
  return nullptr;
}

PJRT_Error* PJRT_CopyToDeviceStream_AddChunk(
    PJRT_CopyToDeviceStream_AddChunk_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_CopyToDeviceStream_AddChunk_Args",
      PJRT_CopyToDeviceStream_AddChunk_Args_STRUCT_SIZE, args->struct_size));

  xla::Future<> future =
      args->stream->stream->AddChunk(ConvertToCppChunk(*args->chunk));
  args->transfer_complete = new PJRT_Event{std::move(future)};
  return nullptr;
}

PJRT_Error* PJRT_CopyToDeviceStream_TotalBytes(
    PJRT_CopyToDeviceStream_TotalBytes_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_CopyToDeviceStream_TotalBytes_Args",
      PJRT_CopyToDeviceStream_TotalBytes_Args_STRUCT_SIZE, args->struct_size));

  args->total_bytes = args->stream->stream->total_bytes();
  return nullptr;
}

PJRT_Error* PJRT_CopyToDeviceStream_GranuleSize(
    PJRT_CopyToDeviceStream_GranuleSize_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_CopyToDeviceStream_GranuleSize_Args",
      PJRT_CopyToDeviceStream_GranuleSize_Args_STRUCT_SIZE, args->struct_size));

  args->granule_size_in_bytes = args->stream->stream->granule_size_in_bytes();
  return nullptr;
}

PJRT_Error* PJRT_CopyToDeviceStream_CurrentBytes(
    PJRT_CopyToDeviceStream_CurrentBytes_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_CopyToDeviceStream_CurrentBytes_Args",
      PJRT_CopyToDeviceStream_CurrentBytes_Args_STRUCT_SIZE,
      args->struct_size));

  args->current_bytes = args->stream->stream->current_bytes();
  return nullptr;
}

// -------------------------------- Events -------------------------------------

PJRT_Error* PJRT_Event_Destroy(PJRT_Event_Destroy_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Event_Destroy", PJRT_Event_Destroy_Args_STRUCT_SIZE,
      args->struct_size));

  delete args->event;
  return nullptr;
}

PJRT_Error* PJRT_Event_IsReady(PJRT_Event_IsReady_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Event_IsReady", PJRT_Event_IsReady_Args_STRUCT_SIZE,
      args->struct_size));

  args->is_ready = args->event->future.IsReady();
  return nullptr;
}

PJRT_Error* PJRT_Event_Await(PJRT_Event_Await_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Event_Await", PJRT_Event_Await_Args_STRUCT_SIZE,
      args->struct_size));

  PJRT_Event* event = args->event;
  PJRT_RETURN_IF_ERROR(event->future.Await());
  return nullptr;
}

PJRT_Error* PJRT_Event_Error(PJRT_Event_Error_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Event_Error", PJRT_Event_Error_Args_STRUCT_SIZE,
      args->struct_size));

  PJRT_Event* event = args->event;
  CHECK(event->future.IsReady());
  PJRT_RETURN_IF_ERROR(event->future.Await());
  return nullptr;
}

PJRT_Error* PJRT_Event_OnReady(PJRT_Event_OnReady_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Event_OnReady", PJRT_Event_OnReady_Args_STRUCT_SIZE,
      args->struct_size));

  struct OnReadyCallback {
    PJRT_Event_OnReadyCallback callback;
    void* user_arg;
    void operator()(absl::Status status) const {
      PJRT_Error* error = nullptr;
      if (!status.ok()) {
        error = StatusToPjRtError(status);
      }
      tsl::NoCfiCall(callback, error, user_arg);
    }
  };
  args->event->future.OnReady(OnReadyCallback{args->callback, args->user_arg});
  return nullptr;
}

PJRT_Error* PJRT_Event_Create(PJRT_Event_Create_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Event_Create", PJRT_Event_Create_Args_STRUCT_SIZE,
      args->struct_size));
  auto [promise, future] = xla::MakePromise();
  args->event = new PJRT_Event{std::move(future), std::move(promise)};
  return nullptr;
}

PJRT_Error* PJRT_Event_Set(PJRT_Event_Set_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Event_Set", PJRT_Event_Set_Args_STRUCT_SIZE, args->struct_size));
  absl::Status status(
      PjrtErrorCodeToStatusCode(args->error_code),
      absl::string_view(args->error_message, args->error_message_size));
  args->event->promise.Set(std::move(status));
  return nullptr;
}

// ------------------------------ Device Topology ------------------------------

PJRT_Error* PJRT_TopologyDescription_Destroy(
    PJRT_TopologyDescription_Destroy_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_TopologyDescription_Destroy_Args",
      PJRT_TopologyDescription_Destroy_Args_STRUCT_SIZE, args->struct_size));
  delete args->topology;
  return nullptr;
}

PJRT_Error* PJRT_TopologyDescription_PlatformName(
    PJRT_TopologyDescription_PlatformName_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_TopologyDescription_PlatformName_Args",
      PJRT_TopologyDescription_PlatformName_Args_STRUCT_SIZE,
      args->struct_size));
  absl::string_view platform_name = args->topology->topology->platform_name();
  args->platform_name = platform_name.data();
  args->platform_name_size = platform_name.size();
  return nullptr;
}

PJRT_Error* PJRT_TopologyDescription_PlatformVersion(
    PJRT_TopologyDescription_PlatformVersion_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_TopologyDescription_PlatformVersion_Args",
      PJRT_TopologyDescription_PlatformVersion_Args_STRUCT_SIZE,
      args->struct_size));
  absl::string_view platform_version =
      args->topology->topology->platform_version();
  args->platform_version = platform_version.data();
  args->platform_version_size = platform_version.size();
  return nullptr;
}

PJRT_Error* PJRT_TopologyDescription_GetDeviceDescriptions(
    PJRT_TopologyDescription_GetDeviceDescriptions_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_TopologyDescription_GetDeviceDescriptions_Args",
      PJRT_TopologyDescription_GetDeviceDescriptions_Args_STRUCT_SIZE,
      args->struct_size));
  args->descriptions = args->topology->description_pointers.data();
  args->num_descriptions = args->topology->description_pointers.size();
  return nullptr;
}

PJRT_Error* PJRT_TopologyDescription_Serialize(
    PJRT_TopologyDescription_Serialize_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_TopologyDescription_Serialize_Args",
      PJRT_TopologyDescription_Serialize_Args_STRUCT_SIZE, args->struct_size));
  PJRT_ASSIGN_OR_RETURN(xla::PjRtTopologyDescriptionProto proto,
                        args->topology->topology->ToProto());
  std::string out;
  if (!proto.SerializeToString(&out)) {
    return StatusToPjRtError(absl::InternalError(
        "Failed to serialize PjRtTopologyDescriptionProto."));
  }
  auto* storage = new PJRT_SerializedTopology{std::move(out)};
  args->serialized_topology = storage;
  args->serialized_topology_deleter =
      +[](PJRT_SerializedTopology* serialized_topology) {
        delete serialized_topology;
      };
  args->serialized_bytes = storage->serialized.data();
  args->serialized_bytes_size = storage->serialized.size();
  return nullptr;
}

PJRT_Error* PJRT_TopologyDescription_Fingerprint(
    PJRT_TopologyDescription_Fingerprint_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_TopologyDescription_Fingerprint_Args",
      PJRT_TopologyDescription_Fingerprint_Args_STRUCT_SIZE,
      args->struct_size));
  PJRT_ASSIGN_OR_RETURN(args->fingerprint,
                        args->topology->topology->Fingerprint());
  return nullptr;
}

PJRT_Error* PJRT_TopologyDescription_Attributes(
    PJRT_TopologyDescription_Attributes_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_TopologyDescription_Attributes_Args",
      PJRT_TopologyDescription_Attributes_Args_STRUCT_SIZE, args->struct_size));
  args->attributes = args->topology->attributes.data();
  args->num_attributes = args->topology->attributes.size();
  return nullptr;
}

PJRT_Error* PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace(
    PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace_Args",
      PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace_Args_STRUCT_SIZE,  // NOLINT (whitespace/line_length)
      args->struct_size));

  PJRT_ASSIGN_OR_RETURN(
      xla::Shape input_shape,
      pjrt::BuildXlaShapeFromC(args->element_type, args->dims, args->num_dims,
                               /*layout=*/nullptr));

  const xla::Layout* layout_ptr = nullptr;
  xla::Layout layout;
  if (args->layout != nullptr) {
    if (args->layout->type !=
        PJRT_Buffer_MemoryLayout_Type::PJRT_Buffer_MemoryLayout_Type_Tiled) {
      return StatusToPjRtError(absl::InvalidArgumentError(
          "Only tiled layout is supported for conversion to xla::Layout."));
    }
    PJRT_ASSIGN_OR_RETURN(layout, ConvertToLayout(args->layout->tiled));
    layout_ptr = &layout;
  }

  PJRT_ASSIGN_OR_RETURN(
      xla::Shape canonical_shape,
      args->topology->topology->MakeCanonicalShapeForMemorySpace(
          args->memory_space_kind_id, input_shape, layout_ptr));

  xla::ShapeProto proto = canonical_shape.ToProto();
  std::string out;
  if (!proto.SerializeToString(&out)) {
    return StatusToPjRtError(
        absl::InternalError("Failed to serialize ShapeProto."));
  }

  char* buffer = new char[out.size()];
  memcpy(buffer, out.data(), out.size());
  args->serialized_shape = buffer;
  args->serialized_shape_size = out.size();
  args->serialized_shape_deleter = +[](const char* ptr) { delete[] ptr; };

  return nullptr;
}

PJRT_Error* PJRT_TopologyDescription_GetMemorySpaceKindIds(
    PJRT_TopologyDescription_GetMemorySpaceKindIds_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_TopologyDescription_GetMemorySpaceKindIds_Args",
      PJRT_TopologyDescription_GetMemorySpaceKindIds_Args_STRUCT_SIZE,
      args->struct_size));

  absl::Span<const int> kind_ids =
      args->topology->topology->GetMemorySpaceKindIds();
  args->memory_space_kind_ids = kind_ids.data();
  args->num_memory_space_kind_ids = kind_ids.size();
  return nullptr;
}

PJRT_Error* PJRT_Compile(PJRT_Compile_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Compile_Args", PJRT_Compile_Args_STRUCT_SIZE, args->struct_size));
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Program", PJRT_Program_STRUCT_SIZE, args->program->struct_size));

  xla::PjRtClient* client = nullptr;
  if (args->client != nullptr) {
    client = args->client->client.get();
  }
  PJRT_ASSIGN_OR_RETURN(
      xla::CompileOptions options,
      ParseCompileOptions(absl::string_view(args->compile_options,
                                            args->compile_options_size)));

  PJRT_ASSIGN_OR_RETURN(auto module_or_hlo, ParsePjrtProgram(args->program));
  PJRT_ASSIGN_OR_RETURN(
      xla::PjRtExecutableRef executable,
      std::visit(absl::Overload{
                     [&](xla::MaybeOwningMlirModule module) {
                       return PjRtCompile(options, std::move(module),
                                          *args->topology->topology, client);
                     },
                     [&](xla::XlaComputation program) {
                       return PjRtCompile(options, program,
                                          *args->topology->topology, client);
                     },
                 },
                 std::move(module_or_hlo)));
  args->executable =
      executable != nullptr ? executable.release()->ToCApiPtr() : nullptr;
  return nullptr;
}

PJRT_Error* PJRT_TopologyDescription_Deserialize(
    PJRT_TopologyDescription_Deserialize_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_TopologyDescription_Attributes_Args",
      PJRT_TopologyDescription_Attributes_Args_STRUCT_SIZE, args->struct_size));

  xla::PjRtTopologyDescriptionProto proto;
  if (!proto.ParseFromString(absl::string_view(
          args->serialized_topology, args->serialized_topology_size))) {
    return StatusToPjRtError(xla::InvalidArgument(
        "Failed to parse PjRtTopologyDescriptionProto at the C API level, "
        "from binary string of size: %d",
        args->serialized_topology_size));
  }

  PJRT_ASSIGN_OR_RETURN(xla::PjRtCompiler * compiler,
                        xla::GetDefaultPjRtCompiler(proto.platform_name()));
  std::string serialized_topology_str(args->serialized_topology,
                                      args->serialized_topology_size);
  PJRT_ASSIGN_OR_RETURN(
      std::unique_ptr<xla::PjRtTopologyDescription> deserialized_topology,
      compiler->DeserializePjRtTopologyDescription(serialized_topology_str));

  args->topology =
      pjrt::CreateWrapperDeviceTopology(std::move(deserialized_topology));
  return nullptr;
}

PJRT_Error* PJRT_LoadedExecutable_GetDeviceAssignment(
    PJRT_LoadedExecutable_GetDeviceAssignment_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_LoadedExecutable_GetDeviceAssignment_Args",
      PJRT_LoadedExecutable_GetDeviceAssignment_Args_STRUCT_SIZE,
      args->struct_size));

  // A portable executable doesn't have a device assignment. Return an empty
  // assignment and no-op deleter in this case.
  PJRT_ASSIGN_OR_RETURN(bool is_portable, args->executable->IsPortable());
  if (is_portable) {
    args->serialized_bytes_size = 0;
    args->serialized_device_assignment = nullptr;
    args->serialized_device_assignment_deleter =
        +[](PJRT_DeviceAssignmentSerialized* serialized_device_assignment) {};
    return nullptr;
  }

  const xla::DeviceAssignment& device_assignment =
      args->executable->executable->device_assignment();

  xla::DeviceAssignmentProto proto;
  device_assignment.Serialize(&proto);

  std::string serialized_proto;
  if (!proto.SerializeToString(&serialized_proto)) {
    return StatusToPjRtError(xla::ResourceExhausted(
        "Device assignment serialization failed, likely due to exceeding "
        "the max supported protobuf size of 2 GiB."));
  }

  PJRT_DeviceAssignmentSerialized* serialized_da =
      new PJRT_DeviceAssignmentSerialized;
  if (serialized_da == nullptr) {
    return StatusToPjRtError(xla::ResourceExhausted(
        "Out of memory for `PJRT_LoadedExecutable_GetDeviceAssignment()`"));
  }
  serialized_da->serialized = std::move(serialized_proto);
  args->serialized_device_assignment = serialized_da;
  args->serialized_bytes = serialized_da->serialized.data();
  args->serialized_bytes_size = serialized_da->serialized.size();
  args->serialized_device_assignment_deleter =
      +[](PJRT_DeviceAssignmentSerialized* serialized_device_assignment) {
        delete serialized_device_assignment;
      };
  return nullptr;
}

// ---------------------------------- Layouts ----------------------------------

PJRT_Error* PJRT_Layouts_MemoryLayout_Destroy(
    PJRT_Layouts_MemoryLayout_Destroy_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Layouts_MemoryLayout_Destroy_Args",
      PJRT_Layouts_MemoryLayout_Destroy_Args_STRUCT_SIZE, args->struct_size));
  delete args->layout;
  return nullptr;
}

PJRT_Error* PJRT_Layouts_MemoryLayout_Serialize(
    PJRT_Layouts_MemoryLayout_Serialize_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Layouts_MemoryLayout_Serialize_Args",
      PJRT_Layouts_MemoryLayout_Serialize_Args_STRUCT_SIZE, args->struct_size));

  PJRT_Layouts_SerializedLayout* s_layout = new PJRT_Layouts_SerializedLayout{
      /* .serialized = */ args->layout->layout->Serialize()};
  args->serialized_layout = s_layout;
  args->serialized_bytes = s_layout->serialized.data();
  args->serialized_bytes_size = s_layout->serialized.size();
  args->serialized_layout_deleter =
      +[](PJRT_Layouts_SerializedLayout* s_lay) { delete s_lay; };
  return nullptr;
}

PJRT_Error* PJRT_Layouts_PJRT_Client_GetDefaultLayout(
    PJRT_Layouts_PJRT_Client_GetDefaultLayout_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Layouts_PJRT_Client_GetDefaultLayout_Args",
      PJRT_Layouts_PJRT_Client_GetDefaultLayout_Args_STRUCT_SIZE,
      args->struct_size));

  PJRT_ASSIGN_OR_RETURN(xla::Layout xla_layout,
                        args->client->client->GetDefaultLayout(
                            pjrt::ConvertFromPjRtBufferType(args->type),
                            {args->dims, args->num_dims}));
  auto pjrt_xla_layout = std::make_shared<xla::PjRtLayout>(xla_layout);
  args->layout = new PJRT_Layouts_MemoryLayout{std::move(pjrt_xla_layout)};
  return nullptr;
}

PJRT_Error* PJRT_Layouts_PJRT_Buffer_MemoryLayout(
    PJRT_Layouts_PJRT_Buffer_MemoryLayout_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Layouts_PJRT_Buffer_MemoryLayout_Args",
      PJRT_Layouts_PJRT_Buffer_MemoryLayout_Args_STRUCT_SIZE,
      args->struct_size));

  args->layout = new PJRT_Layouts_MemoryLayout{args->buffer->buffer->layout()};
  return nullptr;
}

PJRT_Error* PJRT_Layouts_PJRT_Topology_GetDefaultLayout(
    PJRT_Layouts_PJRT_Topology_GetDefaultLayout_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Layouts_PJRT_Topology_GetDefaultLayout_Args",
      PJRT_Layouts_PJRT_Topology_GetDefaultLayout_Args_STRUCT_SIZE,
      args->struct_size));

  PJRT_ASSIGN_OR_RETURN(xla::Layout xla_layout,
                        args->topology_description->topology->GetDefaultLayout(
                            ConvertFromPjRtBufferType(args->type),
                            absl::MakeSpan(args->dims, args->num_dims)));

  auto pjrt_xla_layout = std::make_shared<xla::PjRtLayout>(xla_layout);
  args->layout = new PJRT_Layouts_MemoryLayout{std::move(pjrt_xla_layout)};
  return nullptr;
}

PJRT_Error* PJRT_Layouts_PJRT_Executable_GetParameterLayouts(
    PJRT_Layouts_PJRT_Executable_GetParameterLayouts_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Layouts_PJRT_Executable_GetParameterLayouts_Args",
      PJRT_Layouts_PJRT_Executable_GetParameterLayouts_Args_STRUCT_SIZE,
      args->struct_size));
  PJRT_RETURN_IF_ERROR(
      EnsureExecutableParameterLayoutsPopulated(args->executable));
  PJRT_Executable_LocalState* state = GetExecutableLocalState(args->executable);
  args->num_parameters = state->parameter_layouts_pointers.size();
  args->layouts = state->parameter_layouts_pointers.data();
  return nullptr;
}

PJRT_Error* PJRT_Layouts_PJRT_Executable_GetOutputLayouts(
    PJRT_Layouts_PJRT_Executable_GetOutputLayouts_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Layouts_PJRT_Executable_GetOutputLayouts_Args",
      PJRT_Layouts_PJRT_Executable_GetOutputLayouts_Args_STRUCT_SIZE,
      args->struct_size));
  PJRT_RETURN_IF_ERROR(
      EnsureExecutableOutputLayoutsPopulated(args->executable));
  PJRT_Executable_LocalState* state = GetExecutableLocalState(args->executable);
  args->num_outputs = state->out_layouts_pointers.size();
  args->layouts = state->out_layouts_pointers.data();
  return nullptr;
}

static std::vector<PJRT_NamedValue> PopulatePjrtAttributes(
    const absl::flat_hash_map<std::string, xla::PjRtDeviceAttribute>&
        attributes) {
  std::vector<PJRT_NamedValue> c_attributes;
  c_attributes.resize(attributes.size());
  int ind = 0;
  // Doing shallow copy of attribute names and values when it's string or an
  // array.
  for (auto const& [name, value] : attributes) {
    PJRT_NamedValue& cur_attribute = c_attributes[ind];
    cur_attribute.struct_size = PJRT_NamedValue_STRUCT_SIZE;
    cur_attribute.extension_start = nullptr;
    cur_attribute.name = name.c_str();
    cur_attribute.name_size = name.size();
    if (const std::string* string_val = std::get_if<std::string>(&value)) {
      cur_attribute.type = PJRT_NamedValue_Type::PJRT_NamedValue_kString;
      cur_attribute.string_value = string_val->c_str();
      cur_attribute.value_size = string_val->size();
    } else if (const std::vector<int64_t>* vector_val =
                   std::get_if<std::vector<int64_t>>(&value)) {
      cur_attribute.type = PJRT_NamedValue_Type::PJRT_NamedValue_kInt64List;
      cur_attribute.int64_array_value = vector_val->data();
      cur_attribute.value_size = vector_val->size();
    } else if (const int64_t* int_value = std::get_if<int64_t>(&value)) {
      cur_attribute.type = PJRT_NamedValue_Type::PJRT_NamedValue_kInt64;
      cur_attribute.int64_value = *int_value;
      cur_attribute.value_size = 1;
    } else if (const bool* bool_value = std::get_if<bool>(&value)) {
      cur_attribute.type = PJRT_NamedValue_Type::PJRT_NamedValue_kBool;
      cur_attribute.bool_value = *bool_value;
      cur_attribute.value_size = 1;
    } else {
      // Do not allow other types (such as
      // PJRT_NamedValue::PJRT_NamedValue_kFloat) since device attributes
      // currently should not return other types.
      CHECK(false) << "Unexpected attribute type " << value.index() << " for "
                   << name;
    }
    ++ind;
  }
  return c_attributes;
}

static void PopulatePjrtClientDevices(PJRT_Client* c_client) {
  absl::Span<xla::PjRtDevice* const> cpp_devices = c_client->client->devices();
  const size_t num_devices = cpp_devices.size();
  c_client->owned_devices.reserve(num_devices);
  c_client->devices.reserve(num_devices);
  c_client->addressable_devices.reserve(
      c_client->client->addressable_device_count());

  for (xla::PjRtDevice* device : cpp_devices) {
    c_client->owned_devices.push_back(
        PJRT_Device{device, {&device->description()}});
    PJRT_Device* c_device = &c_client->owned_devices.back();
    c_device->client = c_client;
    c_device->description.attributes =
        PopulatePjrtAttributes(device->description().Attributes());
    c_client->devices.push_back(c_device);
    if (device->IsAddressable()) {
      c_client->addressable_devices.push_back(c_device);
    }
    c_client->c_device_from_cpp_device[device] = c_device;
  }
  CHECK_EQ(c_client->addressable_devices.size(),
           c_client->client->addressable_device_count());
}

static void PopulatePjrtClientMemories(PJRT_Client* c_client) {
  absl::Span<xla::PjRtMemorySpace* const> memory_spaces =
      c_client->client->memory_spaces();
  c_client->addressable_memories.reserve(memory_spaces.size());
  for (xla::PjRtMemorySpace* memory_space : memory_spaces) {
    PJRT_Memory* c_memory = memory_space->ToCApiPtr();
    CHECK(c_memory != nullptr);

    auto* local_state = new PJRT_Memory_LocalState();
    local_state->client = c_client;

    c_memory->vtable->set_user_data(
        c_memory, &kLocalStateKey, local_state,
        [](void* data) { delete static_cast<PJRT_Memory_LocalState*>(data); });

    c_client->addressable_memories.push_back(c_memory);
  }
}

static void AttachDevicesAndMemories(PJRT_Client* c_client) {
  for (PJRT_Device* c_device : c_client->devices) {
    // TODO(yueshengys): Remove this when global memories are supported.
    if (!c_device->device->IsAddressable()) {
      continue;
    }
    absl::Span<xla::PjRtMemorySpace* const> cpp_memories =
        c_device->device->memory_spaces();
    c_device->addressable_memories.reserve(cpp_memories.size());
    for (xla::PjRtMemorySpace* memory_space : cpp_memories) {
      c_device->addressable_memories.push_back(memory_space->ToCApiPtr());
    }
  }

  // TODO(yueshengys): Expand this to all memories when supported, not just
  // addressable ones.
  for (PJRT_Memory* c_memory : c_client->addressable_memories) {
    auto* state = GetLocalState(c_memory);
    CHECK(state != nullptr);
    absl::Span<xla::PjRtDevice* const> cpp_devices =
        xla::PjRtMemorySpace::FromC(c_memory)->devices();
    state->devices.reserve(cpp_devices.size());
    for (xla::PjRtDevice* cpp_device : cpp_devices) {
      state->devices.push_back(GetCDevice(c_client, cpp_device));
    }
  }
}

static absl::StatusOr<std::unique_ptr<PJRT_TopologyDescription>>
GetStatusOrTopologyDescription(const xla::PjRtClient& cpp_client) {
  absl::StatusOr<const xla::PjRtTopologyDescription*> status_or_cpp_topo =
      cpp_client.GetTopologyDescription();
  if (!status_or_cpp_topo.ok()) {
    return status_or_cpp_topo.status();
  }
  return std::unique_ptr<PJRT_TopologyDescription>(
      CreateWrapperDeviceTopology(*status_or_cpp_topo));
}

PJRT_Client* CreateWrapperClient(const PJRT_Api* api,
                                 std::unique_ptr<xla::PjRtClient> cpp_client) {
  PJRT_Client* c_client = new PJRT_Client(api, std::move(cpp_client));
  PopulatePjrtClientDevices(c_client);
  PopulatePjrtClientMemories(c_client);
  AttachDevicesAndMemories(c_client);
  return c_client;
}

PJRT_ExecuteContext* CreateWrapperExecuteContext(
    std::unique_ptr<xla::ExecuteContext> cpp_execute_context) {
  PJRT_ExecuteContext* execute_context =
      new PJRT_ExecuteContext{std::move(cpp_execute_context)};
  return execute_context;
}

PJRT_TopologyDescription* CreateWrapperDeviceTopology(
    const xla::PjRtTopologyDescription* cpp_topology) {
  PJRT_TopologyDescription* c_topology =
      new PJRT_TopologyDescription{/*owned_topology=*/nullptr, cpp_topology};
  c_topology->cpp_descriptions = c_topology->topology->DeviceDescriptions();
  c_topology->descriptions.reserve(c_topology->cpp_descriptions.size());
  c_topology->description_pointers.reserve(c_topology->cpp_descriptions.size());
  for (auto& description : c_topology->cpp_descriptions) {
    c_topology->descriptions.emplace_back(
        PJRT_DeviceDescription{description.get()});
    c_topology->description_pointers.emplace_back(
        &c_topology->descriptions.back());
    c_topology->descriptions.back().attributes =
        PopulatePjrtAttributes(description->Attributes());
  }
  c_topology->attributes =
      PopulatePjrtAttributes(c_topology->topology->Attributes());
  return c_topology;
}

PJRT_TopologyDescription* CreateWrapperDeviceTopology(
    std::unique_ptr<xla::PjRtTopologyDescription> cpp_topology) {
  PJRT_TopologyDescription* topo_desc =
      CreateWrapperDeviceTopology(cpp_topology.get());
  topo_desc->owned_topology = std::move(cpp_topology);
  return topo_desc;
}

PJRT_Error* PJRT_Device_GetAttributes(PJRT_Device_GetAttributes_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Device_GetAttributes_Args",
      PJRT_Device_GetAttributes_Args_STRUCT_SIZE, args->struct_size));

  auto device_attributes = std::make_unique<PJRT_Device_Attributes>();
  device_attributes->attributes =
      PopulatePjrtAttributes(args->device->device->Attributes());

  args->num_attributes = device_attributes->attributes.size();
  args->attributes = device_attributes->attributes.data();
  args->attributes_deleter = [](PJRT_Device_Attributes* device_attributes) {
    delete device_attributes;
  };
  args->device_attributes = device_attributes.release();
  return nullptr;
}

}  // namespace pjrt

PJRT_Client::PJRT_Client(const PJRT_Api* api,
                         std::unique_ptr<xla::PjRtClient> cpp_client)
    : api(api),
      client(std::move(cpp_client)),
      topology(pjrt::GetStatusOrTopologyDescription(*client)) {}

PJRT_Executable_LocalState::PJRT_Executable_LocalState() = default;

PJRT_Executable_LocalState::~PJRT_Executable_LocalState() = default;

static void PopulatePjrtExecutableAddressableDeviceLogicalIds(
    PJRT_LoadedExecutable* executable) {
  CHECK(executable->client != nullptr) << ": client was null";
  absl::StatusOr<absl::Span<const xla::PjRtLoadedExecutable::LogicalDeviceIds>>
      cpp_ids = executable->get()->addressable_device_logical_ids();
  if (!cpp_ids.ok()) {
    executable->addressable_device_logical_ids = cpp_ids.status();
    return;
  }

  std::vector<PJRT_LogicalDeviceIds> exec_ids;
  exec_ids.reserve(cpp_ids->size());
  for (const auto& id : *cpp_ids) {
    exec_ids.push_back(PJRT_LogicalDeviceIds{id.replica, id.partition});
  }
  executable->addressable_device_logical_ids = std::move(exec_ids);
}

PJRT_LoadedExecutable::PJRT_LoadedExecutable(
    std::shared_ptr<xla::PjRtLoadedExecutable> executable, PJRT_Client* client)
    : executable(std::move(executable)), client(client) {
  pjrt::PopulatePjrtExecutableAddressableDevices(this);
  PopulatePjrtExecutableAddressableDeviceLogicalIds(this);
}

absl::StatusOr<bool> PJRT_LoadedExecutable::IsPortable() const {
  absl::call_once(is_portable_once, [this]() {
    absl::StatusOr<xla::CompileOptions> compile_options =
        executable->GetCompileOptions();
    if (!compile_options.ok()) {
      is_portable = compile_options.status();
    } else {
      is_portable = compile_options->compile_portable_executable;
    }
  });
  return is_portable;
}

namespace pjrt {

PJRT_Api CreatePjrtApi(PJRT_Client_Create* create_fn,
                       PJRT_ExecuteContext_Create* execute_context_create_fn,
                       PJRT_TopologyDescription_Create* topology_create_fn,
                       PJRT_Plugin_Initialize* plugin_initialize_fn,
                       PJRT_Extension_Base* extension_start,
                       PJRT_Plugin_Attributes* plugin_attributes_fn) {
  return PJRT_Api{
      /*struct_size=*/PJRT_Api_STRUCT_SIZE,
      /*extension_start=*/extension_start,

      /*pjrt_api_version=*/
      PJRT_Api_Version{/*struct_size=*/PJRT_Api_Version_STRUCT_SIZE,
                       /*priv=*/nullptr,
                       /*major_version=*/PJRT_API_MAJOR,
                       /*minor_version=*/PJRT_API_MINOR},

      /*PJRT_Error_Destroy=*/pjrt::PJRT_Error_Destroy,
      /*PJRT_Error_Message=*/pjrt::PJRT_Error_Message,
      /*PJRT_Error_GetCode=*/pjrt::PJRT_Error_GetCode,

      /*PJRT_Plugin_Initialize=*/plugin_initialize_fn,
      /*PJRT_Plugin_Attributes=*/plugin_attributes_fn,

      /*PJRT_Event_Destroy=*/pjrt::PJRT_Event_Destroy,
      /*PJRT_Event_IsReady=*/pjrt::PJRT_Event_IsReady,
      /*PJRT_Event_Error=*/pjrt::PJRT_Event_Error,
      /*PJRT_Event_Await=*/pjrt::PJRT_Event_Await,
      /*PJRT_Event_OnReady=*/pjrt::PJRT_Event_OnReady,

      /*PJRT_Client_Create=*/create_fn,
      /*PJRT_Client_Destroy=*/pjrt::PJRT_Client_Destroy,
      /*PJRT_Client_PlatformName=*/pjrt::PJRT_Client_PlatformName,
      /*PJRT_Client_ProcessIndex=*/pjrt::PJRT_Client_ProcessIndex,
      /*PJRT_Client_PlatformVersion= */ pjrt::PJRT_Client_PlatformVersion,
      /*PJRT_Client_Devices= */ pjrt::PJRT_Client_Devices,
      /*PJRT_Client_AddressableDevices=*/
      pjrt::PJRT_Client_AddressableDevices,
      /*PJRT_Client_LookupDevice=*/pjrt::PJRT_Client_LookupDevice,
      /*PJRT_Client_LookupAddressableDevice=*/
      pjrt::PJRT_Client_LookupAddressableDevice,
      /*PJRT_Client_AddressableMemories=*/pjrt::PJRT_Client_AddressableMemories,
      /*PJRT_Client_Compile=*/pjrt::PJRT_Client_Compile,
      /*PJRT_Client_DefaultDeviceAssignment=*/
      pjrt::PJRT_Client_DefaultDeviceAssignment,
      /*PJRT_Client_BufferFromHostBuffer=*/
      pjrt::PJRT_Client_BufferFromHostBuffer,

      /*PJRT_DeviceDescription_Id=*/pjrt::PJRT_DeviceDescription_Id,
      /*PJRT_DeviceDescription_ProcessIndex=*/
      pjrt::PJRT_DeviceDescription_ProcessIndex,
      /*PJRT_DeviceDescription_Attributes=*/
      pjrt::PJRT_DeviceDescription_Attributes,
      /*PJRT_DeviceDescription_Kind=*/pjrt::PJRT_DeviceDescription_Kind,
      /*PJRT_DeviceDescription_DebugString=*/
      pjrt::PJRT_DeviceDescription_DebugString,
      /*PJRT_DeviceDescription_ToString=*/
      pjrt::PJRT_DeviceDescription_ToString,

      /*PJRT_Device_GetDescription=*/pjrt::PJRT_Device_GetDescription,
      /*PJRT_Device_IsAddressable=*/pjrt::PJRT_Device_IsAddressable,
      /*PJRT_Device_LocalHardwareId=*/pjrt::PJRT_Device_LocalHardwareId,
      /*PJRT_Device_AddressableMemories=*/pjrt::PJRT_Device_AddressableMemories,
      /*PJRT_Device_DefaultMemory=*/pjrt::PJRT_Device_DefaultMemory,
      /*PJRT_Device_MemoryStats=*/pjrt::PJRT_Device_MemoryStats,

      /*PJRT_Memory_Id=*/pjrt::PJRT_Memory_Id,
      /*PJRT_Memory_Kind=*/pjrt::PJRT_Memory_Kind,
      /*PJRT_Memory_DebugString=*/pjrt::PJRT_Memory_DebugString,
      /*PJRT_Memory_ToString=*/pjrt::PJRT_Memory_ToString,
      /*PJRT_Memory_AddressableByDevices=*/
      pjrt::PJRT_Memory_AddressableByDevices,

      /*PJRT_Executable_Destroy=*/pjrt::PJRT_Executable_Destroy,
      /*PJRT_Executable_Name=*/pjrt::PJRT_Executable_Name,
      /*PJRT_Executable_NumReplicas=*/pjrt::PJRT_Executable_NumReplicas,
      /*PJRT_Executable_NumPartitions=*/
      pjrt::PJRT_Executable_NumPartitions,
      /*PJRT_Executable_NumOutputs=*/pjrt::PJRT_Executable_NumOutputs,
      /*PJRT_Executable_SizeOfGeneratedCodeInBytes=*/
      pjrt::PJRT_Executable_SizeOfGeneratedCodeInBytes,
      /*PJRT_Executable_GetCostAnalysis=*/pjrt::PJRT_Executable_GetCostAnalysis,
      /*PJRT_Executable_OutputMemoryKinds=*/
      pjrt::PJRT_Executable_OutputMemoryKinds,
      /*PJRT_Executable_OptimizedProgram=*/
      pjrt::PJRT_Executable_OptimizedProgram,
      /*PJRT_Executable_Serialize=*/pjrt::PJRT_Executable_Serialize,

      /*PJRT_LoadedExecutable_Destroy=*/pjrt::PJRT_LoadedExecutable_Destroy,
      /*PJRT_LoadedExecutable_GetExecutable=*/
      pjrt::PJRT_LoadedExecutable_GetExecutable,
      /*PJRT_LoadedExecutable_AddressableDevices=*/
      pjrt::PJRT_LoadedExecutable_AddressableDevices,
      /*PJRT_LoadedExecutable_Delete=*/pjrt::PJRT_LoadedExecutable_Delete,
      /*PJRT_LoadedExecutable_IsDeleted=*/
      pjrt::PJRT_LoadedExecutable_IsDeleted,
      /*PJRT_LoadedExecutable_Execute=*/pjrt::PJRT_LoadedExecutable_Execute,
      /*PJRT_Executable_DeserializeAndLoad=*/
      pjrt::PJRT_Executable_DeserializeAndLoad,
      /*PJRT_LoadedExecutable_Fingerprint=*/
      pjrt::PJRT_LoadedExecutable_Fingerprint,

      /*PJRT_Buffer_Destroy=*/pjrt::PJRT_Buffer_Destroy,
      /*PJRT_Buffer_ElementType=*/pjrt::PJRT_Buffer_ElementType,
      /*PJRT_Buffer_Dimensions=*/pjrt::PJRT_Buffer_Dimensions,
      /*PJRT_Buffer_UnpaddedDimensions=*/
      pjrt::PJRT_Buffer_UnpaddedDimensions,
      /*PJRT_Buffer_DynamicDimensionIndices=*/
      pjrt::PJRT_Buffer_DynamicDimensionIndices,
      /*PJRT_Buffer_GetMemoryLayout=*/
      pjrt::PJRT_Buffer_GetMemoryLayout,
      /*PJRT_Buffer_OnDeviceSizeInBytes=*/
      pjrt::PJRT_Buffer_OnDeviceSizeInBytes,
      /*PJRT_Buffer_Device=*/pjrt::PJRT_Buffer_Device,
      /*PJRT_Buffer_Memory=*/pjrt::PJRT_Buffer_Memory,
      /*PJRT_Buffer_Delete=*/pjrt::PJRT_Buffer_Delete,
      /*PJRT_Buffer_IsDeleted=*/pjrt::PJRT_Buffer_IsDeleted,
      /*PJRT_Buffer_CopyToDevice=*/pjrt::PJRT_Buffer_CopyToDevice,
      /*PJRT_Buffer_ToHostBuffer=*/pjrt::PJRT_Buffer_ToHostBuffer,
      /*PJRT_Buffer_IsOnCpu=*/pjrt::PJRT_Buffer_IsOnCpu,
      /*PJRT_Buffer_ReadyEvent=*/pjrt::PJRT_Buffer_ReadyEvent,
      /*PJRT_Buffer_UnsafePointer=*/pjrt::PJRT_Buffer_UnsafePointer,
      /*PJRT_Buffer_IncreaseExternalReferenceCount=*/
      pjrt::PJRT_Buffer_IncreaseExternalReferenceCount,
      /*PJRT_Buffer_DecreaseExternalReferenceCount=*/
      pjrt::PJRT_Buffer_DecreaseExternalReferenceCount,
      /*PJRT_Buffer_OpaqueDeviceMemoryDataPointer=*/
      pjrt::PJRT_Buffer_OpaqueDeviceMemoryDataPointer,

      /*PJRT_CopyToDeviceStream_Destroy=*/
      pjrt::PJRT_CopyToDeviceStream_Destroy,
      /*PJRT_CopyToDeviceStream_AddChunk=*/
      pjrt::PJRT_CopyToDeviceStream_AddChunk,
      /*PJRT_CopyToDeviceStream_TotalBytes=*/
      pjrt::PJRT_CopyToDeviceStream_TotalBytes,
      /*PJRT_CopyToDeviceStream_GranuleSize=*/
      pjrt::PJRT_CopyToDeviceStream_GranuleSize,
      /*PJRT_CopyToDeviceStream_CurrentBytes=*/
      pjrt::PJRT_CopyToDeviceStream_CurrentBytes,

      /*PJRT_TopologyDescription_Create=*/topology_create_fn,
      /*PJRT_TopologyDescription_Destroy=*/
      pjrt::PJRT_TopologyDescription_Destroy,
      /*PJRT_TopologyDescription_PlatformName=*/
      pjrt::PJRT_TopologyDescription_PlatformName,
      /*PJRT_TopologyDescription_PlatformVersion=*/
      pjrt::PJRT_TopologyDescription_PlatformVersion,
      /*PJRT_TopologyDescription_GetDeviceDescriptions=*/
      pjrt::PJRT_TopologyDescription_GetDeviceDescriptions,
      /*PJRT_TopologyDescription_Serialize=*/
      pjrt::PJRT_TopologyDescription_Serialize,
      /*PJRT_TopologyDescription_Attributes=*/
      pjrt::PJRT_TopologyDescription_Attributes,

      /*PJRT_Compile=*/pjrt::PJRT_Compile,

      // Always add new fields to the end of the struct. Move fields below to
      // their corresponding places after each major version bump.
      /*PJRT_Executable_OutputElementTypes=*/
      pjrt::PJRT_Executable_OutputElementTypes,
      /*PJRT_Executable_OutputDimensions=*/
      pjrt::PJRT_Executable_OutputDimensions,
      /*PJRT_Buffer_CopyToMemory=*/
      pjrt::PJRT_Buffer_CopyToMemory,
      /*PJRT_Client_CreateViewOfDeviceBuffer=*/
      pjrt::PJRT_Client_CreateViewOfDeviceBuffer,
      /*PJRT_Executable_Fingerprint=*/pjrt::PJRT_Executable_Fingerprint,
      /*PJRT_Client_TopologyDescription= */
      pjrt::PJRT_Client_TopologyDescription,
      /*PJRT_Executable_GetCompiledMemoryStats= */
      pjrt::PJRT_Executable_GetCompiledMemoryStats,
      /*PJRT_Memory_Kind_Id=*/pjrt::PJRT_Memory_Kind_Id,

      /*PJRT_ExecuteContext_Create=*/execute_context_create_fn,
      /*PJRT_ExecuteContext_Destroy=*/pjrt::PJRT_ExecuteContext_Destroy,
      /*PJRT_Buffer_CopyRawToHost=*/pjrt::PJRT_Buffer_CopyRawToHost,
      /*PJRT_AsyncHostToDeviceTransferManager_Destroy=*/
      pjrt::PJRT_AsyncHostToDeviceTransferManager_Destroy,
      /*PJRT_AsyncHostToDeviceTransferManager_TransferData=*/
      pjrt::PJRT_AsyncHostToDeviceTransferManager_TransferData,
      /*PJRT_Client_CreateBuffersForAsyncHostToDevice=*/
      pjrt::PJRT_Client_CreateBuffersForAsyncHostToDevice,
      /*PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer=*/
      pjrt::PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer,
      /*PJRT_AsyncHostToDeviceTransferManager_Device=*/
      pjrt::PJRT_AsyncHostToDeviceTransferManager_Device,
      /*PJRT_AsyncHostToDeviceTransferManager_BufferCount=*/
      pjrt::PJRT_AsyncHostToDeviceTransferManager_BufferCount,
      /*PJRT_AsyncHostToDeviceTransferManager_BufferSize=*/
      pjrt::PJRT_AsyncHostToDeviceTransferManager_BufferSize,
      /*PJRT_AsyncHostToDeviceTransferManager_SetBufferError=*/
      pjrt::PJRT_AsyncHostToDeviceTransferManager_SetBufferError,
      /*PJRT_AsyncHostToDeviceTransferManager_AddMetadata=*/
      pjrt::PJRT_AsyncHostToDeviceTransferManager_AddMetadata,
      /*PJRT_Client_DmaMap=*/pjrt::PJRT_Client_DmaMap,
      /*PJRT_Client_DmaUnmap=*/pjrt::PJRT_Client_DmaUnmap,

      /*PJRT_Client_CreateUninitializedBuffer=*/
      pjrt::PJRT_Client_CreateUninitializedBuffer,
      /*PJRT_Client_UpdateGlobalProcessInfo=*/
      pjrt::PJRT_Client_UpdateGlobalProcessInfo,
      /*PJRT_TopologyDescription_Deserialize=*/
      pjrt::PJRT_TopologyDescription_Deserialize,
      /*PJRT_Client_CreateAliasBuffer=*/
      pjrt::PJRT_Client_CreateAliasBuffer,
      /*PJRT_Client_FulfillAliasBuffer=*/
      pjrt::PJRT_Client_FulfillAliasBuffer,
      /*PJRT_LoadedExecutable_GetDeviceAssignment=*/
      pjrt::PJRT_LoadedExecutable_GetDeviceAssignment,
      /*PJRT_Client_CreateErrorBuffer=*/
      pjrt::PJRT_Client_CreateErrorBuffer,
      /*PJRT_AsyncHostToDeviceTransferManager_TransferLiteral=*/
      pjrt::PJRT_AsyncHostToDeviceTransferManager_TransferLiteral,
      /*PJRT_Buffer_CopyRawToHostFuture=*/
      pjrt::PJRT_Buffer_CopyRawToHostFuture,
      /*PJRT_Device_PoisonExecution=*/pjrt::PJRT_Device_PoisonExecution,
      /*PJRT_Device_CreateAsyncTrackingEvent=*/
      pjrt::PJRT_Device_CreateAsyncTrackingEvent,
      /*PJRT_AsyncTrackingEvent_Destroy=*/
      pjrt::PJRT_AsyncTrackingEvent_Destroy,
      /*PJRT_Executable_GetCompileOptions=*/
      pjrt::PJRT_Executable_GetCompileOptions,
      /*PJRT_Buffer_DonateWithControlDependency=*/
      pjrt::PJRT_Buffer_DonateWithControlDependency,

      /*PJRT_Event_Create=*/pjrt::PJRT_Event_Create,
      /*PJRT_Event_Set=*/pjrt::PJRT_Event_Set,
      /*PJRT_Device_GetAttributes=*/pjrt::PJRT_Device_GetAttributes,

      /*PJRT_Client_Load=*/pjrt::PJRT_Client_Load,
      /*PJRT_LoadedExecutable_AddressableDeviceLogicalIds=*/
      pjrt::PJRT_LoadedExecutable_AddressableDeviceLogicalIds,
      /*PJRT_Buffer_Bitcast=*/pjrt::PJRT_Buffer_Bitcast,

      /*PJRT_Error_ForEachPayload=*/pjrt::PJRT_Error_ForEachPayload,
      /*PJRT_TopologyDescription_Fingerprint=*/
      pjrt::PJRT_TopologyDescription_Fingerprint,
      /*PJRT_Executable_ParameterMemoryKinds=*/
      pjrt::PJRT_Executable_ParameterMemoryKinds,
      /*PJRT_Device_ClearMemoryStats=*/
      pjrt::PJRT_Device_ClearMemoryStats,
      /*PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace=*/
      pjrt::PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace,
      /*PJRT_TopologyDescription_GetMemorySpaceKindIds=*/
      pjrt::PJRT_TopologyDescription_GetMemorySpaceKindIds,
  };
}

PJRT_Layouts_Extension CreateLayoutsExtension(PJRT_Extension_Base* next) {
  return PJRT_Layouts_Extension{
      PJRT_Extension_Base{
          /*struct_size=*/PJRT_Layouts_Extension_STRUCT_SIZE,
          /*type=*/PJRT_Extension_Type_Layouts,
          /*next=*/next,
      },
      /*PJRT_Layouts_MemoryLayout_Destroy=*/
      pjrt::PJRT_Layouts_MemoryLayout_Destroy,
      /*PJRT_Layouts_MemoryLayout_Serialize=*/
      pjrt::PJRT_Layouts_MemoryLayout_Serialize,
      /*PJRT_Layouts_PJRT_Client_GetDefaultLayout=*/
      pjrt::PJRT_Layouts_PJRT_Client_GetDefaultLayout,
      /*PJRT_Layouts_PJRT_Buffer_MemoryLayout=*/
      pjrt::PJRT_Layouts_PJRT_Buffer_MemoryLayout,
      /*PJRT_Layouts_PJRT_Topology_GetDefaultLayout=*/
      &PJRT_Layouts_PJRT_Topology_GetDefaultLayout,
      /*PJRT_Layouts_PJRT_Executable_GetOutputLayouts=*/
      &PJRT_Layouts_PJRT_Executable_GetOutputLayouts,
      /*PJRT_Layouts_PJRT_Executable_GetParameterLayouts=*/
      &PJRT_Layouts_PJRT_Executable_GetParameterLayouts,
  };
}

PJRT_MemoryDescriptions_Extension CreateMemoryDescriptionsExtension(
    PJRT_Extension_Base* next) {
  return PJRT_MemoryDescriptions_Extension{
      PJRT_Extension_Base{
          /*struct_size=*/PJRT_MemoryDescriptions_Extension_STRUCT_SIZE,
          /*type=*/PJRT_Extension_Type_MemoryDescriptions,
          /*next=*/next,
      },
      /*PJRT_DeviceDescription_MemorySpaces=*/
      pjrt::PJRT_DeviceDescription_MemoryDescriptions,
      /*PJRT_MemoryDescription_Kind=*/
      pjrt::PJRT_MemoryDescription_Kind};
}

PJRT_Shardings_Extension CreateShardingsExtension(PJRT_Extension_Base* next) {
  return PJRT_Shardings_Extension{
      PJRT_Extension_Base{
          /*struct_size=*/PJRT_Shardings_Extension_STRUCT_SIZE,
          /*type=*/PJRT_Extension_Type_Shardings,
          /*next=*/next,
      },
      /*PJRT_Shardings_PJRT_Executable_ParameterShardings=*/
      pjrt::PJRT_Shardings_PJRT_Executable_ParameterShardings,
      /*PJRT_Shardings_PJRT_Executable_OutputShardings=*/
      pjrt::PJRT_Shardings_PJRT_Executable_OutputShardings};
}

}  // namespace pjrt
