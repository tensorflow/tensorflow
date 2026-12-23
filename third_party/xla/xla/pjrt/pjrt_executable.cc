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

#include "xla/pjrt/pjrt_executable.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "google/protobuf/descriptor.h"
#include "xla/client/executable_build_options.h"
#include "xla/debug_options_flags.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/layout.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/pjrt_abi_version.h"
#include "xla/pjrt/pjrt_common.h"
#include "xla/pjrt/pjrt_layout.h"
#include "xla/pjrt/proto/compile_options.pb.h"
#include "xla/pjrt/proto/executable_metadata.pb.h"
#include "xla/pjrt/proto/execute_options.pb.h"
#include "xla/pjrt/utils.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/compiler.h"
#include "xla/service/computation_layout.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/service/hlo_value.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/util/no_cfi_call.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

void SetOptionOverride(OptionOverrideProto& option, const std::string& value) {
  option.set_string_field(value);
}

void SetOptionOverride(OptionOverrideProto& option, bool value) {
  option.set_bool_field(value);
}

void SetOptionOverride(OptionOverrideProto& option, int64_t value) {
  option.set_int_field(value);
}

void SetOptionOverride(OptionOverrideProto& option, double value) {
  option.set_double_field(value);
}

}  // namespace

absl::StatusOr<CompileOptionsProto> CompileOptions::ToProto() const {
  CompileOptionsProto output;
  if (argument_layouts.has_value()) {
    for (const auto& layout : *argument_layouts) {
      *output.add_argument_layouts() = layout.ToProto();
    }
  }
  output.set_allow_in_place_mlir_modification(allow_in_place_mlir_modification);
  output.set_matrix_unit_operand_precision(matrix_unit_operand_precision);
  output.set_parameter_is_tupled_arguments(parameter_is_tupled_arguments);
  ABSL_ASSIGN_OR_RETURN(*output.mutable_executable_build_options(),
                   executable_build_options.ToProto());
  output.set_compile_portable_executable(compile_portable_executable);
  output.set_profile_version(profile_version);
  std::vector<int> sorted_individually_defined_output_indices(
      individually_defined_output_indices.begin(),
      individually_defined_output_indices.end());
  std::sort(sorted_individually_defined_output_indices.begin(),
            sorted_individually_defined_output_indices.end());
  output.mutable_individually_defined_output_indices()->Add(
      sorted_individually_defined_output_indices.begin(),
      sorted_individually_defined_output_indices.end());
  if (!serialized_multi_slice_config.empty()) {
    output.set_serialized_multi_slice_config(serialized_multi_slice_config);
  } else if (multi_slice_config != nullptr) {
    output.set_serialized_multi_slice_config(multi_slice_config->Serialize());
  }
  for (auto& env_option_override : env_option_overrides) {
    auto& tmp =
        (*output.mutable_env_option_overrides())[env_option_override.first];
    std::visit([&](const auto& arg) { SetOptionOverride(tmp, arg); },
               env_option_override.second);
  }

  if (gpu_target_config.has_value()) {
    *output.mutable_target_config() = gpu_target_config->ToProto();
  }
  return output;
}

absl::StatusOr<CompileOptions> CompileOptions::FromProto(
    const CompileOptionsProto& proto) {
  CompileOptions output;
  if (!proto.serialized_multi_slice_config().empty()) {
    LOG(WARNING) << "Multi slice config from proto, must deserialize to use.";
    output.serialized_multi_slice_config =
        proto.serialized_multi_slice_config();
  }

  if (proto.argument_layouts_size() > 0) {
    std::vector<Shape> output_argument_layouts;
    output_argument_layouts.reserve(proto.argument_layouts_size());
    for (const auto& argument_layout : proto.argument_layouts()) {
      ABSL_ASSIGN_OR_RETURN(Shape shape, Shape::FromProto(argument_layout));
      output_argument_layouts.emplace_back(std::move(shape));
    }
    output.argument_layouts = std::move(output_argument_layouts);
  }
  output.allow_in_place_mlir_modification =
      proto.allow_in_place_mlir_modification();
  output.matrix_unit_operand_precision = proto.matrix_unit_operand_precision();
  output.parameter_is_tupled_arguments = proto.parameter_is_tupled_arguments();
  ABSL_ASSIGN_OR_RETURN(
      ExecutableBuildOptions executable_build_options,
      ExecutableBuildOptionsFromProto(proto.executable_build_options()));
  output.executable_build_options = executable_build_options;
  output.compile_portable_executable = proto.compile_portable_executable();
  output.profile_version = proto.profile_version();
  output.individually_defined_output_indices.insert(
      proto.individually_defined_output_indices().begin(),
      proto.individually_defined_output_indices().end());
  ABSL_ASSIGN_OR_RETURN(output.env_option_overrides,
                   LoadEnvOptionOverrides(proto.env_option_overrides()));

  if (proto.has_target_config()) {
    ABSL_ASSIGN_OR_RETURN(
        output.gpu_target_config,
        Compiler::GpuTargetConfig::FromProto(proto.target_config()));
  }
  return output;
}

bool IsEarlyExitCompilation(const xla::CompileOptions& compile_options) {
  bool early_exit_with_layouts =
      compile_options.executable_build_options.has_debug_options() &&
      compile_options.executable_build_options.debug_options()
          .xla_early_exit_with_layouts();
  DebugOptions::EarlyExitPoint early_exit_point =
      compile_options.executable_build_options.has_debug_options()
          ? compile_options.executable_build_options.debug_options()
                .xla_gpu_experimental_early_exit()
          : DebugOptions::EARLY_EXIT_POINT_UNSET;

  // Some callers may not have called compile_options.ApplyAllOptionOverrides,
  // so we check the env_option_overrides directly.
  for (const auto& [k, v] : compile_options.env_option_overrides) {
    if (k == "xla_early_exit_with_layouts") {
      if (const bool* b = std::get_if<bool>(&v)) {
        early_exit_with_layouts = *b;
      }
    } else if (k == "xla_gpu_experimental_early_exit") {
      if (const std::string* s = std::get_if<std::string>(&v)) {
        DebugOptions::EarlyExitPoint override_point;
        if (DebugOptions::EarlyExitPoint_Parse(*s, &override_point)) {
          early_exit_point = override_point;
        }
      }
    }
  }

  return early_exit_with_layouts ||
         early_exit_point != DebugOptions::EARLY_EXIT_POINT_UNSET;
}

void MultiSliceConfigInterface::AddRef() const {
  tsl::NoCfiCall(vtable->inc_ref, this);
}

void MultiSliceConfigInterface::DropRef() const {
  tsl::NoCfiCall(vtable->dec_ref, this);
}

bool MultiSliceConfigInterface::IsUnique() const {
  if (vtable->struct_size >=
          PJRT_STRUCT_SIZE(PJRT_MultiSlice_Config_FunctionTable, is_unique) &&
      vtable->is_unique != nullptr) {
    return tsl::NoCfiCall(vtable->is_unique, this);
  }
  return false;
}

int32_t MultiSliceConfigInterface::NumSlices() const {
  if (const auto* cpp = down_cast<MultiSliceConfig>()) {
    return cpp->NumSlices();
  }
  LOG(FATAL) << "NumSlices is not supported.";
}

int32_t MultiSliceConfigInterface::SliceId() const {
  if (const auto* cpp = down_cast<MultiSliceConfig>()) {
    return cpp->SliceId();
  }
  LOG(FATAL) << "SliceId is not supported.";
}

absl::flat_hash_map<int32_t, int32_t>
MultiSliceConfigInterface::NumDevicesPerSlice() const {
  if (const auto* cpp = down_cast<MultiSliceConfig>()) {
    return cpp->NumDevicesPerSlice();
  }
  LOG(FATAL) << "NumDevicesPerSlice is not supported.";
}

std::string MultiSliceConfigInterface::Serialize() const {
  if (const auto* cpp = down_cast<MultiSliceConfig>()) {
    return cpp->Serialize();
  }
  LOG(FATAL) << "Serialize is not supported.";
}

absl::StatusOr<std::optional<GlobalDeviceId>>
MultiSliceConfigInterface::GetSliceLocalDeviceId(
    int64_t multi_slice_device_id) const {
  if (const auto* cpp = down_cast<MultiSliceConfig>()) {
    return cpp->GetSliceLocalDeviceId(multi_slice_device_id);
  }
  return absl::UnimplementedError("GetSliceLocalDeviceId is not supported.");
}

const PJRT_MultiSlice_Config_FunctionTable
    MultiSliceConfig::kMultiSliceConfigVtable = {
        /*struct_size=*/PJRT_MultiSlice_Config_FunctionTable_STRUCT_SIZE,
        /*extension_start=*/nullptr,
        /*instance_struct_size=*/PJRT_MultiSlice_Config_STRUCT_SIZE,
        /*inc_ref=*/
        +[](const PJRT_MultiSlice_Config* config) {
          static_cast<const MultiSliceConfig*>(config)->AddRef();
        },
        /*dec_ref=*/
        +[](const PJRT_MultiSlice_Config* config) {
          static_cast<const MultiSliceConfig*>(config)->DropRef();
        },
        /*is_unique=*/
        +[](const PJRT_MultiSlice_Config* config) {
          return static_cast<const MultiSliceConfig*>(config)->IsUnique();
        },
};

MultiSliceConfig::MultiSliceConfig() { vtable = &kMultiSliceConfigVtable; }

MultiSliceConfig::~MultiSliceConfig() = default;

absl::StatusOr<ExecuteOptionsProto> ExecuteOptions::ToProto() const {
  ExecuteOptionsProto proto;

  proto.set_arguments_are_tupled(false);
  proto.set_untuple_result(true);
  proto.set_launch_id(launch_id);
  if (context != nullptr) {
    return absl::UnimplementedError(
        "ExecuteOptions with non-nullptr context is not serializable");
  }
  proto.set_strict_shape_checking(strict_shape_checking);

  if (multi_slice_config != nullptr) {
    return absl::UnimplementedError(
        "ExecuteOptions with multi-slice config is not serializable");
  }

  if (!send_callbacks.empty() || !recv_callbacks.empty()) {
    return absl::UnimplementedError(
        "ExecuteOptions with send/recv calbacks is not serializable");
  }
  proto.set_use_major_to_minor_data_layout_for_callbacks(
      use_major_to_minor_data_layout_for_callbacks);

  switch (execution_mode) {
    case ExecutionMode::kDefault:
      proto.set_execution_mode(EXECUTION_MODE_DEFAULT);
      break;
    case ExecutionMode::kSynchronous:
      proto.set_execution_mode(EXECUTION_MODE_SYNCHRONOUS);
      break;
    case ExecutionMode::kAsynchronous:
      proto.set_execution_mode(EXECUTION_MODE_ASYNCHRONOUS);
      break;
  }

  proto.mutable_non_donatable_input_indices()->Add(
      non_donatable_input_indices.begin(), non_donatable_input_indices.end());

  if (execution_profile != nullptr) {
    return absl::UnimplementedError(
        "ExecuteOptions with non-nullptr execution_profile is not "
        "serializable");
  }

  proto.set_seed(seed);
  proto.set_use_output_arena(use_output_arena);

  return proto;
}

absl::StatusOr<ExecuteOptions> ExecuteOptions::FromProto(
    const ExecuteOptionsProto& proto) {
  ExecuteOptions options;

  options.launch_id = proto.launch_id();
  options.strict_shape_checking = proto.strict_shape_checking();
  options.use_major_to_minor_data_layout_for_callbacks =
      proto.use_major_to_minor_data_layout_for_callbacks();

  switch (proto.execution_mode()) {
    case EXECUTION_MODE_DEFAULT:
      options.execution_mode = ExecutionMode::kDefault;
      break;
    case EXECUTION_MODE_SYNCHRONOUS:
      options.execution_mode = ExecutionMode::kSynchronous;
      break;
    case EXECUTION_MODE_ASYNCHRONOUS:
      options.execution_mode = ExecutionMode::kAsynchronous;
      break;
    default:
      return absl::UnimplementedError(
          absl::StrCat("Unknown execution mode: ", proto.execution_mode()));
  }

  options.non_donatable_input_indices.insert(
      proto.non_donatable_input_indices().begin(),
      proto.non_donatable_input_indices().end());
  options.seed = proto.seed();
  options.use_output_arena = proto.use_output_arena();

  return options;
}

CompiledMemoryStatsProto CompiledMemoryStats::ToProto() const {
  CompiledMemoryStatsProto proto;
  proto.set_generated_code_size_in_bytes(generated_code_size_in_bytes);
  proto.set_argument_size_in_bytes(argument_size_in_bytes);
  proto.set_output_size_in_bytes(output_size_in_bytes);
  proto.set_alias_size_in_bytes(alias_size_in_bytes);
  proto.set_temp_size_in_bytes(temp_size_in_bytes);
  proto.set_serialized_buffer_assignment(serialized_buffer_assignment);
  proto.set_host_generated_code_size_in_bytes(
      host_generated_code_size_in_bytes);
  proto.set_host_argument_size_in_bytes(host_argument_size_in_bytes);
  proto.set_host_output_size_in_bytes(host_output_size_in_bytes);
  proto.set_host_alias_size_in_bytes(host_alias_size_in_bytes);
  proto.set_host_temp_size_in_bytes(host_temp_size_in_bytes);
  proto.set_peak_memory_in_bytes(peak_memory_in_bytes);
  proto.set_total_size_in_bytes(total_size_in_bytes);
  proto.set_total_allocation_bytes(total_allocation_bytes);
  proto.set_indefinite_allocations(indefinite_allocations);
  proto.set_peak_unpadded_heap_bytes(peak_unpadded_heap_bytes);
  return proto;
}

CompiledMemoryStats CompiledMemoryStats::FromProto(
    const CompiledMemoryStatsProto& proto) {
  CompiledMemoryStats stats;
  stats.generated_code_size_in_bytes = proto.generated_code_size_in_bytes();
  stats.argument_size_in_bytes = proto.argument_size_in_bytes();
  stats.output_size_in_bytes = proto.output_size_in_bytes();
  stats.alias_size_in_bytes = proto.alias_size_in_bytes();
  stats.temp_size_in_bytes = proto.temp_size_in_bytes();
  stats.serialized_buffer_assignment = proto.serialized_buffer_assignment();
  stats.host_generated_code_size_in_bytes =
      proto.host_generated_code_size_in_bytes();
  stats.host_argument_size_in_bytes = proto.host_argument_size_in_bytes();
  stats.host_output_size_in_bytes = proto.host_output_size_in_bytes();
  stats.host_alias_size_in_bytes = proto.host_alias_size_in_bytes();
  stats.host_temp_size_in_bytes = proto.host_temp_size_in_bytes();
  stats.peak_memory_in_bytes = proto.peak_memory_in_bytes();
  stats.total_size_in_bytes = proto.total_size_in_bytes();
  stats.total_allocation_bytes = proto.total_allocation_bytes();
  stats.indefinite_allocations = proto.indefinite_allocations();
  stats.peak_unpadded_heap_bytes = proto.peak_unpadded_heap_bytes();
  return stats;
}

namespace {

void GetOpSharding(const HloSharding& sharding, std::vector<OpSharding>& out) {
  if (sharding.IsTuple()) {
    for (const HloSharding& s : sharding.tuple_elements()) {
      GetOpSharding(s, out);
    }
  } else {
    if (sharding.UseNamedShardingLeaf()) {
      out.push_back(HloSharding::V3ToV2Sharding(sharding).ToProto());
    } else {
      out.push_back(sharding.ToProto());
    }
  }
}

}  // namespace

absl::StatusOr<std::vector<std::shared_ptr<HloModule>>>
PjRtExecutable::GetHloModules() const {
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<HloModule> hlo_module, GetHloModule());
  return std::vector<std::shared_ptr<HloModule>>{std::move(hlo_module)};
}

std::optional<std::vector<OpSharding>> PjRtExecutable::GetOutputShardings()
    const {
  auto modules = GetHloModules();
  if (!modules.ok() || (*modules).empty() ||
      !(*modules)[0]->has_spmd_output_sharding()) {
    return std::nullopt;
  }

  std::vector<OpSharding> out;
  GetOpSharding((*modules)[0]->spmd_output_sharding(), out);
  return out;
}

std::optional<std::vector<OpSharding>> PjRtExecutable::GetParameterShardings()
    const {
  auto modules = GetHloModules();
  if (!modules.ok() || (*modules).empty() ||
      !(*modules)[0]->has_spmd_parameters_shardings()) {
    return std::nullopt;
  }

  std::vector<OpSharding> out;
  for (const auto& s : (*modules)[0]->spmd_parameters_shardings()) {
    GetOpSharding(s, out);
  }
  return out;
}

absl::StatusOr<std::vector<Shape>> PjRtExecutable::GetOutputShapes() const {
  ABSL_ASSIGN_OR_RETURN(auto modules, GetHloModules());
  std::vector<Shape> output_shapes;
  output_shapes.reserve(modules.size());
  for (const auto& module : modules) {
    output_shapes.push_back(module->result_shape());
  }
  return output_shapes;
}

absl::StatusOr<std::vector<std::vector<PrimitiveType>>>
PjRtExecutable::GetOutputElementTypes() const {
  ABSL_ASSIGN_OR_RETURN(auto output_shapes, GetOutputShapes());
  std::vector<std::vector<PrimitiveType>> output_element_types;
  output_element_types.reserve(output_shapes.size());
  for (int i = 0; i < output_shapes.size(); ++i) {
    const Shape& output_shape = output_shapes[i];
    std::vector<PrimitiveType> element_types;
    if (output_shape.IsTuple()) {
      const auto& tuple_shapes = output_shape.tuple_shapes();
      element_types.reserve(tuple_shapes.size());
      for (int j = 0; j < tuple_shapes.size(); ++j) {
        if (tuple_shapes[j].IsTuple()) {
          return Unimplemented(
              "GetOutputElementTypes() doesn't support programs with "
              "nested-tupled outputs.");
        }
        element_types.push_back(tuple_shapes[j].element_type());
      }
    } else {
      element_types.reserve(1);
      element_types.push_back(output_shape.element_type());
    }
    output_element_types.push_back(std::move(element_types));
  }
  return output_element_types;
}

absl::StatusOr<std::vector<std::vector<DimensionVector>>>
PjRtExecutable::GetOutputDimensions() const {
  ABSL_ASSIGN_OR_RETURN(auto output_shapes, GetOutputShapes());
  std::vector<std::vector<DimensionVector>> output_dimensions;
  output_dimensions.reserve(output_shapes.size());
  for (int i = 0; i < output_shapes.size(); ++i) {
    const Shape& output_shape = output_shapes[i];
    std::vector<DimensionVector> dimensions;
    if (output_shape.IsTuple()) {
      const auto& tuple_shapes = output_shape.tuple_shapes();
      dimensions.reserve(tuple_shapes.size());
      for (int j = 0; j < tuple_shapes.size(); ++j) {
        if (tuple_shapes[j].IsTuple()) {
          return Unimplemented(
              "GetOutputDimensions() doesn't support programs with "
              "nested-tupled outputs.");
        }
        dimensions.push_back(
            ShapeUtil::CreateDimensionVectorFromShape(tuple_shapes[j]));
      }
    } else {
      dimensions.reserve(1);
      dimensions.push_back(
          ShapeUtil::CreateDimensionVectorFromShape(output_shape));
    }
    output_dimensions.push_back(std::move(dimensions));
  }
  return output_dimensions;
}

absl::StatusOr<std::vector<std::shared_ptr<const PjRtLayout>>>
PjRtExecutable::GetParameterLayouts() const {
  ABSL_ASSIGN_OR_RETURN(std::vector<std::shared_ptr<HloModule>> hlo_modules,
                   GetHloModules());
  if (hlo_modules.size() > 1) {
    return Unimplemented(
        "PjRtExecutable::GetParameterLayouts doesn't support MPMD "
        "executables.");
  }
  if (hlo_modules.empty()) {
    return InvalidArgument(
        "PjRtExecutable::GetParameterLayouts: couldn't retrieve HLO module "
        "from executable.");
  }
  ComputationLayout comp_layout = hlo_modules[0]->entry_computation_layout();
  ABSL_ASSIGN_OR_RETURN(std::vector<Layout> layouts,
                   xla::FlattenedParameterLayouts(comp_layout));
  std::vector<std::shared_ptr<const PjRtLayout>> result;
  result.reserve(layouts.size());
  for (const Layout& layout : layouts) {
    result.push_back(std::make_shared<PjRtLayout>(layout));
  }
  return result;
}

absl::StatusOr<std::vector<std::shared_ptr<const PjRtLayout>>>
PjRtExecutable::GetOutputLayouts() const {
  ABSL_ASSIGN_OR_RETURN(std::vector<std::shared_ptr<HloModule>> hlo_modules,
                   GetHloModules());
  if (hlo_modules.size() > 1) {
    return Unimplemented(
        "PjRtExecutable::GetOutputLayouts doesn't support MPMD "
        "executables.");
  }
  if (hlo_modules.empty()) {
    return InvalidArgument(
        "PjRtExecutable::GetOutputLayouts: couldn't retrieve HLO module "
        "from executable.");
  }
  ComputationLayout comp_layout = hlo_modules[0]->entry_computation_layout();
  ABSL_ASSIGN_OR_RETURN(std::vector<Layout> layouts,
                   xla::FlattenedResultLayouts(comp_layout));
  std::vector<std::shared_ptr<const PjRtLayout>> result;
  result.reserve(layouts.size());
  for (const Layout& layout : layouts) {
    result.push_back(std::make_shared<PjRtLayout>(layout));
  }
  return result;
}

absl::StatusOr<absl::flat_hash_map<std::string, PjRtValueType>>
PjRtExecutableUtil::RunHloCostAnalysis(const PjRtExecutable& executable,
                                       HloCostAnalysis* hlo_cost_analysis) {
  ABSL_ASSIGN_OR_RETURN(std::vector<std::shared_ptr<HloModule>> modules,
                   executable.GetHloModules());
  if (modules.empty()) {
    return NotFound(
        "Executable '%s' did not have an HloModule to generate "
        "cost analysis with.",
        executable.name());
  } else if (modules.size() > 1) {
    return Unimplemented(
        "GetCostAnalysis() doesn't support multiple program "
        "multiple data executables (from executable '%s').",
        executable.name());
  }
  return RunHloCostAnalysis(modules, hlo_cost_analysis);
}

absl::StatusOr<absl::flat_hash_map<std::string, PjRtValueType>>
PjRtExecutableUtil::RunHloCostAnalysis(
    const std::vector<std::shared_ptr<xla::HloModule>>& hlo_modules,
    HloCostAnalysis* hlo_cost_analysis) {
  if (hlo_modules.empty()) {
    return NotFound("RunHloCostAnalysis called with empty hlo_modules");
  } else if (hlo_modules.size() > 1) {
    return Unimplemented(
        "GetCostAnalysis() doesn't support multiple program "
        "multiple data executables.");
  }

  ABSL_RETURN_IF_ERROR(
      hlo_modules[0]->entry_computation()->Accept(hlo_cost_analysis));

  // Return cost properties
  absl::flat_hash_map<std::string, PjRtValueType> ret;
  hlo_cost_analysis->properties().ForEach(
      [&](absl::string_view key, float val) { ret[key] = val; });
  return ret;
}

absl::StatusOr<CompileOptions::EnvironmentOptionOverrides>
CompileOptions::LoadEnvOptionOverrides(
    const google::protobuf::Map<std::string, xla::OptionOverrideProto>&
        env_option_overrides) {
  std::vector<std::pair<std::string, CompileOptions::OptionOverride>> result;
  for (auto& env_option_override : env_option_overrides) {
    switch (env_option_override.second.value_case()) {
      case OptionOverrideProto::kStringField:
        result.push_back({env_option_override.first,
                          CompileOptions::OptionOverride(
                              env_option_override.second.string_field())});
        break;
      case OptionOverrideProto::kBoolField:
        result.push_back({env_option_override.first,
                          CompileOptions::OptionOverride(
                              env_option_override.second.bool_field())});
        break;
      case OptionOverrideProto::kIntField:
        result.push_back({env_option_override.first,
                          CompileOptions::OptionOverride(
                              env_option_override.second.int_field())});
        break;
      case OptionOverrideProto::kDoubleField:
        result.push_back({env_option_override.first,
                          CompileOptions::OptionOverride(
                              env_option_override.second.double_field())});
        break;
      case OptionOverrideProto::VALUE_NOT_SET:
        return Internal("OptionOverrideProto value not set.");
    }
  }
  return result;
}

absl::Status ApplyStringOption(const tsl::protobuf::FieldDescriptor* field,
                               const std::string& value,
                               xla::DebugOptions& debug_options) {
  if (field->is_repeated()) {
    debug_options.GetReflection()->AddString(&debug_options, field, value);
  } else {
    debug_options.GetReflection()->SetString(&debug_options, field, value);
  }
  return absl::OkStatus();
}

absl::Status ApplyInt32Option(const tsl::protobuf::FieldDescriptor* field,
                              int32_t value, xla::DebugOptions& debug_options) {
  if (field->is_repeated()) {
    debug_options.GetReflection()->AddInt32(&debug_options, field, value);
  } else {
    debug_options.GetReflection()->SetInt32(&debug_options, field, value);
  }
  return absl::OkStatus();
}
absl::Status ApplyInt64Option(const tsl::protobuf::FieldDescriptor* field,
                              int64_t value, xla::DebugOptions& debug_options) {
  if (field->is_repeated()) {
    debug_options.GetReflection()->AddInt64(&debug_options, field, value);
  } else {
    debug_options.GetReflection()->SetInt64(&debug_options, field, value);
  }
  return absl::OkStatus();
}

absl::Status ApplyFloatOption(const tsl::protobuf::FieldDescriptor* field,
                              float value, xla::DebugOptions& debug_options) {
  if (field->is_repeated()) {
    debug_options.GetReflection()->AddFloat(&debug_options, field, value);
  } else {
    debug_options.GetReflection()->SetFloat(&debug_options, field, value);
  }
  return absl::OkStatus();
}

absl::Status ApplyDoubleOption(const tsl::protobuf::FieldDescriptor* field,
                               double value, xla::DebugOptions& debug_options) {
  if (field->is_repeated()) {
    debug_options.GetReflection()->AddDouble(&debug_options, field, value);
  } else {
    debug_options.GetReflection()->SetDouble(&debug_options, field, value);
  }
  return absl::OkStatus();
}

absl::Status ApplyBoolOption(const tsl::protobuf::FieldDescriptor* field,
                             bool value, xla::DebugOptions& debug_options) {
  if (field->is_repeated()) {
    debug_options.GetReflection()->AddBool(&debug_options, field, value);
  } else {
    debug_options.GetReflection()->SetBool(&debug_options, field, value);
  }
  return absl::OkStatus();
}
absl::Status ApplyEnumOption(const tsl::protobuf::FieldDescriptor* field,
                             int value, xla::DebugOptions& debug_options) {
  if (field->is_repeated()) {
    debug_options.GetReflection()->AddEnumValue(&debug_options, field, value);
  } else {
    debug_options.GetReflection()->SetEnumValue(&debug_options, field, value);
  }
  return absl::OkStatus();
}
absl::Status ApplyEnumOption(const tsl::protobuf::FieldDescriptor* field,
                             const tsl::protobuf::EnumValueDescriptor* value,
                             xla::DebugOptions& debug_options) {
  if (field->is_repeated()) {
    debug_options.GetReflection()->AddEnum(&debug_options, field, value);
  } else {
    debug_options.GetReflection()->SetEnum(&debug_options, field, value);
  }
  return absl::OkStatus();
}

absl::Status CompileOptions::ApplyOption(const std::string& key,
                                         const OptionOverride& value) {
  auto* xla_field = xla::DebugOptions::descriptor()->FindFieldByName(key);
  if (xla_field == nullptr) {
    return InvalidArgument("No such compile option: '%s'", key);
  }
  if (xla::GetFlagStatus(key) == xla::FlagStatus::kDeprecated) {
    LOG(WARNING) << "Compile option '" << key
                 << "' is deprecated and will not be supported when 6 months "
                    "deprecation period ends. Check the flag description "
                    "for more details.";
  }
  xla::DebugOptions& debug_options =
      *executable_build_options.mutable_debug_options();
  const tsl::protobuf::Reflection* reflection = debug_options.GetReflection();
  if (reflection == nullptr) {
    return InvalidArgument(
        "No reflection object associated with xla::DebugOptions.");
  }
  if (xla_field->is_repeated()) {
    debug_options.GetReflection()->ClearField(&debug_options, xla_field);
  }
  if (std::holds_alternative<std::string>(value)) {
    return ApplyOptionFromString(xla_field, std::get<std::string>(value));
  }
  switch (xla_field->type()) {
    case tsl::protobuf::FieldDescriptor::TYPE_BOOL: {
      if (std::holds_alternative<bool>(value)) {
        return ApplyBoolOption(xla_field, std::get<bool>(value), debug_options);
      }
      break;
    }
    case tsl::protobuf::FieldDescriptor::TYPE_INT32: {
      if (std::holds_alternative<int64_t>(value)) {
        int64_t int64_value = std::get<int64_t>(value);
        if (int64_value >= std::numeric_limits<int32_t>::min() &&
            int64_value <= std::numeric_limits<int32_t>::max()) {
          return ApplyInt32Option(xla_field, static_cast<int32_t>(int64_value),
                                  debug_options);
        }
      }
      break;
    }
    case tsl::protobuf::FieldDescriptor::TYPE_INT64: {
      if (std::holds_alternative<int64_t>(value)) {
        return ApplyInt64Option(xla_field, std::get<int64_t>(value),
                                debug_options);
      }
      break;
    }
    case tsl::protobuf::FieldDescriptor::TYPE_FLOAT: {
      if (std::holds_alternative<double>(value)) {
        double double_value = std::get<double>(value);
        if (double_value >= std::numeric_limits<float>::lowest() &&
            double_value <= std::numeric_limits<float>::max()) {
          return ApplyFloatOption(xla_field, static_cast<float>(double_value),
                                  debug_options);
        }
      }
      break;
    }
    case tsl::protobuf::FieldDescriptor::TYPE_DOUBLE: {
      if (std::holds_alternative<double>(value)) {
        return ApplyFloatOption(xla_field, std::get<double>(value),
                                debug_options);
      }
      break;
    }
    case tsl::protobuf::FieldDescriptor::TYPE_ENUM: {
      if (std::holds_alternative<int64_t>(value)) {
        return ApplyEnumOption(xla_field, std::get<int64_t>(value),
                               debug_options);
      }
      break;
    }
    default:
      break;
  }
  return InvalidArgument(
      "While setting option %s, '%s' is not a valid %s value.", key,
      std::visit([](auto&& arg) { return absl::StrCat(arg); }, value),
      xla_field->type_name());
}

absl::Status CompileOptions::ApplyAllOptionOverrides() {
  for (auto& option : env_option_overrides) {
    ABSL_RETURN_IF_ERROR(ApplyOption(option.first, option.second));
  }
  return absl::OkStatus();
}

absl::Status ApplyOptionFromSingleString(
    const tsl::protobuf::FieldDescriptor* field, const std::string& value,
    xla::DebugOptions& debug_options) {
  switch (field->type()) {
    case tsl::protobuf::FieldDescriptor::TYPE_STRING:
      return ApplyStringOption(field, value, debug_options);
    case tsl::protobuf::FieldDescriptor::TYPE_INT32: {
      int32_t int_value;
      if (absl::SimpleAtoi(value, &int_value)) {
        return ApplyInt32Option(field, int_value, debug_options);
      }
      break;
    }
    case tsl::protobuf::FieldDescriptor::TYPE_INT64: {
      int64_t int_value;
      if (absl::SimpleAtoi(value, &int_value)) {
        return ApplyInt64Option(field, int_value, debug_options);
      }
      break;
    }
    case tsl::protobuf::FieldDescriptor::TYPE_FLOAT: {
      float float_value;
      if (absl::SimpleAtof(value, &float_value)) {
        return ApplyFloatOption(field, float_value, debug_options);
      }
      break;
    }
    case tsl::protobuf::FieldDescriptor::TYPE_DOUBLE: {
      double double_value;
      if (absl::SimpleAtod(value, &double_value)) {
        return ApplyDoubleOption(field, double_value, debug_options);
      }
      break;
    }
    case tsl::protobuf::FieldDescriptor::TYPE_BOOL: {
      if (value == "True" || value == "False") {
        return ApplyBoolOption(field, value == "True", debug_options);
      }
      break;
    }
    case tsl::protobuf::FieldDescriptor::TYPE_ENUM: {
      int int_value;
      if (absl::SimpleAtoi(value, &int_value)) {
        return ApplyEnumOption(field, int_value, debug_options);
      }
      auto enum_desc = field->enum_type()->FindValueByName(value);
      if (enum_desc != nullptr) {
        return ApplyEnumOption(field, enum_desc, debug_options);
      }
      break;
    }
    default:
      break;
  }
  return InvalidArgument(
      "While setting option %s, '%s' is not a valid %s value.", field->name(),
      value, field->type_name());
}

absl::Status CompileOptions::ApplyOptionFromString(
    const tsl::protobuf::FieldDescriptor* field, const std::string& value) {
  if (!field->is_repeated()) {
    return ApplyOptionFromSingleString(
        field, value, *executable_build_options.mutable_debug_options());
  }
  if (value.empty()) {
    return absl::OkStatus();
  }
  for (const auto& v : absl::StrSplit(value, ',')) {
    ABSL_RETURN_IF_ERROR(ApplyOptionFromSingleString(
        field, std::string(v),
        *executable_build_options.mutable_debug_options()));
  }
  return absl::OkStatus();
}

void PjRtExecutableInterface::AddRef() {
  tsl::NoCfiCall(vtable->inc_ref, this);
}

void PjRtExecutableInterface::DropRef() {
  tsl::NoCfiCall(vtable->dec_ref, this);
}

int PjRtExecutableInterface::num_replicas() const {
  if (const auto* cpp = down_cast<PjRtExecutable>()) {
    return cpp->num_replicas();
  }
  LOG(FATAL) << "num_replicas is not supported.";
}

int PjRtExecutableInterface::num_partitions() const {
  if (const auto* cpp = down_cast<PjRtExecutable>()) {
    return cpp->num_partitions();
  }
  LOG(FATAL) << "num_partitions is not supported.";
}

int64_t PjRtExecutableInterface::SizeOfGeneratedCodeInBytes() const {
  if (const auto* cpp = down_cast<PjRtExecutable>()) {
    return cpp->SizeOfGeneratedCodeInBytes();
  }
  LOG(FATAL) << "SizeOfGeneratedCodeInBytes is not supported.";
}

absl::string_view PjRtExecutableInterface::name() const {
  if (const auto* cpp = down_cast<PjRtExecutable>()) {
    return cpp->name();
  }
  LOG(FATAL) << "name is not supported.";
}

absl::StatusOr<std::shared_ptr<HloModule>>
PjRtExecutableInterface::GetHloModule() const {
  if (const auto* cpp = down_cast<PjRtExecutable>()) {
    return cpp->GetHloModule();
  }
  return absl::UnimplementedError("GetHloModule is not supported.");
}

absl::StatusOr<std::vector<std::shared_ptr<HloModule>>>
PjRtExecutableInterface::GetHloModules() const {
  if (const auto* cpp = down_cast<PjRtExecutable>()) {
    return cpp->GetHloModules();
  }
  return absl::UnimplementedError("GetHloModules is not supported.");
}

std::optional<HloModuleProto> PjRtExecutableInterface::GetUnoptimizedHloModule()
    const {
  if (const auto* cpp = down_cast<PjRtExecutable>()) {
    return cpp->GetUnoptimizedHloModule();
  }
  return std::nullopt;
}

absl::StatusOr<std::vector<Shape>> PjRtExecutableInterface::GetOutputShapes()
    const {
  if (const auto* cpp = down_cast<PjRtExecutable>()) {
    return cpp->GetOutputShapes();
  }
  return absl::UnimplementedError("GetOutputShapes is not supported.");
}

absl::StatusOr<std::vector<std::vector<PrimitiveType>>>
PjRtExecutableInterface::GetOutputElementTypes() const {
  if (const auto* cpp = down_cast<PjRtExecutable>()) {
    return cpp->GetOutputElementTypes();
  }
  return absl::UnimplementedError("GetOutputElementTypes is not supported.");
}

absl::StatusOr<std::vector<std::vector<DimensionVector>>>
PjRtExecutableInterface::GetOutputDimensions() const {
  if (const auto* cpp = down_cast<PjRtExecutable>()) {
    return cpp->GetOutputDimensions();
  }
  return absl::UnimplementedError("GetOutputDimensions is not supported.");
}

absl::StatusOr<std::vector<std::shared_ptr<const PjRtLayout>>>
PjRtExecutableInterface::GetParameterLayouts() const {
  if (const auto* cpp = down_cast<PjRtExecutable>()) {
    return cpp->GetParameterLayouts();
  }
  return absl::UnimplementedError("GetParameterLayouts is not supported.");
}

absl::StatusOr<std::vector<std::shared_ptr<const PjRtLayout>>>
PjRtExecutableInterface::GetOutputLayouts() const {
  if (const auto* cpp = down_cast<PjRtExecutable>()) {
    return cpp->GetOutputLayouts();
  }
  return absl::UnimplementedError("GetOutputLayouts is not supported.");
}

absl::StatusOr<std::vector<std::vector<absl::string_view>>>
PjRtExecutableInterface::GetParameterMemoryKinds() const {
  if (const auto* cpp = down_cast<PjRtExecutable>()) {
    return cpp->GetParameterMemoryKinds();
  }
  return absl::UnimplementedError("GetParameterMemoryKinds is not supported.");
}

absl::StatusOr<std::vector<std::vector<absl::string_view>>>
PjRtExecutableInterface::GetOutputMemoryKinds() const {
  if (const auto* cpp = down_cast<PjRtExecutable>()) {
    return cpp->GetOutputMemoryKinds();
  }
  return absl::UnimplementedError("GetOutputMemoryKinds is not supported.");
}

std::optional<std::vector<OpSharding>>
PjRtExecutableInterface::GetParameterShardings() const {
  if (const auto* cpp = down_cast<PjRtExecutable>()) {
    return cpp->GetParameterShardings();
  }
  return std::nullopt;
}

std::optional<std::vector<OpSharding>>
PjRtExecutableInterface::GetOutputShardings() const {
  if (const auto* cpp = down_cast<PjRtExecutable>()) {
    return cpp->GetOutputShardings();
  }
  return std::nullopt;
}

absl::StatusOr<CompiledMemoryStats>
PjRtExecutableInterface::GetCompiledMemoryStats() const {
  if (const auto* cpp = down_cast<PjRtExecutable>()) {
    return cpp->GetCompiledMemoryStats();
  }
  return absl::UnimplementedError("GetCompiledMemoryStats is not supported.");
}

absl::StatusOr<absl::flat_hash_map<std::string, PjRtValueType>>
PjRtExecutableInterface::GetCostAnalysis() const {
  if (const auto* cpp = down_cast<PjRtExecutable>()) {
    return cpp->GetCostAnalysis();
  }
  return absl::UnimplementedError("GetCostAnalysis is not supported.");
}

absl::StatusOr<std::string> PjRtExecutableInterface::SerializeExecutable()
    const {
  if (const auto* cpp = down_cast<PjRtExecutable>()) {
    return cpp->SerializeExecutable();
  }
  return absl::UnimplementedError("SerializeExecutable is not supported.");
}

absl::StatusOr<std::unique_ptr<PjRtExecutableAbiVersion>>
PjRtExecutableInterface::GetAbiVersion() const {
  if (const auto* cpp = down_cast<PjRtExecutable>()) {
    return cpp->GetAbiVersion();
  }
  return absl::UnimplementedError("GetAbiVersion is not supported.");
}

absl::StatusOr<std::string> PjRtExecutableInterface::FingerprintExecutable()
    const {
  if (const auto* cpp = down_cast<PjRtExecutable>()) {
    return cpp->FingerprintExecutable();
  }
  return absl::UnimplementedError("FingerprintExecutable is not supported.");
}

absl::StatusOr<struct CompileOptions>
PjRtExecutableInterface::GetCompileOptions() const {
  if (const auto* cpp = down_cast<PjRtExecutable>()) {
    return cpp->GetCompileOptions();
  }
  return absl::UnimplementedError("GetCompileOptions is not supported.");
}

void* PjRtExecutable::GetOrCreateUserDataImpl(PJRT_Executable* executable,
                                              const void* key,
                                              void* (*create)(PJRT_Executable*),
                                              CApiDtor dtor) {
  auto* self = static_cast<PjRtExecutable*>(executable);
  {
    absl::MutexLock lock(self->user_data_mu_);
    for (const auto& [k, v] : self->user_data_) {
      if (k == key) {
        return v.data;
      }
    }
  }
  if (create == nullptr) {
    return nullptr;
  }
  void* created = tsl::NoCfiCall(create, executable);
  if (created == nullptr) {
    return nullptr;
  }
  void* existing = nullptr;
  {
    absl::MutexLock lock(self->user_data_mu_);
    for (const auto& [k, v] : self->user_data_) {
      if (k == key) {
        existing = v.data;
        break;
      }
    }
    if (existing == nullptr) {
      self->user_data_.emplace_back(key, UserData{created, dtor});
      return created;
    }
  }
  if (dtor != nullptr) {
    tsl::NoCfiCall(dtor, created);
  }
  return existing;
}

/*static*/ const PJRT_Executable_FunctionTable
    PjRtExecutable::kExecutableVtable = {
        /*struct_size=*/PJRT_Executable_FunctionTable_STRUCT_SIZE,
        /*extension_start=*/nullptr,
        /*instance_struct_size=*/PJRT_Executable_STRUCT_SIZE,
        /*inc_ref=*/
        +[](PJRT_Executable* executable) {
          static_cast<PjRtExecutable*>(executable)->AddRef();
        },
        /*dec_ref=*/
        +[](PJRT_Executable* executable) {
          static_cast<PjRtExecutable*>(executable)->DropRef();
        },
        /*get_or_create_user_data=*/&PjRtExecutable::GetOrCreateUserDataImpl,
};

PjRtExecutable::PjRtExecutable() { vtable = &kExecutableVtable; }

PjRtExecutable::~PjRtExecutable() {
  std::vector<std::pair<const void*, UserData>> user_data;
  {
    absl::MutexLock lock(user_data_mu_);
    user_data.swap(user_data_);
  }
  for (auto& [key, value] : user_data) {
    if (value.dtor != nullptr && value.data != nullptr) {
      tsl::NoCfiCall(value.dtor, value.data);
    }
  }
}

}  // namespace xla
