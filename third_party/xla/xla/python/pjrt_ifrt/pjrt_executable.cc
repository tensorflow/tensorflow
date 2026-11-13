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

#include "xla/python/pjrt_ifrt/pjrt_executable.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/vlog_is_on.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/cord.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Types.h"
#include "xla/custom_options.h"
#include "xla/ffi/execution_context.h"
#include "xla/ffi/type_registry.h"
#include "xla/future.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/translate/mhlo_to_hlo/type_to_shape.h"
#include "xla/hlo/utils/hlo_sharding_util.h"
#include "xla/layout.h"
#include "xla/pjrt/host_callback.h"
#include "xla/pjrt/layout_mode.h"
#include "xla/pjrt/maybe_owning_mlir_module.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/pjrt_layout.h"
#include "xla/pjrt/pjrt_relocatable.h"
#include "xla/pjrt/utils.h"
#include "xla/python/ifrt/array.h"
#include "xla/python/ifrt/attribute_map.h"
#include "xla/python/ifrt/bundle.h"
#include "xla/python/ifrt/client_impl_util.h"
#include "xla/python/ifrt/custom_options_util.h"
#include "xla/python/ifrt/device_list.h"
#include "xla/python/ifrt/dtype.h"
#include "xla/python/ifrt/executable.h"
#include "xla/python/ifrt/host_callback.h"
#include "xla/python/ifrt/layout.h"
#include "xla/python/ifrt/memory.h"
#include "xla/python/ifrt/rtti.h"
#include "xla/python/ifrt/serdes_version.h"
#include "xla/python/ifrt/serdes_week_4_old_version_accessor.h"
#include "xla/python/ifrt/shape.h"
#include "xla/python/ifrt/sharding.h"
#include "xla/python/ifrt/user_context.h"
#include "xla/python/pjrt_ifrt/executable_metadata.pb.h"
#include "xla/python/pjrt_ifrt/gpu_xla_executable_abi_version.h"
#include "xla/python/pjrt_ifrt/pjrt_array.h"
#include "xla/python/pjrt_ifrt/pjrt_client.h"
#include "xla/python/pjrt_ifrt/pjrt_device.h"
#include "xla/python/pjrt_ifrt/pjrt_dtype.h"
#include "xla/python/pjrt_ifrt/pjrt_host_callback.h"
#include "xla/python/pjrt_ifrt/pjrt_layout.h"
#include "xla/python/pjrt_ifrt/pjrt_memory.h"
#include "xla/python/pjrt_ifrt/tpu_xla_executable_abi_version.h"
#include "xla/python/pjrt_ifrt/xla_compiler.h"
#include "xla/python/pjrt_ifrt/xla_executable_abi_version.h"
#include "xla/python/pjrt_ifrt/xla_executable_version.h"
#include "xla/python/pjrt_ifrt/xla_sharding.h"
#include "xla/runtime/device_id.h"
#include "xla/service/hlo.pb.h"
#include "xla/shape.h"
#include "xla/status_macros.h"
#include "xla/tsl/concurrency/future.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/protobuf.h"

namespace xla {
namespace ifrt {

namespace {

static const MemoryKind kDefaultMemoryKind("device");

absl::StatusOr<std::unique_ptr<XlaExecutableVersion>> GetXlaExecutableVersion(
    xla::PjRtExecutableInterface* pjrt_executable) {
  if (pjrt_executable == nullptr) {
    return absl::InvalidArgumentError("pjrt_executable must not be null.");
  }
  auto abi_version = pjrt_executable->GetAbiVersion();
  if (absl::IsUnimplemented(abi_version.status())) {
    // If the underlying PjRtExecutable does not implement GetAbiVersion (e.g.
    // CPU), return an XlaExecutableVersion without an ABI version so that
    // serialization and execution version queries still succeed.
    return std::make_unique<XlaExecutableVersion>();
  }
  ABSL_RETURN_IF_ERROR(abi_version.status());
  if (*abi_version == nullptr) {
    return absl::InvalidArgumentError(
        "PjRtExecutable returned null ABI version.");
  }
  uint64_t platform_id = (*abi_version)->platform_id();
  std::unique_ptr<XlaExecutableAbiVersion> xla_abi_version;
  if (platform_id == xla::TpuId()) {
    xla_abi_version = std::make_unique<xla::TpuXlaExecutableAbiVersion>(
        *std::move(abi_version));
  } else if (platform_id == xla::CudaId() || platform_id == xla::RocmId() ||
             platform_id == xla::OneapiId()) {
    xla_abi_version = std::make_unique<xla::GpuXlaExecutableAbiVersion>(
        *std::move(abi_version));
  } else {
    return absl::UnimplementedError(absl::StrCat(
        "Unsupported platform ID for XlaExecutableAbiVersion: ", platform_id));
  }
  return std::make_unique<XlaExecutableVersion>(platform_id,
                                                std::move(xla_abi_version));
}

// Returns a pair of flat lists of IFRT dtypes and shapes from XLA shapes
// extracted from an MLIR module's signature.
absl::StatusOr<std::pair<std::vector<DType>, std::vector<Shape>>>
GetDTypesAndShapes(absl::Span<const xla::Shape> mlir_module_xla_shapes) {
  std::vector<DType> dtypes;
  dtypes.reserve(mlir_module_xla_shapes.size());
  std::vector<Shape> shapes;
  shapes.reserve(mlir_module_xla_shapes.size());
  for (const xla::Shape& xla_shape : mlir_module_xla_shapes) {
    ABSL_ASSIGN_OR_RETURN(DType dtype, ToDType(xla_shape.element_type()));
    dtypes.push_back(dtype);
    if (dtype.kind() == DType::kToken) {
      // Token uses a scalar shape by convention.
      shapes.push_back(Shape({}));
    } else {
      ABSL_ASSIGN_OR_RETURN(Shape shape, Shape::Create(xla_shape.dimensions()));
      shapes.push_back(std::move(shape));
    }
  }
  return std::make_pair(std::move(dtypes), std::move(shapes));
}

// Returns a flat list of HLO shardings from the sharding information that a
// PjRt executable returns (a flat list of `OpSharding`s, with some special
// cases). Returns `std::nullopt` if the executable does not have sharding
// information.
absl::StatusOr<std::optional<std::vector<xla::HloSharding>>> GetHloShardings(
    const std::optional<std::vector<xla::OpSharding>>&
        pjrt_executable_op_shardings,
    absl::Span<const DType> dtypes, bool is_output) {
  if (!pjrt_executable_op_shardings.has_value()) {
    return std::nullopt;
  }
  std::vector<xla::HloSharding> hlo_shardings;
  if (is_output && dtypes.empty()) {
    // If the HLO module output is an empty tuple, the output sharding will have
    // a single element for the tuple as a special case. We allow this condition
    // by checking this condition specifically.
    if (pjrt_executable_op_shardings->size() != 1) {
      return FailedPrecondition(
          "HLO module output is an empty tuple, but the output sharding has "
          "%d elements",
          pjrt_executable_op_shardings->size());
    }
    return std::vector<xla::HloSharding>();
  }
  if (pjrt_executable_op_shardings->size() != dtypes.size()) {
    return FailedPrecondition(
        "Output shardings and dtypes have different sizes: %d vs. %d",
        pjrt_executable_op_shardings->size(), dtypes.size());
  }
  hlo_shardings.reserve(pjrt_executable_op_shardings->size());
  for (int i = 0; i < pjrt_executable_op_shardings->size(); ++i) {
    if (dtypes[i].kind() == DType::kToken) {
      // Token uses a fully replicated sharding by convention.
      hlo_shardings.push_back(xla::HloSharding::Replicate());
    } else {
      ABSL_ASSIGN_OR_RETURN(
          auto hlo_sharding,
          xla::HloSharding::FromProto((*pjrt_executable_op_shardings)[i]));
      if (hlo_sharding.UseNamedShardingLeaf()) {
        hlo_sharding = xla::HloSharding::V3ToV2Sharding(hlo_sharding);
      }
      hlo_shardings.push_back(hlo_sharding);
    }
  }
  return hlo_shardings;
}

// Returns a flat list of IFRT memory kinds from the memory kind information
// that a PjRt executable returns (per-module lists of memory kind strings).
// PjRt-IFRT always uses the first module's information.
absl::StatusOr<std::vector<MemoryKind>> GetMemoryKinds(
    const absl::StatusOr<std::vector<std::vector<absl::string_view>>>&
        pjrt_executable_memory_kinds,
    absl::Span<const DType> dtypes) {
  std::vector<MemoryKind> memory_kinds;
  // An unimplemented error is converted into all-default memory kinds.
  if (absl::IsUnimplemented(pjrt_executable_memory_kinds.status())) {
    memory_kinds.resize(/*size=*/dtypes.size(), /*value=*/kDefaultMemoryKind);
    return memory_kinds;
  }
  ABSL_RETURN_IF_ERROR(pjrt_executable_memory_kinds.status());
  if (pjrt_executable_memory_kinds->empty()) {
    return FailedPrecondition("No module found");
  }
  if (pjrt_executable_memory_kinds->front().size() != dtypes.size()) {
    return FailedPrecondition(
        "Memory kinds and dtypes have different sizes: %d vs. %d",
        pjrt_executable_memory_kinds->front().size(), dtypes.size());
  }
  memory_kinds.reserve(pjrt_executable_memory_kinds->front().size());
  for (int i = 0; i < pjrt_executable_memory_kinds->front().size(); ++i) {
    if (dtypes[i].kind() == DType::kToken) {
      // Token uses a device memory kind by convention.
      memory_kinds.push_back(kDefaultMemoryKind);
    } else {
      absl::string_view memory_kind = pjrt_executable_memory_kinds->front()[i];
      if (memory_kind.empty()) {
        memory_kinds.push_back(kDefaultMemoryKind);
      } else {
        memory_kinds.push_back(MemoryKind(memory_kind));
      }
    }
  }
  return memory_kinds;
}

// Makes IFRT shardings created from HLO shardings and memory kinds.
std::vector<ShardingRef> MakeShardings(
    absl::Span<const Shape> shapes,
    const std::optional<std::vector<xla::HloSharding>>& hlo_shardings,
    absl::Span<const MemoryKind> memory_kinds,
    const DeviceListRef& executable_devices) {
  std::vector<ShardingRef> shardings;
  shardings.reserve(memory_kinds.size());
  if (hlo_shardings.has_value()) {
    for (int i = 0; i < memory_kinds.size(); ++i) {
      shardings.push_back(ifrt::HloSharding::Create(
          executable_devices, memory_kinds[i], (*hlo_shardings)[i]));
    }
  } else if (executable_devices->size() == 1) {
    // Prefer SingleDeviceSharding over ConcreteEvenSharding, as it supports
    // more APIs, like IndexDomains().
    for (int i = 0; i < memory_kinds.size(); ++i) {
      shardings.push_back(ifrt::SingleDeviceSharding::Create(
          executable_devices->devices()[0], memory_kinds[i]));
    }
  } else {
    // Assume a traditional replication computation where tile shapes are the
    // same as global shapes.
    //
    // TODO(hyeontaek): Remove this branch once every output uses `HloSharding`.
    for (int i = 0; i < memory_kinds.size(); ++i) {
      shardings.push_back(ifrt::ConcreteEvenSharding::Create(
          executable_devices, memory_kinds[i],
          /*shape=*/shapes[i],
          /*shard_shape=*/shapes[i],
          /*is_fully_replicated=*/false));
    }
  }
  return shardings;
}

// Returns a flat list of layouts by combining layout modes and PjRt executable
// layouts.
// If any error other than an unimplemented error happens, returns
// `std::nullopt`. The layout will be determined at execute time.
//
// TODO(hyeontaek): Remove the nullopt path once obtaining layout modes and
// concrete layouts avoids HLO module serialization/deserialization and always
// succeeds.
absl::StatusOr<
    std::optional<std::vector<std::shared_ptr<const xla::PjRtLayout>>>>
GetLayouts(
    const absl::StatusOr<std::vector<std::shared_ptr<const xla::PjRtLayout>>>&
        pjrt_executable_layouts,
    absl::Span<const xla::LayoutMode> layout_modes) {
  // An unimplemented error is converted into all-default layouts.
  if (absl::IsUnimplemented(pjrt_executable_layouts.status())) {
    return std::vector<std::shared_ptr<const xla::PjRtLayout>>(
        /*size=*/layout_modes.size(), /*value=*/nullptr);
  }
  if (!pjrt_executable_layouts.ok()) {
    return std::nullopt;
  }
  std::vector<std::shared_ptr<const xla::PjRtLayout>> layouts;
  if (pjrt_executable_layouts->size() != layout_modes.size()) {
    return FailedPrecondition(
        "Layouts and layout modes have different sizes: %d vs. %d",
        pjrt_executable_layouts->size(), layout_modes.size());
  }
  layouts.reserve(pjrt_executable_layouts->size());
  for (int i = 0; i < pjrt_executable_layouts->size(); ++i) {
    if (layout_modes[i].mode == xla::LayoutMode::Mode::kDefault) {
      layouts.push_back(nullptr);
    } else {
      layouts.push_back(std::move((*pjrt_executable_layouts)[i]));
    }
  }
  return layouts;
}

// Returns a list of donatable input indices from the given MLIR module.
absl::StatusOr<std::vector<int>> GetDonatableInputIndicesFromMlirModule(
    mlir::ModuleOp module) {
  mlir::func::FuncOp main_func =
      module.lookupSymbol<mlir::func::FuncOp>("main");
  if (!main_func) {
    return absl::InvalidArgumentError("MLIR module must have a main function");
  }
  mlir::FunctionType func_type = main_func.getFunctionType();

  std::optional<mlir::TypeRange> arg_types;
  bool tupled_args = false;
  if (func_type.getNumInputs() == 1) {
    auto tuple_type = llvm::dyn_cast<mlir::TupleType>(func_type.getInput(0));
    if (tuple_type) {
      tupled_args = true;
      arg_types = tuple_type.getTypes();
    }
  }
  if (!arg_types.has_value()) {
    arg_types = func_type.getInputs();
  }

  std::vector<int> donatable_input_indices;
  for (const auto& [i, arg] : llvm::enumerate(*arg_types)) {
    const int index = tupled_args ? 0 : i;
    if (auto donor = main_func.getArgAttrOfType<mlir::BoolAttr>(
            index, "jax.buffer_donor");
        donor && donor.getValue()) {
      donatable_input_indices.push_back(index);
    } else if (main_func.getArgAttrOfType<mlir::IntegerAttr>(
                   index, "tf.aliasing_output")) {
      donatable_input_indices.push_back(index);
    }
  }
  return donatable_input_indices;
}

// Returns a flat list of parameter shapes from the given MLIR module.
absl::StatusOr<std::vector<xla::Shape>> ParameterShapesOfModule(
    mlir::ModuleOp module) {
  mlir::func::FuncOp main = module.lookupSymbol<mlir::func::FuncOp>("main");
  if (!main) {
    return InvalidArgument("MLIR module has no main function");
  }
  mlir::FunctionType type = main.getFunctionType();
  mlir::TypeRange arg_types = type.getInputs();
  if (type.getNumInputs() == 1) {
    if (auto tuple_type = llvm::dyn_cast<mlir::TupleType>(type.getInput(0))) {
      arg_types = tuple_type.getTypes();
    }
  }
  std::vector<xla::Shape> parameter_shapes;
  parameter_shapes.reserve(arg_types.size());
  for (mlir::Type arg_type : arg_types) {
    parameter_shapes.push_back(xla::TypeToShape(arg_type));
  }
  return parameter_shapes;
}

// Returns a list of result shapes from the given MLIR module.
absl::StatusOr<std::vector<xla::Shape>> ResultShapesOfModule(
    mlir::ModuleOp module) {
  mlir::func::FuncOp main = module.lookupSymbol<mlir::func::FuncOp>("main");
  if (!main) {
    return InvalidArgument("MLIR module has no main function");
  }
  mlir::FunctionType type = main.getFunctionType();
  std::vector<xla::Shape> result_shapes;
  result_shapes.reserve(type.getNumResults());
  for (unsigned i = 0; i < type.getNumResults(); ++i) {
    mlir::Type result_type = type.getResult(i);
    result_shapes.push_back(xla::TypeToShape(result_type));
  }
  return result_shapes;
}

// Gathers all `PjRtHostSendAndRecvLoadedHostCallback` from the given list of
// loaded host callbacks.
std::vector<PjRtHostSendAndRecvLoadedHostCallback*>
GatherHostSendAndRecvCallbacks(
    absl::Span<const tsl::RCReference<LoadedHostCallback>>
        loaded_host_callbacks) {
  std::vector<PjRtHostSendAndRecvLoadedHostCallback*>
      host_send_and_recv_callbacks;
  host_send_and_recv_callbacks.reserve(loaded_host_callbacks.size());
  // Gather all `PjRtLoadedHostCallback` separately, as each execution will
  // register `PjRtLoadedHostCallback` for host send and recv. All host
  // callbacks will be referenced by the executable and any pending execution to
  // guarantee the liveliness of host callbacks during executions.
  for (auto& loaded_host_callback : loaded_host_callbacks) {
    auto* host_send_and_recv_callback =
        dyn_cast<PjRtHostSendAndRecvLoadedHostCallback>(
            loaded_host_callback.get());
    if (host_send_and_recv_callback != nullptr) {
      host_send_and_recv_callbacks.push_back(host_send_and_recv_callback);
    }
  }
  return host_send_and_recv_callbacks;
}

// Gathers all `PjRtHloOutputLoadedHostCallback` from the given list of
// loaded host callbacks.
std::vector<PjRtHloOutputLoadedHostCallback*> GatherHloOutputCallbacks(
    absl::Span<const tsl::RCReference<LoadedHostCallback>>
        loaded_host_callbacks) {
  std::vector<PjRtHloOutputLoadedHostCallback*> hlo_output_callbacks;
  hlo_output_callbacks.reserve(loaded_host_callbacks.size());
  for (auto& loaded_host_callback : loaded_host_callbacks) {
    auto* hlo_output_callback =
        dyn_cast<PjRtHloOutputLoadedHostCallback>(loaded_host_callback.get());
    if (hlo_output_callback != nullptr) {
      hlo_output_callbacks.push_back(hlo_output_callback);
    }
  }
  return hlo_output_callbacks;
}

// Converts IFRT custom options to XLA custom options forwarded to the runtime.
// Options consumed by IFRT layers themselves are not forwarded.
xla::CustomOptions::Map ToCustomOptionsMap(const AttributeMap& attribute_map) {
  xla::CustomOptions::Map custom_options;
  attribute_map.ForEach([&](const std::string& name,
                            const AttributeMap::Value& value) {
    if (IsIfrtInternalCustomOption(name)) {
      return;
    }
    std::visit([&](const auto& v) { custom_options.insert({name, v.value}); },
               value);
  });
  return custom_options;
}

// Computes unsharded IFRT `Shape`s from per-shard XLA dimensions and optional
// HLO shardings.
absl::StatusOr<std::vector<Shape>> ComputeUnshardedShapes(
    absl::Span<const DType> dtypes,
    absl::Span<const xla::PrimitiveType> element_types,
    absl::Span<const xla::DimensionVector> shard_dimensions,
    const std::optional<std::vector<xla::HloSharding>>& hlo_shardings,
    bool is_portable) {
  std::vector<Shape> shapes;
  shapes.reserve(dtypes.size());
  for (size_t i = 0; i < dtypes.size(); ++i) {
    if (dtypes[i].kind() == DType::kToken) {
      shapes.push_back(Shape({}));
    } else if (!is_portable && hlo_shardings.has_value()) {
      xla::Shape shard_xla_shape(element_types[i], shard_dimensions[i]);
      xla::Shape global_xla_shape = xla::hlo_sharding_util::UntileShape(
          (*hlo_shardings)[i], shard_xla_shape);
      ABSL_ASSIGN_OR_RETURN(Shape shape,
                       Shape::Create(global_xla_shape.dimensions()));
      shapes.push_back(std::move(shape));
    } else {
      ABSL_ASSIGN_OR_RETURN(Shape shape, Shape::Create(shard_dimensions[i]));
      shapes.push_back(std::move(shape));
    }
  }
  return shapes;
}

}  // namespace

char PjRtCompatibleExecutable::ID = 0;
char PjRtCompatibleLoadedExecutable::ID = 0;
char PjRtExecutable::ID = 0;
char PjRtLoadedExecutable::ID = 0;

absl::StatusOr<ExecutableRef> PjRtExecutable::Create(
    xla::MaybeOwningMlirModule module, xla::CompileOptions compile_options,
    const xla::PjRtTopologyDescription& topology,
    xla::PjRtClient* compile_client,
    std::optional<std::vector<int>> outputs_bundle_slice_sizes) {
  const bool is_portable = compile_options.compile_portable_executable;

  // We have to do process the MLIR before the compile call, since the latter
  // will use the MLIR as scratch space, or possibly even deallocate it.
  ABSL_ASSIGN_OR_RETURN(
      std::vector<int> donatable_input_indices,
      GetDonatableInputIndicesFromMlirModule(module.mlir_module()));
  ABSL_ASSIGN_OR_RETURN(
      const std::vector<xla::Shape> mlir_module_parameter_xla_shapes,
      ParameterShapesOfModule(module.mlir_module()));
  ABSL_ASSIGN_OR_RETURN(const std::vector<xla::Shape> mlir_module_output_xla_shapes,
                   ResultShapesOfModule(module.mlir_module()));
  ABSL_ASSIGN_OR_RETURN(const std::vector<xla::LayoutMode> output_layout_modes,
                   GetOutputLayoutModes(module.mlir_module()));

  ABSL_ASSIGN_OR_RETURN(auto pjrt_executable,
                   PjRtCompile(std::move(compile_options), std::move(module),
                               topology, compile_client));

  ABSL_ASSIGN_OR_RETURN(auto parameter_dtypes_and_shapes,
                   GetDTypesAndShapes(mlir_module_parameter_xla_shapes));
  std::vector<DType> parameter_dtypes =
      std::move(parameter_dtypes_and_shapes.first);
  std::vector<Shape> parameter_shapes =
      std::move(parameter_dtypes_and_shapes.second);
  ABSL_ASSIGN_OR_RETURN(auto output_dtypes_and_shapes,
                   GetDTypesAndShapes(mlir_module_output_xla_shapes));
  std::vector<DType> output_dtypes = std::move(output_dtypes_and_shapes.first);
  std::vector<Shape> output_shapes = std::move(output_dtypes_and_shapes.second);
  ABSL_ASSIGN_OR_RETURN(
      std::optional<std::vector<xla::HloSharding>> output_hlo_shardings,
      GetHloShardings(pjrt_executable->GetOutputShardings(), output_dtypes,
                      /*is_output=*/true));

  ABSL_ASSIGN_OR_RETURN(
      std::vector<MemoryKind> output_memory_kinds,
      GetMemoryKinds(pjrt_executable->GetOutputMemoryKinds(), output_dtypes));

  ABSL_ASSIGN_OR_RETURN(
      std::optional<std::vector<std::shared_ptr<const xla::PjRtLayout>>>
          output_layouts,
      GetLayouts(pjrt_executable->GetOutputLayouts(), output_layout_modes));

  CommonMetadata common_metadata;
  common_metadata.is_portable = is_portable;
  common_metadata.donatable_input_indices = std::move(donatable_input_indices);
  common_metadata.parameter_dtypes = std::move(parameter_dtypes);
  common_metadata.parameter_shapes = std::move(parameter_shapes);
  common_metadata.output_dtypes = std::move(output_dtypes);
  common_metadata.output_shapes = std::move(output_shapes);
  common_metadata.output_hlo_shardings = std::move(output_hlo_shardings);
  common_metadata.output_memory_kinds = std::move(output_memory_kinds);
  common_metadata.output_layouts = std::move(output_layouts);
  common_metadata.outputs_bundle_slice_sizes =
      std::move(outputs_bundle_slice_sizes);

  return ExecutableRef(new PjRtExecutable(std::move(pjrt_executable),
                                          std::move(common_metadata)));
}

absl::StatusOr<ExecutableRef> PjRtExecutable::Create(
    xla::PjRtPhaseCompiler* phase_compiler,
    std::shared_ptr<const xla::PjRtRelocatable> entrypoint,
    std::vector<std::shared_ptr<const xla::PjRtRelocatable>> dependencies,
    xla::CompileOptions compile_options,
    const xla::PjRtTopologyDescription& topology,
    std::optional<std::vector<int>> outputs_bundle_slice_sizes) {
  if (phase_compiler == nullptr) {
    return absl::InvalidArgumentError("phase_compiler must not be null.");
  }
  if (entrypoint == nullptr) {
    return absl::InvalidArgumentError("entrypoint must not be null.");
  }
  const bool is_portable = compile_options.compile_portable_executable;

  // Since the following dimensions come from the compiled relocatable,
  // these are assumed to be already sharded.
  ABSL_ASSIGN_OR_RETURN(std::vector<xla::PrimitiveType> param_types,
                   entrypoint->GetParameterElementTypes());
  ABSL_ASSIGN_OR_RETURN(std::vector<xla::DimensionVector> param_dims,
                   entrypoint->GetParameterDimensions());
  ABSL_ASSIGN_OR_RETURN(std::vector<xla::PrimitiveType> output_types,
                   entrypoint->GetOutputElementTypes());
  ABSL_ASSIGN_OR_RETURN(std::vector<xla::DimensionVector> output_dims,
                   entrypoint->GetOutputDimensions());
  ABSL_ASSIGN_OR_RETURN(
      std::vector<std::shared_ptr<const xla::PjRtLayout>> output_layouts,
      entrypoint->GetOutputLayouts());

  // Create input indices.
  ABSL_ASSIGN_OR_RETURN((std::vector<std::pair<int64_t, int64_t>> aliases),
                   entrypoint->GetParameterOutputAliases());
  std::vector<int> donatable_input_indices;
  donatable_input_indices.reserve(aliases.size());
  for (const auto& [param_idx, output_idx] : aliases) {
    donatable_input_indices.push_back(static_cast<int>(param_idx));
  }

  ABSL_ASSIGN_OR_RETURN(xla::PjRtExecutableRef pjrt_executable,
                   phase_compiler->LinkRelocatables(
                       std::move(compile_options), topology,
                       std::move(entrypoint), std::move(dependencies)));

  // Construct unsharded output shapes and dtypes for metadata.
  std::vector<DType> output_dtypes;
  output_dtypes.reserve(output_types.size());
  for (xla::PrimitiveType elem_type : output_types) {
    ABSL_ASSIGN_OR_RETURN(DType dtype, ToDType(elem_type));
    output_dtypes.push_back(dtype);
  }
  ABSL_ASSIGN_OR_RETURN(
      std::optional<std::vector<xla::HloSharding>> output_hlo_shardings,
      GetHloShardings(pjrt_executable->GetOutputShardings(), output_dtypes,
                      /*is_output=*/true));
  ABSL_ASSIGN_OR_RETURN(
      std::vector<Shape> output_shapes,
      ComputeUnshardedShapes(output_dtypes, output_types, output_dims,
                             output_hlo_shardings, is_portable));

  // Construct unsharded parameter shapes and dtypes for metadata.
  std::vector<DType> param_dtypes;
  param_dtypes.reserve(param_types.size());
  for (xla::PrimitiveType elem_type : param_types) {
    ABSL_ASSIGN_OR_RETURN(DType dtype, ToDType(elem_type));
    param_dtypes.push_back(dtype);
  }
  ABSL_ASSIGN_OR_RETURN(
      std::optional<std::vector<xla::HloSharding>> param_hlo_shardings,
      GetHloShardings(pjrt_executable->GetParameterShardings(), param_dtypes,
                      /*is_output=*/false));
  ABSL_ASSIGN_OR_RETURN(std::vector<Shape> param_shapes,
                   ComputeUnshardedShapes(param_dtypes, param_types, param_dims,
                                          param_hlo_shardings, is_portable));

  ABSL_ASSIGN_OR_RETURN(
      std::vector<MemoryKind> output_memory_kinds,
      GetMemoryKinds(pjrt_executable->GetOutputMemoryKinds(), output_dtypes));

  CommonMetadata common_metadata;
  common_metadata.is_portable = is_portable;
  common_metadata.donatable_input_indices = std::move(donatable_input_indices);
  common_metadata.parameter_dtypes = std::move(param_dtypes);
  common_metadata.parameter_shapes = std::move(param_shapes);
  common_metadata.output_dtypes = std::move(output_dtypes);
  common_metadata.output_shapes = std::move(output_shapes);
  common_metadata.output_hlo_shardings = std::move(output_hlo_shardings);
  common_metadata.output_memory_kinds = std::move(output_memory_kinds);
  common_metadata.output_layouts =
      std::make_optional(std::move(output_layouts));
  common_metadata.outputs_bundle_slice_sizes =
      std::move(outputs_bundle_slice_sizes);

  return ExecutableRef(new PjRtExecutable(std::move(pjrt_executable),
                                          std::move(common_metadata)));
}

PjRtExecutable::PjRtExecutable(xla::PjRtExecutableRef pjrt_executable,
                               CommonMetadata common_metadata)
    : pjrt_executable_(std::move(pjrt_executable)),
      common_metadata_(std::move(common_metadata)) {
  pjrt_output_memory_kinds_.emplace_back();
  for (const MemoryKind& memory_kind : common_metadata_.output_memory_kinds) {
    pjrt_output_memory_kinds_.back().push_back(memory_kind.value());
  }
}

absl::StatusOr<std::optional<std::string>> PjRtExecutable::Fingerprint() const {
  return pjrt_executable_->FingerprintExecutable();
}

absl::StatusOr<std::string> PjRtExecutable::CommonMetadata::Serialize(
    xla::PjRtExecutableInterface* pjrt_executable) const {
  if (pjrt_executable != nullptr &&
      pjrt_executable->down_cast<xla::PjRtExecutable>() == nullptr) {
    return absl::UnimplementedError(
        "Serializing a non-C++ PjRtExecutableInterface is not supported.");
  }
  const SerDesVersion serdes_version = SerDesWeek4OldVersionAccessor::Get();

  SerializedXlaExecutableMetadata metadata;
  metadata.set_ifrt_version_number(serdes_version.version_number().value());
  metadata.set_runtime_name(PjRtClient::kRuntimeType);

  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<XlaExecutableVersion> xla_executable_version,
                   GetXlaExecutableVersion(pjrt_executable));
  ABSL_ASSIGN_OR_RETURN(SerializedXlaExecutableVersion serialized_executable_version,
                   xla_executable_version->ToProto(serdes_version));
  *metadata.mutable_executable_version() = serialized_executable_version;

  metadata.set_computation_name(pjrt_executable->name());

  absl::StatusOr<std::vector<std::vector<xla::DimensionVector>>>
      output_dimensions = pjrt_executable->GetOutputDimensions();

  // Encode output specs.
  for (int i = 0; i < output_dtypes.size(); ++i) {
    SerializedXlaExecutableMetadata::OutputSpec& output_spec =
        *metadata.add_output_specs();
    // Layout - only populate if it's not the default layout
    if (output_layouts.has_value() && (*output_layouts)[i] != nullptr) {
      auto pjrt_layout = PjRtLayout::Create((*output_layouts)[i]);
      ABSL_ASSIGN_OR_RETURN(*output_spec.mutable_layout(),
                       pjrt_layout->ToProto(serdes_version));
    }

    // Sharding
    if (output_hlo_shardings.has_value()) {
      *output_spec.mutable_op_sharding() = (*output_hlo_shardings)[i].ToProto();
    }

    // Memory kind
    output_spec.set_memory_kind(std::string(output_memory_kinds[i].value()));

    // Shape
    std::optional<Shape> shard_shape;
    {
      // Prefer the per-device output dimensions reported by the compiled
      // executable. This handles manual SPMD shardings (`{manual}` from
      // `shard_map`) and unevenly tiled shardings, where
      // `hlo_sharding_util::TileShape` would otherwise return the unsharded
      // global shape or fail its divisibility check.
      if (output_dtypes[i].kind() == DType::kToken) {
        shard_shape = output_shapes[i];
      } else if (output_dimensions.ok() && !output_dimensions->empty() &&
                 (*output_dimensions)[0].size() == output_dtypes.size()) {
        ABSL_ASSIGN_OR_RETURN(shard_shape,
                         Shape::Create((*output_dimensions)[0][i]));
      } else if (!output_hlo_shardings.has_value()) {
        shard_shape = output_shapes[i];
      } else {
        ABSL_ASSIGN_OR_RETURN(xla::PrimitiveType element_type,
                         ToPrimitiveType(output_dtypes[i]));
        xla::Shape xla_shape(element_type, output_shapes[i].dims());
        xla::Shape xla_shard_shape = xla::hlo_sharding_util::TileShape(
            (*output_hlo_shardings)[i], xla_shape);
        ABSL_ASSIGN_OR_RETURN(shard_shape,
                         Shape::Create(xla_shard_shape.dimensions()));
      }
    }
    *output_spec.mutable_shard_shape() = shard_shape->ToProto(serdes_version);
    *output_spec.mutable_shape() = output_shapes[i].ToProto(serdes_version);

    // DType
    *output_spec.mutable_dtype() = output_dtypes[i].ToProto(serdes_version);
  }

  // Get parameter specs.
  const std::optional<std::vector<xla::OpSharding>> parameter_shardings =
      pjrt_executable->GetParameterShardings();
  // TODO(skye): add API for getting number of parameters, so we don't need this
  // convoluted logic that potentially results in setting num_parameters = 0.
  uint64_t num_parameters;
  std::vector<std::shared_ptr<const xla::PjRtLayout>> parameter_layouts;
  if (auto maybe_layouts = pjrt_executable->GetParameterLayouts();
      maybe_layouts.ok()) {
    num_parameters = maybe_layouts->size();
    parameter_layouts = *std::move(maybe_layouts);
  } else if (absl::IsUnimplemented(maybe_layouts.status())) {
    // An unimplemented error is converted into all-default layouts. This
    // happens when a parameter is a token or opaque. Since parameter layouts
    // are not load bearing in such a case (no custom layouts are expected to be
    // used), we can use a default layout. However, this should be fixed in both
    // PjRt and PjRt-IFRT so that token and opaque parameters can be used with
    // other parameters that have custom layouts.
    //
    // TODO(hyeontaek): Once parameter layouts are changed to use the IFRT
    // layout style (default layouts are not using concrete PjRt layouts),
    // extract parameters directly from StableHLO and avoid calling
    // `GetParameterLayouts()`.
    if (parameter_dtypes.has_value()) {
      num_parameters = parameter_dtypes->size();
    } else if (parameter_shardings.has_value()) {
      num_parameters = parameter_shardings->size();
    } else {
      num_parameters = 0;
    }
    parameter_layouts = std::vector<std::shared_ptr<const xla::PjRtLayout>>(
        /*size=*/num_parameters,
        /*value=*/nullptr);
  } else {
    return maybe_layouts.status();
  }
  if (parameter_shardings.has_value()) {
    if (parameter_shardings->size() != num_parameters) {
      return FailedPrecondition(
          "Parameter shardings have a different size from parameter layouts: "
          "%d vs. %d",
          parameter_shardings->size(), num_parameters);
    }
  }
  if (parameter_dtypes.has_value() != parameter_shapes.has_value()) {
    return FailedPrecondition(
        "Parameter dtypes and shapes must both be present or both be absent.");
  }
  if (parameter_dtypes.has_value()) {
    if (parameter_dtypes->size() != num_parameters) {
      return FailedPrecondition(
          "Parameter dtypes have a different size from parameters: %d vs. %d",
          parameter_dtypes->size(), num_parameters);
    }
    if (parameter_shapes->size() != num_parameters) {
      return FailedPrecondition(
          "Parameter shapes have a different size from parameters: %d vs. %d",
          parameter_shapes->size(), num_parameters);
    }
  }
  absl::flat_hash_set<int> donated_inputs_set(donatable_input_indices.begin(),
                                              donatable_input_indices.end());

  // Encode parameter specs.
  for (int i = 0; i < num_parameters; ++i) {
    SerializedXlaExecutableMetadata::ParameterSpec& parameter_spec =
        *metadata.add_parameter_specs();
    // Layout (nullptr means default layout)
    if (parameter_layouts[i] != nullptr) {
      auto pjrt_layout = PjRtLayout::Create(parameter_layouts[i]);
      ABSL_ASSIGN_OR_RETURN(*parameter_spec.mutable_layout(),
                       pjrt_layout->ToProto(serdes_version));
    }

    // Sharding
    if (parameter_shardings.has_value()) {
      ABSL_ASSIGN_OR_RETURN(auto hlo_sharding,
                       xla::HloSharding::FromProto(parameter_shardings->at(i)));
      if (hlo_sharding.UseNamedShardingLeaf()) {
        hlo_sharding = xla::HloSharding::V3ToV2Sharding(hlo_sharding);
      }
      *parameter_spec.mutable_op_sharding() = hlo_sharding.ToProto();
    }

    // Donated input
    bool is_donated = donated_inputs_set.contains(i);
    parameter_spec.set_donated_input(is_donated);

    // Shape and DType
    if (parameter_dtypes.has_value()) {
      *parameter_spec.mutable_dtype() =
          (*parameter_dtypes)[i].ToProto(serdes_version);
      *parameter_spec.mutable_shape() =
          (*parameter_shapes)[i].ToProto(serdes_version);
    }
  }

  metadata.set_portable(is_portable);

  if (outputs_bundle_slice_sizes.has_value()) {
    metadata.set_has_outputs_bundle_slice_sizes(true);
    metadata.mutable_outputs_bundle_slice_sizes()->Add(
        outputs_bundle_slice_sizes->begin(), outputs_bundle_slice_sizes->end());
  }

  // Write the metadata to a serialized executable string.
  std::string serialized_executable;
  {
    tsl::protobuf::io::StringOutputStream output_stream(&serialized_executable);
    if (!tsl::protobuf::util::SerializeDelimitedToZeroCopyStream(
            std::move(metadata), &output_stream)) {
      return absl::InternalError("Failed to serialize executable metadata.");
    }
  }

  // Get and write the serialized PjRt executable to string.
  ABSL_ASSIGN_OR_RETURN(std::string serialized_pjrt_executable,
                   pjrt_executable->SerializeExecutable());
  serialized_executable.append(std::move(serialized_pjrt_executable));

  return serialized_executable;
}

absl::StatusOr<std::pair<PjRtExecutable::CommonMetadata, absl::Cord>>
PjRtExecutable::CommonMetadata::Deserialize(
    const absl::Cord& serialized_executable,
    absl::FunctionRef<absl::Status(const ExecutableVersion& executable_version,
                                   const DeviceListRef& devices)>
        is_executable_version_compatible,
    const XlaDeserializeExecutableOptions& xla_deserialize_executable_options) {
  SerializedXlaExecutableMetadata metadata;
  tsl::protobuf::io::CordInputStream input_stream(&serialized_executable);
  if (!tsl::protobuf::util::ParseDelimitedFromZeroCopyStream(
          &metadata, &input_stream, nullptr)) {
    return absl::InvalidArgumentError(
        "Failed to parse SerializedXlaExecutableMetadata");
  }

  absl::Cord serialized_pjrt_executable = serialized_executable.Subcord(
      input_stream.ByteCount(),
      serialized_executable.size() - input_stream.ByteCount());

  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<xla::ifrt::XlaExecutableVersion> executable_version,
      xla::ifrt::XlaExecutableVersion::FromProto(
          metadata.executable_version()));
  if (xla_deserialize_executable_options.devices.has_value()) {
    auto executable_version_compatible = is_executable_version_compatible(
        *executable_version, *xla_deserialize_executable_options.devices);
    // Handle an `UnimplementedError` gracefully. PjRt-IFRT currently does not
    // track XLA executable versions.
    // TODO(hyeontaek): Remove this check and always forward the error once
    // PjRt-IFRT tracks XLA executable versions.
    if (!absl::IsUnimplemented(executable_version_compatible)) {
      ABSL_RETURN_IF_ERROR(executable_version_compatible);
    }
  } else {
    // Accept unspecified `devices` for now.
    // TODO(hyeontaek): Require all callers to specify `devices` and remove this
    // branch.
  }

  std::vector<int> donated_input_indices;
  std::optional<std::vector<DType>> parameter_dtypes;
  std::optional<std::vector<Shape>> parameter_shapes;
  if (metadata.parameter_specs().empty()) {
    parameter_dtypes.emplace();
    parameter_shapes.emplace();
  } else if (metadata.parameter_specs(0).has_dtype() &&
             metadata.parameter_specs(0).has_shape()) {
    parameter_dtypes.emplace();
    parameter_dtypes->reserve(metadata.parameter_specs_size());
    parameter_shapes.emplace();
    parameter_shapes->reserve(metadata.parameter_specs_size());
  }
  std::vector<DType> output_dtypes;
  std::vector<Shape> output_shapes;
  std::optional<std::vector<xla::HloSharding>> output_hlo_shardings;
  std::vector<MemoryKind> output_memory_kinds;
  std::optional<std::vector<std::shared_ptr<const xla::PjRtLayout>>>
      output_layouts;
  output_layouts.emplace();

  output_dtypes.reserve(metadata.output_specs_size());
  output_shapes.reserve(metadata.output_specs_size());
  output_memory_kinds.reserve(metadata.output_specs_size());
  output_layouts->reserve(metadata.output_specs_size());

  for (int i = 0; i < metadata.parameter_specs_size(); ++i) {
    const auto& parameter_spec = metadata.parameter_specs(i);
    if (parameter_spec.donated_input()) {
      donated_input_indices.push_back(i);
    }
    if (parameter_spec.has_dtype() != parameter_dtypes.has_value() ||
        parameter_spec.has_shape() != parameter_shapes.has_value()) {
      return absl::InvalidArgumentError(
          "All parameters must either have both dtype and shape, or neither.");
    }
    if (parameter_dtypes.has_value()) {
      ABSL_ASSIGN_OR_RETURN(DType dtype, DType::FromProto(parameter_spec.dtype()));
      parameter_dtypes->push_back(dtype);
      ABSL_ASSIGN_OR_RETURN(Shape shape, Shape::FromProto(parameter_spec.shape()));
      parameter_shapes->push_back(std::move(shape));
    }
  }

  for (const auto& output_spec : metadata.output_specs()) {
    ABSL_ASSIGN_OR_RETURN(auto dtype, DType::FromProto(output_spec.dtype()));
    output_dtypes.push_back(dtype);
    ABSL_ASSIGN_OR_RETURN(auto shape, Shape::FromProto(output_spec.shape()));
    output_shapes.push_back(std::move(shape));
    if (output_spec.has_op_sharding()) {
      if (!output_hlo_shardings.has_value()) {
        output_hlo_shardings.emplace();
        output_hlo_shardings->reserve(metadata.output_specs_size());
      }
      ABSL_ASSIGN_OR_RETURN(auto hlo_sharding,
                       xla::HloSharding::FromProto(output_spec.op_sharding()));
      output_hlo_shardings->push_back(std::move(hlo_sharding));
    } else {
      // TODO(hyeontaek): Remove this branch once every output uses
      // `HloSharding` as `output_spec.has_op_sharding()` would be always true.
      if (output_hlo_shardings.has_value()) {
        return absl::InvalidArgumentError(
            "All outputs must use either HloSharding or ConcreteEvenSharding, "
            "not a mix of the two.");
      }
    }
    if (output_spec.memory_kind().empty()) {
      output_memory_kinds.push_back(MemoryKind());
    } else {
      output_memory_kinds.push_back(MemoryKind(output_spec.memory_kind()));
    }
    if (output_spec.has_layout()) {
      ABSL_ASSIGN_OR_RETURN(auto layout, Layout::FromProto(output_spec.layout()));
      output_layouts->push_back(cast<PjRtLayout>(layout.get())->pjrt_layout());
    } else {
      output_layouts->push_back(nullptr);
    }
  }

  std::optional<std::vector<int>> outputs_bundle_slice_sizes;
  if (metadata.has_outputs_bundle_slice_sizes() ||
      !metadata.outputs_bundle_slice_sizes().empty()) {
    outputs_bundle_slice_sizes.emplace(
        metadata.outputs_bundle_slice_sizes().begin(),
        metadata.outputs_bundle_slice_sizes().end());
  }

  CommonMetadata common_metadata;
  common_metadata.is_portable = metadata.portable();
  common_metadata.donatable_input_indices = std::move(donated_input_indices);
  common_metadata.parameter_dtypes = std::move(parameter_dtypes);
  common_metadata.parameter_shapes = std::move(parameter_shapes);
  common_metadata.output_dtypes = std::move(output_dtypes);
  common_metadata.output_shapes = std::move(output_shapes);
  common_metadata.output_hlo_shardings = std::move(output_hlo_shardings);
  common_metadata.output_memory_kinds = std::move(output_memory_kinds);
  common_metadata.output_layouts = std::move(output_layouts);
  common_metadata.outputs_bundle_slice_sizes =
      std::move(outputs_bundle_slice_sizes);

  return std::make_pair(std::move(common_metadata),
                        std::move(serialized_pjrt_executable));
}

absl::StatusOr<std::string> PjRtExecutable::Serialize() const {
  return common_metadata_.Serialize(pjrt_executable_.get());
}

absl::StatusOr<LoadedExecutableRef> PjRtLoadedExecutable::Create(
    PjRtClient* client,
    std::shared_ptr<xla::PjRtLoadedExecutable> pjrt_loaded_executable,
    std::vector<tsl::RCReference<LoadedHostCallback>> loaded_host_callbacks,
    DeviceListRef executable_devices,
    PjRtExecutable::CommonMetadata common_metadata) {
  VLOG(3) << "PjRtLoadedExecutable::Create";

  return LoadedExecutableRef(new PjRtLoadedExecutable(
      client, std::move(pjrt_loaded_executable), std::move(executable_devices),
      std::move(loaded_host_callbacks), std::move(common_metadata)));
}

absl::StatusOr<LoadedExecutableRef> PjRtLoadedExecutable::Create(
    PjRtClient* client, xla::MaybeOwningMlirModule module,
    xla::CompileOptions compile_options,
    std::vector<tsl::RCReference<LoadedHostCallback>> loaded_host_callbacks,
    std::optional<std::vector<int>> outputs_bundle_slice_sizes,
    DeviceListRef executable_devices) {
  VLOG(3) << "PjRtLoadedExecutable::Create";
  if (VLOG_IS_ON(3)) {
    module.mlir_module().print(llvm::errs(),
                               mlir::OpPrintingFlags().useLocalScope());
    llvm::errs() << "\n";
  }
  VLOG(3) << compile_options.ToProto()->DebugString();

  const bool is_portable = compile_options.compile_portable_executable;
  // We have to do process the MLIR before the compile call, since the latter
  // will use the MLIR as scratch space, or possibly even deallocate it.
  ABSL_ASSIGN_OR_RETURN(
      std::vector<int> donatable_input_indices,
      GetDonatableInputIndicesFromMlirModule(module.mlir_module()));
  ABSL_ASSIGN_OR_RETURN(
      const std::vector<xla::Shape> mlir_module_parameter_xla_shapes,
      ParameterShapesOfModule(module.mlir_module()));
  ABSL_ASSIGN_OR_RETURN(const std::vector<xla::Shape> mlir_module_output_xla_shapes,
                   ResultShapesOfModule(module.mlir_module()));
  ABSL_ASSIGN_OR_RETURN(const std::vector<xla::LayoutMode> output_layout_modes,
                   GetOutputLayoutModes(module.mlir_module()));

  ABSL_ASSIGN_OR_RETURN(
      std::shared_ptr<xla::PjRtLoadedExecutable> pjrt_loaded_executable,
      client->pjrt_client()->CompileAndLoad(std::move(module),
                                            std::move(compile_options)));

  ABSL_ASSIGN_OR_RETURN(auto parameter_dtypes_and_shapes,
                   GetDTypesAndShapes(mlir_module_parameter_xla_shapes));
  std::vector<DType> parameter_dtypes =
      std::move(parameter_dtypes_and_shapes.first);
  std::vector<Shape> parameter_shapes =
      std::move(parameter_dtypes_and_shapes.second);
  ABSL_ASSIGN_OR_RETURN(auto output_dtypes_and_shapes,
                   GetDTypesAndShapes(mlir_module_output_xla_shapes));
  std::vector<DType> output_dtypes = std::move(output_dtypes_and_shapes.first);
  std::vector<Shape> output_shapes = std::move(output_dtypes_and_shapes.second);
  ABSL_ASSIGN_OR_RETURN(
      std::optional<std::vector<xla::HloSharding>> output_hlo_shardings,
      GetHloShardings(pjrt_loaded_executable->GetOutputShardings(),
                      output_dtypes, /*is_output=*/true));
  ABSL_ASSIGN_OR_RETURN(
      std::vector<MemoryKind> output_memory_kinds,
      GetMemoryKinds(pjrt_loaded_executable->GetOutputMemoryKinds(),
                     output_dtypes));
  ABSL_ASSIGN_OR_RETURN(
      std::optional<std::vector<std::shared_ptr<const xla::PjRtLayout>>>
          output_layouts,
      GetLayouts(pjrt_loaded_executable->GetOutputLayouts(),
                 output_layout_modes));

  PjRtExecutable::CommonMetadata common_metadata;
  common_metadata.is_portable = is_portable;
  common_metadata.donatable_input_indices = std::move(donatable_input_indices);
  common_metadata.parameter_dtypes = std::move(parameter_dtypes);
  common_metadata.parameter_shapes = std::move(parameter_shapes);
  common_metadata.output_dtypes = std::move(output_dtypes);
  common_metadata.output_shapes = std::move(output_shapes);
  common_metadata.output_hlo_shardings = std::move(output_hlo_shardings);
  common_metadata.output_memory_kinds = std::move(output_memory_kinds);
  common_metadata.output_layouts = std::move(output_layouts);
  common_metadata.outputs_bundle_slice_sizes =
      std::move(outputs_bundle_slice_sizes);

  return LoadedExecutableRef(new PjRtLoadedExecutable(
      client, std::move(pjrt_loaded_executable),
      is_portable ? DeviceListRef() : std::move(executable_devices),
      std::move(loaded_host_callbacks), std::move(common_metadata)));
}

PjRtLoadedExecutable::PjRtLoadedExecutable(
    PjRtClient* client,
    std::shared_ptr<xla::PjRtLoadedExecutable> pjrt_loaded_executable,
    DeviceListRef devices,
    std::vector<tsl::RCReference<LoadedHostCallback>> all_loaded_host_callbacks,
    PjRtExecutable::CommonMetadata common_metadata)
    : client_(client),
      pjrt_loaded_executable_(std::move(pjrt_loaded_executable)),
      devices_(std::move(devices)),
      addressable_devices_(devices_ != nullptr
                               ? devices_->AddressableDeviceList()->devices()
                               : absl::Span<Device* const>()),
      all_loaded_host_callbacks_(
          std::make_shared<std::vector<tsl::RCReference<LoadedHostCallback>>>(
              std::move(all_loaded_host_callbacks))),
      host_send_recv_callbacks_(
          GatherHostSendAndRecvCallbacks(*all_loaded_host_callbacks_)),
      host_hlo_output_callbacks_(
          GatherHloOutputCallbacks(*all_loaded_host_callbacks_)),
      common_metadata_(std::move(common_metadata)),
      user_context_(UserContextScope::current()) {
  if (devices_ != nullptr) {
    output_shardings_ = MakeShardings(
        common_metadata_.output_shapes,
        common_metadata_.is_portable ? std::nullopt
                                     : common_metadata_.output_hlo_shardings,
        common_metadata_.output_memory_kinds, devices_);
  }
  pjrt_output_memory_kinds_.emplace_back();
  for (const MemoryKind& memory_kind : common_metadata_.output_memory_kinds) {
    pjrt_output_memory_kinds_.back().push_back(memory_kind.value());
  }
}

PjRtLoadedExecutable::~PjRtLoadedExecutable() = default;

namespace {

// Helper to reconstitute a recovered PjRtArray from original array metadata and
// recovered buffers.
absl::StatusOr<tsl::RCReference<Array>> ReconstituteRecoveredArray(
    PjRtClient* client, const ArrayRef& orig_array,
    PjRtArray::PjRtBuffers buffers) {
  auto* orig_pjrt_array = cast<PjRtArray>(orig_array.get());
  std::shared_ptr<const xla::PjRtLayout> layout =
      orig_pjrt_array->pjrt_layout();
  UserContextScope user_context_scope(orig_pjrt_array->user_context());
  if (orig_pjrt_array->has_dynamic_shape()) {
    return PjRtArray::Create(client, orig_pjrt_array->dtype(),
                             orig_pjrt_array->dynamic_shape(),
                             orig_pjrt_array->shared_ptr_sharding(),
                             std::move(buffers), std::move(layout));
  }
  return PjRtArray::Create(client, orig_pjrt_array->dtype(),
                           orig_pjrt_array->shape(),
                           orig_pjrt_array->shared_ptr_sharding(),
                           std::move(buffers), std::move(layout));
}

// Collates recovered buffers from per-device futures into a single future of
// recovered Arrays.
tsl::Future<std::vector<ArrayRef>> CollateRecoveryFutures(
    PjRtClient* client, absl::Span<ArrayRef> args, tsl::Future<> status,
    std::vector<tsl::Future<std::vector<std::unique_ptr<PjRtBuffer>>>>
        pjrt_recovery_futures) {
  std::vector<ArrayRef> captured_args(args.begin(), args.end());
  return JoinFutures(absl::MakeSpan(pjrt_recovery_futures))
      .Map([client, captured_args = std::move(captured_args),
            status = std::move(status)](
               std::vector<std::vector<std::unique_ptr<PjRtBuffer>>>
                   per_device_recovered) -> tsl::Future<std::vector<ArrayRef>> {
        const int num_computations = per_device_recovered.size();
        std::vector<ArrayRef> recovered_arrays;
        for (size_t i = 0; i < captured_args.size(); ++i) {
          PjRtArray::PjRtBuffers buffers;
          for (int d = 0; d < num_computations; ++d) {
            if (i < per_device_recovered[d].size() &&
                per_device_recovered[d][i] != nullptr) {
              buffers.push_back(std::move(per_device_recovered[d][i]));
            }
          }
          if (!buffers.empty()) {
            if (buffers.size() != num_computations) {
              return absl::InternalError(absl::StrFormat(
                  "Inconsistent donation recovery for argument %d: recovered "
                  "on %d of %d addressable devices",
                  i, buffers.size(), num_computations));
            }
            if (recovered_arrays.empty()) {
              recovered_arrays.resize(captured_args.size());
            }
            ABSL_ASSIGN_OR_RETURN(recovered_arrays[i],
                             ReconstituteRecoveredArray(
                                 client, captured_args[i], std::move(buffers)));
          }
        }
        if (recovered_arrays.empty()) {
          return status.MapTo(std::vector<ArrayRef>{});
        }
        return recovered_arrays;
      });
}

}  // namespace

absl::StatusOr<PjRtLoadedExecutable::ExecuteResult>
PjRtLoadedExecutable::Execute(absl::Span<ArrayRef> args,
                              const ExecuteOptions& options,
                              std::optional<DeviceListRef> devices) {
  // TODO(hyeontaek): Check input sharding consistency.

  // Convert an Array vector into 2-level PjRtBuffer vectors, optionally copying
  // to new devices.
  std::vector<std::vector<PjRtBuffer*>> argument_handles;
  std::vector<std::unique_ptr<PjRtBuffer>> owned_buffers;

  int num_computations;
  const bool portable_execution = common_metadata_.is_portable;
  PjRtCompatibleDevice* portable_execution_device = nullptr;
  if (devices_ != nullptr && devices.has_value() &&
      (*devices == nullptr || **devices != *devices_)) {
    return InvalidArgument(
        "Cannot execute with devices that differ from the bound devices");
  }
  if (portable_execution) {
    const DeviceListRef& execution_devices =
        devices.has_value() ? *devices : devices_;
    if (execution_devices == nullptr || execution_devices->empty()) {
      return InvalidArgument("No devices provided for portable executable");
    }
    if (execution_devices->size() != 1) {
      return InvalidArgument(
          "Only single-shard portable execution is supported");
    }
    portable_execution_device =
        static_cast<PjRtDevice*>(execution_devices->devices().front());
    num_computations = 1;
  } else {
    if (devices_ == nullptr || devices_->empty()) {
      return InvalidArgument("No devices provided for executable");
    }
    num_computations = addressable_devices_.size();
  }
  argument_handles.resize(num_computations);
  for (int i = 0; i < num_computations; ++i) {
    argument_handles[i].reserve(args.size());
  }
  for (int i = 0; i < args.size(); ++i) {
    auto* pjrt_array = dyn_cast_or_null<PjRtCompatibleArray>(args[i].get());
    if (!pjrt_array) {
      return InvalidArgument(
          "Only PjRtCompatibleArray is supported, but argument %d is %s", i,
          args[i] ? args[i]->DebugString() : "null");
    }
    if (pjrt_array->IsDeleted()) {
      return InvalidArgument("Argument %d has already been deleted or donated",
                             i);
    }
    if (pjrt_array->pjrt_buffers().size() != num_computations) {
      return InvalidArgument(
          "Argument %d has %d buffers, but executable expects %d computations",
          i, static_cast<int>(pjrt_array->pjrt_buffers().size()),
          num_computations);
    }
    int j = 0;
    for (const auto& pjrt_buffer : pjrt_array->pjrt_buffers()) {
      argument_handles[j].push_back(pjrt_buffer.get());
      ++j;
    }
  }

  xla::ExecuteOptions opts;
  opts.launch_id = options.launch_id;
  opts.use_major_to_minor_data_layout_for_callbacks = true;
  opts.non_donatable_input_indices = options.non_donatable_input_indices;
  opts.execution_stream_id = options.execution_stream_id;
  opts.use_output_arena = false;
  if (options.custom_options.has_value()) {
    if (auto use_output_arena = options.custom_options->Get<bool>(
            std::string(PjRtCompatibleLoadedExecutable::kUseOutputArena));
        use_output_arena.ok()) {
      opts.use_output_arena = *use_output_arena;
    }
  }
  absl::StatusOr<absl::flat_hash_map<int, IncarnationId>> incarnations =
      client()->Incarnations();
  if (incarnations.ok()) {
    opts.incarnations = *std::move(incarnations);
  } else {
    VLOG(3) << "Unable to get incarnations: " << incarnations.status();
  }

  if (options.custom_options.has_value()) {
    auto call_location = options.custom_options->Get<std::string>(
        std::string(xla::ifrt::PjRtCompatibleLoadedExecutable::kCallLocation));
    if (call_location.ok()) {
      opts.call_location = *call_location;
    }
  }

  auto context = std::make_unique<xla::ExecuteContext>();
  auto platform_id = pjrt_loaded_executable_->client()->platform_id();
  auto ffi_callbacks = std::make_unique<xla::FfiLoadedHostCallbacks>();
  auto callbacks = std::make_unique<std::vector<void*>>();
  // Forward callbacks via FFI's ExecutionContext for CPU/GPU platforms only.
  if (platform_id == CpuId() || platform_id == CudaId() ||
      platform_id == RocmId() || platform_id == OneapiId()) {
    for (const auto& loaded_host_callback : *all_loaded_host_callbacks_) {
      auto* ffi_loaded_host_callback =
          dyn_cast<PjRtFfiLoadedHostCallback>(loaded_host_callback.get());
      if (ffi_loaded_host_callback != nullptr) {
        void* callback = ffi_loaded_host_callback->callable();
        callbacks->push_back(callback);
      }
    }
    // NOTE(dsuo): For now, check that either all or none of the host callbacks
    // are FFI callbacks. Otherwise, we have an error.
    // TODO(b/406585850): Improve how we determine when loaded host callbacks
    // are forwarded to ffi::ExecutionContext.
    if (!callbacks->empty() &&
        callbacks->size() != all_loaded_host_callbacks_->size()) {
      return InvalidArgument(
          "ifrt::LoadedHostCallbacks must either be all "
          "ifrt::PjRtFfiLoadedHostCallback or none.");
    }
    ffi_callbacks->callbacks = callbacks->data();
    ffi_callbacks->num_callbacks = callbacks->size();
    ffi::TypeRegistry::TypeId type_id(FfiLoadedHostCallbacks::id.type_id);
    CHECK_OK(context->ffi_context().Insert(type_id, ffi_callbacks.get()));
    opts.context = context.get();
  }

  if (options.custom_options.has_value()) {
    xla::CustomOptions::Map custom_options =
        ToCustomOptionsMap(*options.custom_options);
    if (!custom_options.empty()) {
      opts.custom_options =
          std::make_shared<const xla::CustomOptions>(std::move(custom_options));
    }
  }

  // When using host callbacks on CPU, we need to use synchronous dispatch to
  // avoid deadlocks with reentrant callbacks. Note that this option only
  // affects the CPU runtime.
  if (!all_loaded_host_callbacks_->empty()) {
    opts.execution_mode = xla::ExecuteOptions::ExecutionMode::kSynchronous;
  }

  std::unique_ptr<HostCallbackStates> host_callback_states;
  if (!host_send_recv_callbacks_.empty() ||
      !host_hlo_output_callbacks_.empty()) {
    host_callback_states = std::make_unique<HostCallbackStates>();
    for (int i = 0; i < num_computations; ++i) {
      auto& contexts = host_callback_states->contexts.emplace_back();
      auto& send_callbacks =
          host_callback_states->send_callbacks.emplace_back();
      auto& recv_callbacks =
          host_callback_states->recv_callbacks.emplace_back();

      for (const auto& host_send_recv_callback : host_send_recv_callbacks_) {
        contexts.push_back(CreateHostCallbackStateAndAppendSendRecvCallbacks(
            host_send_recv_callback->host_callback(),
            /*host_memory_for_device_manager=*/nullptr, send_callbacks,
            recv_callbacks, opts.use_major_to_minor_data_layout_for_callbacks));
      }
    }
    for (const auto& hlo_output_callback : host_hlo_output_callbacks_) {
      host_callback_states->hlo_output_callbacks.push_back(
          hlo_output_callback->hlo_output_callback());
    }
    opts.send_callbacks = host_callback_states->send_callbacks;
    opts.recv_callbacks = host_callback_states->recv_callbacks;
    opts.hlo_output_callbacks = host_callback_states->hlo_output_callbacks;
  }

  // Execute the computation.
  std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> pjrt_outputs;
  tsl::Future<> status;
  tsl::Future<std::vector<ArrayRef>> recovery_future;
  if (options.fill_recovery_future) {
    pjrt_outputs.reserve(num_computations);
    std::vector<tsl::Future<std::vector<std::unique_ptr<PjRtBuffer>>>>
        pjrt_recovery_futures;
    pjrt_recovery_futures.reserve(num_computations);
    if (portable_execution) {
      std::optional<tsl::Future<>> returned_pjrt_future;
      TF_RET_CHECK(portable_execution_device->IsAddressable());
      ABSL_ASSIGN_OR_RETURN(
          auto res,
          pjrt_loaded_executable_->ExecutePortableWithDonationRecovery(
              argument_handles.front(),
              portable_execution_device->pjrt_device(), opts,
              returned_pjrt_future));
      pjrt_outputs.push_back(std::move(res.output_buffers));
      status = *std::move(returned_pjrt_future);
      pjrt_recovery_futures.push_back(std::move(res.recovery_future));
    } else {
      std::vector<tsl::Future<>> returned_futures;
      returned_futures.reserve(num_computations);
      for (int i = 0; i < num_computations; ++i) {
        std::optional<tsl::Future<>> ret_fut;
        xla::PjRtDevice* pjrt_device =
            static_cast<PjRtDevice*>(addressable_devices_[i])->pjrt_device();
        ABSL_ASSIGN_OR_RETURN(
            auto res,
            pjrt_loaded_executable_->ExecuteShardedWithDonationRecovery(
                argument_handles[i], pjrt_device, opts, ret_fut));
        pjrt_outputs.push_back(std::move(res.output_buffers));
        returned_futures.push_back(*std::move(ret_fut));
        pjrt_recovery_futures.push_back(std::move(res.recovery_future));
      }
      status = JoinFutures(absl::MakeSpan(returned_futures));
    }
    recovery_future = CollateRecoveryFutures(client_, args, status,
                                             std::move(pjrt_recovery_futures));
  } else if (portable_execution) {
    std::optional<tsl::Future<>> returned_pjrt_future;
    TF_RET_CHECK(portable_execution_device->IsAddressable());
    ABSL_ASSIGN_OR_RETURN(
        std::vector<std::unique_ptr<PjRtBuffer>> single_device_pjrt_results,
        pjrt_loaded_executable_->ExecutePortable(
            argument_handles.front(), portable_execution_device->pjrt_device(),
            opts, returned_pjrt_future,
            /*fill_future=*/true));

    pjrt_outputs.push_back(std::move(single_device_pjrt_results));
    status = *std::move(returned_pjrt_future);
  } else {
    std::optional<std::vector<tsl::Future<>>> returned_pjrt_futures;
    returned_pjrt_futures.emplace();

    ABSL_ASSIGN_OR_RETURN(pjrt_outputs,
                     pjrt_loaded_executable_->Execute(argument_handles, opts,
                                                      returned_pjrt_futures));

    status = JoinFutures(absl::MakeSpan(*returned_pjrt_futures));
  }

  for (const int idx : common_metadata_.donatable_input_indices) {
    CHECK_GE(idx, 0);
    CHECK_LT(idx, args.size());
    if (!options.non_donatable_input_indices.contains(idx)) {
      args[idx]->Delete();
    }
  }

  if (!all_loaded_host_callbacks_->empty()) {
    // For host callbacks to work, returned futures must be supported so that we
    // can use the futures to extend the lifetime of the host callbacks until
    // the execution finishes.
    status.OnReady([all_loaded_host_callbacks = all_loaded_host_callbacks_,
                    host_callback_states = std::move(host_callback_states),
                    context = std::move(context),
                    ffi_callbacks = std::move(ffi_callbacks),
                    callbacks = std::move(callbacks)](absl::Status) mutable {
      all_loaded_host_callbacks.reset();
    });
  }

  // Convert 2-level PjRtBuffer vectors into an Array vector.
  std::vector<ArrayRef> outputs;
  // TODO(hyeontaek): Check output dtype/shape consistency with the actual
  // output.
  if (pjrt_outputs.size() != num_computations) {
    return FailedPrecondition(
        "Unexpected number of computations in outputs: %d vs. %d",
        pjrt_outputs.size(), num_computations);
  }
  const int num_outputs = pjrt_outputs.empty()
                              ? common_metadata_.output_dtypes.size()
                              : pjrt_outputs.front().size();
  if (num_outputs != common_metadata_.output_dtypes.size()) {
    return FailedPrecondition("Unexpected number of outputs: %d vs. %d",
                              num_outputs,
                              common_metadata_.output_dtypes.size());
  }
  outputs.reserve(num_outputs);
  // Single-device Shardings for portable execution. Outputs with the same
  // memory_kind shares the same Sharding object.
  absl::flat_hash_map<MemoryKind, ShardingRef> single_device_shardings;

  std::vector<std::shared_ptr<const xla::PjRtLayout>> layouts;
  layouts.reserve(num_outputs);
  if (common_metadata_.output_layouts.has_value()) {
    // TODO(hyeontaek): Once we can get `output_layouts_` reliably, only keep
    // this path.
    layouts = *common_metadata_.output_layouts;
  } else if (!pjrt_outputs.empty()) {
    for (int i = 0; i < num_outputs; ++i) {
      auto layout =
          common_metadata_.output_dtypes[i].kind() == xla::ifrt::DType::kToken
              ? std::make_shared<xla::PjRtLayout>(xla::Layout())
              : pjrt_outputs.front()[i]->layout();
      layouts.push_back(std::move(layout));
    }
  } else {
    auto maybe_layouts = GetOutputLayouts();
    // An unimplemented error is converted into all-default layouts.
    if (absl::IsUnimplemented(maybe_layouts.status())) {
      layouts.resize(/*size=*/num_outputs, /*value=*/nullptr);
    } else {
      ABSL_RETURN_IF_ERROR(maybe_layouts.status());
      layouts = *std::move(maybe_layouts);
    }
  }

  for (int i = 0; i < num_outputs; ++i) {
    PjRtArray::PjRtBuffers buffers;
    buffers.reserve(num_computations);
    const MemoryKind dst_memory_kind = common_metadata_.output_memory_kinds[i];

    for (int j = 0; j < num_computations; ++j) {
      if (j > 0) {
        if (auto memory_kind =
                MakeMemoryKindFromPjRtBuffer(pjrt_outputs[j][i].get());
            dst_memory_kind.value() != memory_kind.value()) {
          return FailedPrecondition(
              "Memory kind mismatch. Got sharding with memory kind '%v' and "
              "buffer with memory_kind '%v'",
              dst_memory_kind, memory_kind);
        }
      }
      buffers.push_back(
          std::shared_ptr<PjRtBuffer>(pjrt_outputs[j][i].release()));
    }
    std::optional<ShardingRef> sharding;
    if (output_shardings_.empty()) {
      if (auto it = single_device_shardings.find(dst_memory_kind);
          it == single_device_shardings.end()) {
        sharding = single_device_shardings
                       .insert({dst_memory_kind, SingleDeviceSharding::Create(
                                                     portable_execution_device,
                                                     dst_memory_kind)})
                       .first->second;
      } else {
        sharding = it->second;
      }
    } else {
      sharding = output_shardings_[i];
    }
    outputs.push_back(*PjRtArray::Create(
        client_, common_metadata_.output_dtypes[i],
        common_metadata_.output_shapes[i], *std::move(sharding),
        std::move(buffers), std::move(layouts[i])));
  }

  ExecuteResult result;
  if (options.fill_status) {
    result.status = status;
  }
  if (options.fill_recovery_future) {
    result.recovery_future = std::move(recovery_future);
  }
  result.outputs = std::move(outputs);
  return result;
}

absl::StatusOr<LoadedExecutable::ExecuteBundleResult>
PjRtLoadedExecutable::ExecuteBundle(absl::Span<BundleRef> args,
                                    const ExecuteOptions& options) {
  return xla::ifrt::LoadedExecutableExecuteBundle(
      this, args, options, common_metadata_.outputs_bundle_slice_sizes);
}

absl::StatusOr<std::optional<std::string>> PjRtLoadedExecutable::Fingerprint()
    const {
  absl::StatusOr<std::string> fingerprint =
      pjrt_loaded_executable_->FingerprintExecutable();
  if (fingerprint.ok()) {
    return {fingerprint.value()};
  }
  if (fingerprint.status().code() == absl::StatusCode::kUnimplemented) {
    // Return nullopt in case of unimplemented error.
    return std::nullopt;
  }
  return fingerprint.status();
}

absl::StatusOr<std::shared_ptr<const ExecutableVersion>>
PjRtLoadedExecutable::executable_version() const {
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<XlaExecutableVersion> xla_executable_version,
      GetXlaExecutableVersion(pjrt_loaded_executable_->GetExecutable()));
  return std::shared_ptr<const ExecutableVersion>(
      std::move(xla_executable_version));
}

absl::StatusOr<std::string> PjRtLoadedExecutable::Serialize() const {
  return common_metadata_.Serialize(pjrt_loaded_executable_->GetExecutable());
}

}  // namespace ifrt
}  // namespace xla
