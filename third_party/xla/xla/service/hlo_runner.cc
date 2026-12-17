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

#include "xla/service/hlo_runner.h"

#include <array>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "absl/log/die_if_null.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/escaping.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "google/protobuf/descriptor.h"
#include "google/protobuf/message.h"
#include "xla/executable_run_options.h"
#include "xla/future.h"
#include "xla/hlo/builder/xla_computation.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/layout.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/pjrt/host_memory_spaces.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/runtime/device_id.h"
#include "xla/service/computation_layout.h"
#include "xla/service/device_assignment.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/hlo_runner_interface.h"
#include "xla/shape_layout.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/tsl/concurrency/future.h"
#include "xla/tsl/lib/io/random_inputstream.h"
#include "xla/tsl/lib/io/zlib_compression_options.h"
#include "xla/tsl/lib/io/zlib_inputstream.h"
#include "xla/tsl/lib/io/zlib_outputbuffer.h"
#include "xla/tsl/lib/strings/proto_serialization.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/file_system.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "tsl/platform/fingerprint.h"
#include "tsl/platform/path.h"
#include "tsl/platform/tstring.h"

namespace xla {

namespace {

absl::Status SanityCheckParameterLayouts(
    const absl::Span<const ShapeLayout> layouts) {
  bool has_nested_tuples =
      absl::c_any_of(layouts, [](const auto& shape_layout) {
        return ShapeUtil::IsNestedTuple(shape_layout.shape());
      });
  if (has_nested_tuples) {
    return InvalidArgument(
        "PJRT does not support nested tuples as input parameters");
  }
  int num_tuples = absl::c_count_if(layouts, [](const auto& shape_layout) {
    return shape_layout.shape().IsTuple();
  });
  if (num_tuples > 1) {
    return InvalidArgument(
        "PJRT does not support more than one tuple as input parameters"
        " (found %d tuples)",
        num_tuples);
  }
  if (num_tuples == 1 && num_tuples != layouts.size()) {
    return InvalidArgument(
        "PJRT does not support mixing tuples and non-tuples as input "
        "parameters (found 1 tuple out of %d arguments)",
        layouts.size());
  }
  return absl::OkStatus();
}

absl::StatusOr<bool> MustFlattenInputTuple(
    const absl::Span<const ShapeLayout> layouts) {
  ABSL_RETURN_IF_ERROR(SanityCheckParameterLayouts(layouts));
  // Strictly, we only need to flatten tuples with mixed host/device leaves
  // because mixed host/device PjRtBuffer's are not supported.
  // However, splitting all tuples makes the code simpler and is the way
  // PJRT is commonly used by JAX.
  return layouts.size() == 1 && layouts[0].shape().IsTuple();
}

absl::StatusOr<std::vector<Layout>> FlattenedParameterLayouts(
    const absl::Span<const ShapeLayout> layouts) {
  std::vector<Layout> result;
  for (const ShapeLayout& layout : layouts) {
    ABSL_RETURN_IF_ERROR(ShapeUtil::ForEachSubshapeWithStatus(
        layout.shape(),
        [&result](const Shape& subshape,
                  const ShapeIndex& index) -> absl::Status {
          if (subshape.IsTuple()) {
            return absl::OkStatus();
          }
          if (!subshape.IsArray()) {
            return absl::UnimplementedError(
                absl::StrFormat("FlattenedParameterLayouts doesn't support "
                                "token or opaque parameters (got: %s)",
                                subshape.ToString(true)));
          }
          if (!subshape.has_layout()) {
            return absl::InvalidArgumentError(absl::StrFormat(
                "FlattenedParameterLayouts can only be called after all "
                "parameters have layouts assigned (got: %s)",
                subshape.ToString(true)));
          }
          result.push_back(subshape.layout());
          return absl::OkStatus();
        }));
  }
  return result;
}

ExecuteOptions UpdateOrCreateDefaultExecuteOptions(
    const HloRunnerInterface::ReplicatedExecuteOptions&
        replicated_execute_options,
    std::optional<ExecuteOptions> in_options = std::nullopt) {
  // If a setting is not specified in execute_options, try to get it from the
  // ReplicatedExecuteOptions. If that is not specified, fall back to a
  // HloRunner-specific default value (or leave the setting untouched).

  ExecuteOptions out_options;
  if (!in_options.has_value()) {
    // Use the seed from ReplicatedExecuteOptions if specified.
    out_options.seed = replicated_execute_options.seed;
  } else {
    out_options = *in_options;
  }
  if (out_options.hlo_output_callbacks.empty()) {
    out_options.hlo_output_callbacks =
        replicated_execute_options.hlo_output_callbacks;
  }

  // Always enable strict shape checking.
  out_options.strict_shape_checking = true;
  return out_options;
}

inline GlobalDeviceId DeviceIdForInvocation(
    const DeviceAssignment& device_assignment, const int64_t i) {
  const int64_t computation_count = device_assignment.computation_count();
  return GlobalDeviceId(
      device_assignment(i / computation_count, i % computation_count));
}

absl::StatusOr<DeviceAssignment> GetStaticDeviceAssignmentOrComputeDefault(
    const HloModule& module, PjRtClient& client) {
  if (module.config().has_static_device_assignment()) {
    return module.config().static_device_assignment();
  }
  return client.GetDefaultDeviceAssignment(module.config().replica_count(),
                                           module.config().num_partitions());
}

std::vector<PjRtBuffer*> BufferVecToPointerVec(
    const absl::Span<const std::unique_ptr<PjRtBuffer>> buffer) {
  std::vector<PjRtBuffer*> argument_ptrs;
  argument_ptrs.resize(buffer.size());
  for (int i = 0; i < buffer.size(); ++i) {
    argument_ptrs[i] = buffer[i].get();
  }

  return argument_ptrs;
}

std::vector<std::vector<PjRtBuffer*>> BufferMatToPointerMat(
    const absl::Span<const std::vector<std::unique_ptr<PjRtBuffer>>> buffer) {
  std::vector<std::vector<PjRtBuffer*>> argument_ptrs;
  argument_ptrs.reserve(buffer.size());
  for (int i = 0; i < buffer.size(); ++i) {
    argument_ptrs.push_back(BufferVecToPointerVec(buffer[i]));
  }
  return argument_ptrs;
}

constexpr int kDeviceIdx = 0;

absl::StatusOr<PjRtMemorySpace* absl_nonnull> GetMemorySpaceFromLayout(
    PjRtDevice* absl_nonnull const device, const Layout& layout) {
  PjRtMemorySpace* memory_space = nullptr;
  if (layout.memory_space() == Layout::kHostMemorySpace) {
    ABSL_ASSIGN_OR_RETURN(memory_space, device->memory_space_by_kind(
                                       PinnedHostMemorySpace::kKind));
  } else {
    ABSL_ASSIGN_OR_RETURN(memory_space, device->default_memory_space());
  }
  TF_RET_CHECK(memory_space != nullptr)
      << "Memory space " << layout.memory_space()
      << " does not exist on device " << device->global_device_id();
  return memory_space;
}

class HloRunnerExecutable : public OpaqueExecutable {
 public:
  // Construct an internal executable with a PjRt executable that requires
  // loading prior to execution.
  HloRunnerExecutable(const HloRunner* absl_nonnull creator,
                      PjRtExecutableRef executable)
      : OpaqueExecutable(creator), executable_(std::move(executable)) {}
  // Construct an internal executable with a pre-loaded PjRt executable. This
  // only exists to support PjRt clients that do not implement Compile() and
  // DeserializeExecutable() functionality.
  HloRunnerExecutable(const HloRunner* absl_nonnull creator,
                      std::unique_ptr<PjRtLoadedExecutable> loaded_executable)
      : OpaqueExecutable(creator),
        loaded_executable_(std::move(loaded_executable)) {}

  PjRtExecutableInterface* executable() const {
    if (executable_ != nullptr) {
      return executable_.get();
    }
    return loaded_executable_->GetExecutable();
  }
  absl::StatusOr<PjRtLoadedExecutable* absl_nonnull> GetOrLoadExecutable(
      PjRtClient* const absl_nonnull client) {
    if (loaded_executable_ == nullptr) {
      ABSL_ASSIGN_OR_RETURN(loaded_executable_,
                       client->Load(std::move(executable_), LoadOptions()));
    }
    return loaded_executable_.get();
  }

  static absl::StatusOr<HloRunnerExecutable*> TryUnwrap(
      const HloRunner& runner, OpaqueExecutable* absl_nonnull const wrapped) {
    return OpaqueExecutable::TryUnwrap<HloRunnerExecutable>(runner, wrapped);
  }
  static absl::StatusOr<const HloRunnerExecutable*> TryUnwrap(
      const HloRunner& runner,
      const OpaqueExecutable* absl_nonnull const wrapped) {
    return OpaqueExecutable::TryUnwrap<HloRunnerExecutable>(runner, wrapped);
  }

 private:
  // If the executable is loaded, executable_ is null and loaded_executable_ is
  // non-null. The executable is loaded if and only if required, and is cached
  // thereafter.
  PjRtExecutableRef executable_;
  std::unique_ptr<PjRtLoadedExecutable> loaded_executable_;
};

// Obtains the best device assignment for the given executable.
// If the executable was compiled with a device assignment, that assignment is
// returned. Otherwise, the static device assignment is pulled from the module
// and returned instead. If that does not exist either, the default device
// assignment is computed and returned.
absl::StatusOr<DeviceAssignment> GetBestDeviceAssignment(
    HloRunnerExecutable* const executable, PjRtClient& client) {
  ABSL_ASSIGN_OR_RETURN(CompileOptions compile_options,
                   executable->executable()->GetCompileOptions());
  if (compile_options.executable_build_options.has_device_assignment()) {
    return compile_options.executable_build_options.device_assignment();
  }

  ABSL_ASSIGN_OR_RETURN(std::vector<std::shared_ptr<HloModule>> hlo_modules,
                   executable->executable()->GetHloModules());
  TF_RET_CHECK(hlo_modules.size() == 1);
  return GetStaticDeviceAssignmentOrComputeDefault(*hlo_modules.front(),
                                                   client);
}

}  // namespace

HloRunner::HloRunner(std::unique_ptr<PjRtClient> pjrt_client)
    : pjrt_client_(std::move(pjrt_client)) {}

absl::StatusOr<CompileOptions> HloRunner::GenerateDefaultCompileOptions(
    HloModule* module, bool run_hlo_passes) {
  ABSL_ASSIGN_OR_RETURN(
      const DeviceAssignment device_assignment,
      GetStaticDeviceAssignmentOrComputeDefault(*module, *pjrt_client_));

  CompileOptions compile_options;

  // LINT.IfChange
  compile_options.executable_build_options.set_num_partitions(
      module->config().num_partitions());
  compile_options.executable_build_options.set_num_replicas(
      module->config().replica_count());
  compile_options.executable_build_options.set_use_spmd_partitioning(
      module->config().use_spmd_partitioning());
  compile_options.executable_build_options
      .set_allow_spmd_sharding_propagation_to_parameters(
          module->config().allow_spmd_sharding_propagation_to_parameters());
  compile_options.executable_build_options
      .set_allow_spmd_sharding_propagation_to_output(
          module->config().allow_spmd_sharding_propagation_to_output());
  compile_options.executable_build_options.set_use_auto_spmd_partitioning(
      module->config().use_auto_spmd_partitioning());
  compile_options.executable_build_options
      .set_auto_spmd_partitioning_mesh_shape(std::vector<int64_t>(
          module->config().auto_spmd_partitioning_mesh_shape().begin(),
          module->config().auto_spmd_partitioning_mesh_shape().end()));
  compile_options.executable_build_options.set_auto_spmd_partitioning_mesh_ids(
      std::vector<int64_t>(
          module->config().auto_spmd_partitioning_mesh_ids().begin(),
          module->config().auto_spmd_partitioning_mesh_ids().end()));
  compile_options.executable_build_options.set_optimization_level(
      module->config().optimization_level());
  compile_options.executable_build_options.set_memory_fitting_level(
      module->config().memory_fitting_level());
  compile_options.executable_build_options.set_deduplicate_hlo(
      module->config().deduplicate_hlo());
  *compile_options.executable_build_options.mutable_debug_options() =
      module->config().debug_options();
  compile_options.executable_build_options.set_device_assignment(
      device_assignment);
  compile_options.executable_build_options.set_fdo_profile(
      std::string(module->config().fdo_profile()));
  compile_options.executable_build_options.set_alias_passthrough_params(
      module->config().alias_passthrough_params());
  compile_options.executable_build_options.set_device_memory_size(
      module->config().device_memory_size());
  compile_options.executable_build_options.set_use_shardy_partitioner(
      module->config().use_shardy_partitioner());
  // LINT.ThenChange(
  //   //xla/service/hlo_module_util.cc
  // )

  compile_options.executable_build_options.set_run_backend_only(
      !run_hlo_passes);
  *compile_options.executable_build_options.mutable_comp_envs() =
      module->comp_envs();

  std::vector<Shape> parameter_shapes;
  parameter_shapes.reserve(
      module->entry_computation_layout().parameter_count());
  for (const ShapeLayout& shape_layout :
       module->entry_computation_layout().parameter_layouts()) {
    parameter_shapes.push_back(shape_layout.shape());
  }
  compile_options.argument_layouts = parameter_shapes;

  ABSL_ASSIGN_OR_RETURN(bool flatten,
                   MustFlattenInputTuple(
                       module->entry_computation_layout().parameter_layouts()));
  compile_options.parameter_is_tupled_arguments = flatten;

  compile_options.executable_build_options.set_result_layout(
      module->entry_computation_layout().result_shape());

  return compile_options;
}

absl::StatusOr<std::vector<std::unique_ptr<PjRtBuffer>>>
HloRunner::TransferLiteralsToDefaultDevice(
    const absl::Span<const ShapeLayout> layouts,
    const absl::Span<const Literal* const> literals) {
  // Note: This function is used for single (default) device execution.
  if (pjrt_client_->addressable_device_count() <= kDeviceIdx) {
    return absl::InternalError("No addressable devices available");
  }
  PjRtDevice* device = pjrt_client_->addressable_devices()[kDeviceIdx];
  TF_RET_CHECK(device != nullptr)
      << "Device with ordinal " << kDeviceIdx << " is null.";

  return TransferLiteralsToDevice(layouts, literals, device);
}

absl::StatusOr<Literal> HloRunner::TransferLiteralsFromDevice(
    absl::Span<const std::unique_ptr<PjRtBuffer>> output_buffers,
    const bool untuple_result) {
  if (!untuple_result) {
    // If not flattened, the tuple should only contain arrays with layouts.
    TF_RET_CHECK(output_buffers.size() == 1)
        << ", got " << output_buffers.size();
    return TransferLiteralFromDevice(*output_buffers[0]);
  }
  std::vector<Literal> result_leaves;
  for (const std::unique_ptr<PjRtBuffer>& leaf_buffer : output_buffers) {
    const Shape& leaf_shape = leaf_buffer->on_device_shape();
    if (leaf_shape.IsArray()) {
      ABSL_ASSIGN_OR_RETURN(Literal leaf, TransferLiteralFromDevice(*leaf_buffer));
      result_leaves.push_back(std::move(leaf));
    } else {
      // Untupled non-array buffers are not supported by
      // TransferLiteralFromDevice. We skip token, opaque, and tuple outputs.
      // This is similar to how this case is handled for HloRunner:
      // cs/symbol:xla::GenericTransferManager::TransferLiteralFromDevice
      //
      // Since we still need to return a tuple literal, create an empty literal
      // for the non-array buffer.
      result_leaves.push_back(Literal(leaf_shape));
    }
  }
  return Literal::MoveIntoTuple(absl::MakeSpan(result_leaves));
}

absl::StatusOr<Literal> HloRunner::Execute(
    std::unique_ptr<HloModule> module,
    absl::Span<const Literal* const> arguments, bool run_hlo_passes) {
  ABSL_ASSIGN_OR_RETURN(const std::unique_ptr<OpaqueExecutable> executable,
                   CreateExecutable(std::move(module), run_hlo_passes));
  return HloRunnerInterface::ExecuteWithExecutable(executable.get(), arguments);
}

absl::StatusOr<std::vector<std::unique_ptr<PjRtBuffer>>>
HloRunner::ExecuteWithDeviceBuffers(
    OpaqueExecutable* executable,
    const std::vector<std::unique_ptr<PjRtBuffer>>& arguments,
    const ExecuteOptions* execute_options) {
  ABSL_ASSIGN_OR_RETURN(HloRunnerExecutable* const wrapped_executable,
                   HloRunnerExecutable::TryUnwrap(*this, executable));

  HloRunnerInterface::ReplicatedExecuteOptions replicated_execute_options;
  const ExecuteOptions new_execute_options =
      UpdateOrCreateDefaultExecuteOptions(
          replicated_execute_options, execute_options != nullptr
                                          ? std::make_optional(*execute_options)
                                          : std::nullopt);

  ABSL_ASSIGN_OR_RETURN(PjRtLoadedExecutable * pjrt_executable,
                   wrapped_executable->GetOrLoadExecutable(pjrt_client_.get()));
  std::vector<PjRtBuffer*> argument_ptrs = BufferVecToPointerVec(arguments);
  std::optional<Future<>> returned_future = {};
  ABSL_ASSIGN_OR_RETURN(
      std::vector<std::unique_ptr<PjRtBuffer>> buffers,
      pjrt_executable->ExecuteSharded(
          argument_ptrs, pjrt_client_->addressable_devices()[kDeviceIdx],
          new_execute_options, returned_future, true));
  if (returned_future.has_value()) {
    ABSL_RETURN_IF_ERROR(returned_future->Await());
  }
  return buffers;
}

absl::StatusOr<std::vector<absl::StatusOr<Literal>>>
HloRunner::ExecuteWithExecutable(OpaqueExecutable* executable,
                                 absl::Span<const Literal* const> arguments,
                                 int64_t num_repeats) {
  ABSL_ASSIGN_OR_RETURN(HloRunnerExecutable* const wrapped_executable,
                   HloRunnerExecutable::TryUnwrap(*this, executable));

  ABSL_ASSIGN_OR_RETURN(std::vector<std::shared_ptr<HloModule>> hlo_modules,
                   wrapped_executable->executable()->GetHloModules());
  TF_RET_CHECK(hlo_modules.size() == 1);
  const HloModule& module = *hlo_modules.front();

  ABSL_ASSIGN_OR_RETURN(
      std::vector<std::unique_ptr<PjRtBuffer>> argument_handles,
      TransferLiteralsToDefaultDevice(
          module.entry_computation_layout().parameter_layouts(), arguments));
  HloRunnerInterface::ReplicatedExecuteOptions replicated_execute_options;
  ExecuteOptions execute_options =
      UpdateOrCreateDefaultExecuteOptions(replicated_execute_options);

  std::vector<absl::StatusOr<Literal>> results;
  results.reserve(num_repeats);
  for (int64_t i = 0; i < num_repeats; ++i) {
    absl::StatusOr<std::vector<std::unique_ptr<PjRtBuffer>>> output_buffers =
        ExecuteWithDeviceBuffers(wrapped_executable, argument_handles,
                                 &execute_options);
    if (!output_buffers.ok()) {
      results.push_back(output_buffers.status());
      continue;
    }
    results.push_back(TransferLiteralsFromDevice(
        *std::move(output_buffers), module.result_shape().IsTuple()));
  }
  return results;
}

absl::StatusOr<std::unique_ptr<OpaqueExecutable>> HloRunner::CreateExecutable(
    std::unique_ptr<HloModule> module, bool run_hlo_passes) {
  ABSL_ASSIGN_OR_RETURN(CompileOptions compile_options,
                   GenerateDefaultCompileOptions(module.get(), run_hlo_passes));
  XlaComputation computation(module->ToProto());

  // Attempt to compile without loading. If that fails, fall back to compile +
  // load functionality instead.
  absl::StatusOr<PjRtExecutableRef> pjrt_executable =
      pjrt_client_->Compile(computation, compile_options);
  if (pjrt_executable.ok()) {
    return std::make_unique<HloRunnerExecutable>(this,
                                                 *std::move(pjrt_executable));
  }
  if (!absl::IsUnimplemented(pjrt_executable.status())) {
    return pjrt_executable.status();
  }

  // Fall back to compile + load if Compile() was not implemented.
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<PjRtLoadedExecutable> pjrt_loaded_executable,
      pjrt_client_->CompileAndLoad(computation, std::move(compile_options)));
  return std::make_unique<HloRunnerExecutable>(
      this, std::move(pjrt_loaded_executable));
}

absl::StatusOr<std::unique_ptr<OpaqueExecutable>>
HloRunner::DeserializeExecutable(const absl::string_view serialized) const {
  // TODO: b/237720161 - According to the comment in the base class, the
  // `options` argument is mandatory. However, our implementation is capable of
  // handling the default case where it is not present. The options are
  // serialized with the executable and we can read them from there.
  // Remove this comment once the bug is closed.
  absl::StatusOr<PjRtExecutableRef> pjrt_executable =
      pjrt_client_->DeserializeExecutable(serialized, /*options=*/std::nullopt);
  if (pjrt_executable.ok()) {
    return std::make_unique<HloRunnerExecutable>(this,
                                                 *std::move(pjrt_executable));
  }
  if (!absl::IsUnimplemented(pjrt_executable.status())) {
    return pjrt_executable.status();
  }

  // Fall back to deserialize + load if DeserializeExecutable() was not
  // implemented. This is similar to how we handle CreateExecutable above.
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<PjRtLoadedExecutable> pjrt_loaded_executable,
                   pjrt_client_->LoadSerializedExecutable(
                       serialized, /*options=*/std::nullopt, LoadOptions()));
  return std::make_unique<HloRunnerExecutable>(
      this, std::move(pjrt_loaded_executable));
}

absl::StatusOr<std::vector<Literal>> HloRunner::ExecuteReplicated(
    std::unique_ptr<HloModule> module,
    const HloRunnerInterface::ReplicatedExecuteOptions& options) {
  return ExecuteReplicated(std::move(module), options,
                           /*device_assignment=*/nullptr);
}

absl::StatusOr<std::vector<Literal>> HloRunner::ExecuteReplicated(
    std::unique_ptr<HloModule> module,
    const HloRunnerInterface::ReplicatedExecuteOptions& options,
    DeviceAssignment* device_assignment) {
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<OpaqueExecutable> executable,
                   CreateExecutable(std::move(module), options.run_hlo_passes));
  return ExecuteReplicatedWithExecutable(executable.get(), options,
                                         device_assignment);
}

absl::StatusOr<std::vector<Literal>> HloRunner::ExecuteReplicatedWithExecutable(
    OpaqueExecutable* const absl_nonnull executable,
    const ReplicatedExecuteOptions& options) {
  return ExecuteReplicatedWithExecutable(executable, options,
                                         /*device_assignment=*/nullptr);
}

absl::StatusOr<std::vector<Literal>> HloRunner::ExecuteReplicatedWithExecutable(
    OpaqueExecutable* const absl_nonnull executable,
    const HloRunnerInterface::ReplicatedExecuteOptions& options,
    DeviceAssignment* device_assignment) {
  return ExecuteReplicated(
      [&](int64_t replica) { return executable; },
      [&](int64_t replica) { return options.arguments.size(); },
      [&](int64_t replica, int64_t index) { return options.arguments[index]; },
      options, device_assignment);
}

absl::StatusOr<std::vector<Literal>> HloRunner::ExecuteReplicated(
    absl::AnyInvocable<OpaqueExecutable*(int64_t)> executable_provider,
    absl::AnyInvocable<int64_t(int64_t)> argument_count_provider,
    absl::AnyInvocable<const Literal*(int64_t, int64_t)> argument_provider,
    const HloRunnerInterface::ReplicatedExecuteOptions& options,
    DeviceAssignment* device_assignment) {
  CHECK_GT(options.num_devices, 0);
  ABSL_ASSIGN_OR_RETURN(
      HloRunnerExecutable* const wrapped_executable_device0,
      HloRunnerExecutable::TryUnwrap(*this, executable_provider(0)));

  // NB: we assume all executables have the same device assignments.  If a
  // device assignment is provided, use it. Otherwise, use the one from the
  // first device's executable, or if that is not available, generate a default
  // one.
  std::optional<DeviceAssignment> device_assignment_storage = std::nullopt;
  if (device_assignment == nullptr) {
    ABSL_ASSIGN_OR_RETURN(
        device_assignment_storage,
        GetBestDeviceAssignment(wrapped_executable_device0, *pjrt_client_));
    device_assignment = &*device_assignment_storage;
  }
  CHECK_NE(device_assignment, nullptr);

  return ExecuteReplicatedImpl(
      [&](absl::Span<const std::vector<PjRtBuffer*>> argument_buffer_slices,
          absl::AnyInvocable<OpaqueExecutable*(int64_t)>
              executable_provider_arg,
          absl::Span<PjRtDevice* const> id_to_device_ptr,
          const ExecuteOptions& execute_options)
          -> absl::StatusOr<
              std::vector<std::vector<std::unique_ptr<PjRtBuffer>>>> {
        // The underlying data is modified concurrently. We don't need to
        // protect access as each replica writes only to its own slot.
        std::vector<absl::StatusOr<std::vector<std::unique_ptr<PjRtBuffer>>>>
            per_replica_results(options.num_devices);
        absl::c_fill(per_replica_results,
                     absl::InternalError("No result for replica."));

        {
          RunId run_id = RunId::CreateUniqueId();
          // NB: `pool` is joined on destruction.
          tsl::thread::ThreadPool pool(tsl::Env::Default(), "replicas",
                                       options.num_devices);
          for (int64_t i = 0; i < options.num_devices; ++i) {
            if (!id_to_device_ptr[i]->IsAddressable()) {
              per_replica_results[i].emplace();
              continue;
            }
            for (const PjRtBuffer* const buffer : argument_buffer_slices[i]) {
              TF_RET_CHECK(buffer != nullptr);
            }
            ABSL_ASSIGN_OR_RETURN(HloRunnerExecutable* const executable,
                             HloRunnerExecutable::TryUnwrap(
                                 *this, executable_provider_arg(i)));
            ABSL_ASSIGN_OR_RETURN(
                PjRtLoadedExecutable * pjrt_executable,
                executable->GetOrLoadExecutable(pjrt_client_.get()));
            pool.Schedule([&per_replica_results, i, pjrt_executable,
                           // Add 1 to the launch ID to avoid a zero, because
                           // zero means that launch id is not set.
                           launch_id = run_id.ToInt() + 1,
                           args = argument_buffer_slices[i],
                           device_ptr = id_to_device_ptr[i],
                           execute_options]() {
              ExecuteOptions execute_options_for_replica = execute_options;
              execute_options_for_replica.launch_id = launch_id;
              std::optional<Future<>> returned_future = {};
              per_replica_results[i] = pjrt_executable->ExecuteSharded(
                  args, device_ptr, execute_options_for_replica,
                  /*returned_future=*/returned_future,
                  /*fill_future=*/true);
              if (returned_future.has_value()) {
                if (const absl::Status& status = returned_future->Await();
                    !status.ok()) {
                  per_replica_results[i] = status;
                }
              }
            });
          }
        }
        // Aggregate results.
        std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> results;
        std::vector<std::string> failure_messages;
        absl::Status first_failure_status = absl::OkStatus();
        for (int64_t i = 0; i < options.num_devices; ++i) {
          absl::StatusOr<std::vector<std::unique_ptr<PjRtBuffer>>>&
              replica_result = per_replica_results[i];
          if (!replica_result.ok()) {
            first_failure_status.Update(replica_result.status());
            failure_messages.push_back(
                absl::StrFormat("%s: %s", id_to_device_ptr[i]->DebugString(),
                                replica_result.status().message()));
          } else {
            results.push_back(*std::move(replica_result));
          }
        }
        if (!failure_messages.empty()) {
          if (failure_messages.size() == 1) {
            return first_failure_status;
          }
          return tsl::errors::CreateWithUpdatedMessage(
              first_failure_status,
              absl::StrCat("Execution failed on ", failure_messages.size(),
                           " devices:\n\n",
                           absl::StrJoin(failure_messages, "\n\n")));
        }
        return results;
      },
      std::move(executable_provider), std::move(argument_count_provider),
      std::move(argument_provider), options, device_assignment);
}

absl::StatusOr<std::vector<Literal>> HloRunner::ExecuteReplicatedImpl(
    absl::AnyInvocable<
        absl::StatusOr<std::vector<std::vector<std::unique_ptr<PjRtBuffer>>>>(
            absl::Span<const std::vector<PjRtBuffer*>>,
            absl::AnyInvocable<OpaqueExecutable*(int64_t)>,
            absl::Span<PjRtDevice* const>, const ExecuteOptions&)>
        execution_helper,
    absl::AnyInvocable<OpaqueExecutable*(int64_t)> executable_provider,
    absl::AnyInvocable<int64_t(int64_t)> argument_count_provider,
    absl::AnyInvocable<const Literal*(int64_t, int64_t)> argument_provider,
    const ReplicatedExecuteOptions& options,
    DeviceAssignment* device_assignment) {
  TF_RET_CHECK(options.num_devices > 0)
      << "Need at least one device for execution.";
  TF_RET_CHECK(options.infeed_values.empty() ||
               options.infeed_values.size() == options.num_devices);
  TF_RET_CHECK(device_assignment != nullptr);

  std::vector<PjRtDevice*> id_to_device_ptr(options.num_devices, nullptr);
  std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> argument_buffer_slices(
      options.num_devices);
  std::vector<bool> is_tuple_result(options.num_devices, false);
  bool has_addressable_device = false;
  for (int64_t i = 0; i < options.num_devices; ++i) {
    // Amortize device lookup.
    ABSL_ASSIGN_OR_RETURN(PjRtDevice* const device_ptr,
                     pjrt_client_->LookupDevice(
                         DeviceIdForInvocation(*device_assignment, i)));
    id_to_device_ptr[i] = device_ptr;
    if (!device_ptr->IsAddressable()) {
      continue;
    }
    has_addressable_device = true;

    // Get the entry layout.
    OpaqueExecutable* const wrapped_executable = executable_provider(i);
    ABSL_ASSIGN_OR_RETURN(const HloModule* const module,
                     HloModuleFromWrapped(wrapped_executable));
    const ComputationLayout& ecl = module->entry_computation_layout();
    is_tuple_result[i] = ecl.result_shape().IsTuple();

    // Transfer literals to device.
    const int64_t argument_count = argument_count_provider(i);
    std::vector<const Literal*> replica_argument_ptrs;
    replica_argument_ptrs.reserve(argument_count);
    for (int64_t arg_index = 0; arg_index < argument_count; arg_index++) {
      replica_argument_ptrs.push_back(argument_provider(i, arg_index));
    }
    ABSL_ASSIGN_OR_RETURN(
        argument_buffer_slices[i],
        TransferLiteralsToDevice(ecl.parameter_layouts(), replica_argument_ptrs,
                                 device_ptr));
  }
  if (!has_addressable_device) {
    LOG(WARNING) << "None of the " << options.num_devices
                 << " replicas in the device assignment are addressable by "
                    "this process; returning placeholder results.";
  }

  // Handle infeed and outfeed.
  const bool has_infeed = !options.infeed_values.empty();
  const bool has_outfeed = ShapeUtil::IsInitialized(options.outfeed_shape);
  std::unique_ptr<tsl::thread::ThreadPool> pool = nullptr;
  absl::Mutex infeed_outfeed_status_mu;
  absl::Status infeed_outfeed_status = absl::OkStatus();
  if (has_infeed || has_outfeed) {
    // One infeed per infeed value and one outfeed per replica.
    const int64_t num_threads =
        options.infeed_values.size() + (has_outfeed ? options.num_devices : 0);
    pool = std::make_unique<tsl::thread::ThreadPool>(
        tsl::Env::Default(), "infeed_outfeed", num_threads);
  }
  if (has_infeed) {
    for (int64_t i = 0; i < options.num_devices; ++i) {
      if (!id_to_device_ptr[i]->IsAddressable()) {
        continue;
      }
      pool->Schedule(
          [device = id_to_device_ptr[i],
           &infeed_literal = *ABSL_DIE_IF_NULL(options.infeed_values[i]),
           infeed_steps = options.infeed_steps, &infeed_outfeed_status_mu,
           &infeed_outfeed_status]() {
            VLOG(1) << "Starting infeed on device " << device->ToString();
            absl::Status per_feed_status = absl::OkStatus();
            for (int64_t step = 1; infeed_steps < 0 || step <= infeed_steps;
                 ++step) {
              per_feed_status.Update(device->TransferToInfeed(infeed_literal));
              if (step % 100 == 0) {
                VLOG(1) << "Infeed step " << step;
              }
            }
            absl::MutexLock lock(infeed_outfeed_status_mu);
            infeed_outfeed_status.Update(per_feed_status);
          });
    }
  }
  if (has_outfeed) {
    if (options.outfeed_values != nullptr) {
      options.outfeed_values->resize(options.num_devices);
    }
    for (int64_t i = 0; i < options.num_devices; ++i) {
      if (!id_to_device_ptr[i]->IsAddressable()) {
        continue;
      }
      pool->Schedule([i, device = id_to_device_ptr[i],
                      outfeed_values = options.outfeed_values,
                      outfeed_shape = options.outfeed_shape,
                      infeed_steps = options.infeed_steps,
                      &infeed_outfeed_status_mu, &infeed_outfeed_status]() {
        VLOG(1) << "Starting outfeed on device " << device->ToString();
        absl::Status per_feed_status = absl::OkStatus();
        for (int64_t step = 1; infeed_steps < 0 || step <= infeed_steps;
             ++step) {
          Literal literal(outfeed_shape);
          per_feed_status.Update(device->TransferFromOutfeed(&literal));
          if (outfeed_values != nullptr) {
            outfeed_values->at(i) = std::move(literal);
          }
          if (step % 100 == 0) {
            VLOG(1) << "Outfeed step " << step;
          }
        }
        absl::MutexLock lock(infeed_outfeed_status_mu);
        infeed_outfeed_status.Update(per_feed_status);
      });
    }
  }

  ExecuteOptions execute_options = UpdateOrCreateDefaultExecuteOptions(options);

  VLOG(1) << "Replicated execution started";
  ABSL_ASSIGN_OR_RETURN(
      const std::vector<std::vector<std::unique_ptr<PjRtBuffer>>>
          result_buffers,
      execution_helper(BufferMatToPointerMat(argument_buffer_slices),
                       std::move(executable_provider), id_to_device_ptr,
                       execute_options));
  VLOG(1) << "Replicated execution terminated";

  // Get the result from execution for locally addressable devices.
  std::vector<Literal> result_literals(options.num_devices);
  for (int64_t i = 0; i < options.num_devices; ++i) {
    if (id_to_device_ptr[i]->IsAddressable()) {
      ABSL_ASSIGN_OR_RETURN(
          result_literals[i],
          TransferLiteralsFromDevice(result_buffers[i], is_tuple_result[i]));
    }
  }

  // Join infeed and outfeed threads, if they exist. The thread pool's threads
  // are joined on destruction. No-op otherwise.
  pool = nullptr;
  ABSL_RETURN_IF_ERROR(infeed_outfeed_status);

  return std::move(result_literals);
}

absl::StatusOr<std::vector<std::unique_ptr<PjRtBuffer>>>
HloRunner::TransferLiteralsToDevice(absl::Span<const ShapeLayout> layouts,
                                    absl::Span<const Literal* const> literals,
                                    PjRtDevice* absl_nonnull device) {
  ABSL_ASSIGN_OR_RETURN(bool flatten, MustFlattenInputTuple(layouts));
  ABSL_ASSIGN_OR_RETURN(std::vector<Layout> parameter_layouts,
                   FlattenedParameterLayouts(layouts));

  absl::Span<const Literal* const> input_literals = literals;
  std::optional<std::vector<Literal>> flattened;
  std::optional<std::vector<const Literal*>> flattened_ptrs;
  if (flatten) {
    Literal cloned_literal = literals[0]->Clone();
    flattened = cloned_literal.DecomposeTuple();
    flattened_ptrs = std::vector<const Literal*>{};
    flattened_ptrs->reserve(flattened->size());
    for (const Literal& literal : *flattened) {
      flattened_ptrs->push_back(&literal);
    }
    input_literals = *flattened_ptrs;
  }

  TF_RET_CHECK(parameter_layouts.size() == input_literals.size());
  std::vector<std::unique_ptr<PjRtBuffer>> buffers;
  buffers.reserve(input_literals.size());
  std::vector<tsl::Future<>> buffer_ready_futures;
  buffer_ready_futures.reserve(input_literals.size());
  for (int i = 0; i < input_literals.size(); ++i) {
    const Literal* literal = input_literals[i];
    TF_RET_CHECK(literal != nullptr);
    const Layout& on_device_layout = parameter_layouts[i];
    ABSL_ASSIGN_OR_RETURN(PjRtMemorySpace* absl_nonnull memory_space,
                     GetMemorySpaceFromLayout(device, on_device_layout));
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<PjRtBuffer> buffer,
        TransferLiteralToDevice(*literal, memory_space, on_device_layout));
    buffer_ready_futures.push_back(buffer->GetReadyFuture());
    buffers.push_back(std::move(buffer));
  }

  if (flattened.has_value()) {
    // Extend the lifetime of the flattened literals (only matters if used)
    // until the buffers are ready.
    tsl::JoinFutures(buffer_ready_futures)
        .OnReady([flattened = std::move(flattened)](absl::Status) {});
  }
  return buffers;
}

absl::StatusOr<std::unique_ptr<PjRtBuffer>> HloRunner::TransferLiteralToDevice(
    const Literal& literal, PjRtMemorySpace* absl_nonnull const memory_space,
    const Layout& on_device_layout) {
  // Whenever possible, we want to respect the provided on-device layout. This
  // layout was either provided by the user or was inferred by the compiler. The
  // runtime should ideally not select a layout of its own accord.
  //
  // Not all clients implement this functionality.
  if (absl::StatusOr<std::unique_ptr<PjRtBuffer>> buffer =
          pjrt_client_->BufferFromHostLiteral(literal, memory_space,
                                              &on_device_layout);
      buffer.ok() || !absl::IsUnimplemented(buffer.status())) {
    return buffer;
  }
  // Fall back to the two-argument version of BufferFromHostLiteral.
  return pjrt_client_->BufferFromHostLiteral(literal, memory_space);
}

absl::StatusOr<Literal> HloRunner::TransferLiteralFromDevice(
    PjRtBuffer& buffer) {
  ABSL_RETURN_IF_ERROR(buffer.GetReadyFuture().Await());

  // Implementations of ToLiteralSync() do not support empty tuples. Since an
  // empty tuple literal is easy to construct, we do so here.
  if (const Shape& on_device_shape = buffer.on_device_shape();
      on_device_shape.IsTuple() && on_device_shape.tuple_shapes().size() == 0) {
    return LiteralUtil::MakeTuple({});
  }
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<Literal> literal,
                   buffer.ToLiteral().Await());
  return std::move(*literal);
}

absl::string_view HloRunner::Name() const { return "HloRunner"; }

bool HloRunner::HasProperty(const HloRunnerPropertyTag::Type tag) const {
  if (tag == HloRunnerPropertyTag::kUsingGpuRocm) {
    return pjrt_client_->platform_name() == RocmName();
  }
  if (tag == HloRunnerPropertyTag::kCpu) {
    return pjrt_client_->platform_name() == CpuName();
  }
  if (tag == HloRunnerPropertyTag::kUsingGpuCuda) {
    return pjrt_client_->platform_name() == CudaName();
  }
  if (tag == HloRunnerPropertyTag::kUsingGpuOneAPI) {
    return pjrt_client_->platform_name() == OneapiName();
  }
  return false;
}

absl::StatusOr<const HloModule* absl_nonnull> HloRunner::HloModuleFromWrapped(
    const OpaqueExecutable* wrapped) const {
  ABSL_ASSIGN_OR_RETURN(const HloRunnerExecutable* const hlo_runner_pjrt_executable,
                   HloRunnerExecutable::TryUnwrap(*this, wrapped));
  ABSL_ASSIGN_OR_RETURN(std::vector<std::shared_ptr<HloModule>> modules,
                   hlo_runner_pjrt_executable->executable()->GetHloModules());
  if (!modules.empty()) {
    return modules.front().get();
  }
  return absl::NotFoundError("PjRtLoadedExecutable has no modules.");
}

bool HloRunner::ExecutablesAreEquivalent(
    const OpaqueExecutable* absl_nonnull lhs,
    const OpaqueExecutable* absl_nonnull rhs) const {
  constexpr auto kFingerprint =
      [](const absl::StatusOr<const HloRunnerExecutable*> wrapped)
      -> absl::StatusOr<std::string> {
    ABSL_ASSIGN_OR_RETURN(const HloRunnerExecutable* const executable, wrapped);
    return executable->executable()->FingerprintExecutable();
  };

  const absl::StatusOr<std::string> lhs_fingerprint =
      kFingerprint(HloRunnerExecutable::TryUnwrap(*this, lhs));
  if (!lhs_fingerprint.ok()) {
    return false;
  }
  const absl::StatusOr<std::string> rhs_fingerprint =
      kFingerprint(HloRunnerExecutable::TryUnwrap(*this, rhs));
  if (!rhs_fingerprint.ok()) {
    return false;
  }
  return *lhs_fingerprint == *rhs_fingerprint;
}

absl::StatusOr<DeviceAssignment> HloRunner::GetDefaultDeviceAssignment(
    int num_replicas, int num_partitions) const {
  return pjrt_client_->GetDefaultDeviceAssignment(num_replicas, num_partitions);
}

// HloRunner implementations for AoT use cases (i.e., compilation being a
// phase distinct from execution):

namespace {

std::string SerializeDeterministically(const tsl::protobuf::Message& message) {
  std::string buffer;
  CHECK(tsl::SerializeToStringDeterministic(message, &buffer));
  return buffer;
}

void ClearNonSemanticDebugOptions(DebugOptions* debug_options) {
  const tsl::protobuf::Descriptor* descriptor = debug_options->GetDescriptor();
  const tsl::protobuf::Reflection* reflection = debug_options->GetReflection();
  for (int i = 0; i < descriptor->field_count(); ++i) {
    const tsl::protobuf::FieldDescriptor* field = descriptor->field(i);
    if (absl::StartsWith(field->name(), "xla_dump_")) {
      reflection->ClearField(debug_options, field);
    }
  }
}

std::string MakeFilename(const HloModule& module, const bool run_hlo_passes) {
  // Stream HLO text (including large and tuple constants) directly through
  // HighwayHashPrinter without materializing the full module string.
  HloPrintOptions print_options = HloPrintOptions::Default();
  print_options.set_print_large_constants(true);
  tsl::Fprint128 fingerprint =
      tsl::Fingerprint128(module.GetFingerprint128(print_options));
  // Fingerprint the run_hlo_passes flag, as this is an input from the test.
  fingerprint = tsl::FingerprintCat128(
      fingerprint, tsl::Fingerprint128(run_hlo_passes ? "true" : "false"));
  fingerprint = tsl::FingerprintCat128(
      fingerprint, tsl::Fingerprint128(SerializeDeterministically(
                       module.comp_envs().ToProto())));
  // Fingerprint the full HloModuleConfig (including DebugOptions, SPMD flags,
  // FDO profile, and static device assignment), clearing non semantic dump
  // options so test time dump flags do not cause AOT misses.
  HloModuleConfigProto config_proto = module.config().ToProto();
  // HloModuleConfig::ToProto() omits page_size_kib_ and
  // pre_simulation_device_assignment_; populate/fingerprint both explicitly.
  config_proto.set_page_size_kib(module.config().page_size_kib());
  ClearNonSemanticDebugOptions(config_proto.mutable_debug_options());
  fingerprint = tsl::FingerprintCat128(
      fingerprint,
      tsl::Fingerprint128(SerializeDeterministically(config_proto)));
  if (module.config().has_pre_simulation_device_assignment()) {
    DeviceAssignmentProto da_proto;
    module.config().pre_simulation_device_assignment().Serialize(&da_proto);
    fingerprint = tsl::FingerprintCat128(
        fingerprint, tsl::Fingerprint128("pre_simulation_device_assignment"));
    fingerprint = tsl::FingerprintCat128(
        fingerprint, tsl::Fingerprint128(SerializeDeterministically(da_proto)));
  }
  // Fingerprint module level SPMD shardings, which HloModule::ToString omits.
  if (module.has_spmd_output_sharding()) {
    fingerprint = tsl::FingerprintCat128(
        fingerprint, tsl::Fingerprint128("spmd_output_sharding"));
    fingerprint = tsl::FingerprintCat128(
        fingerprint, tsl::Fingerprint128(SerializeDeterministically(
                         module.spmd_output_sharding().ToProto())));
  }
  if (module.has_spmd_parameters_shardings()) {
    fingerprint = tsl::FingerprintCat128(
        fingerprint, tsl::Fingerprint128("spmd_parameters_shardings"));
    for (const HloSharding& param_sharding :
         module.spmd_parameters_shardings()) {
      fingerprint = tsl::FingerprintCat128(
          fingerprint, tsl::Fingerprint128(SerializeDeterministically(
                           param_sharding.ToProto())));
    }
  }

  // Convert the fingerprint into a hex string and concatenate it with the
  // .bin.gz extension.
  const std::array<char, 16> fingerprint_bytes =
      tsl::Fprint128ToBytes(fingerprint);
  const absl::string_view fingerprint_bytes_view(fingerprint_bytes.data(),
                                                 fingerprint_bytes.size());
  return absl::StrCat(absl::BytesToHexString(fingerprint_bytes_view),
                      ".bin.gz");
}

inline absl::StatusOr<DeviceAssignment> AotDefaultDeviceAssignment(
    int num_replicas, int num_partitions) {
  DeviceAssignment device_assignment(num_replicas, num_partitions);
  device_assignment.FillIota(0);
  return device_assignment;
}

}  // namespace

absl::StatusOr<std::unique_ptr<OpaqueExecutable>>
CompilePhaseHloRunner::CreateExecutable(std::unique_ptr<HloModule> module,
                                        const bool run_hlo_passes) {
  const std::string path =
      tsl::io::JoinPath(artifact_dir_, MakeFilename(*module, run_hlo_passes));
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<OpaqueExecutable> wrapped_executable,
      HloRunner::CreateExecutable(std::move(module), run_hlo_passes));
  ABSL_ASSIGN_OR_RETURN(
      HloRunnerExecutable* const executable,
      HloRunnerExecutable::TryUnwrap(*this, wrapped_executable.get()));

  ABSL_ASSIGN_OR_RETURN(const std::string serialized_executable,
                   executable->executable()->SerializeExecutable());
  ABSL_RETURN_IF_ERROR(WriteCompressedExecutable(path, serialized_executable));
  return wrapped_executable;
}

/* static */
absl::Status CompilePhaseHloRunner::WriteCompressedExecutable(
    absl::string_view path, absl::string_view serialized_executable) {
  std::unique_ptr<tsl::WritableFile> file;
  ABSL_RETURN_IF_ERROR(
      tsl::Env::Default()->NewWritableFile(std::string(path), &file));

  tsl::io::ZlibCompressionOptions gz_opts =
      tsl::io::ZlibCompressionOptions::GZIP();
  tsl::io::ZlibOutputBuffer gz_file(file.get(), gz_opts.input_buffer_size,
                                    gz_opts.output_buffer_size, gz_opts);
  ABSL_RETURN_IF_ERROR(gz_file.Init());
  ABSL_RETURN_IF_ERROR(gz_file.Append(serialized_executable));
  ABSL_RETURN_IF_ERROR(gz_file.Close());
  return file->Close();
}

absl::StatusOr<DeviceAssignment>
CompilePhaseHloRunner::GetDefaultDeviceAssignment(int num_replicas,
                                                  int num_partitions) const {
  return AotDefaultDeviceAssignment(num_replicas, num_partitions);
}

absl::StatusOr<std::unique_ptr<OpaqueExecutable>>
ExecutePhaseHloRunner::CreateExecutable(std::unique_ptr<HloModule> module,
                                        const bool run_hlo_passes) {
  const std::string filename = MakeFilename(*module, run_hlo_passes);
  const std::string path = tsl::io::JoinPath(artifact_dir_, filename);
  tsl::tstring serialized_executable;

  if (const absl::Status status =
          ReadCompressedExecutable(path, &serialized_executable);
      !status.ok()) {
    if (!compile_if_not_found_) {
      return absl::NotFoundError(absl::StrCat(
          "Failed to read serialized executable. ", status.message()));
    }
    LOG(INFO) << "Failed to read serialized executable. " << status;
    return HloRunner::CreateExecutable(std::move(module), run_hlo_passes);
  }
  LOG(INFO) << "ExecutePhase deserializing " << module->name() << " from "
            << filename;

  // If fail_duplicate_loads_ is enabled, fail if we previously loaded an
  // executable at this path, and the file at this path exists.
  if (fail_duplicate_loads_) {
    if (const auto [unused_it, did_insert] =
            loaded_executable_paths_.insert(path);
        !did_insert) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "ExecutePhaseHloRunner::CreateExecutable called with a module "
          "that loads an executable that was previously loaded. The module "
          "name is %s and the filename is %s. If this is intentional, please "
          "set fail_duplicate_loads to false. This error exists to snuff out "
          "accidental duplicate loads originating from fingerprint collisions. "
          "If you intended to load two different executables, this error "
          "indicates that their fingerprints are the same. If you wish to "
          "avoid this issue in a test, you can either force their fingerprints "
          "to be different through some superficial change in the module (e.g. "
          "the module name), or by disabling ahead-of-time compilation by "
          "setting aot_compile_test = False in the corresponding xla_test.",
          module->name(), filename));
    }
  }

  return DeserializeExecutable(serialized_executable);
}

/* static */
absl::Status ExecutePhaseHloRunner::ReadCompressedExecutable(
    absl::string_view path, tsl::tstring* serialized_executable) {
  std::unique_ptr<tsl::RandomAccessFile> file;
  ABSL_RETURN_IF_ERROR(
      tsl::Env::Default()->NewRandomAccessFile(std::string(path), &file));

  tsl::io::RandomAccessInputStream stream(file.get());
  tsl::io::ZlibCompressionOptions gz_opts =
      tsl::io::ZlibCompressionOptions::GZIP();
  tsl::io::ZlibInputStream gz_stream(&stream, gz_opts.input_buffer_size,
                                     gz_opts.output_buffer_size, gz_opts);
  absl::Status status = gz_stream.ReadNBytes(INT_MAX, serialized_executable);
  if (absl::IsOutOfRange(status)) {
    return absl::OkStatus();
  }
  return status;
}

absl::StatusOr<DeviceAssignment>
ExecutePhaseHloRunner::GetDefaultDeviceAssignment(int num_replicas,
                                                  int num_partitions) const {
  return AotDefaultDeviceAssignment(num_replicas, num_partitions);
}

}  // namespace xla
