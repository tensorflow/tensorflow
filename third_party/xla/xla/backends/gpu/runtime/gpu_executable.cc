/* Copyright 2017 The OpenXLA Authors.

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

#include "xla/backends/gpu/runtime/gpu_executable.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/log_severity.h"
#include "absl/base/nullability.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "riegeli/bytes/string_writer.h"
#include "riegeli/bytes/writer.h"
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/backends/gpu/collectives/gpu_clique_key.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/executable/gpu_executable.pb.h"
#include "xla/backends/gpu/hlo/analysis/alias_info.h"
#include "xla/backends/gpu/libraries/cudnn/cudnn_support_utils.h"
#include "xla/backends/gpu/runtime/annotation.h"
#include "xla/backends/gpu/runtime/async_thunk.h"
#include "xla/backends/gpu/runtime/buffer_allocations.h"
#include "xla/backends/gpu/runtime/collective_clique_requests.h"
#include "xla/backends/gpu/runtime/collective_cliques.h"
#include "xla/backends/gpu/runtime/collective_memory.h"
#include "xla/backends/gpu/runtime/collective_memory_cache.h"
#include "xla/backends/gpu/runtime/collective_memory_requests.h"
#include "xla/backends/gpu/runtime/collective_params.h"
#include "xla/backends/gpu/runtime/command.h"
#include "xla/backends/gpu/runtime/command_buffer_conversion_pass.h"
#include "xla/backends/gpu/runtime/command_buffer_requests.h"
#include "xla/backends/gpu/runtime/command_buffer_thunk.h"
#include "xla/backends/gpu/runtime/dynamic_slice_fusion_v2_thunk.h"
#include "xla/backends/gpu/runtime/execution_stream_id.h"
#include "xla/backends/gpu/runtime/ffi_kernel_registry.h"
#include "xla/backends/gpu/runtime/gpu_executable_buffer_allocator.h"
#include "xla/backends/gpu/runtime/gpu_executable_run_options.h"
#include "xla/backends/gpu/runtime/gpu_module_globals.h"
#include "xla/backends/gpu/runtime/launch_ordering.h"
#include "xla/backends/gpu/runtime/sequential_thunk.h"
#include "xla/backends/gpu/runtime/stream_executor_util.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/backends/gpu/runtime/thunk_buffer_debug_pass.h"
#include "xla/backends/gpu/runtime/thunk_executor.h"
#include "xla/backends/gpu/runtime/thunk_pass_pipeline.h"
#include "xla/backends/gpu/runtime/thunk_proto_deserialization.h"
#include "xla/client/executable_build_options.h"
#include "xla/core/collectives/clique_key.h"
#include "xla/debug_options_flags.h"
#include "xla/executable_run_options.h"
#include "xla/hlo/ir/hlo_input_output_alias_config.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/pjrt/proto/compile_options.pb.h"
#include "xla/runtime/device_id.h"
#include "xla/runtime/hang_watchdog.h"
#include "xla/service/buffer_allocation.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/collective_ops_utils.h"
#include "xla/service/device_assignment.h"
#include "xla/service/dump.h"
#include "xla/service/executable.h"
#include "xla/service/gpu_topology.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/hlo_module_executable.h"
#include "xla/service/hlo_value.h"
#include "xla/service/llvm_ir/buffer_assignment_util.h"
#include "xla/service/maybe_owning_device_address.h"
#include "xla/service/rendezvous.h"
#include "xla/service/riegeli_dump_writer.h"
#include "xla/service/service_executable_run_options.h"
#include "xla/service/shaped_buffer.h"
#include "xla/service/shaped_slice.h"
#include "xla/service/stream_pool.h"
#include "xla/service/xla_debug_info_manager.h"
#include "xla/shape.h"
#include "xla/shape_tree.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/abi/executable_abi_version.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/cuda/cuda_platform_id.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_address_allocator.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/event_based_timer.h"
#include "xla/stream_executor/gpu_compute_capability.h"
#include "xla/stream_executor/kernel_stats.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_id.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/stream_executor/rocm/rocm_platform_id.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/sycl/oneapi_compute_capability.h"
#include "xla/stream_executor/sycl/sycl_platform_id.h"
#include "xla/stream_executor/target_gpu_compute_capability.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tuple_tree.h"
#include "xla/util.h"
#include "xla/util/split_proto/split_executable_and_options_writer.h"
#include "xla/util/split_proto/split_gpu_executable_writer.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/profiler/lib/scoped_annotation.h"
#include "tsl/profiler/lib/traceme.h"

namespace xla::gpu {
namespace {

bool DeviceMatchesTargetDevice(
    const se::DeviceGpuComputeCapability& device_cc,
    const se::TargetGpuComputeCapability& target_cc) {
  if (const se::TargetCudaComputeCapability* target_cuda =
          target_cc.cuda_compute_capability()) {
    const se::DeviceCudaComputeCapability* device_cuda =
        device_cc.cuda_compute_capability();
    // Compare (major, minor) explicitly rather than operator== while
    // DeviceCudaComputeCapability aliases legacy CudaComputeCapability
    // carrying feature_extension (b/592571332).
    return device_cuda != nullptr &&
           device_cuda->major == target_cuda->major_version() &&
           device_cuda->minor == target_cuda->minor_version();
  }
  return target_cc.device_capability() == device_cc;
}

std::optional<absl::flat_hash_map<std::string, const HloInstruction*>>
MakeConstantsMap(HloModule* absl_nullable debug_module) {
  if (!debug_module) {
    return std::nullopt;
  }
  absl::flat_hash_map<std::string, const HloInstruction*> constants;
  for (const HloComputation* computation :
       debug_module->MakeComputationSorted()) {
    for (const HloInstruction* instr : computation->instructions()) {
      if (instr->opcode() != HloOpcode::kConstant) {
        continue;
      }
      if (llvm_ir::SanitizeConstantName(*instr) != instr->name()) {
        continue;
      }
      auto [it, inserted] = constants.try_emplace(
          llvm_ir::ConstantHloToGlobalName(*instr), instr);
      CHECK(inserted) << "Duplicate constant global name found: " << it->first;
    }
  }
  return constants;
}

// Chooses the correct allocations to be used within the GpuExecutable code.
std::vector<const BufferAllocation*> GatherAllocationPtrs(
    absl::Span<const BufferAllocation> allocations,
    const std::deque<BufferAllocation>& thunk_pass_allocations) {
  std::vector<const BufferAllocation*> alloc_ptrs;
  alloc_ptrs.reserve(allocations.size());
  for (const BufferAllocation& alloc : allocations) {
    alloc_ptrs.push_back(&alloc);
  }

  if (!thunk_pass_allocations.empty()) {
    alloc_ptrs.reserve(alloc_ptrs.size() + thunk_pass_allocations.size());
    for (const BufferAllocation& alloc : thunk_pass_allocations) {
      alloc_ptrs.push_back(&alloc);
    }
  }

  return alloc_ptrs;
}

class GpuExecutableThunkPassBufferAllocator : public ThunkPassBufferAllocator {
 public:
  ~GpuExecutableThunkPassBufferAllocator() override = default;

  explicit GpuExecutableThunkPassBufferAllocator(
      BufferAllocation::Index start_idx)
      : next_idx_(start_idx) {}

  absl::StatusOr<BufferAllocation* absl_nonnull> NewEmptyAllocation(
      int64_t size) override {
    allocations_.push_back(BufferAllocation(next_idx_++, size, /*color=*/0));
    return &allocations_.back();
  }

  std::deque<BufferAllocation>& MutableAllocations() { return allocations_; }

 private:
  BufferAllocation::Index next_idx_ = 0;
  // std::deque is used to ensure pointer stability.
  std::deque<BufferAllocation> allocations_;
};

absl::StatusOr<bool> ShouldCollectiveUseMinimalResource(
    const HloModule& module) {
  int64_t sync_collective_count = 0;
  int64_t total_sync_coll_size = 0;

  int64_t async_collective_count = 0;
  int64_t total_async_coll_size = 0;
  for (HloComputation* computation : module.MakeNonfusionComputations()) {
    for (HloInstruction* inst : computation->instructions()) {
      if (IsCollective(inst)) {
        ABSL_ASSIGN_OR_RETURN(GpuBackendConfig gpu_backend_config,
                         inst->backend_config<GpuBackendConfig>());

        bool is_sync = gpu_backend_config.collective_backend_config().is_sync();
        int64_t total_size =
            ShapeUtil::ByteSizeOfElementsRecursive(inst->shape());

        if (is_sync) {
          sync_collective_count++;
          total_sync_coll_size += total_size;
        } else {
          async_collective_count++;
          total_async_coll_size += total_size;
        }
      }
    }
  }
  // Simple Heuristics to determine if we should minimize SM usage.
  // If we have more async collective count or larger message sizes
  // for async collectives, then we will choose to minimize SM
  // usage to give resource for computes.
  return (sync_collective_count <= async_collective_count ||
          total_sync_coll_size <= total_async_coll_size);
}

absl::StatusOr<absl::flat_hash_map<LocalityDomainStreamId, StreamPool::Ptr>>
ProvisionLocalityDomainStreams(
    absl::Span<const LocalityDomainStreamId> referenced_domains,
    const ServiceExecutableRunOptions& run_options,
    se::StreamExecutor* executor, int compiled_locality_domain_count) {
  absl::flat_hash_map<LocalityDomainStreamId, StreamPool::Ptr> leases;
  if (referenced_domains.empty()) {
    return leases;
  }

  int runtime_locality_domain_count =
      executor->GetDeviceDescription().locality_domain_count();
  if (compiled_locality_domain_count <= 0 ||
      runtime_locality_domain_count <= 0) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Locality-domain compute is not supported: compile/PjRT reports ",
        compiled_locality_domain_count,
        " usable locality domains and the runtime executor reports ",
        runtime_locality_domain_count));
  }

  for (LocalityDomainStreamId id : referenced_domains) {
    if (id.value() >= static_cast<uint64_t>(compiled_locality_domain_count) ||
        id.value() >= static_cast<uint64_t>(runtime_locality_domain_count)) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Invalid locality-domain stream id ", id.value(),
          "; compile/PjRT reports ", compiled_locality_domain_count,
          " usable locality domains and the runtime executor reports ",
          runtime_locality_domain_count));
    }
  }

  if (!run_options.HasLocalityDomainStreamBorrower()) {
    return absl::FailedPreconditionError(
        "Locality-domain compute requires a locality-domain stream borrower");
  }

  leases.reserve(referenced_domains.size());
  for (LocalityDomainStreamId id : referenced_domains) {
    absl::StatusOr<StreamPool::Ptr> owner = run_options.BorrowStream(
        executor->device_ordinal(), se::StreamPriority::Default,
        static_cast<int>(id.value()));
    if (!owner.ok()) {
      absl::StatusCode code = owner.status().code();
      if (code == absl::StatusCode::kUnimplemented) {
        code = absl::StatusCode::kFailedPrecondition;
      }
      return absl::Status(
          code, absl::StrCat("Failed to borrow locality-domain stream ",
                             id.value(), ": ", owner.status().message()));
    }
    leases.emplace(id, std::move(*owner));
  }
  return leases;
}
}  // namespace

using ::tsl::profiler::ScopedAnnotation;

// Returns the number of additional streams to allocate for a `GpuExecutable`.
static void CollectAdditionalStreams(
    const ThunkSequence& thunks, int& compute, int& comm, bool& need_d2h_stream,
    bool& need_h2d_stream,
    absl::flat_hash_set<LocalityDomainStreamId>& locality_domains) {
  for (const auto& thunk : thunks) {
    thunk->Walk([&](Thunk* nested) {
      if (auto* async_start = dynamic_cast<AsyncStartThunk*>(nested)) {
        ExecutionStreamId id = async_start->execution_stream_id();
        if (id.is_computation()) {
          compute = std::max<int>(compute, id.computation_id().value() + 1);
        } else if (id.is_communication()) {
          comm = std::max<int>(comm, id.communication_id().value() + 1);
        } else if (id.is_memcpy()) {
          if (id.memcpy_id() == kMemcpyD2HStreamId) {
            need_d2h_stream = true;
          } else if (id.memcpy_id() == kMemcpyH2DStreamId) {
            need_h2d_stream = true;
          }
        } else if (id.is_locality_domain()) {
          locality_domains.insert(id.locality_domain_id());
        }
      } else if (nested->kind() == Thunk::kDynamicSliceFusion) {
        // DynamicSliceFusionV2Thunk hides embedded thunks from Thunk::Walk.
        const auto& dynamic_slice =
            static_cast<const DynamicSliceFusionV2Thunk&>(*nested);
        CollectAdditionalStreams(dynamic_slice.thunks(), compute, comm,
                                 need_d2h_stream, need_h2d_stream,
                                 locality_domains);
      }
    });
  }
}

// Returns true if any collective or collective kernel thunk executes inside a
// `CommandBufferThunk`, recursing into `DynamicSliceFusionV2Thunk` whose
// embedded thunks are hidden from `Thunk::Walk`.
static bool ContainsCollectiveInCommandBuffer(const ThunkSequence& thunks,
                                              bool in_command_buffer = false) {
  for (const std::unique_ptr<Thunk>& thunk : thunks) {
    bool found = false;
    auto check_thunk = [&](const Thunk* node, bool inside_cmd_buffer) {
      if (found) {
        return;
      }
      if (inside_cmd_buffer &&
          (node->IsCollective() || node->kind() == Thunk::kCollectiveKernel)) {
        found = true;
        return;
      }
      if (node->kind() == Thunk::kDynamicSliceFusion) {
        const auto& dynamic_slice =
            static_cast<const DynamicSliceFusionV2Thunk&>(*node);
        if (ContainsCollectiveInCommandBuffer(dynamic_slice.thunks(),
                                              inside_cmd_buffer)) {
          found = true;
        }
      }
    };
    thunk->Walk([&](const Thunk* nested) {
      if (found) {
        return;
      }
      if (!in_command_buffer && nested->kind() == Thunk::kCommandBuffer) {
        nested->Walk([&](const Thunk* cmd_thunk) {
          check_thunk(cmd_thunk, /*inside_cmd_buffer=*/true);
        });
        static_cast<const CommandBufferThunk&>(*nested)
            .WalkCommands([&](const Command* cmd) {
              cmd->Walk([&](const Thunk* cmd_thunk) {
                check_thunk(cmd_thunk, /*inside_cmd_buffer=*/true);
              });
              return absl::OkStatus();
            })
            .IgnoreError();
      } else {
        check_thunk(nested, in_command_buffer);
      }
    });
    if (found) {
      return true;
    }
  }
  return false;
}

static GpuExecutable::NumAdditionalStreams GetNumAdditionalStreams(
    ThunkExecutor& executor, const DebugOptions& opts) {
  // First initialize based on what was requested via the DebugOptions.
  int compute = opts.xla_gpu_executable_num_compute_streams();
  int comm = opts.xla_gpu_executable_num_communication_streams();

  // Clamp explicitly requested stream counts to non-negative values.
  compute = std::max(0, compute);
  comm = std::max(0, comm);
  bool need_d2h_stream = false;
  bool need_h2d_stream = false;
  absl::flat_hash_set<LocalityDomainStreamId> locality_domains;

  // Then traverse all thunks to see if anyone requested more streams. This
  // also sizes sparse collective-domain stream pools from their assigned IDs.
  CollectAdditionalStreams(executor.thunks(), compute, comm, need_d2h_stream,
                           need_h2d_stream, locality_domains);

  std::vector<LocalityDomainStreamId> sorted_locality_domains(
      locality_domains.begin(), locality_domains.end());
  absl::c_sort(sorted_locality_domains);
  return {compute, comm, need_d2h_stream, need_h2d_stream,
          std::move(sorted_locality_domains)};
}

GpuExecutable::BorrowedStreams GpuExecutable::BorrowedStreams::Assign(
    se::Stream* stream, int num_streams) {
  return BorrowedStreams{std::vector<se::Stream*>(num_streams, stream), {}};
}

absl::StatusOr<GpuExecutable::BorrowedStreams> GpuExecutable::BorrowStreams(
    const ServiceExecutableRunOptions& run_options, int device_ordinal,
    int num_streams, se::StreamPriority priority) {
  ABSL_ASSIGN_OR_RETURN(
      std::vector<StreamPool::Ptr> owners,
      run_options.BorrowStreams(device_ordinal, num_streams, priority));

  std::vector<se::Stream*> streams;
  streams.reserve(num_streams);
  for (auto& stream : owners) {
    streams.push_back(stream.get());
  }

  return BorrowedStreams{std::move(streams), std::move(owners)};
}

static absl::Status RunThunkPasses(
    const DebugOptions& debug_options, const se::DeviceDescription& device_info,
    SequentialThunk* root_thunk, HloModule* hlo_module,
    const std::vector<ShapedSlice>& module_output_slices,
    ThunkPassBufferAllocator& allocator, int devices_per_host,
    int64_t slice_size) {
  ThunkPassPipeline pipeline("thunk-passes");
  if (debug_options.xla_gpu_experimental_enable_checksum_tracing_on_thunks() ||
      debug_options.xla_gpu_experimental_thunk_buffer_debug_module_outputs()) {
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<ThunkBufferDebugPass> pass,
        ThunkBufferDebugPass::Create(ThunkBufferDebugPass::Mode::kChecksum,
                                     module_output_slices, devices_per_host));
    pipeline.AddPass(std::move(pass));
  }
  if (debug_options.xla_gpu_experimental_enable_buffer_saver_on_thunks() ||
      debug_options.xla_gpu_experimental_thunk_buffer_debug_module_outputs()) {
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<ThunkBufferDebugPass> pass,
        ThunkBufferDebugPass::Create(ThunkBufferDebugPass::Mode::kBufferSaver,
                                     module_output_slices, devices_per_host));
    pipeline.AddPass(std::move(pass));
  }
  if ((debug_options.xla_gpu_detect_nan() !=
       DebugOptions::DETECTION_MODE_NONE) ||
      (debug_options.xla_gpu_detect_inf() !=
       DebugOptions::DETECTION_MODE_NONE) ||
      debug_options.xla_gpu_log_minmax() ||
      debug_options.xla_gpu_experimental_thunk_buffer_debug_module_outputs()) {
    LOG(ERROR) << "Adding ThunkBufferDebugPass for nan/inf/minmax checking";
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<ThunkBufferDebugPass> pass,
        ThunkBufferDebugPass::Create(ThunkBufferDebugPass::Mode::kFloatChecker,
                                     module_output_slices, devices_per_host));
    pipeline.AddPass(std::move(pass));
  }
  pipeline.AddPass(std::make_unique<CommandBufferConversionPass>(
      hlo_module ? hlo_module->name() : "Anonymous", devices_per_host,
      slice_size));

  ABSL_ASSIGN_OR_RETURN(bool changed,
                   pipeline.Run(&root_thunk->thunks(), debug_options,
                                hlo_module, device_info, allocator));
  if (changed) {
    VLOG(3) << "Thunk passes changed the thunk tree.";
    if (hlo_module && DumpingEnabledForHloModule(*hlo_module)) {
      DumpToFileInDirOrStdout(
          *hlo_module, "",
          absl::StrCat("thunk_sequence_after_thunk_passes", ".txt"),
          root_thunk->ToString(/*indent=*/0));
    }
  }

  if (hlo_module && DumpingEnabledForHloModule(*hlo_module)) {
    ThunkMetadataListProto metadata_list_proto =
        GetMetadataListProtoFromThunkGraph(root_thunk->executor().thunks());
    DumpPerModuleProtobufToFile(*hlo_module, metadata_list_proto, debug_options,
                                "thunk_metadata");
  }

  return absl::OkStatus();
}

// Returns the ShapedSlices for the array output buffers, in the order they
// appear in the output shape (DFS order). Tuple subshapes are skipped:
// ThunkBufferDebugPass rejects tuple slices.
static absl::StatusOr<std::vector<ShapedSlice>> GetModuleOutputSlices(
    const ProgramShape& program_shape,
    const TupleTree<std::optional<GpuExecutable::OutputInfo>>& output_info,
    absl::Span<const BufferAllocation> allocations) {
  std::vector<ShapedSlice> output_slices;

  if (program_shape.result().element_type() == PRIMITIVE_TYPE_INVALID) {
    return output_slices;
  }

  ABSL_RETURN_IF_ERROR(ShapeUtil::ForEachSubshapeWithStatus(
      program_shape.result(),
      [&](const Shape& subshape, const ShapeIndex& index) -> absl::Status {
        if (!subshape.IsArray()) {
          return absl::OkStatus();
        }
        auto it = output_info.find(index);
        if (it == output_info.end() || !it->second.has_value()) {
          return absl::InternalError("No output info for index");
        }
        const GpuExecutable::OutputInfo& output_info = *it->second;

        TF_RET_CHECK(output_info.allocation_index < allocations.size())
            << "Output allocation index out of bounds: "
            << output_info.allocation_index << " >= " << allocations.size();
        const BufferAllocation* allocation =
            &allocations[output_info.allocation_index];

        ShapedSlice shaped_slice = {
            // Outputs take up their entire allocation.
            BufferAllocation::Slice(allocation, /*offset=*/0,
                                    allocation->size(),
                                    subshape.element_type()),
            subshape};

        output_slices.push_back(std::move(shaped_slice));
        return absl::OkStatus();
      }));

  return output_slices;
}

absl::StatusOr<std::unique_ptr<GpuExecutable>> GpuExecutable::Create(
    Params params) {
  return CreateImpl(std::move(params), /*module_config_metadata=*/std::nullopt);
}

absl::StatusOr<std::unique_ptr<GpuExecutable>> GpuExecutable::CreateImpl(
    Params params, std::optional<ModuleConfigMetadata> module_config_metadata) {
  if (params.buffer_allocations_debug_summary.empty()) {
    return absl::InvalidArgumentError(
        "Must set buffer_allocations_debug_summary.");
  }

  if (!module_config_metadata.has_value()) {
    module_config_metadata.emplace();
    if (params.debug_module != nullptr) {
      const HloModuleConfig& config = params.debug_module->config();
      module_config_metadata->debug_options = config.debug_options();
      module_config_metadata->slice_size = config.partition_size();
      if (config.has_static_device_assignment()) {
        module_config_metadata->static_device_assignment =
            config.static_device_assignment();
      }
    } else {
      // Without a module config the compile-time options are unknown, so we
      // use the options that were passed in. For JIT-compiled executables
      // these are the compile-time options.
      module_config_metadata->debug_options = params.debug_options;
    }
  }

  int64_t next_idx = params.allocations.size();

  GpuExecutableThunkPassBufferAllocator allocator(next_idx);

  // TODO(b/461380690): Remove this once we have a better way to distinguish
  // between compiler-generated and runtime-loaded GPU executables.
  absl::StatusOr<std::vector<ThunkProto>> thunk_sequence_proto =
      [&]() -> absl::StatusOr<std::vector<ThunkProto>> {
    std::vector<ThunkProto> protos;
    protos.reserve(params.executable->thunks().size());
    for (const auto& thunk : params.executable->thunks()) {
      ABSL_ASSIGN_OR_RETURN(ThunkProto proto, thunk->ToProto());
      protos.push_back(std::move(proto));
    }
    return protos;
  }();

  // Wrap the ThunkExecutor's thunks in a temporary SequentialThunk for running
  // thunk passes (which operate on SequentialThunk).
  auto seq_thunk = std::make_unique<SequentialThunk>(
      Thunk::ThunkInfo(), std::move(params.executable->thunks()));
  ABSL_ASSIGN_OR_RETURN(
      std::vector<ShapedSlice> module_output_slices,
      GetModuleOutputSlices(params.program_shape, params.output_info,
                            params.allocations));
  const int devices_per_host = params.gpu_topology.has_value()
                                   ? params.gpu_topology->num_devices_per_host()
                                   : 0;
  // Executables serialized before `GpuExecutableProto` had the `gpu_topology`
  // field don't have a topology, so we fall back to the slice size from the
  // module config metadata.
  const int64_t slice_size =
      params.gpu_topology.has_value()
          ? std::max<int64_t>(params.gpu_topology->slice_size(), 0)
          : module_config_metadata->slice_size;
  // Ensure thunk passes observe explicit launch ordering if either load-time
  // or module-config debug options enable it (e.g., in GpuExecutable::FromProto
  // when compiled with launch ordering and loaded with default flags).
  const bool explicit_launch_ordering =
      params.debug_options.xla_gpu_experimental_explicit_launch_ordering() ||
      module_config_metadata->debug_options
          .xla_gpu_experimental_explicit_launch_ordering();
  DebugOptions thunk_pass_debug_options = params.debug_options;
  if (explicit_launch_ordering) {
    thunk_pass_debug_options.set_xla_gpu_experimental_explicit_launch_ordering(
        true);
  }
  ABSL_RETURN_IF_ERROR(RunThunkPasses(
      thunk_pass_debug_options, params.device_description, seq_thunk.get(),
      params.debug_module.get(), module_output_slices, allocator,
      devices_per_host, slice_size));
  // Extract modified thunks back into a ThunkExecutor.
  auto executor =
      std::make_unique<ThunkExecutor>(std::move(seq_thunk->thunks()));

  // A collective inside a command buffer records no launch event.
  if (explicit_launch_ordering) {
    if (absl::c_linear_search(
            params.debug_options.xla_gpu_enable_command_buffer(),
            DebugOptions::COLLECTIVES)) {
      return absl::InvalidArgumentError(
          "xla_gpu_experimental_explicit_launch_ordering does not order "
          "collectives inside command buffers, remove COLLECTIVES from "
          "xla_gpu_enable_command_buffer");
    }
    if (ContainsCollectiveInCommandBuffer(executor->thunks())) {
      return absl::InvalidArgumentError(
          "xla_gpu_experimental_explicit_launch_ordering does not order "
          "collectives inside command buffers");
    }
  }

  // Precompute if collectives should use minimal resource once, as it can be
  // expensive because it requires whole HLO module traversal.
  bool collective_use_minimal_resource = false;
  if (params.debug_module != nullptr) {
    ABSL_ASSIGN_OR_RETURN(collective_use_minimal_resource,
                     ShouldCollectiveUseMinimalResource(*params.debug_module));
  }

  se::TargetGpuComputeCapability target_compute_capability;
  if (params.target_compute_capability.has_value()) {
    target_compute_capability = *params.target_compute_capability;
  } else if (params.gpu_topology.has_value() &&
             params.gpu_topology->has_gpu_target_config()) {
    target_compute_capability =
        params.gpu_topology->gpu_target_config().target_compute_capability;
  } else {
    ABSL_ASSIGN_OR_RETURN(target_compute_capability,
                     se::TargetGpuComputeCapability::FromLegacy(
                         params.device_description.gpu_compute_capability()));
  }

  return std::unique_ptr<GpuExecutable>(new GpuExecutable(
      std::move(params.debug_module), std::move(params.binary),
      std::move(params.dnn_compiled_graphs),
      std::move(params.device_description),
      std::move(target_compute_capability), std::move(executor),
      std::move(params.module_name), std::move(params.program_shape),
      std::move(params.allocations), std::move(allocator.MutableAllocations()),
      std::move(params.alias_info), std::move(params.debug_options),
      std::move(params.constants), std::move(params.output_info),
      params.enable_debug_info_manager, std::move(params.module_stats),
      std::move(thunk_sequence_proto), std::move(params.executable_abi_version),
      std::move(params.cpu_target_machine_options),
      std::move(params.buffer_assignment_proto),
      params.expose_buffer_assignment_proto,
      std::move(params.buffer_allocations_debug_summary),
      collective_use_minimal_resource, std::move(params.gpu_topology),
      *std::move(module_config_metadata)));
}

// Implementation note: HLO profiling is always enabled for GPU executables,
// since we can use timers around thunks.
GpuExecutable::GpuExecutable(
    std::shared_ptr<HloModule> debug_module, std::vector<uint8_t> binary,
    BinaryMap dnn_compiled_graphs, se::DeviceDescription device_description,
    se::TargetGpuComputeCapability target_compute_capability,
    std::unique_ptr<ThunkExecutor> executable, std::string module_name,
    ProgramShape program_shape, std::vector<BufferAllocation> allocations,
    std::deque<BufferAllocation> thunk_pass_allocations,
    std::unique_ptr<GpuAliasInfo> alias_info, DebugOptions debug_options,
    std::vector<ConstantInfo> constants,
    TupleTree<std::optional<OutputInfo>> output_info,
    bool enable_debug_info_manager, ModuleStats module_stats,
    absl::StatusOr<std::vector<ThunkProto>> thunk_sequence_proto,
    se::ExecutableAbiVersion executable_abi_version,
    std::optional<xla::cpu::TargetMachineOptions> cpu_target_machine_options,
    BufferAssignmentProto buffer_assignment_proto,
    bool expose_buffer_assignment_proto,
    std::string buffer_allocations_debug_summary,
    bool collective_use_minimal_resource,
    std::optional<GpuTopology> gpu_topology,
    ModuleConfigMetadata module_config_metadata)
    : HloModuleExecutable(std::move(debug_module)),
      binary_(std::move(binary)),
      dnn_compiled_graphs_(std::move(dnn_compiled_graphs)),
      gpu_version_(std::move(target_compute_capability)),
      locality_domain_count_(device_description.locality_domain_count()),
      ffi_kernel_registry_(
          gpu_topology.has_value() ? gpu_topology->num_devices_per_host() : 0),
      thunk_executor_(std::move(executable)),
      definition_plan_(ThunkExecutor::BuildDefinitionPlan(*thunk_executor_)),
      num_additional_streams_(
          GetNumAdditionalStreams(*thunk_executor_, debug_options)),
      module_name_(std::move(module_name)),
      program_shape_(std::move(program_shape)),
      allocation_ptrs_(
          GatherAllocationPtrs(allocations, thunk_pass_allocations)),
      allocations_(std::move(allocations)),
      buffer_assignment_proto_(std::move(buffer_assignment_proto)),
      expose_buffer_assignment_proto_(expose_buffer_assignment_proto),
      thunk_pass_allocations_(std::move(thunk_pass_allocations)),
      alias_info_(std::move(alias_info)),
      runtime_debug_options_(std::move(module_config_metadata.debug_options)),
      static_device_assignment_(
          std::move(module_config_metadata.static_device_assignment)),
      module_annotations_([&] {
        const TraceAnnotationLevel annotation_level =
            static_cast<TraceAnnotationLevel>(
                runtime_debug_options_.xla_gpu_trace_annotation_level());
        if (has_module()) {
          return ModuleAnnotations(module(), annotation_level);
        }
        return ModuleAnnotations(module_name_, annotation_level);
      }()),
      debug_buffer_assignment_show_max_(
          debug_options.xla_debug_buffer_assignment_show_max()),
      constants_(std::move(constants)),
      module_globals_(std::make_unique<GpuModuleGlobals>(
          binary_, constants_,
          gpu_topology.has_value() ? gpu_topology->num_devices_per_host() : 0)),
      output_info_(std::move(output_info)),
      enable_debug_info_manager_(enable_debug_info_manager),
      thunk_sequence_proto_(std::move(thunk_sequence_proto)),
      executable_abi_version_(std::move(executable_abi_version)),
      cpu_target_machine_options_(std::move(cpu_target_machine_options)),
      collective_memory_cache_(
          gpu_topology.has_value() ? gpu_topology->num_devices_per_host() : 0),
      buffer_allocations_debug_summary_(
          std::move(buffer_allocations_debug_summary)),
      collective_use_minimal_resource_(collective_use_minimal_resource),
      gpu_topology_(std::move(gpu_topology)) {
  if (has_module() && enable_debug_info_manager_) {
    XlaDebugInfoManager::Get()->RegisterModule(shared_module(),
                                               buffer_assignment_proto_);
  }
  set_module_stats(std::move(module_stats));

  buffer_allocator_ = GpuExecutableBufferAllocator::Create(
      module_name_, allocation_ptrs_, program_shape_.result(),
      &runtime_debug_options_, thunk_executor_.get(),
      gpu_topology_.has_value() ? gpu_topology_->num_devices_per_host() : 0);
}

GpuExecutable::~GpuExecutable() {
  buffer_allocator_.reset();
  if (has_module() && enable_debug_info_manager_) {
    XlaDebugInfoManager::Get()->UnregisterModule(module().unique_id());
  }
}

absl::Status GpuExecutable::CheckCompatibilityWithServiceExecutableRunOptions(
    const ServiceExecutableRunOptions* run_options) {
  se::Stream* main_stream = run_options->stream();

  se::PlatformId platform_id = main_stream->parent()->GetPlatform()->id();
  if (platform_id == se::rocm::kROCmPlatformId) {
    auto cc = main_stream->GetRocmComputeCapability();
    std::string stream_arch = cc.gcn_arch_name();
    const se::RocmComputeCapability* exec_cc =
        gpu_version_.rocm_compute_capability();
    TF_RET_CHECK(exec_cc != nullptr && stream_arch == exec_cc->gcn_arch_name())
        << "AMDGPU GCN ISA version mismatch; expected {"
        << gpu_version_.ToString() << ", but was " << stream_arch;
  } else if (platform_id == se::cuda::kCudaPlatformId) {
    se::DeviceCudaComputeCapability cc =
        main_stream->GetCudaComputeCapability();
    const se::TargetCudaComputeCapability* exec_cc =
        gpu_version_.cuda_compute_capability();
    // Compare (major, minor) explicitly rather than operator== while
    // DeviceCudaComputeCapability aliases legacy CudaComputeCapability
    // carrying feature_extension (b/592571332).
    TF_RET_CHECK(exec_cc != nullptr && cc.major == exec_cc->major_version() &&
                 cc.minor == exec_cc->minor_version())
        << "Compute capability mismatch; expected {" << gpu_version_.ToString()
        << "}, but was {" << cc.ToString() << "}";
  } else if (platform_id == se::sycl::kSyclPlatformId) {
    se::OneAPIComputeCapability cc = main_stream->GetOneAPIComputeCapability();
    const se::OneAPIComputeCapability* exec_cc =
        gpu_version_.oneapi_compute_capability();
    TF_RET_CHECK(exec_cc != nullptr && cc == *exec_cc)
        << "Compute capability mismatch; expected {" << gpu_version_.ToString()
        << "}, but was {" << cc.ToString() << "}";
  } else {
    return Internal("Unknown platform");
  }

  return absl::OkStatus();
}

absl::Status MaybeSyncAndProfile(const ServiceExecutableRunOptions* run_options,
                                 se::EventBasedTimer* execution_timer,
                                 se::Stream* stream_to_sync);

absl::Status RendezvousAfterInitialization(
    const ServiceExecutableRunOptions& run_options,
    const DebugOptions& debug_options);

absl::Status RendezvousAfterExecution(
    const ServiceExecutableRunOptions& run_options,
    const DebugOptions& debug_options);

namespace {

// Logs a progress-tracker dump for `tracker` when a host or device execution
// watchdog fires.
void LogExecutionProgress(
    absl::string_view watchdog_name, int32_t device_ordinal,
    int32_t max_thunks_to_log, ThunkExecutor::ProgressTracker* tracker,
    absl::LogSeverity severity = absl::LogSeverity::kError) {
  if (tracker == nullptr) {
    return;
  }

  size_t num_thunks = tracker->num_thunks();
  size_t num_executions = tracker->num_executions();
  size_t num_completed = tracker->NumCompletedThunks();
  size_t num_pending = tracker->NumPendingThunks();

  LOG(LEVEL(severity)) << absl::StreamFormat("Progress tracking for %s:",
                                             watchdog_name);
  LOG(LEVEL(severity)) << absl::StreamFormat(
      "[%d] Completed thunks: %d/%d (unique thunks: %d)", device_ordinal,
      num_completed, num_executions, num_thunks);
  LOG(LEVEL(severity)) << absl::StreamFormat(
      "[%d] Pending thunks: %d/%d (unique thunks: %d)", device_ordinal,
      num_pending, num_executions, num_thunks);

  auto log_thunks =
      [&](absl::string_view label,
          std::vector<ThunkExecutor::ProgressTracker::ThunkExecution> thunks,
          bool log_nested_thunks) {
        LOG(LEVEL(severity)) << absl::StreamFormat(
            "[%d] %s: size=%d", device_ordinal, label, thunks.size());
        absl::c_sort(thunks, [](const auto& a, const auto& b) {
          return a.exec_idx < b.exec_idx;
        });
        for (const auto& thunk : thunks) {
          std::string loop_info;
          for (const auto& state : thunk.loop_nest) {
            absl::StrAppendFormat(&loop_info, " [%s iter=%d]", state.loop_name,
                                  state.loop_iteration);
          }
          LOG(LEVEL(severity)) << absl::StreamFormat(
              "[%d]   - exec[%d] thunk[%d/%d] %v: %s at %s%s", device_ordinal,
              thunk.exec_idx, thunk.thunk_idx, num_thunks, thunk.kind,
              thunk.name,
              absl::FormatTime("%Y-%m-%d %H:%M:%S.%E6f", thunk.executed,
                               absl::LocalTimeZone()),
              loop_info);
          if (log_nested_thunks) {
            for (const auto& nested : thunk.nested_thunks) {
              LOG(LEVEL(severity)) << absl::StreamFormat(
                  "[%d]       nested thunk[%d/%d] %v: %s", device_ordinal,
                  nested.thunk_idx, num_thunks, nested.kind, nested.name);
            }
          }
        }
      };

  log_thunks("Last completed thunks",
             tracker->LastCompletedThunks(max_thunks_to_log),
             /*log_nested_thunks=*/false);
  log_thunks("First pending thunks",
             tracker->FirstPendingThunks(max_thunks_to_log),
             /*log_nested_thunks=*/true);
  if (num_pending > static_cast<size_t>(max_thunks_to_log)) {
    log_thunks("Last pending thunks",
               tracker->LastPendingThunks(max_thunks_to_log),
               /*log_nested_thunks=*/true);
  }
}

// Returns HangWatchdog guards for the given execution timeout handlers.
std::vector<std::shared_ptr<HangWatchdog::Guard>> ExecutionTimeoutGuards(
    absl::Span<ExecutionTimeoutHandler> handlers,
    absl::string_view watchdog_name, int32_t device_ordinal,
    int32_t max_thunks_to_log,
    std::shared_ptr<ThunkExecutor::ProgressTracker> progress_tracker) {
  std::vector<std::shared_ptr<HangWatchdog::Guard>> guards;
  for (ExecutionTimeoutHandler& handler : handlers) {
    if (!handler.callback || handler.timeout == absl::InfiniteDuration()) {
      continue;
    }

    guards.push_back(HangWatchdog::Global().Watch(
        watchdog_name, handler.timeout,
        [watchdog_name = std::string(watchdog_name), timeout = handler.timeout,
         device_ordinal, max_thunks_to_log, progress_tracker,
         callback = std::move(handler.callback)]() mutable {
          LOG(ERROR) << absl::StreamFormat(
              "%s failed to finish in %v, call execution timeout handler.",
              watchdog_name, timeout);
          LogExecutionProgress(watchdog_name, device_ordinal, max_thunks_to_log,
                               progress_tracker.get());
          std::move(callback)(watchdog_name, timeout);
        }));
  }
  return guards;
}

}  // namespace

absl::Status GpuExecutable::ExecuteThunksImpl(
    const DebugOptions& debug_options, const std::string& module_name,
    ThunkExecutor& thunk_executor, Thunk::ExecutableSource executable_source,
    const ServiceExecutableRunOptions* run_options,
    const BufferAllocations& buffer_allocations, bool block_host_until_done,
    std::optional<absl::Span<const BufferAllocation::Index>>
        persistent_alloc_indices,
    const GpuExecutable::NumAdditionalStreams& num_additional_streams,
    CollectiveMemoryCache& collective_memory_cache,
    FfiKernelRegistry& ffi_kernel_registry,
    bool collective_use_minimal_resource, int compiled_locality_domain_count) {
  const GpuExecutableRunOptions* gpu_run_options =
      run_options->run_options().gpu_executable_run_options();

  bool mock_collectives =
      gpu_run_options && gpu_run_options->enable_mock_collectives();

  int64_t collective_max_nchannels =
      debug_options.xla_gpu_nccl_collective_max_nchannels();
  int64_t p2p_max_nchannels = debug_options.xla_gpu_nccl_p2p_max_nchannels();
  bool use_highest_priority_for_async_stream =
      debug_options.xla_gpu_enable_highest_priority_async_stream();
  // A symmetric window can hold default memory, where offsets differ by rank.
  bool all_collectives_use_symmetric_memory =
      // NOLINTNEXTLINE(clang-diagnostic-deprecated-declarations)
      debug_options.xla_gpu_experimental_enable_nccl_symmetric_buffers() ||
      absl::c_any_of(
          SymmetricMemoryFilters(debug_options),
          [](const DebugOptions::CollectiveFilter& filter) {
            return filter.collective() == DebugOptions::ALLCOLLECTIVES &&
                   !filter.has_max_size_bytes() && !filter.has_op_type();
          });

  se::Stream* main_stream = run_options->stream();
  se::StreamExecutor* executor = main_stream->parent();
  se::StreamPriority communication_stream_priority =
      se::StreamPriority::Default;

  // TODO(intel-tf): Enable stream priorities for sycl backend.
  if (executor->GetPlatform()->id() == se::sycl::kSyclPlatformId) {
    use_highest_priority_for_async_stream = false;
  }
  if (use_highest_priority_for_async_stream) {
    communication_stream_priority = se::StreamPriority::Highest;
  }

  // Maybe install progress tracker for this execution.
  int32_t max_thunks_to_log =
      debug_options.xla_gpu_execution_progress_tracking();

  std::optional<ThunkExecutor::ScopedProgressTracker> tracker;
  if (max_thunks_to_log > 0) {
    ABSL_ASSIGN_OR_RETURN(tracker, InstallProgressTracker(executor, thunk_executor));
  }
  std::shared_ptr<ThunkExecutor::ProgressTracker> progress_tracker =
      tracker.has_value() ? tracker->tracker() : nullptr;

  auto make_progress_logger =
      [&](absl::string_view watchdog_name,
          absl::LogSeverity severity =
              absl::LogSeverity::kError) -> HangWatchdog::CancelCallback {
    if (progress_tracker == nullptr) {
      return nullptr;
    }
    return [watchdog_name = std::string(watchdog_name),
            device_ordinal = executor->device_ordinal(), max_thunks_to_log,
            progress_tracker, severity]() {
      LogExecutionProgress(watchdog_name, device_ordinal, max_thunks_to_log,
                           progress_tracker.get(), severity);
    };
  };

  auto make_warn_callback = [&](absl::string_view watchdog_name,
                                absl::Duration timeout) {
    return [watchdog_name = std::string(watchdog_name), timeout,
            log_progress = make_progress_logger(
                watchdog_name, absl::LogSeverity::kWarning)]() mutable {
      LOG(WARNING) << absl::StreamFormat(
          "%s has not finished in %v (warn stuck timeout); continuing "
          "execution without aborting.",
          watchdog_name, timeout);
      if (log_progress) {
        std::move(log_progress)();
      }
    };
  };

  auto parse_timeout =
      [](absl::string_view value,
         absl::string_view label) -> absl::StatusOr<absl::Duration> {
    absl::Duration timeout = absl::InfiniteDuration();
    if (!value.empty()) {
      TF_RET_CHECK(absl::ParseDuration(value, &timeout) &&
                   timeout >= absl::ZeroDuration())
          << "Failed to parse non-negative " << label;
    }
    return timeout;
  };

  ABSL_ASSIGN_OR_RETURN(
      absl::Duration host_warn_timeout,
      parse_timeout(debug_options.xla_gpu_execution_warn_stuck_timeout(),
                    "XLA host execution warn stuck timeout"));
  ABSL_ASSIGN_OR_RETURN(
      absl::Duration host_timeout,
      parse_timeout(debug_options.xla_gpu_execution_terminate_timeout(),
                    "XLA host execution terminate timeout"));
  ABSL_ASSIGN_OR_RETURN(
      absl::Duration device_warn_timeout,
      parse_timeout(debug_options.xla_gpu_device_execution_warn_stuck_timeout(),
                    "XLA device execution warn stuck timeout"));
  ABSL_ASSIGN_OR_RETURN(
      absl::Duration device_timeout,
      parse_timeout(debug_options.xla_gpu_device_execution_terminate_timeout(),
                    "XLA device execution terminate timeout"));

  // Timeout handlers for this execution, partitioned into host and device.
  std::vector<ExecutionTimeoutHandler> handlers;
  if (gpu_run_options != nullptr) {
    handlers = gpu_run_options->execution_timeout_handlers();
  }
  size_t num_host =
      absl::c_partition(handlers, ExecutionTimeoutHandler::IsHost) -
      handlers.begin();
  auto host_handlers = absl::MakeSpan(handlers).first(num_host);
  auto device_handlers = absl::MakeSpan(handlers).subspan(num_host);

  RunId run_id = run_options->run_options().run_id();

  std::string host_watchdog_name =
      absl::StrFormat("[%d] XLA GPU host execution `%s` (run_id=%v)",
                      executor->device_ordinal(), module_name, run_id);

  // Monitors that host thread makes progress and does not get stuck.
  std::vector<std::shared_ptr<HangWatchdog::Guard>> host_guards =
      ExecutionTimeoutGuards(host_handlers, host_watchdog_name,
                             executor->device_ordinal(), max_thunks_to_log,
                             progress_tracker);

  if (host_warn_timeout < absl::InfiniteDuration()) {
    host_guards.push_back(HangWatchdog::Global().Watch(
        host_watchdog_name, host_warn_timeout,
        make_warn_callback(host_watchdog_name, host_warn_timeout)));
  }

  if (host_timeout < absl::InfiniteDuration()) {
    host_guards.push_back(HangWatchdog::Global().Watch(
        host_watchdog_name, host_timeout,
        HangWatchdog::Abort(host_watchdog_name, host_timeout,
                            make_progress_logger(host_watchdog_name))));
  }

  // Borrow stream for tracing command buffers.
  se::Stream* command_buffer_trace_stream = nullptr;
  StreamPool::Ptr borrowed_command_buffer_trace_stream;
  if (run_options->HasStreamBorrower()) {
    ABSL_ASSIGN_OR_RETURN(borrowed_command_buffer_trace_stream,
                     run_options->BorrowStream(executor->device_ordinal()));
    command_buffer_trace_stream = borrowed_command_buffer_trace_stream.get();
  }

  // Borrow streams for communication.
  BorrowedStreams communication_streams = BorrowedStreams::Assign(
      main_stream, num_additional_streams.communication);
  if (run_options->HasStreamBorrower()) {
    ABSL_ASSIGN_OR_RETURN(communication_streams,
                     BorrowStreams(*run_options, executor->device_ordinal(),
                                   num_additional_streams.communication,
                                   communication_stream_priority));
    XLA_VLOG_DEVICE(2, run_options->device_ordinal())
        << absl::StreamFormat("Using %d additional communication streams.",
                              num_additional_streams.communication);
  }

  // Borrow streams for computations.
  BorrowedStreams compute_streams =
      BorrowedStreams::Assign(main_stream, num_additional_streams.compute);
  if (run_options->HasStreamBorrower()) {
    ABSL_ASSIGN_OR_RETURN(compute_streams,
                     BorrowStreams(*run_options, executor->device_ordinal(),
                                   num_additional_streams.compute,
                                   se::StreamPriority::Default));
    XLA_VLOG_DEVICE(2, run_options->device_ordinal()) << absl::StreamFormat(
        "Using %d additional compute streams.", num_additional_streams.compute);
  }

  ABSL_ASSIGN_OR_RETURN(auto locality_domain_stream_leases,
                   ProvisionLocalityDomainStreams(
                       num_additional_streams.locality_domains, *run_options,
                       executor, compiled_locality_domain_count));
  absl::flat_hash_map<LocalityDomainStreamId, se::Stream*>
      locality_domain_streams;
  locality_domain_streams.reserve(locality_domain_stream_leases.size());
  for (const auto& [id, lease] : locality_domain_stream_leases) {
    locality_domain_streams.emplace(id, lease.get());
  }

  tsl::profiler::TraceMe hlo_module_activity(
      [&] { return absl::StrCat(module_name, ":XLA GPU module"); },
      tsl::profiler::TraceMeLevel::kInfo);

  std::unique_ptr<se::EventBasedTimer> execution_timer;
  if (ExecutionProfile* profile =
          run_options->run_options().execution_profile();
      profile) {
    ABSL_ASSIGN_OR_RETURN(execution_timer, main_stream->CreateEventBasedTimer(
                                          profile->warmup_run_executed()));
  }

  // A state container for this execution.
  Thunk::ExecutionScopedState execution_scoped_state;

  const int device_ordinal = run_options->device_ordinal() != -1
                                 ? run_options->device_ordinal()
                                 : main_stream->parent()->device_ordinal();
  ABSL_ASSIGN_OR_RETURN(CollectiveParams collective_params,
                   CollectiveParams::Create(
                       *run_options, communication_streams.streams,
                       LocalDeviceId(device_ordinal), collective_max_nchannels,
                       p2p_max_nchannels, collective_use_minimal_resource));
  // NCCL has known issues related to symmetric memory below 2.32.6.
  collective_params.nccl_window_symmetric =
      debug_options.has_xla_gpu_experimental_nccl_window_symmetric()
          ? debug_options.xla_gpu_experimental_nccl_window_symmetric()
          : all_collectives_use_symmetric_memory &&
                collective_params.collectives->LinkedVersion() >= 23206 &&
                collective_params.collectives->CompilerVersion() >= 23206;
  collective_params.cache_nccl_window_in_communicator =
      debug_options.xla_gpu_experimental_cache_nccl_window_in_communicator();

  CollectiveCliqueRequests collective_clique_requests;
  CollectiveMemoryRequests collective_memory_requests(buffer_allocations);
  CommandBufferRequests command_buffer_requests;

  {  // Prepare thunks for execution and collect requested GPU cliques.
    Thunk::PrepareParams prepare_params{
        &collective_params,
        &collective_clique_requests,
        &collective_memory_requests,
        executor,
        &buffer_allocations,
        &execution_scoped_state,
        run_options->run_options().custom_options(),
        &command_buffer_requests,
        &ffi_kernel_registry};

    tsl::profiler::TraceMe trace_prepare("Thunks::Prepare");
    ABSL_RETURN_IF_ERROR(thunk_executor.Prepare(prepare_params));
  }

  XLA_VLOG_DEVICE(3, run_options->device_ordinal()) << absl::StreamFormat(
      "Prepared GPU executable module: %s for execution: "
      "#collective=[cliques=%d, symmetric=%d]",
      module_name, collective_clique_requests.size(),
      collective_memory_requests.symmetric_size());

  std::vector<std::unique_ptr<CliqueKey>>* clique_keys =
      run_options->run_options().clique_keys();
  if (clique_keys != nullptr) {
    for (const GpuCliqueKey& clique_key :
         collective_clique_requests.RequestedCliques()) {
      clique_keys->push_back(std::make_unique<GpuCliqueKey>(clique_key));
    }
  }

  // Acquire collective cliques requested by thunks.
  CollectiveCliques collective_cliques;
  if (!mock_collectives) {
    ABSL_ASSIGN_OR_RETURN(collective_cliques,
                     AcquireCollectiveCliques(collective_params,
                                              collective_clique_requests));
  }

  // Acquire collective memories requested by thunks.
  ABSL_ASSIGN_OR_RETURN(CollectiveMemory collective_memory,
                   AcquireCollectiveMemory(
                       collective_params, collective_cliques,
                       collective_memory_requests, collective_memory_cache));
  {  // Initialize thunks using prepared resources before execution.
    Thunk::InitializeParams initialize_params{
        executor,
        executable_source,
        &buffer_allocations,
        main_stream,
        command_buffer_trace_stream,
        &collective_params,
        &collective_cliques,
        &collective_memory,
        run_options->run_options().custom_options(),
        run_options->run_options().ffi_execution_context(),
        run_options->local_device_count(),
        &execution_scoped_state,
        persistent_alloc_indices,
        &command_buffer_requests,
        &ffi_kernel_registry};
    initialize_params.locality_domain_streams = locality_domain_streams;

    tsl::profiler::TraceMe trace_initialize("Thunks::Initialize");
    ABSL_RETURN_IF_ERROR(thunk_executor.Initialize(initialize_params));
  }

  // Join a round of rendezvous after thunk initialization. We do this only in
  // presence of newly acquired collective cliques which means that we have
  // collective operations and clique initialization is famous for introducing
  // deadlocks if we try to execute it concurrently with other potentially
  // memory-allocating operations.
  if (!collective_cliques.empty()) {
    ABSL_RETURN_IF_ERROR(RendezvousAfterInitialization(*run_options, debug_options));
  }

  // A backend that records no launch event has nothing to order.
  std::optional<LaunchOrdering> launch_ordering;
  if (debug_options.xla_gpu_experimental_explicit_launch_ordering()) {
    ABSL_ASSIGN_OR_RETURN(bool records_launch_completion,
                     collective_cliques.SupportsLaunchCompletion(
                         collective_params.global_device_id));
    if (records_launch_completion) {
      se::StreamExecutor* device = main_stream->parent();
      launch_ordering.emplace(
          device->GetOrConstructResource<LaunchEventPool>(device));
    } else {
      tsl::profiler::TraceMe::InstantActivity([] {
        return "LaunchOrderingDisabled: backend records no launch event";
      });
    }
  }

  // Prepare parameters for thunks execution.
  Thunk::ExecuteParams execute_params = Thunk::ExecuteParams::Create(
      *run_options, buffer_allocations, main_stream,
      command_buffer_trace_stream, &collective_params, &collective_cliques,
      &collective_memory, std::move(compute_streams.streams),
      &execution_scoped_state, persistent_alloc_indices,
      std::move(locality_domain_streams));
  execute_params.launch_ordering =
      launch_ordering ? &*launch_ordering : nullptr;

  // device_to_host_stream/host_to_device_stream above come from run_options,
  // which are only populated when running through PJRT. Fall back to a
  // borrowed stream (or main_stream, if no stream borrower is available) so
  // that async host<->device copy thunks also work for non-PJRT clients.
  StreamPool::Ptr borrowed_device_to_host_stream;
  if (num_additional_streams.need_d2h_stream &&
      execute_params.device_to_host_stream == nullptr) {
    if (run_options->HasStreamBorrower()) {
      ABSL_ASSIGN_OR_RETURN(borrowed_device_to_host_stream,
                       run_options->BorrowStream(executor->device_ordinal()));
      execute_params.device_to_host_stream =
          borrowed_device_to_host_stream.get();
    } else {
      execute_params.device_to_host_stream = main_stream;
    }
  }
  StreamPool::Ptr borrowed_host_to_device_stream;
  if (num_additional_streams.need_h2d_stream &&
      execute_params.host_to_device_stream == nullptr) {
    if (run_options->HasStreamBorrower()) {
      ABSL_ASSIGN_OR_RETURN(borrowed_host_to_device_stream,
                       run_options->BorrowStream(executor->device_ordinal()));
      execute_params.host_to_device_stream =
          borrowed_host_to_device_stream.get();
    } else {
      execute_params.host_to_device_stream = main_stream;
    }
  }

  // Retire borrowed launch events while all borrowed streams are still alive,
  // even if execution returns early or runs asynchronously on the GPU.
  absl::Cleanup retire_launch_ordering = [&] {
    if (launch_ordering.has_value()) {
      absl::Status status = launch_ordering->Retire();
      if (!status.ok()) {
        LOG(ERROR) << "Failed to retire launch ordering events: " << status;
      }
    }
  };

  XLA_VLOG_DEVICE(1, run_options->device_ordinal())
      << "Start GpuExecutable::ExecuteOnStream module: " << module_name;
  ABSL_RETURN_IF_ERROR(thunk_executor.ExecuteOnStream(execute_params));
  if (launch_ordering.has_value()) {
    ABSL_RETURN_IF_ERROR(launch_ordering->Retire());
  }
  tracker.reset();
  XLA_VLOG_DEVICE(1, run_options->device_ordinal())
      << "End GpuExecutable::ExecuteOnStream module: " << module_name;

  // Join a round of rendezvous after thunk execution when the executable has
  // collective operations. This ensures all participating local devices have
  // enqueued their collective operations onto their streams before any device
  // starts a subsequent execution that may acquire the CUDA driver lock (e.g.
  // cuModuleLoadData or cuGraphInstantiate) while waiting for in-flight device
  // work.
  if (!collective_cliques.empty()) {
    ABSL_RETURN_IF_ERROR(RendezvousAfterExecution(*run_options, debug_options));
  }

  // Device monitoring is independent of host monitoring. The stream owns these
  // guards until the empty callback runs after the enqueued device work.
  std::string device_watchdog_name =
      absl::StrFormat("[%d] XLA GPU device execution `%s` (run_id=%v)",
                      executor->device_ordinal(), module_name, run_id);

  std::vector<std::shared_ptr<HangWatchdog::Guard>> device_guards =
      ExecutionTimeoutGuards(device_handlers, device_watchdog_name,
                             executor->device_ordinal(), max_thunks_to_log,
                             progress_tracker);

  if (device_warn_timeout < absl::InfiniteDuration()) {
    device_guards.push_back(HangWatchdog::Global().Watch(
        device_watchdog_name, device_warn_timeout,
        make_warn_callback(device_watchdog_name, device_warn_timeout)));
  }

  if (device_timeout < absl::InfiniteDuration()) {
    device_guards.push_back(HangWatchdog::Global().Watch(
        device_watchdog_name, device_timeout,
        HangWatchdog::Abort(device_watchdog_name, device_timeout,
                            make_progress_logger(device_watchdog_name))));
  }

  if (!device_guards.empty()) {
    ABSL_RETURN_IF_ERROR(
        main_stream->DoHostCallback([guards = std::move(device_guards)] {}));
  }

  return MaybeSyncAndProfile(run_options, execution_timer.get(),
                             block_host_until_done ? main_stream : nullptr);
}

namespace {
// Wrap RunId into a unique struct to guarantee we do not accidentally try to
// run multiple unrelated rendezvous for a same key.
struct InitializationKey {
  RunId run_id;

  template <typename H>
  friend H AbslHashValue(H h, const InitializationKey& key) {
    return H::combine(std::move(h), key.run_id);
  }

  friend bool operator==(const InitializationKey& a,
                         const InitializationKey& b) = default;
};

struct ExecutionCompletionKey {
  RunId run_id;

  template <typename H>
  friend H AbslHashValue(H h, const ExecutionCompletionKey& key) {
    return H::combine(std::move(h), key.run_id);
  }

  friend bool operator==(const ExecutionCompletionKey& a,
                         const ExecutionCompletionKey& b) = default;
};

absl::StatusOr<int64_t> GetNumLocalParticipants(
    const ServiceExecutableRunOptions& run_options) {
  auto* gpu_opts = run_options.run_options().gpu_executable_run_options();
  auto* device_assn = run_options.run_options().device_assignment();

  // If we don't have Gpu executable options or device assignment it means we
  // are running in a single Gpu config and don't need a rendezvous.
  if (!gpu_opts || !device_assn) {
    return 1;
  }

  // Assume that all participants execute locally first, if we have a local
  // device id to global device id map we will use it to get the real number of
  // participating local devices.
  int64_t num_local_participants =
      device_assn->replica_count() * device_assn->computation_count();

  // Find what local devices are part of the device assignment.
  if (gpu_opts->gpu_global_device_ids()) {
    auto d2l_map = device_assn->GetDeviceToLogicalIdMap();

    num_local_participants = 0;
    for (auto& [local_id, global_id] : *gpu_opts->gpu_global_device_ids()) {
      num_local_participants += d2l_map.contains(global_id);
    }

    if (num_local_participants == 0) {
      return absl::InternalError(
          "Cound't find the number of local participants");
    }
  }
  return num_local_participants;
}
}  // namespace

absl::Status RendezvousAfterInitialization(
    const ServiceExecutableRunOptions& run_options,
    const DebugOptions& debug_options) {
  // Thunk initialization can allocate new control data structures on device
  // that can lead to deadlocks if other replicas are executing concurrently
  // (i.e. this happens if we try to instantiate CUDA graph when other replica
  // is executing NCCL kernels). If we detect that we are running in multi-gpu
  // setup we synchronize after first initialization to make sure that all
  // replicas completed initialization process before we start execution.
  ABSL_ASSIGN_OR_RETURN(int64_t num_local_participants,
                   GetNumLocalParticipants(run_options));
  if (num_local_participants <= 1) {
    return absl::OkStatus();
  }

  XLA_VLOG_DEVICE(1, run_options.device_ordinal()) << absl::StreamFormat(
      "Join thunks initialization rendezvous with %d local participants",
      num_local_participants);

  tsl::profiler::TraceMe trace([&] {
    return tsl::profiler::TraceMeEncode(
        "RendezvousAfterInitialization",
        {{"run_id", run_options.run_options().run_id().ToInt()},
         {"num_local_participants", num_local_participants}});
  });

  auto rendezvous_key = InitializationKey{run_options.run_options().run_id()};
  auto rendezvous_name = absl::StrFormat(
      "thunk initialization completion for device ordinal %d; run_id=%d",
      run_options.device_ordinal(), run_options.run_options().run_id().ToInt());

  return Rendezvous(
      rendezvous_name, rendezvous_key, num_local_participants,
      absl::Seconds(
          debug_options.xla_gpu_executable_warn_stuck_timeout_seconds()),
      absl::Seconds(
          debug_options.xla_gpu_executable_terminate_timeout_seconds()));
}

absl::Status RendezvousAfterExecution(
    const ServiceExecutableRunOptions& run_options,
    const DebugOptions& debug_options) {
  ABSL_ASSIGN_OR_RETURN(int64_t num_local_participants,
                   GetNumLocalParticipants(run_options));
  if (num_local_participants <= 1) {
    return absl::OkStatus();
  }

  XLA_VLOG_DEVICE(1, run_options.device_ordinal()) << absl::StreamFormat(
      "Join thunks execution completion rendezvous with %d local participants",
      num_local_participants);

  tsl::profiler::TraceMe trace([&] {
    return tsl::profiler::TraceMeEncode(
        "RendezvousAfterExecution",
        {{"run_id", run_options.run_options().run_id().ToInt()},
         {"num_local_participants", num_local_participants}});
  });

  auto rendezvous_key =
      ExecutionCompletionKey{run_options.run_options().run_id()};
  auto rendezvous_name = absl::StrFormat(
      "thunk execution completion for device ordinal %d; run_id=%d",
      run_options.device_ordinal(), run_options.run_options().run_id().ToInt());

  return Rendezvous(
      rendezvous_name, rendezvous_key, num_local_participants,
      absl::Seconds(
          debug_options.xla_gpu_executable_warn_stuck_timeout_seconds()),
      absl::Seconds(
          debug_options.xla_gpu_executable_terminate_timeout_seconds()));
}

absl::Status MaybeSyncAndProfile(const ServiceExecutableRunOptions* run_options,
                                 se::EventBasedTimer* execution_timer,
                                 se::Stream* stream_to_sync = nullptr) {
  // If we're measuring the execution time then it's important to queue the
  // stop event before triggering any synchronization.
  if (ExecutionProfile* profile =
          run_options->run_options().execution_profile();
      profile) {
    ABSL_ASSIGN_OR_RETURN(absl::Duration elapsed,
                     execution_timer->GetElapsedDuration());
    profile->set_compute_time_ns(
        std::max(absl::ToDoubleNanoseconds(elapsed), 1.0));
  }

  // Make sure kernels are completed before deallocating temporary buffers or
  // the profiler state.
  // TODO(b/30100571): we could potentially postpone deallocating the temp
  // buffers until a different computation is executed.
  if (stream_to_sync) {
    absl::Status block_status = stream_to_sync->BlockHostUntilDone();
    if (!block_status.ok()) {
      return Internal(
          "Failed to complete all kernels launched on stream %p: %s",
          stream_to_sync, block_status.message());
    }
  }

  return absl::OkStatus();
}

absl::StatusOr<const GpuExecutable::BufferAllocToDeviceMemoryMap*>
GpuExecutable::ResolveConstantGlobals(se::Stream* stream) {
  return module_globals_->Resolve(stream);
}

absl::StatusOr<ExecutionOutput> GpuExecutable::ExecuteAsyncOnStream(
    const ServiceExecutableRunOptions* run_options,
    std::vector<ExecutionInput> arguments) {
  return ExecuteAsyncOnStreamImpl(run_options, absl::MakeSpan(arguments));
}

absl::StatusOr<ScopedShapedBuffer> GpuExecutable::ExecuteAsyncOnStream(
    const ServiceExecutableRunOptions* run_options,
    absl::Span<const ShapedBuffer* const> arguments) {
  ABSL_ASSIGN_OR_RETURN(ExecutionOutput out,
                   ExecuteAsyncOnStreamImpl(run_options, arguments));
  return out.ConsumeResult();
}

absl::StatusOr<ExecutionOutput> GpuExecutable::ExecuteAsyncOnStreamImpl(
    const ServiceExecutableRunOptions* run_options,
    VariantArguments arguments) {
  if (static_device_assignment_.has_value() &&
      !static_device_assignment_->IsIota()) {
    LOG(ERROR) << "XLA:GPU only supports iota device assignment. Got: "
               << static_device_assignment_->ToString()
               << ". This may lead to incorrect results.";
  }

  if (run_options->run_options().device_assignment() != nullptr) {
    const DeviceAssignment& runtime_device_assignment =
        *run_options->run_options().device_assignment();
    if (!runtime_device_assignment.IsIota()) {
      LOG(ERROR) << "XLA:GPU only supports iota device assignment. Got: "
                 << runtime_device_assignment.ToString()
                 << ". This may lead to incorrect results.";
    }
  }

  XLA_SCOPED_LOGGING_TIMER(absl::StrCat(
      "GpuExecutable::ExecuteAsyncOnStreamImpl(", module_name_, ")"));
  se::DeviceAddressAllocator* const memory_allocator = run_options->allocator();
  se::StreamExecutor* executor = run_options->stream()->parent();

  // GpuExecutable always bound to a single GpuContext during its execution, so
  // we activate it once to skip expensive context activations later.
  auto activation = executor->Activate();

  // Lock the GPU with a shared lock so that we don't interfere with autotuning
  // that may be running during JIT compilation while allowing multiple XLA
  // computations to use the same GPU simultaneously. We do not add locking for
  // "recursive" invocations, which are done when holding a lock already.
  std::variant<absl::ReaderMutexLock, absl::WriterMutexLock> gpu_lock(
      std::in_place_index_t<0>{}, GetGpuMutex(executor));

  // Maybe update to a writer lock to get exclusive access to underlying GPU.
  if (auto* gpu_opts = run_options->run_options().gpu_executable_run_options();
      gpu_opts && gpu_opts->requires_exclusive_lock_on_gpu()) {
    gpu_lock.emplace<1>(GetGpuMutex(executor));
  }

  const GpuExecutable::BufferAllocToDeviceMemoryMap* globals;
  {
    tsl::profiler::TraceMe hlo_module_activity(
        [&] { return std::string("Resolve constant globals"); },
        tsl::profiler::TraceMeLevel::kInfo);

    ABSL_ASSIGN_OR_RETURN(globals, ResolveConstantGlobals(run_options->stream()));
  }

  // Use the `device_ordinal` from the `run_options` if it is provided. This is
  // the ordinal of the logical devices (e.g., virtual GPUs). If it is not
  // provided, the ordinals of the logical and physical devices are the same.
  const int device_ordinal = run_options->device_ordinal() != -1
                                 ? run_options->device_ordinal()
                                 : executor->device_ordinal();
  ExecutionOutput result(/*on_device_shape=*/program_shape_.result(),
                         memory_allocator, device_ordinal,
                         executor->device_ordinal());

  auto get_parameter_buffer = [&](const BufferAllocation& allocation)
      -> absl::StatusOr<GpuExecutableBufferAllocator::ParameterBuffer> {
    int64_t param_no = allocation.parameter_number();
    if (auto unowned_shapedbuffers =
            std::get_if<absl::Span<const ShapedBuffer* const>>(&arguments)) {
      return GpuExecutableBufferAllocator::ParameterBuffer{
          (*unowned_shapedbuffers)[param_no]->buffers().element(
              allocation.param_shape_index()),
          param_no};
    }
    return GpuExecutableBufferAllocator::ParameterBuffer{
        std::get<absl::Span<ExecutionInput>>(arguments)[param_no]
            .Buffer(allocation.param_shape_index())
            .AsDeviceAddress(),
        param_no};
  };

  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<GpuExecutableBufferAllocator::ExecutionScope>
                       allocation_scope,
                   buffer_allocator_->CreateExecutionScope(
                       run_options, memory_allocator, device_ordinal));

  ABSL_ASSIGN_OR_RETURN(
      BufferAllocations buffer_allocations,
      allocation_scope->GenerateBufferAllocations(
          run_options, get_parameter_buffer, globals, memory_allocator));
  XLA_VLOG_DEVICE(3, device_ordinal) << buffer_allocations.ToString();
  absl::Span<const BufferAllocation* const> allocations = GetAllocations();

  absl::flat_hash_set<se::DeviceAddressBase> buffers_in_result;
  buffers_in_result.reserve(output_info_.size());

  const bool is_entire_tuple_contents_aliased = [&] {
    for (auto& p : result.MutableResult()->buffers().leaves()) {
      auto it = output_info_.find(p.first);
      if (it == output_info_.end() || !it->second.has_value()) {
        continue;
      }
      const OutputInfo& output_info = *it->second;
      if (!output_info.alias_config.has_value()) {
        return false;
      }
    }
    return true;
  }();

  for (auto& p : result.MutableResult()->buffers()) {
    const ShapeIndex& index = p.first;
    auto it = output_info_.find(index);
    if (it == output_info_.end() || !it->second.has_value()) {
      continue;
    }
    const OutputInfo& output_info = *it->second;
    const BufferAllocation* allocation =
        allocations[output_info.allocation_index];
    se::DeviceAddressBase& result_buffer = p.second;

    XLA_VLOG_DEVICE(4, device_ordinal)
        << "Looking at: allocation " << output_info.allocation_index
        << " @ index: " << index.ToString();

    if (output_info.alias_config) {
      MaybeOwningDeviceAddress* maybe_owning_memory =
          [&]() -> xla::MaybeOwningDeviceAddress* {
        // ShapedBuffer is never an owned buffer.
        if (std::holds_alternative<absl::Span<const ShapedBuffer* const>>(
                arguments)) {
          return nullptr;
        }
        auto unowned_execution_input =
            std::get<absl::Span<ExecutionInput>>(arguments);
        ExecutionInput& input =
            unowned_execution_input[allocation->parameter_number()];
        return input.MutableBuffer(allocation->param_shape_index());
      }();
      if (output_info.alias_config->must_alias() && maybe_owning_memory &&
          !maybe_owning_memory->HasOwnership()) {
        return InvalidArgument(
            "An input was configured to be must-alias at "
            "compile time but not donated at runtime: allocation %d",
            output_info.allocation_index);
      }
      if (maybe_owning_memory && maybe_owning_memory->HasOwnership()) {
        std::optional<tensorflow::se::ScopedDeviceAddress<uint8_t>> owning =
            maybe_owning_memory->Release();
        // If the caller passes the ownership of the device memory, reuse it
        // as the output buffer. It is up to the caller whether or not to
        // donate a buffer; the aliasing information describes which buffers
        // may alias, not buffers that must alias.
        se::DeviceAddressBase argument_buffer = owning->Release();
        *maybe_owning_memory = argument_buffer;
        result_buffer = argument_buffer;
        // The caller is giving us the
        // input buffer, but in case of error from the execute call, we should
        // not be releasing it as it contains valid data (for example, it is a
        // parameter which the user wants us to alias, in a gradient update
        // computation). So we store the index into the result in the aliased
        // vector, which will be fed to the ExecutionOutput, which will use
        // the indices to drop the addresses from its own ScopedShapedBuffer
        // result, if the ExecutionOutput is not committed.
        result.AddAliasedIndex(index);
      } else if (!output_info.passthrough &&
                 !ShapeUtil::GetSubshape(program_shape_.result(), index)
                      .IsTuple()) {
        ABSL_ASSIGN_OR_RETURN(
            result_buffer,
            allocation_scope->AllocateCopyProtectedOutputBuffer(
                run_options, buffer_allocations, index, *allocation,
                memory_allocator, [&](absl::Status status) {
                  return ResourceExhausted("%s\n%s\n", status.message(),
                                           buffer_allocations_debug_summary());
                }));
      }
    }

    if (result_buffer.is_null()) {
      // The source instruction should have a non-parameter buffer
      // assigned.
      result_buffer =
          buffer_allocations.GetDeviceAddress(output_info.allocation_index);

      // If the entire tuple contents is aliased, the copy insertion will *not*
      // materialize a new tuple, so we mark it as aliased as well.
      if (is_entire_tuple_contents_aliased) {
        result.AddAliasedIndex(index);
      }
    }
    buffers_in_result.insert(result_buffer);
  }

  absl::Status execute_status = allocation_scope->ExecuteWithBufferAllocations(
      buffer_allocations,
      [&](const BufferAllocations& execution_buffers,
          std::optional<absl::Span<const BufferAllocation::Index>>
              persistent_alloc_indices) {
        return ExecuteThunks(execution_buffers, run_options,
                             persistent_alloc_indices);
      });
  absl::Status teardown_status =
      allocation_scope->TearDown(buffers_in_result, buffer_allocations);

  ABSL_RETURN_IF_ERROR(execute_status);
  ABSL_RETURN_IF_ERROR(teardown_status);

  // Free allocations for arguments.
  if (auto args = std::get_if<absl::Span<ExecutionInput>>(&arguments)) {
    MarkToBeReleasedArguments(*args, result);
  }
  return std::move(result);
}

void GpuExecutable::LogChangedAllocationsInBetweenExecutions(
    const BufferAllocations& buffer_allocations,
    const ServiceExecutableRunOptions* run_options) {
  se::StreamExecutor* executor = run_options->stream()->parent();

  // Collect the set of allocations that changed between executions.
  std::vector<std::pair<int32_t, std::string>> changed_allocations;

  absl::MutexLock lock(module_allocations_mutex_);
  if (!module_allocations_.contains(executor)) {
    std::vector<se::DeviceAddressBase> allocs_addr;
    allocs_addr.reserve(buffer_allocations.size());
    for (int i = 0; i < buffer_allocations.size(); i++) {
      allocs_addr.push_back(buffer_allocations.GetDeviceAddress(i));
    }
    module_allocations_[executor] = std::move(allocs_addr);
  } else {
    for (int i = 0; i < buffer_allocations.size(); i++) {
      if (module_allocations_[executor][i].IsSameAs(
              buffer_allocations.GetDeviceAddress(i))) {
        continue;
      }
      module_allocations_[executor][i] = buffer_allocations.GetDeviceAddress(i);
      const BufferAllocation& allocation = *allocation_ptrs_[i];
      const char* allocation_type = allocation.is_entry_computation_parameter()
                                        ? "parameter"
                                    : allocation.is_constant()    ? "constant"
                                    : allocation.is_persistent()  ? "persistent"
                                    : allocation.maybe_live_out() ? "live-out"
                                                                  : "temp";
      changed_allocations.emplace_back(i, allocation_type);
    }
  }

  if (!changed_allocations.empty()) {
    XLA_VLOG_DEVICE(5, executor->device_ordinal()) << absl::StreamFormat(
        "Buffer allocations changed address between module %s executions: "
        "[%s]",
        module_name_,
        absl::StrJoin(changed_allocations, ", ", absl::PairFormatter(":")));
  }
}

const BufferAssignmentProto* GpuExecutable::buffer_assignment_proto() const {
  return expose_buffer_assignment_proto_ ? &buffer_assignment_proto_ : nullptr;
}

absl::Status GpuExecutable::ExecuteThunks(
    const BufferAllocations& buffer_allocations,
    const ServiceExecutableRunOptions* run_options,
    std::optional<absl::Span<const BufferAllocation::Index>>
        persistent_alloc_indices) {
  tsl::profiler::TraceMe trace([&] {
    return tsl::profiler::TraceMeEncode(
        absl::StrFormat("[%d] GpuExecutable::ExecuteThunks",
                        run_options->device_ordinal()),
        {{"module_name", module_name_}});
  });

  if (VLOG_IS_ON(5)) {
    LogChangedAllocationsInBetweenExecutions(buffer_allocations, run_options);
  }

  se::DeviceAddressAllocator* const memory_allocator = run_options->allocator();
  // Force synchronous execution if the allocator requires it.
  const bool block_host_until_done =
      !memory_allocator->AllowsAsynchronousDeallocation();

  ABSL_RETURN_IF_ERROR(
      CheckCompatibilityWithServiceExecutableRunOptions(run_options));

  ScopedAnnotation annotation([&] { return module_annotations_.top_level; });
  ScopedModuleAnnotations module_annotations(&module_annotations_);

  Thunk::ExecutableSource executable_source = {"", binary_,
                                               &dnn_compiled_graphs_};

  se::StreamExecutor* executor = run_options->stream()->parent();

  XLA_VLOG_DEVICE(3, executor->device_ordinal()) << absl::StreamFormat(
      "ExecuteThunks: persistent_alloc_indices.size()=%d",
      buffer_allocator_->command_buffer_allocation_count());

  return ExecuteThunksImpl(
      runtime_debug_options_, module_name_, *thunk_executor_, executable_source,
      run_options, buffer_allocations, block_host_until_done,
      persistent_alloc_indices, num_additional_streams_,
      collective_memory_cache_, ffi_kernel_registry_,
      collective_use_minimal_resource_, locality_domain_count_);
}

int64_t GpuExecutable::SizeOfGeneratedCodeInBytes() const {
  int64_t size = binary().size();
  for (const BufferAllocation* allocation : GetAllocations()) {
    if (allocation->is_constant() || allocation->is_persistent()) {
      size += allocation->size();
    }
  }
  return size;
}

absl::StatusOr<TupleTree<std::optional<GpuExecutable::OutputInfo>>>
GetOutputInfo(const HloModule& hlo_module, const BufferAssignment& assignment) {
  const HloInstruction* root =
      hlo_module.entry_computation()->root_instruction();

  InstructionValueSet root_value_set =
      assignment.dataflow_analysis().GetInstructionValueSet(root);

  if (root_value_set.IsAmbiguous()) {
    return Unimplemented("Points-to set of root instruction is ambiguous");
  }

  TupleTree<std::optional<GpuExecutable::OutputInfo>> output(root->shape());
  ABSL_RETURN_IF_ERROR(output.ForEachMutableElementWithStatus(
      [&](const ShapeIndex& index,
          std::optional<GpuExecutable::OutputInfo>* info_slot) -> absl::Status {
        const auto& sources = root_value_set.element(index);
        // The points-to set is unambiguous so the set should be a
        // singleton. That is, we know exactly which instruction
        // produced the array at this element.
        CHECK_EQ(1, sources.values().size());
        HloInstruction* src_hlo = sources.values()[0]->instruction();

        GpuExecutable::OutputInfo& info = info_slot->emplace();
        info.passthrough = src_hlo->opcode() == HloOpcode::kParameter;
        ABSL_ASSIGN_OR_RETURN(
            const BufferAllocation::Slice slice,
            assignment.GetUniqueSlice(src_hlo, sources.values()[0]->index()));
        CHECK_EQ(slice.offset(), 0) << "Outputs should get its own slice";
        info.allocation_index = slice.index();

        info.alias_config =
            hlo_module.input_output_alias_config().GetAliasedParameter(index);

        return absl::OkStatus();
      }));
  return output;
}

GpuExecutableProto::OutputInfoProto GpuExecutable::OutputInfo::ToProto() const {
  GpuExecutableProto::OutputInfoProto proto;
  proto.set_allocation_index(allocation_index);
  proto.set_passthrough(passthrough);

  if (alias_config.has_value()) {
    proto.mutable_alias_config()->set_parameter_number(
        alias_config->parameter_number);
    proto.mutable_alias_config()->mutable_parameter_shape_index()->Assign(
        alias_config->parameter_index.begin(),
        alias_config->parameter_index.end());

    switch (alias_config->kind) {
      case xla::HloInputOutputAliasConfig::AliasKind::kMayAlias:
        proto.mutable_alias_config()->set_kind(Kind::MAY_ALIAS);
        break;
      case xla::HloInputOutputAliasConfig::AliasKind::kMustAlias:
        proto.mutable_alias_config()->set_kind(Kind::MUST_ALIAS);
        break;
    }
  }

  return proto;
}

absl::StatusOr<GpuExecutable::OutputInfo> GpuExecutable::OutputInfo::FromProto(
    const GpuExecutableProto::OutputInfoProto& proto) {
  OutputInfo output_info;
  output_info.allocation_index = proto.allocation_index();
  output_info.passthrough = proto.passthrough();
  if (proto.has_alias_config()) {
    xla::HloInputOutputAliasConfig::AliasKind alias_kind;
    switch (proto.alias_config().kind()) {
      case Kind::MAY_ALIAS:
        alias_kind = xla::HloInputOutputAliasConfig::AliasKind::kMayAlias;
        break;
      case Kind::MUST_ALIAS:
        alias_kind = xla::HloInputOutputAliasConfig::AliasKind::kMustAlias;
        break;
      default:
        return absl::InvalidArgumentError("Given alias kind is invalid");
    }
    const auto& parameter_shape_index =
        proto.alias_config().parameter_shape_index();
    output_info.alias_config.emplace(
        proto.alias_config().parameter_number(),
        ShapeIndex{parameter_shape_index.begin(), parameter_shape_index.end()},
        alias_kind);
  }
  return output_info;
}

absl::StatusOr<GpuExecutableProto> GpuExecutable::ToProto() const {
  GpuExecutableProto proto;
  proto.set_binary(binary_.data(), binary_.size());
  proto.mutable_dnn_compiled_graphs()->insert(dnn_compiled_graphs_.cbegin(),
                                              dnn_compiled_graphs_.cend());

  *proto.mutable_gpu_compute_capability() = gpu_version_.ToProto();

  // TODO(b/461380690): Generate the proto on-the-fly once we have a better way
  // to distinguish between compiler-generated and runtime-loaded GPU
  // executables.
  ABSL_ASSIGN_OR_RETURN(const auto& thunk_sequence_proto, thunk_sequence_proto_);
  proto.mutable_thunks()->Reserve(thunk_sequence_proto.size());
  for (const auto& thunk_proto : thunk_sequence_proto) {
    *proto.add_thunks() = thunk_proto;
  }

  proto.set_module_name(module_name_);
  *proto.mutable_program_shape() = program_shape_.ToProto();

  absl::Span<const BufferAllocation* const> allocations = GetAllocations();
  proto.mutable_buffer_allocations()->mutable_values()->Reserve(
      allocations.size());
  for (const auto& allocation : allocations) {
    proto.mutable_buffer_allocations()->mutable_values()->Add(
        allocation->ToProto());
  }

  *proto.mutable_buffer_assignment() = buffer_assignment_proto_;
  proto.set_buffer_allocations_debug_summary(buffer_allocations_debug_summary_);

  if (has_module()) {
    *proto.mutable_hlo_module_with_config() = module().ToProtoWithConfig(
        HloProtoOptions{/*deduplicate_backend_config=*/true});
  }

  proto.mutable_output_info_map()->Reserve(output_info_.size());
  for (const auto& [shape_index, output_info] : output_info_) {
    if (!output_info.has_value()) {
      continue;
    }
    auto map_entry = proto.add_output_info_map();
    *map_entry->mutable_shape_index() = shape_index.ToProto();
    *map_entry->mutable_output_info() = output_info->ToProto();
  }

  proto.mutable_constants()->Reserve(constants_.size());
  for (const auto& constant : constants_) {
    *proto.add_constants() = constant.ToProto(has_module());
  }

  *proto.mutable_executable_abi_version() = executable_abi_version_.proto();

  if (cpu_target_machine_options_.has_value()) {
    *proto.mutable_cpu_target_machine_options() =
        cpu_target_machine_options_->ToProto();
  }

  if (!gpu_topology_.has_value()) {
    return absl::FailedPreconditionError(
        "Cannot serialize GpuExecutable without gpu_topology.");
  }
  *proto.mutable_gpu_topology() = gpu_topology_->ToProto();

  return proto;
}

absl::StatusOr<GpuExecutable::ModuleConfigMetadata>
GpuExecutable::ModuleConfigMetadataFromProto(
    const HloModuleProtoWithConfig& proto,
    const DebugOptions& load_time_debug_options) {
  const HloModuleConfigProto& config = proto.config();
  ModuleConfigMetadata metadata;

  // Same defaults as `HloModuleConfig::CreateFromProto`.
  metadata.debug_options = config.has_debug_options()
                               ? config.debug_options()
                               : DefaultDebugOptionsIgnoringFlags();
  // Same overrides as `FromProto` applies to the deserialized module.
  ApplyLoadTimeDebugOptionsOverrides(load_time_debug_options,
                                     metadata.debug_options);

  metadata.slice_size = config.partition_size();

  // Like `HloModule::CreateFromProto`, fall back to the module's device
  // assignment if the config doesn't have one.
  if (config.has_static_device_assignment()) {
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<DeviceAssignment> device_assignment,
        DeviceAssignment::Deserialize(config.static_device_assignment()));
    metadata.static_device_assignment = std::move(*device_assignment);
  } else if (proto.hlo_module().has_device_assignment()) {
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<DeviceAssignment> device_assignment,
        DeviceAssignment::Deserialize(proto.hlo_module().device_assignment()));
    metadata.static_device_assignment = std::move(*device_assignment);
  }

  return metadata;
}

absl::StatusOr<std::unique_ptr<GpuExecutable>> GpuExecutable::FromProto(
    const GpuExecutableProto& proto,
    const se::DeviceDescription& device_description,
    absl::string_view platform_name, DebugOptions debug_options,
    const std::optional<se::KernelLoaderSpec::SymbolResolver>& symbol_resolver,
    std::shared_ptr<HloModule> debug_module) {
  Params params;
  params.debug_options = std::move(debug_options);
  params.enable_debug_info_manager =
      params.debug_options.xla_gpu_executable_embed_debug_info();
  const std::string& binary = proto.binary();
  params.binary.assign(binary.begin(), binary.end());
  if (debug_module != nullptr) {
    // The runtime metadata below is read from `proto`, not from the module. So
    // the module has to be the one that was serialized into `proto` (which is
    // what `GpuAotCompilationResult::LoadExecutable` passes).
    DCHECK(!proto.has_hlo_module_with_config() ||
           debug_module->name() ==
               proto.hlo_module_with_config().hlo_module().name())
        << "debug_module " << debug_module->name()
        << " doesn't match the serialized module "
        << proto.hlo_module_with_config().hlo_module().name();
    params.debug_module = std::move(debug_module);
  } else if (proto.has_hlo_module_with_config() &&
             proto.hlo_module_with_config().has_hlo_module()) {
    ABSL_ASSIGN_OR_RETURN(params.debug_module, HloModule::CreateFromProtoWithConfig(
                                              proto.hlo_module_with_config()));
  }
  if (params.debug_module != nullptr) {
    // The HLO module deserialized from the proto carries DebugOptions from the
    // process that originally compiled it. Override runtime-configurable
    // options (such as dump paths and execution timeouts) from the current
    // process's DebugOptions so serving flags take effect on loaded
    // executables.
    ApplyLoadTimeDebugOptionsOverrides(
        params.debug_options,
        params.debug_module->mutable_config().mutable_debug_options());
  }

  // Read the runtime metadata straight from the config proto, so that it
  // doesn't depend on the deserialized HLO module.
  std::optional<ModuleConfigMetadata> module_config_metadata;
  if (proto.has_hlo_module_with_config()) {
    ABSL_ASSIGN_OR_RETURN(module_config_metadata,
                     ModuleConfigMetadataFromProto(
                         proto.hlo_module_with_config(), params.debug_options));
  }
  if (!proto.has_buffer_assignment()) {
    return absl::InvalidArgumentError(
        "Serialized GpuExecutableProto must have buffer_assignment.");
  }
  params.buffer_assignment_proto = proto.buffer_assignment();

  params.allocations.reserve(proto.buffer_allocations().values_size());
  for (const BufferAllocationProto& allocation_proto :
       proto.buffer_allocations().values()) {
    params.allocations.push_back(BufferAllocation::FromProto(allocation_proto));
  }

  params.buffer_allocations_debug_summary =
      proto.buffer_allocations_debug_summary();

  for (const auto& [key, value] : proto.dnn_compiled_graphs()) {
    params.dnn_compiled_graphs.emplace(key, value);
  }

  ABSL_ASSIGN_OR_RETURN(se::TargetGpuComputeCapability target_compute_capability,
                   se::TargetGpuComputeCapability::FromProto(
                       proto.gpu_compute_capability()));

  if (!DeviceMatchesTargetDevice(device_description.gpu_compute_capability(),
                                 target_compute_capability)) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "GPU compute capability of serialized executable doesn't match target "
        "device capability. (serialized: %s, target: %s)",
        target_compute_capability.ToString(),
        device_description.gpu_compute_capability().ToString()));
  }

  params.device_description = device_description;
  params.target_compute_capability = target_compute_capability;

  if (proto.has_cpu_target_machine_options()) {
    ABSL_ASSIGN_OR_RETURN(params.cpu_target_machine_options,
                     xla::cpu::TargetMachineOptions::FromProto(
                         proto.cpu_target_machine_options()));
  }

  // TODO(b/567074116): Make `gpu_topology` mandatory in `FromProto` after April
  // 2027, once executables serialized before cl/989587532 have aged out of the
  // 6-month AOT backward compatibility window, before dropping `optional` from
  // `GpuExecutableProto.gpu_topology`.
  if (proto.has_gpu_topology()) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<const GpuTopology> gpu_topology,
                     GpuTopology::FromProto(proto.gpu_topology()));
    params.gpu_topology = *gpu_topology;
  }

  ThunkSequenceProto thunk_sequence_proto;
  *thunk_sequence_proto.mutable_thunks() = proto.thunks();
  ABSL_ASSIGN_OR_RETURN(
      ThunkSequence thunk_sequence,
      DeserializeThunkSequenceProto(
          thunk_sequence_proto, params.allocations, params.debug_module.get(),
          platform_name, target_compute_capability, params.gpu_topology,
          params.debug_options, symbol_resolver,
          params.cpu_target_machine_options));

  params.executable =
      std::make_unique<ThunkExecutor>(std::move(thunk_sequence));

  std::optional<absl::flat_hash_map<std::string, const HloInstruction*>>
      name_to_const = MakeConstantsMap(params.debug_module.get());

  params.constants.reserve(proto.constants().size());
  for (const auto& constant_proto : proto.constants()) {
    ABSL_ASSIGN_OR_RETURN(
        params.constants.emplace_back(),
        ConstantInfo::FromProto(constant_proto, name_to_const.has_value()
                                                    ? &*name_to_const
                                                    : nullptr));
  }

  params.module_name = proto.module_name();
  ABSL_ASSIGN_OR_RETURN(params.program_shape,
                   ProgramShape::FromProto(proto.program_shape()));

  params.output_info =
      TupleTree<std::optional<OutputInfo>>(params.program_shape.result());
  for (const auto& output_info_proto : proto.output_info_map()) {
    ShapeIndex shape_index =
        ShapeIndex::FromProto(output_info_proto.shape_index());
    ABSL_ASSIGN_OR_RETURN(OutputInfo output_info,
                     OutputInfo::FromProto(output_info_proto.output_info()));
    auto it = params.output_info.find(shape_index);
    if (it == params.output_info.end()) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Output info index %s is out of bounds for result shape %s",
          shape_index.ToString(), params.program_shape.result().ToString()));
    }
    it->second = std::move(output_info);
  }

  ABSL_ASSIGN_OR_RETURN(
      params.executable_abi_version,
      se::ExecutableAbiVersion::FromProto(proto.executable_abi_version()));

  return CreateImpl(std::move(params), std::move(module_config_metadata));
}

static absl::StatusOr<ExecutableBuildOptionsProto>
CreateSerializableBuildOptionsProto(const ExecutableBuildOptions& options) {
  ExecutableBuildOptions serializable_opts = options;
  // These fields are not serializable, and the toProto will fail if they are
  // set, but we also don't need them for the dump so just clear them.
  serializable_opts.set_layout_canonicalization_callback(nullptr);
  serializable_opts.set_compile_thread_pool(nullptr);

  return serializable_opts.ToProto();
}

absl::Status GpuExecutable::DumpExecutableIfEnabled(
    const ExecutableBuildOptions& options,
    const DebugOptions& debug_options) const {
  if (!debug_options.has_xla_dump_to() ||
      !debug_options.xla_gpu_experimental_dump_gpu_executable()) {
    return absl::OkStatus();
  }

  ABSL_ASSIGN_OR_RETURN(GpuExecutableProto gpu_executable_proto, ToProto());
  ExecutableAndOptionsProto dump_proto;
  ABSL_RETURN_IF_ERROR(
      WriteSplitGpuExecutable(std::move(gpu_executable_proto),
                              std::make_unique<riegeli::StringWriter<>>(
                                  dump_proto.mutable_serialized_executable())));
  ABSL_ASSIGN_OR_RETURN(
      *dump_proto.mutable_compile_options()->mutable_executable_build_options(),
      CreateSerializableBuildOptionsProto(options));

  constexpr absl::string_view kDumpFilename = "gpu_executable.riegeli";
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<riegeli::Writer> writer,
                   CreateRiegeliDumpWriter(debug_options, kDumpFilename,
                                           has_module() ? &module() : nullptr));
  ABSL_RETURN_IF_ERROR(
      WriteSplitExecutableAndOptions(dump_proto, std::move(writer)));

  return absl::OkStatus();
}

}  // namespace xla::gpu
