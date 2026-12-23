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

#include "xla/backends/gpu/runtime/thunk_proto_deserialization.h"

#include <memory>
#include <optional>
#include <utility>

#include "absl/base/nullability.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "google/protobuf/descriptor.h"
#include "google/protobuf/message.h"
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/backends/gpu/runtime/all_gather_thunk.h"
#include "xla/backends/gpu/runtime/all_reduce_thunk.h"
#include "xla/backends/gpu/runtime/all_to_all_thunk.h"
#include "xla/backends/gpu/runtime/async_execution.h"
#include "xla/backends/gpu/runtime/async_thunk.h"
#include "xla/backends/gpu/runtime/collective_broadcast_thunk.h"
#include "xla/backends/gpu/runtime/collective_group_thunk.h"
#include "xla/backends/gpu/runtime/collective_kernel_thunk.h"
#include "xla/backends/gpu/runtime/collective_permute_thunk.h"
#include "xla/backends/gpu/runtime/collective_reduce_thunk.h"
#include "xla/backends/gpu/runtime/conditional_thunk.h"
#include "xla/backends/gpu/runtime/convolution_reorder_thunk.h"
#include "xla/backends/gpu/runtime/convolution_thunk.h"
#include "xla/backends/gpu/runtime/copy_thunk.h"
#include "xla/backends/gpu/runtime/cudnn_thunk.h"
#include "xla/backends/gpu/runtime/custom_call_thunk.h"
#include "xla/backends/gpu/runtime/custom_kernel_thunk.h"
#include "xla/backends/gpu/runtime/device_to_device_copy_thunk.h"
#include "xla/backends/gpu/runtime/device_to_host_copy_thunk.h"
#include "xla/backends/gpu/runtime/dynamic_slice_fusion_v2_thunk.h"
#include "xla/backends/gpu/runtime/fft_thunk.h"
#include "xla/backends/gpu/runtime/gemm_thunk.h"
#include "xla/backends/gpu/runtime/gpublas_lt_matmul_thunk.h"
#include "xla/backends/gpu/runtime/host_execute_thunk.h"
#include "xla/backends/gpu/runtime/host_send_recv_thunk.h"
#include "xla/backends/gpu/runtime/host_to_device_copy_thunk.h"
#include "xla/backends/gpu/runtime/infeed_thunk.h"
#include "xla/backends/gpu/runtime/kernel_thunk.h"
#include "xla/backends/gpu/runtime/legacy_custom_call_thunk.h"
#include "xla/backends/gpu/runtime/memset_thunk.h"
#include "xla/backends/gpu/runtime/norm_thunk.h"
#include "xla/backends/gpu/runtime/outfeed_thunk.h"
#include "xla/backends/gpu/runtime/ragged_all_to_all_thunk.h"
#include "xla/backends/gpu/runtime/recv_thunk.h"
#include "xla/backends/gpu/runtime/replica_id_thunk.h"
#include "xla/backends/gpu/runtime/rng_get_and_update_state_thunk.h"
#include "xla/backends/gpu/runtime/rng_seed_thunk.h"
#include "xla/backends/gpu/runtime/select_k_thunk_proto_deserialization.h"
#include "xla/backends/gpu/runtime/send_thunk.h"
#include "xla/backends/gpu/runtime/sequential_thunk.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/backends/gpu/runtime/triangular_solve_thunk.h"
#include "xla/backends/gpu/runtime/while_thunk.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/service/buffer_allocation.h"
#include "xla/service/gpu_topology.h"
#include "xla/service/hlo.pb.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/target_gpu_compute_capability.h"
#include "xla/util.h"
#include "xla/xla.pb.h"

namespace xla::gpu {

namespace {

static std::optional<absl::string_view> GetStoredThunkTypeName(
    const ThunkProto& proto) {
  const tsl::protobuf::Descriptor* descriptor = proto.GetDescriptor();
  const tsl::protobuf::Reflection* reflection = proto.GetReflection();
  const tsl::protobuf::OneofDescriptor* impl_descriptor =
      descriptor->FindOneofByName("impl");
  const tsl::protobuf::FieldDescriptor* field_descriptor =
      reflection->GetOneofFieldDescriptor(proto, impl_descriptor);
  CHECK(impl_descriptor != nullptr);

  if (field_descriptor == nullptr) {
    // This happens when `proto` has no thunk set at all
    return std::nullopt;
  }

  return field_descriptor->name();
}

absl::StatusOr<std::unique_ptr<Thunk>> DeserializeThunkProtoImpl(
    const ThunkProto& thunk_proto,
    absl::Span<const BufferAllocation> buffer_allocations,
    const HloModule* absl_nullable hlo_module, absl::string_view platform_name,
    HostExecuteAsyncEventsMap& host_executable_async_events_map,
    std::shared_ptr<HostSendRecvAsyncEvents>& host_send_recv_async_events,
    AsyncExecutionMap& async_execution_map,
    std::shared_ptr<RngState>& rng_state,
    const se::TargetGpuComputeCapability& target_compute_capability,
    const std::optional<stream_executor::KernelLoaderSpec::SymbolResolver>&
        symbol_resolver,
    const std::optional<xla::cpu::TargetMachineOptions>&
        cpu_target_machine_options,
    const std::optional<GpuTopology>& gpu_topology,
    const DebugOptions& runtime_debug_options) {
  ABSL_ASSIGN_OR_RETURN(Thunk::ThunkInfo thunk_info,
                   Thunk::ThunkInfo::FromProto(thunk_proto.thunk_info()));
  auto deserializer = [&](const ThunkProto& thunk_proto) {
    return DeserializeThunkProtoImpl(
        thunk_proto, buffer_allocations, hlo_module, platform_name,
        host_executable_async_events_map, host_send_recv_async_events,
        async_execution_map, rng_state, target_compute_capability,
        symbol_resolver, cpu_target_machine_options, gpu_topology,
        runtime_debug_options);
  };

  switch (thunk_proto.impl_case()) {
    case ThunkProto::kSequentialThunk: {
      return SequentialThunk::FromProto(
          std::move(thunk_info), thunk_proto.sequential_thunk(), deserializer);
    }
    case ThunkProto::kCopyThunk:
      return CopyThunk::FromProto(std::move(thunk_info),
                                  thunk_proto.copy_thunk(), buffer_allocations);
    case ThunkProto::kDeviceToHostCopyThunk:
      return DeviceToHostCopyThunk::FromProto(
          std::move(thunk_info), thunk_proto.device_to_host_copy_thunk(),
          buffer_allocations);
    case ThunkProto::kHostToDeviceCopyThunk:
      return HostToDeviceCopyThunk::FromProto(
          std::move(thunk_info), thunk_proto.host_to_device_copy_thunk(),
          buffer_allocations);
    case ThunkProto::kDeviceToDeviceCopyThunk:
      return DeviceToDeviceCopyThunk::FromProto(
          std::move(thunk_info), thunk_proto.device_to_device_copy_thunk(),
          buffer_allocations);
    case ThunkProto::kWhileThunk:
      return WhileThunk::FromProto(
          std::move(thunk_info), thunk_proto.while_thunk(), buffer_allocations,
          deserializer,
          gpu_topology.has_value() ? gpu_topology->num_devices_per_host() : 0);
    case ThunkProto::kConditionalThunk:
      return ConditionalThunk::FromProto(
          std::move(thunk_info), thunk_proto.conditional_thunk(),
          buffer_allocations, deserializer,
          gpu_topology.has_value() ? gpu_topology->num_devices_per_host() : 0);
    case ThunkProto::kGemmThunk:
      return GemmThunk::FromProto(std::move(thunk_info),
                                  thunk_proto.gemm_thunk(), buffer_allocations);
    case ThunkProto::kTriangularSolveThunk:
      return TriangularSolveThunk::FromProto(
          std::move(thunk_info), thunk_proto.triangular_solve_thunk(),
          buffer_allocations);
    case ThunkProto::kKernelThunk:
      return KernelThunk::FromProto(
          std::move(thunk_info), thunk_proto.kernel_thunk(), buffer_allocations,
          gpu_topology.has_value() ? gpu_topology->num_devices_per_host() : 0);
    case ThunkProto::kReplicaIdThunk:
      return ReplicaIdThunk::FromProto(std::move(thunk_info),
                                       thunk_proto.replica_id_thunk(),
                                       buffer_allocations);
    case ThunkProto::kPartitionIdThunk:
      return PartitionIdThunk::FromProto(std::move(thunk_info),
                                         thunk_proto.partition_id_thunk(),
                                         buffer_allocations);
    case ThunkProto::kCudnnThunk:
      return CuDnnThunk::FromProto(
          std::move(thunk_info), thunk_proto.cudnn_thunk(), buffer_allocations);
    case ThunkProto::kMemzeroThunk:
      return MemzeroThunk::FromProto(std::move(thunk_info),
                                     thunk_proto.memzero_thunk(),
                                     buffer_allocations);
    case ThunkProto::kInfeedThunk:
      return InfeedThunk::FromProto(std::move(thunk_info),
                                    thunk_proto.infeed_thunk(),
                                    buffer_allocations);
    case ThunkProto::kCublasLtMatmulThunk:
      return CublasLtMatmulThunk::FromProto(
          std::move(thunk_info), thunk_proto.cublas_lt_matmul_thunk(),
          buffer_allocations, runtime_debug_options);
    case ThunkProto::kNormThunk:
      return NormThunk::FromProto(
          std::move(thunk_info), thunk_proto.norm_thunk(), buffer_allocations,
          gpu_topology.has_value() ? gpu_topology->num_devices_per_host() : 0);
    case ThunkProto::kConvolutionThunk:
      return ConvolutionThunk::FromProto(
          std::move(thunk_info), thunk_proto.convolution_thunk(),
          buffer_allocations,
          gpu_topology.has_value() ? gpu_topology->num_devices_per_host() : 0);
    case ThunkProto::kConvolutionReorderThunk: {
      return ConvolutionReorderThunk::FromProto(
          std::move(thunk_info), thunk_proto.convolution_reorder_thunk(),
          buffer_allocations);
    }
    case ThunkProto::kFftThunk:
      return FftThunk::FromProto(
          std::move(thunk_info), thunk_proto.fft_thunk(), buffer_allocations,
          gpu_topology.has_value() ? gpu_topology->num_devices_per_host() : 0);
    case ThunkProto::kMemset32BitValueThunk:
      return Memset32BitValueThunk::FromProto(
          std::move(thunk_info), thunk_proto.memset32bit_value_thunk(),
          buffer_allocations);
    case ThunkProto::kDynamicSliceFusionThunk: {
      auto deserializer =
          [&](const ThunkProto& thunk_proto,
              absl::Span<const BufferAllocation> custom_allocations) {
            return DeserializeThunkProtoImpl(
                thunk_proto, custom_allocations, hlo_module, platform_name,
                host_executable_async_events_map, host_send_recv_async_events,
                async_execution_map, rng_state, target_compute_capability,
                symbol_resolver, cpu_target_machine_options, gpu_topology,
                runtime_debug_options);
          };
      return DynamicSliceFusionV2Thunk::FromProto(
          std::move(thunk_info), thunk_proto.dynamic_slice_fusion_thunk(),
          buffer_allocations, deserializer);
    }
    case ThunkProto::kCustomCallThunk: {
      const auto& cc_proto = thunk_proto.custom_call_thunk();
      if (cc_proto.api_version() !=
          CustomCallApiVersion::API_VERSION_TYPED_FFI) {
        return LegacyCustomCallThunk::FromProto(
            std::move(thunk_info), cc_proto, buffer_allocations, platform_name);
      }
      return CustomCallThunk::FromProto(
          std::move(thunk_info), cc_proto, buffer_allocations, hlo_module,
          platform_name, target_compute_capability, cpu_target_machine_options);
    }
    case ThunkProto::kHostExecuteStartThunk:
      return HostExecuteStartThunk::FromProto(
          std::move(thunk_info), thunk_proto.host_execute_start_thunk(),
          buffer_allocations, host_executable_async_events_map,
          gpu_topology.has_value() ? gpu_topology->num_devices_per_host() : 0);
    case ThunkProto::kHostExecuteDoneThunk:
      return HostExecuteDoneThunk::FromProto(
          std::move(thunk_info), thunk_proto.host_execute_done_thunk(),
          buffer_allocations, host_executable_async_events_map,
          gpu_topology.has_value() ? gpu_topology->num_devices_per_host() : 0);
    // TODO: Remove this case on Apr 30, 2027
    case ThunkProto::kSelectKThunk:
      return DeserializeSelectKThunkProto(
          std::move(thunk_info), thunk_proto.select_k_thunk(),
          buffer_allocations, platform_name, target_compute_capability);
    case ThunkProto::kHostSendThunk:
      return HostSendThunk::FromProto(
          std::move(thunk_info), thunk_proto.host_send_thunk(),
          buffer_allocations, host_send_recv_async_events,
          gpu_topology.has_value() ? gpu_topology->num_devices_per_host() : 0);
    case ThunkProto::kHostSendDoneThunk:
      return HostSendDoneThunk::FromProto(
          std::move(thunk_info), thunk_proto.host_send_done_thunk(),
          buffer_allocations, host_send_recv_async_events,
          gpu_topology.has_value() ? gpu_topology->num_devices_per_host() : 0);
    case ThunkProto::kHostRecvThunk:
      return HostRecvThunk::FromProto(
          std::move(thunk_info), thunk_proto.host_recv_thunk(),
          buffer_allocations, host_send_recv_async_events,
          gpu_topology.has_value() ? gpu_topology->num_devices_per_host() : 0);
    case ThunkProto::kHostRecvDoneThunk:
      return HostRecvDoneThunk::FromProto(
          std::move(thunk_info), thunk_proto.host_recv_done_thunk(),
          buffer_allocations, host_send_recv_async_events,
          gpu_topology.has_value() ? gpu_topology->num_devices_per_host() : 0);
    case ThunkProto::kOutfeedThunk:
      return OutfeedThunk::FromProto(std::move(thunk_info),
                                     thunk_proto.outfeed_thunk(),
                                     buffer_allocations);
    case ThunkProto::kCustomKernelThunk:
      return CustomKernelThunk::FromProto(
          std::move(thunk_info), thunk_proto.custom_kernel_thunk(),
          buffer_allocations,
          gpu_topology.has_value() ? gpu_topology->num_devices_per_process()
                                   : 0,
          symbol_resolver);
    case ThunkProto::kAllGatherThunk:
      return AllGatherThunk::FromProto(std::move(thunk_info),
                                       thunk_proto.all_gather_thunk(),
                                       buffer_allocations);
    case ThunkProto::kAllReduceThunk:
      return AllReduceThunk::FromProto(std::move(thunk_info),
                                       thunk_proto.all_reduce_thunk(),
                                       buffer_allocations);
    case ThunkProto::kReduceScatterThunk:
      return ReduceScatterThunk::FromProto(std::move(thunk_info),
                                           thunk_proto.reduce_scatter_thunk(),
                                           buffer_allocations);
    case ThunkProto::kAllToAllThunk:
      return AllToAllThunk::FromProto(
          std::move(thunk_info), thunk_proto.all_to_all_thunk(),
          buffer_allocations,
          gpu_topology.has_value() ? gpu_topology->num_devices_per_host() : 0);
    case ThunkProto::kRaggedAllToAllThunk:
      return RaggedAllToAllThunk::FromProto(
          std::move(thunk_info), thunk_proto.ragged_all_to_all_thunk(),
          buffer_allocations,
          gpu_topology.has_value() ? gpu_topology->num_devices_per_host() : 0);
    case ThunkProto::kCollectivePermuteThunk:
      return CollectivePermuteThunk::FromProto(
          std::move(thunk_info), thunk_proto.collective_permute_thunk(),
          buffer_allocations);
    case ThunkProto::kSendThunk:
      return SendThunk::FromProto(std::move(thunk_info),
                                  thunk_proto.send_thunk(), buffer_allocations);
    case ThunkProto::kRecvThunk:
      return RecvThunk::FromProto(std::move(thunk_info),
                                  thunk_proto.recv_thunk(), buffer_allocations);
    case ThunkProto::kCollectiveBroadcastThunk:
      return CollectiveBroadcastThunk::FromProto(
          std::move(thunk_info), thunk_proto.collective_broadcast_thunk(),
          buffer_allocations,
          gpu_topology.has_value() ? gpu_topology->num_devices_per_host() : 0);
    case ThunkProto::kCollectiveReduceThunk:
      return CollectiveReduceThunk::FromProto(
          std::move(thunk_info), thunk_proto.collective_reduce_thunk(),
          buffer_allocations,
          gpu_topology.has_value() ? gpu_topology->num_devices_per_host() : 0);
    case ThunkProto::kCollectiveGroupThunk:
      return CollectiveGroupThunk::FromProto(
          std::move(thunk_info), thunk_proto.collective_group_thunk(),
          buffer_allocations, deserializer);
    case ThunkProto::kCollectiveKernelThunk:
      return CollectiveKernelThunk::FromProto(
          std::move(thunk_info), thunk_proto.collective_kernel_thunk(),
          buffer_allocations,
          gpu_topology.has_value() ? gpu_topology->num_devices_per_process()
                                   : 0);
    case ThunkProto::kAsyncStartThunk:
      return AsyncStartThunk::FromProto(
          std::move(thunk_info), thunk_proto.async_start_thunk(), deserializer,
          async_execution_map,
          gpu_topology.has_value() ? gpu_topology->num_devices_per_host() : 0);
    case ThunkProto::kAsyncDoneThunk:
      return AsyncDoneThunk::FromProto(std::move(thunk_info),
                                       thunk_proto.async_done_thunk(),
                                       async_execution_map);
    case ThunkProto::kRngSeedThunk:
      return RngSeedThunk::FromProto(std::move(thunk_info),
                                     thunk_proto.rng_seed_thunk(),
                                     buffer_allocations);
    case ThunkProto::kRngGetAndUpdateStateThunk: {
      std::shared_ptr<RngState> state = rng_state;
      if (state == nullptr) {
        state = std::make_shared<RngState>(
            gpu_topology.has_value() ? gpu_topology->num_devices_per_host()
                                     : 0);
      }
      ABSL_ASSIGN_OR_RETURN(std::unique_ptr<RngGetAndUpdateStateThunk> thunk,
                       RngGetAndUpdateStateThunk::FromProto(
                           std::move(thunk_info),
                           thunk_proto.rng_get_and_update_state_thunk(),
                           buffer_allocations, state));
      rng_state = std::move(state);
      return thunk;
    }
    default:
      std::optional<absl::string_view> unsupported_thunk_type =
          GetStoredThunkTypeName(thunk_proto);

      if (!unsupported_thunk_type.has_value()) {
        return absl::InvalidArgumentError(
            "Encountered ThunkProto without an embedded thunk. This indicates "
            "that the loaded executable contains a thunk type that is not "
            "supported by this version of XLA.");
      }

      return absl::InvalidArgumentError(absl::StrFormat(
          "Thunk deserialization of thunks of type %s is not yet supported.",
          GetStoredThunkTypeName(thunk_proto).value()));
  }
}

}  // namespace

absl::StatusOr<ThunkSequence> DeserializeThunkSequenceProto(
    const ThunkSequenceProto& thunk_sequence_proto,
    absl::Span<const BufferAllocation> buffer_allocations,
    const HloModule* absl_nullable hlo_module, absl::string_view platform_name,
    const se::TargetGpuComputeCapability& target_compute_capability,
    const std::optional<GpuTopology>& gpu_topology,
    const DebugOptions& runtime_debug_options,
    const std::optional<stream_executor::KernelLoaderSpec::SymbolResolver>&
        symbol_resolver,
    const std::optional<xla::cpu::TargetMachineOptions>&
        cpu_target_machine_options) {
  HostExecuteAsyncEventsMap host_executable_async_events_map;
  std::shared_ptr<HostSendRecvAsyncEvents> host_send_recv_async_events;
  AsyncExecutionMap async_execution_map;
  std::shared_ptr<RngState> rng_state;
  ThunkSequence sequence;
  for (const ThunkProto& thunk_proto : thunk_sequence_proto.thunks()) {
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<Thunk> thunk,
        DeserializeThunkProtoImpl(
            thunk_proto, buffer_allocations, hlo_module, platform_name,
            host_executable_async_events_map, host_send_recv_async_events,
            async_execution_map, rng_state, target_compute_capability,
            symbol_resolver, cpu_target_machine_options, gpu_topology,
            runtime_debug_options));
    sequence.push_back(std::move(thunk));
  }
  return sequence;
}

}  // namespace xla::gpu
