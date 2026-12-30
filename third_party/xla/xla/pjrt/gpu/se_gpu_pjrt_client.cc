/* Copyright 2020 The OpenXLA Authors.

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

#include "xla/pjrt/gpu/se_gpu_pjrt_client.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/btree_map.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/backends/gpu/collectives/allocator_memory_registration.h"
#include "xla/backends/gpu/collectives/gpu_clique.h"
#include "xla/backends/gpu/collectives/gpu_clique_key.h"
#include "xla/backends/gpu/collectives/gpu_cliques.h"
#include "xla/backends/gpu/collectives/gpu_collectives.h"
#include "xla/backends/gpu/collectives/gpu_communicator.h"
#include "xla/backends/gpu/hlo/analysis/gpu_memory_space_assignment.h"
#include "xla/backends/gpu/runtime/gpu_executable_run_options.h"
#include "xla/backends/gpu/target_config/target_config.h"
#include "xla/client/local_client.h"
#include "xla/core/collectives/clique_id.h"
#include "xla/core/collectives/collectives.h"
#include "xla/core/collectives/communicator.h"
#include "xla/core/collectives/rank_id.h"
#include "xla/executable_run_options.h"
#include "xla/future.h"
#include "xla/pjrt/async_work_runner.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/common_pjrt_client.h"
#include "xla/pjrt/device_event.h"
#include "xla/pjrt/device_event_utils.h"
#include "xla/pjrt/distributed/in_memory_key_value_store.h"
#include "xla/pjrt/distributed/key_value_store_interface.h"
#include "xla/pjrt/distributed/protocol.pb.h"
#include "xla/pjrt/distributed/topology_util.h"
#include "xla/pjrt/gpu/allocator_config.h"
#include "xla/pjrt/gpu/cross_host_transfer_clique_key.h"
#include "xla/pjrt/gpu/gpu_dma_buf_cache.h"
#include "xla/pjrt/gpu/gpu_helpers.h"
#include "xla/pjrt/gpu/se_gpu_pjrt_cross_host_transfer.pb.h"
#include "xla/pjrt/gpu/se_gpu_pjrt_runtime_abi_version.h"
#include "xla/pjrt/gpu/se_gpu_topology_description.h"
#include "xla/pjrt/gpu/vmm_allocator_gate.h"
#include "xla/pjrt/host_memory_allocator.h"
#include "xla/pjrt/host_memory_spaces.h"
#include "xla/pjrt/linearize_throttler.h"
#include "xla/pjrt/pjrt_abi_version.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_common.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_device_description.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/plugin/xla_gpu/xla_gpu_client_options.h"
#include "xla/pjrt/proto/topology_description.pb.h"
#include "xla/pjrt/raw_buffer.h"
#include "xla/pjrt/se/buffer_sequencing_event.h"
#include "xla/pjrt/se/local_device_state.h"
#include "xla/pjrt/se/pjrt_stream_executor_client.h"
#include "xla/pjrt/se/pjrt_stream_executor_device_description.h"
#include "xla/pjrt/se/se_raw_buffer.h"
#include "xla/pjrt/se/tracked_device_buffer.h"
#include "xla/pjrt/worker_thread.h"
#include "xla/runtime/device_id.h"
#include "xla/runtime/hang_watchdog.h"
#include "xla/runtime/process_id.h"
#include "xla/service/compiler.h"
#include "xla/service/gpu_topology.h"
#include "xla/service/gpu_topology.pb.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_address_allocator.h"
#include "xla/stream_executor/device_address_vmm_allocator.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/device_description.pb.h"
#include "xla/stream_executor/device_interconnect_resource.h"
#include "xla/stream_executor/gpu/dma_buf.h"
#include "xla/stream_executor/gpu/gpu_executor.h"
#include "xla/stream_executor/gpu/locality_domain_memory.h"
#include "xla/stream_executor/integrations/tf_allocator_adapter.h"
#include "xla/stream_executor/memory_space.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/concurrency/async_value.h"
#include "xla/tsl/concurrency/async_value_ref.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/tsl/framework/allocator.h"
#include "xla/tsl/framework/bfc_allocator.h"
#include "xla/tsl/protobuf/coordination_service.pb.h"
#include "xla/tsl/util/env_var.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/context.h"
#include "tsl/platform/fingerprint.h"
#include "tsl/platform/numa.h"
#include "tsl/platform/protobuf.h"
#include "tsl/platform/random.h"
#include "tsl/profiler/lib/nvtx_utils.h"
#include "tsl/profiler/lib/traceme.h"

#if defined(GOOGLE_CUDA) || defined(TENSORFLOW_USE_ROCM) || \
    defined(TENSORFLOW_USE_SYCL)
#include "xla/backends/gpu/runtime/buffer_allocations.h"
#include "xla/backends/gpu/runtime/gpu_constants.h"
#include "xla/backends/gpu/runtime/gpu_executable.h"
#include "xla/backends/gpu/runtime/gpu_executable_buffer_allocator.h"
#include "xla/backends/gpu/runtime/stream_executor_util.h"
#include "xla/backends/gpu/runtime/thunk_executor.h"
#include "xla/debug_options_flags.h"
#include "xla/hlo/ir/hlo_input_output_alias_config.h"
#include "xla/pjrt/gpu/gpu_metrics.h"
#include "xla/pjrt/proto/compile_options.pb.h"
#include "xla/pjrt/se/stream_executor_executable.pb.h"
#include "xla/tsl/framework/scoped_allocation_trace.h"
#include "xla/tuple_tree.h"
#include "xla/xla.pb.h"
#endif  // GOOGLE_CUDA || TENSORFLOW_USE_ROCM || TENSORFLOW_USE_SYCL

#if GOOGLE_CUDA
#include "third_party/gpus/cuda/include/cuda.h"
#include "third_party/gpus/cuda/include/cuda_runtime_api.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/gpu/gpu_cudamallocasync_allocator.h"
#endif

namespace xla {

absl::Status RunCallbackOnStream(
    se::Stream* stream, AsyncWorkRunner* async_work_runner,
    absl::AnyInvocable<void() &&> callback,
    absl::AnyInvocable<void(absl::Status) &&> error_callback) {
  if (error_callback) {
    error_callback = [cb = std::move(error_callback),
                      worker = async_work_runner](absl::Status status) mutable {
      worker->Execute(
          [cb = std::move(cb), status]() mutable { std::move(cb)(status); });
    };
  }
  return stream->DoHostCallbackWithStatus(
      [cb = std::move(callback), worker = async_work_runner]() mutable {
        worker->Execute([cb = std::move(cb)]() mutable { std::move(cb)(); });
        return absl::OkStatus();
      },
      std::move(error_callback));
}

static std::shared_ptr<StreamExecutorGpuTopologyDescription>
CreateSEGpuTopology(absl::string_view platform_name,
                    std::shared_ptr<const GpuTopology> gpu_topology,
                    se::StreamExecutor* s) {
  std::optional<se::GpuTargetConfigProto> target_config;
  // Temporary ability to disable TargetConfig via env var until
  // internal tests can be fixed.
  const char* disable_target_config_str =
      std::getenv("PJRT_GPU_SE_DISABLE_TARGET_CONFIG");
  int disable_target_config = 0;
  if (s &&
      (!disable_target_config_str ||
       !absl::SimpleAtoi(disable_target_config_str, &disable_target_config) ||
       disable_target_config != 1)) {
    target_config = xla::gpu::GpuTargetConfig(s).ToProto();
  }
  absl::flat_hash_map<std::string, PjRtDeviceAttribute> attrs;
  if (target_config.has_value()) {
    std::string attr;
    if (tsl::protobuf::TextFormat::PrintToString(*target_config, &attr)) {
      attrs["target_config"] = std::move(attr);
    }
  }

  std::string host_target_machine_options;
  if (tsl::protobuf::TextFormat::PrintToString(
          xla::cpu::TargetMachineOptions().ToProto(),
          &host_target_machine_options)) {
    attrs["host_target_machine_options"] =
        std::move(host_target_machine_options);
  }

  return std::make_shared<xla::StreamExecutorGpuTopologyDescription>(
      tsl::Fingerprint64(platform_name), platform_name,
      s ? GetGpuPlatformVersion(s->GetDeviceDescription()) : "<unknown>",
      std::move(gpu_topology), attrs, target_config);
}

static se::StreamExecutor* GetFirstExecutor(
    absl::Span<const std::unique_ptr<LocalDeviceState>> local_device_states) {
  for (const auto& state : local_device_states) {
    if (state != nullptr) {
      return state->executor();
    }
  }
  return nullptr;
}

namespace {

// Derives the platform version string (e.g. "cuda 12080") from the runtime
// device description, independent of compile-time macros.
static std::string GpuPlatformVersionFromDevices(
    const StreamExecutorGpuRawClient* raw_client,
    absl::Span<const std::unique_ptr<CommonPjRtDevice>> devices) {
  for (const std::unique_ptr<CommonPjRtDevice>& device : devices) {
    auto local_device_state =
        raw_client->GetLocalDeviceState(device->local_device_id());
    if (!local_device_state.ok()) {
      continue;
    }
    const se::DeviceDescription& desc =
        local_device_state.value()->executor()->GetDeviceDescription();
    std::string version = GetGpuPlatformVersion(desc);
    if (version != "<unknown>") {
      return version;
    }
  }
  return "<unknown>";
}

}  // namespace

void StreamExecutorGpuRawClient::UpdateGlobalProcessInfo(
    absl::Span<xla::coordination::TaskInfo> infos) {
  if (!abort_collectives_on_failure_) {
    return;
  }
  absl::Status s = ::xla::gpu::UpdateGlobalProcessInfo(infos);
  if (!s.ok()) {
    LOG(WARNING) << s;
  }
}

void StreamExecutorGpuRawClient::UpdateCompileOptionsTopology(
    const PjRtTopologyDescription& topology, CompileOptions* options) const {
  options->executable_build_options.set_gpu_topology(
      absl::down_cast<const StreamExecutorGpuTopologyDescription*>(&topology)
          ->gpu_topology());
}

// ==== Start cross-host transfer implementations ==== //

// Anonymous namespace for se_gpu_pjrt_client.cc internal cross-host transfer
// helpers.
namespace {

// Creates a communicator for a cross-host transfer; used by the original
// cross-host transfers API.
absl::StatusOr<std::unique_ptr<Communicator>> CreateTransferCommunicator(
    LocalDeviceState* local_device, gpu::GpuCollectives* gpu_collectives,
    CliqueId clique_id, bool is_sender) {
  VLOG(3) << "Creating a new communicator for cross host transfer, is_sender = "
          << is_sender;

  // Create the communicator.
  //
  // TODO(mwhittaker): The way we are constructing GpuCliqueKeys is a
  // big hack. This code doesn't know the GlobalDeviceId of the sending
  // process. Instead, we use two arbitrary GlobalDeviceIds. This
  // works because NcclCommunicators don't actually use the
  // GlobalDeviceIds. Instead, they just need to the know the number
  // of devices (2 in this case).
  gpu::GpuCliqueKey clique_key(
      /*devices=*/{GlobalDeviceId(0), GlobalDeviceId(1)},
      /*num_local_participants=*/1);
  CliqueIds clique_ids(clique_id);
  gpu::GpuCollectives::Device collectives_device(local_device->executor());
  std::vector<Collectives::DeviceRank> ranks = {
      Collectives::DeviceRank(&collectives_device, RankId(is_sender ? 1 : 0))};
  gpu::GpuCollectives::Config config;

  ABSL_ASSIGN_OR_RETURN(std::vector<std::unique_ptr<Communicator>> communicators,
                   gpu_collectives->CreateCommunicators(clique_key, clique_ids,
                                                        ranks, config));
  CHECK_EQ(communicators.size(), 1);

  return std::move(communicators[0]);
}

// Helper structs / classes for second cross-host transfers API.
using AcquiredCliqueAndCommunicator =
    std::pair<std::shared_ptr<gpu::LockableGpuClique::Lock>,
              gpu::GpuCommunicator*>;

class PreparedTransfer {
 public:
  StreamExecutorGpuRawClient* client_;
  gpu::GpuCliqueKey clique_key_;
  PjRtRawBufferRef raw_buffer_;
  tsl::AsyncValueRef<BufferSequencingEvent> transfer_event_;
  AcquiredCliqueAndCommunicator clique_and_communicator_;
  bool is_sender_;

  PreparedTransfer(StreamExecutorGpuRawClient* client,
                   gpu::GpuCliqueKey clique_key, PjRtRawBufferRef raw_buffer,
                   tsl::AsyncValueRef<BufferSequencingEvent> transfer_event,
                   AcquiredCliqueAndCommunicator clique_and_communicator,
                   bool is_sender)
      : client_(client),
        clique_key_(std::move(clique_key)),
        raw_buffer_(std::move(raw_buffer)),
        transfer_event_(std::move(transfer_event)),
        clique_and_communicator_(std::move(clique_and_communicator)),
        is_sender_(is_sender) {}

  PreparedTransfer(PreparedTransfer&&) = default;
  PreparedTransfer& operator=(PreparedTransfer&&) = default;

  ~PreparedTransfer() {
    if (!transfer_event_ || transfer_event_->IsDefined()) {
      return;
    }
    LOG(WARNING)
        << "PreparedTransfer destroyed with unfulfilled transfer_event.";
    client_->SetEventAsError(
        transfer_event_,
        absl::InternalError(
            "PreparedTransfer destroyed without fulfilling transfer_event."));
  }
};

static absl::Duration PjRtClientWatchdogTimeout() {
  const auto& debug_options = GetDebugOptionsFromFlags();
  absl::Duration timeout = absl::InfiniteDuration();
  if (!debug_options.xla_gpu_execution_terminate_timeout().empty()) {
    if (!absl::ParseDuration(
            debug_options.xla_gpu_execution_terminate_timeout(), &timeout)) {
      LOG(WARNING) << "Failed to parse xla_gpu_execution_terminate_timeout: "
                   << debug_options.xla_gpu_execution_terminate_timeout();
      return absl::InfiniteDuration();
    }
  }
  return timeout;
}

// Acquire the GPU clique and communicator for a given clique key.
absl::StatusOr<AcquiredCliqueAndCommunicator> AcquireCliqueAndCommunicator(
    StreamExecutorGpuRawClient* client, gpu::GpuCollectives* gpu_collectives,
    const gpu::GpuCliqueKey& clique_key,
    absl::Span<const std::vector<GlobalDeviceId>> device_groups,
    gpu::AcquiredCliquesMap& acquired_cliques_map, RankId rank_id,
    se::Stream* stream) {
  gpu::CliqueIdCallback clique_id_callback =
      client->gpu_run_options()->clique_id_callback();

  // Acquire the GPU clique for this receive. Guard the acquisition with a hang
  // watchdog because AcquireClique can block indefinitely inside ncclCommInit
  // waiting for remote nodes during NCCL communicator setup.
  if (!acquired_cliques_map.contains(clique_key)) {
    int32_t device_ordinal = stream->parent()->device_ordinal();
    absl::Duration watchdog_timeout = PjRtClientWatchdogTimeout();

    std::shared_ptr<HangWatchdog::Guard> guard = nullptr;
    if (watchdog_timeout < absl::InfiniteDuration()) {
      std::string watchdog_name =
          absl::StrFormat("[%d] PjRt GPU client AcquireClique for %v",
                          device_ordinal, clique_key);
      guard = HangWatchdog::Global().Watch(
          watchdog_name, watchdog_timeout,
          HangWatchdog::Abort(watchdog_name, watchdog_timeout));
    }

    ABSL_ASSIGN_OR_RETURN(
        acquired_cliques_map[clique_key],
        AcquireClique(gpu_collectives,
                      /*device=*/stream->parent(), RunId(0), clique_key,
                      device_groups, clique_id_callback, rank_id,
                      acquired_cliques_map,
                      /*max_nchannels=*/0));
  }
  std::shared_ptr<gpu::LockableGpuClique::Lock> clique =
      acquired_cliques_map[clique_key];

  // Get the communicator to use for this receive.
  std::optional<Communicator*> maybe_communicator = (*clique)->comm(rank_id);
  if (!maybe_communicator.has_value()) {
    return absl::InternalError(
        "AcquireCliqueAndCommunicator: Unable to get communicator from "
        "acquired GPU clique.");
  }

  return AcquiredCliqueAndCommunicator{
      std::move(clique),
      absl::down_cast<gpu::GpuCommunicator*>(*maybe_communicator)};
}

// Create a `PreparedTransfer` object bundling together state needed to perform
// a transfer.
absl::StatusOr<PreparedTransfer> PrepareTransfer(
    StreamExecutorGpuRawClient* client, gpu::GpuCollectives* gpu_collectives,
    se::Stream* stream, GlobalDeviceId src_global_device_id,
    GlobalDeviceId dst_global_device_id, PjRtRawBufferRef raw_buffer,
    gpu::AcquiredCliquesMap& acquired_cliques_map,
    tsl::AsyncValueRef<BufferSequencingEvent> transfer_event, bool is_sender,
    const std::optional<std::array<IncarnationId, 2>>& incarnations) {
  GlobalDeviceId src_device(src_global_device_id.value());
  GlobalDeviceId dst_device(dst_global_device_id.value());

  tsl::profiler::TraceMe trace([&] {
    return absl::StrFormat("PrepareTransfer: src=%v dst=%v", src_device,
                           dst_device);
  });

  const gpu::GpuCliqueKey clique_key =
      CrossHostTransferCliqueKey(src_device, dst_device, incarnations);

  // Get the clique and communicator for the transfer.
  ABSL_ASSIGN_OR_RETURN(
      AcquiredCliqueAndCommunicator clique_and_communicator,
      AcquireCliqueAndCommunicator(client, gpu_collectives, clique_key,
                                   /*device_groups=*/{{src_device, dst_device}},
                                   acquired_cliques_map,
                                   RankId(is_sender ? 0 : 1), stream));

  // Return the result.
  return PreparedTransfer(client, std::move(clique_key), std::move(raw_buffer),
                          std::move(transfer_event),
                          std::move(clique_and_communicator), is_sender);
}

// Groups transfers by clique key, preserving the order in which each clique
// key first appears in `prepared_transfers`.
//
// Cross-host transfers deadlock unless all participating ranks process clique
// groups in the same order. We guarantee that if every rank submits its
// transfers in a mutually consistent order, the returned grouping will be
// consistent across ranks too.
std::vector<std::pair<gpu::GpuCliqueKey, std::vector<PreparedTransfer>>>
GroupTransfersByCliqueKey(std::vector<PreparedTransfer>&& prepared_transfers) {
  std::vector<std::pair<gpu::GpuCliqueKey, std::vector<PreparedTransfer>>>
      grouped_results;
  absl::flat_hash_map<gpu::GpuCliqueKey, size_t> key_to_group_idx;
  for (auto& prepared_transfer : prepared_transfers) {
    auto [it, inserted] = key_to_group_idx.try_emplace(
        prepared_transfer.clique_key_, grouped_results.size());
    if (inserted) {
      grouped_results.emplace_back(prepared_transfer.clique_key_,
                                   std::vector<PreparedTransfer>{});
    }
    size_t group_idx = it->second;
    grouped_results[group_idx].second.push_back(std::move(prepared_transfer));
  }
  return grouped_results;
}

void FulfillDeviceEvent(PjRtStreamExecutorRawClient* client,
                        LocalDeviceState* local_device_state,
                        se::Stream* stream,
                        tsl::AsyncValueRef<BufferSequencingEvent> device_event,
                        const absl::Status& status) {
  if (!status.ok()) {
    client->SetEventAsError(device_event, status);
    return;
  }
  absl::Status s = client->AllocateAndRecordEvent(
      device_event, local_device_state, stream, "CrossHostTransferBuffers");
  if (!s.ok()) {
    client->SetEventAsError(device_event, s);
  }
}

absl::Status WaitForDeviceEventRefsOnStream(
    PjRtDeviceEventSpan device_event_refs, se::Stream* stream) {
  for (size_t i = 0; i < device_event_refs.size(); ++i) {
    PjRtDeviceEventPtr event = device_event_refs[i];
    tsl::AsyncValuePtr<BufferSequencingEvent> event_ref =
        event.down_cast<BufferSequencingEvent>();
    if (!event_ref) {
      return InvalidArgument(
          "WaitForDeviceEventRefsOnStream assumes that all input "
          "PjRtDeviceEventRefs are backed by BufferSequencingEventRefs.");
    }
    event_ref->WaitForEventOnStream(stream);
    if (auto* status = event_ref.value()->GetErrorIfPresent();
        status != nullptr) {
      return *status;
    }
  }
  return absl::OkStatus();
}
}  // namespace

absl::StatusOr<PjRtDeviceEventRefVector>
StreamExecutorGpuRawClient::CrossHostTransferBuffers(
    PjRtDeviceEventRefVector transfer_dependencies,
    std::vector<CommonPjRtClient::CrossHostTransferSpec> transfer_specs) {
  // Validate arguments.
  for (int i = 0; i < transfer_specs.size(); ++i) {
    if (transfer_specs[i].raw_buffer->memory_space()->devices().size() != 1) {
      return InvalidArgument(
          "CrossHostTransferBuffers: Received a raw buffer with a memory space "
          "that is not attached to exactly 1 device.");
    }
    PjRtDevice* buffer_device =
        transfer_specs[i].raw_buffer->memory_space()->devices()[0];
    if (!buffer_device->IsAddressable()) {
      return InvalidArgument(
          "CrossHostTransferBuffers: raw buffer %d is on non-addressable "
          "device with global device id %d.",
          i, buffer_device->global_device_id().value());
    }
    // Each transfer must be between an addressable and a non-addressable
    // device. If both devices are addressable, then both a data transfer and a
    // 'normal' XLA SPMD executable may try to acquire the same GPU clique,
    // causing issues.
    GlobalDeviceId remote_id = (transfer_specs[i].src_global_device_id ==
                                buffer_device->global_device_id())
                                   ? transfer_specs[i].dst_global_device_id
                                   : transfer_specs[i].src_global_device_id;
    ABSL_ASSIGN_OR_RETURN(PjRtDevice * remote_device,
                     buffer_device->client()->LookupDevice(remote_id));
    if (remote_device->IsAddressable()) {
      return InvalidArgument(
          "CrossHostTransferBuffers: remote device for buffer %d is "
          "addressable (global device id %d), but cross-host transfers must "
          "be between an addressable and a non-addressable device.",
          i, remote_id.value());
    }
  }

  // Group the transfers by their buffers' device.
  absl::flat_hash_map<PjRtDevice*, std::vector<int>> transfers_by_device;
  for (int i = 0; i < transfer_specs.size(); ++i) {
    PjRtDevice* buffer_device =
        transfer_specs[i].raw_buffer->memory_space()->devices()[0];
    transfers_by_device[buffer_device].push_back(i);
  }

  // We will register a single transfer event for all transfers to/from the same
  // device. We will collect the references to those events inside
  // output_transfer_events. This will eventually be returned to the user.
  std::vector<PjRtDeviceEventRef> output_transfer_events(transfer_specs.size(),
                                                         PjRtDeviceEventRef());

  // Schedule transfers.
  for (const auto& [device, transfer_idxs] : transfers_by_device) {
    const GlobalDeviceId device_id = device->global_device_id();

    // Create a transfer event for transfers on this device.
    tsl::AsyncValueRef<BufferSequencingEvent> transfer_event =
        BufferSequencingEvent::Create(this->async_work_runner());

    // Form transfer specs.
    std::vector<CommonPjRtClient::CrossHostTransferSpec> curr_transfer_specs;
    curr_transfer_specs.reserve(transfer_idxs.size());

    for (int idx : transfer_idxs) {
      // Keep raw_buffer alive until transfer_event completes, preventing
      // the allocation from being freed while the transfer is in-flight.
      transfer_event.AndThen(
          [raw_buffer = transfer_specs[idx].raw_buffer]() {});
      curr_transfer_specs.push_back(std::move(transfer_specs[idx]));
      output_transfer_events[idx] = PjRtDeviceEventRef(transfer_event);
    }

    // Get the local_device_state and use it to schedule transfers. Fail
    // transfers early if we cannot get the local_device_state.
    auto local_device_state_or = GetLocalDeviceState(device->local_device_id());
    if (!local_device_state_or.ok()) {
      SetEventAsError(transfer_event, local_device_state_or.status());
      continue;
    }
    LocalDeviceState* local_device_state = *local_device_state_or;

    // Launch ScheduleTransfersOnLocalDevice on either the async dispatch thread
    // of the calling thread.
    if (local_device_state->async_dispatch_thread()) {
      local_device_state->async_dispatch_thread()->Schedule(
          tsl::WithCurrentContext(
              [this, local_device_state, device_id, transfer_dependencies,
               curr_transfer_specs = std::move(curr_transfer_specs),
               transfer_event = std::move(transfer_event)]() mutable {
                ScheduleTransfersOnLocalDevice(local_device_state, device_id,
                                               std::move(transfer_event),
                                               std::move(transfer_dependencies),
                                               std::move(curr_transfer_specs));
              }));
    } else {
      ScheduleTransfersOnLocalDevice(
          local_device_state, device_id, std::move(transfer_event),
          transfer_dependencies, std::move(curr_transfer_specs));
    }
  }

  PjRtDeviceEventRefVector result;
  result.reserve(output_transfer_events.size());
  for (auto& ev : output_transfer_events) {
    result.push_back(std::move(ev));
  }
  return result;
}

void StreamExecutorGpuRawClient::ScheduleTransfersOnLocalDevice(
    LocalDeviceState* local_device_state, GlobalDeviceId device_id,
    tsl::AsyncValueRef<BufferSequencingEvent> transfer_event,
    PjRtDeviceEventRefVector transfer_dependencies,
    std::vector<CommonPjRtClient::CrossHostTransferSpec> transfer_specs) {
  tsl::profiler::TraceMe trace([&] {
    return tsl::profiler::TraceMeEncode(
        absl::StrFormat(
            "[%v] StreamExecutorGpuRawClient::ScheduleTransfersOnLocalDevice",
            local_device_state->local_device_id()),
        {{"num_buffers", transfer_specs.size()}});
  });

  se::Stream* stream = local_device_state->GetDeviceToDeviceStream();
  std::vector<PreparedTransfer> prepared_transfers;
  prepared_transfers.reserve(transfer_specs.size());

  auto prepare_transfers = [&]() -> absl::Status {
    gpu::GpuCollectives* gpu_collectives =
        gpu::GpuCollectives::Default(stream->parent()->GetPlatform()->Name());

    gpu::AcquiredCliquesMap acquired_cliques_map;
    for (int i = 0; i < transfer_specs.size(); ++i) {
      const bool is_sender =
          device_id == transfer_specs[i].src_global_device_id;
      ABSL_ASSIGN_OR_RETURN(
          PreparedTransfer prepared_transfer,
          PrepareTransfer(this, gpu_collectives, stream,
                          transfer_specs[i].src_global_device_id,
                          transfer_specs[i].dst_global_device_id,
                          std::move(transfer_specs[i].raw_buffer),
                          acquired_cliques_map, transfer_event, is_sender,
                          transfer_specs[i].incarnations));

      prepared_transfers.push_back(std::move(prepared_transfer));
    }

    return absl::OkStatus();
  };

  if (absl::Status status = prepare_transfers(); !status.ok()) {
    FulfillDeviceEvent(this, local_device_state, stream, transfer_event,
                       status);
    return;
  }

  // Form the closure called for each group of transfers.
  auto launch_transfer_group =
      [](gpu::GpuCommunicator* gpu_communicator,
         absl::Span<PreparedTransfer> prepared_transfers,
         se::Stream* stream) -> absl::Status {
    for (PreparedTransfer& prepared_transfer : prepared_transfers) {
      // Launch the transfer.
      auto mem = prepared_transfer.raw_buffer_
                     ->down_cast<PjRtStreamExecutorRawBuffer>()
                     ->device_buffer();

      // We always set `peer` to RankId(1) if we are the sender, and RankId(0)
      // if we are the receiver. This is because `PrepareTransfer()` always
      // acquires a GPU clique where the sender is rank 0 and the receiver is
      // rank 1.
      if (prepared_transfer.is_sender_) {
        ABSL_RETURN_IF_ERROR(gpu_communicator->LaunchSend(
            /*send_buffer=*/mem->mem(),
            /*dtype=*/U8,
            /*count=*/mem->mem().size(),
            /*peer=*/RankId(1),
            /*executor=*/gpu::GpuCollectives::On(*stream)));
      } else {
        ABSL_RETURN_IF_ERROR(gpu_communicator->LaunchRecv(
            /*recv_buffer=*/mem->mem(),
            /*dtype=*/U8,
            /*count=*/mem->mem().size(),
            /*peer=*/RankId(0),
            /*executor=*/gpu::GpuCollectives::On(*stream)));
      }
    }
    return absl::OkStatus();
  };

  // Form the closure to schedule on the device's execute thread.
  auto execute_transfers_fn =
      [this, local_device_state, stream,
       transfer_dependencies = std::move(transfer_dependencies),
       prepared_transfers = std::move(prepared_transfers),
       launch_transfer_group = std::move(launch_transfer_group),
       transfer_event = std::move(transfer_event)]() mutable {
        // Wait for transfer dependencies.
        if (auto status =
                WaitForDeviceEventRefsOnStream(transfer_dependencies, stream);
            !status.ok()) {
          FulfillDeviceEvent(this, local_device_state, stream, transfer_event,
                             status);
          return;
        }

        // Group transfers by GPU clique.
        std::vector<std::pair<gpu::GpuCliqueKey, std::vector<PreparedTransfer>>>
            grouped_transfers =
                GroupTransfersByCliqueKey(std::move(prepared_transfers));

        // Transfers for a particular clique are executed as a group. This
        // vector holds group futures for each clique_key in grouped_transfers.
        std::vector<Future<>> group_futures;
        group_futures.reserve(grouped_transfers.size());

        for (auto& [clique_key, curr_transfers] : grouped_transfers) {
          tsl::profiler::TraceMe trace([&k = clique_key] {
            return tsl::profiler::TraceMeEncode("LaunchTransfer",
                                                {{"clique", k}});
          });

          // Get the communicator on which we will execute this group of
          // transfers. We assume each clique key is associated with a unique
          // communicator, so we just take the communicator of the first
          // transfer_idx of this clique key.
          gpu::GpuCommunicator* gpu_communicator =
              curr_transfers[0].clique_and_communicator_.second;

          // Launch the group of transfers.
          group_futures.push_back(gpu_communicator->GroupExecute(
              [&launch_transfer_group, &curr_transfers = curr_transfers, stream,
               gpu_communicator]() {
                return launch_transfer_group(
                    gpu_communicator, absl::MakeSpan(curr_transfers), stream);
              }));
        }

        // On a separate thread pool, await group futures and fulfill buffer
        // sequencing events and promises.
        Future<> all_transfers_future = JoinFutures(group_futures);

        all_transfers_future.OnReady(
            *async_work_runner(),
            [this, local_device_state, stream, transfer_event,
             grouped_transfers = std::move(grouped_transfers)](
                const absl::Status& status) mutable {
              // Add transfer_event onto the stream.
              FulfillDeviceEvent(this, local_device_state, stream,
                                 transfer_event, status);
            });
      };

  // Schedule transfers on the execute thread.
  local_device_state->execute_thread()->Schedule(
      std::move(execute_transfers_fn));
}

namespace {

absl::Status SignalTransferDone(KeyValueStoreInterface& kv_store,
                                absl::string_view key, int num_buffers,
                                int delta) {
  if (delta < num_buffers) {
    ABSL_ASSIGN_OR_RETURN(int64_t count,
                     kv_store.Increment(absl::StrCat(key, "/count"), delta));
    if (count < num_buffers) {
      return absl::OkStatus();
    }
  }
  return kv_store.Set(absl::StrCat(key, "/done"), "");
}

}  // namespace

// Coalesces KV store completion signals for cross-host transfers sharing the
// same rendezvous key.
class StreamExecutorGpuRawClient::RemoteTransferBatcher
    : public std::enable_shared_from_this<RemoteTransferBatcher> {
 public:
  RemoteTransferBatcher(std::shared_ptr<KeyValueStoreInterface> kv_store,
                        AsyncWorkRunner* async_work_runner)
      : kv_store_(std::move(kv_store)), async_work_runner_(async_work_runner) {}

  void Shutdown() {
    absl::MutexLock lock(mu_);
    async_work_runner_ = nullptr;
  }

  void Signal(std::string key, int num_buffers,
              PjRtBuffer::RemoteSendCallback on_done) {
    {
      absl::MutexLock lock(mu_);

      if (async_work_runner_ != nullptr) {
        auto [it, inserted] = pending_.try_emplace(key);
        it->second.push_back(std::move(on_done));
        if (inserted) {
          async_work_runner_->Execute(
              [self = shared_from_this(), key = std::move(key), num_buffers]() {
                self->Flush(key, num_buffers);
              });
        }
        return;
      }
    }
    // Client is tearing down; signal inline rather than touching a destroyed
    // `AsyncWorkRunner`.
    absl::Status s =
        SignalTransferDone(*kv_store_, key, num_buffers, /*delta=*/1);
    on_done(s, /*sends_were_enqueued=*/s.ok());
  }

 private:
  void Flush(const std::string& key, int num_buffers) {
    while (true) {
      std::vector<PjRtBuffer::RemoteSendCallback> callbacks;
      {
        absl::MutexLock lock(mu_);
        auto it = pending_.find(key);
        if (it->second.empty()) {
          pending_.erase(it);
          return;
        }
        callbacks.swap(it->second);
      }

      absl::Status s =
          SignalTransferDone(*kv_store_, key, num_buffers, callbacks.size());
      for (PjRtBuffer::RemoteSendCallback& on_done : callbacks) {
        on_done(s, /*sends_were_enqueued=*/s.ok());
      }
    }
  }

  std::shared_ptr<KeyValueStoreInterface> kv_store_;
  absl::Mutex mu_;
  AsyncWorkRunner* async_work_runner_ ABSL_GUARDED_BY(mu_);
  absl::flat_hash_map<std::string, std::vector<PjRtBuffer::RemoteSendCallback>>
      pending_ ABSL_GUARDED_BY(mu_);
};

std::shared_ptr<StreamExecutorGpuRawClient::RemoteTransferBatcher>
StreamExecutorGpuRawClient::GetRemoteTransferBatcher() {
  absl::MutexLock lock(mu_);
  if (remote_transfer_batcher_ == nullptr) {
    remote_transfer_batcher_ = std::make_shared<RemoteTransferBatcher>(
        kv_store_, this->async_work_runner());
  }
  return remote_transfer_batcher_;
}

StreamExecutorGpuRawClient::~StreamExecutorGpuRawClient() {
  std::shared_ptr<RemoteTransferBatcher> batcher;
  {
    absl::MutexLock lock(mu_);
    batcher = std::move(remote_transfer_batcher_);
  }
  if (batcher != nullptr) {
    batcher->Shutdown();
  }
}

void StreamExecutorGpuRawClient::ScheduleRemoteSend(
    LocalDeviceId local_device_id, int memory_kind_id,
    PjRtRawBufferRef raw_buffer, PjRtDeviceEventRefVector definition_events,
    PjRtDeviceEventPromiseRef usage_event_promise,
    Future<std::string> serialized_descriptor,
    PjRtBuffer::RemoteSendCallback on_done) {
  BufferSequencingEventRef usage_event =
      BufferSequencingEvent::Create(this->async_work_runner());

  // Keep memory alive until the event is done.
  usage_event.AndThen([raw_buffer]() {});

  // `WaitForAllocation` below is deferred until the descriptor and the
  // definition events are ready, so record the allocation event now.
  // `raw_buffer` is null for error buffers, whose error is reported through
  // `definition_events` below.
  if (raw_buffer != nullptr) {
    MaterializeAllocationEvent(*raw_buffer);
  }

  serialized_descriptor.OnReady(
      [this, on_done = std::move(on_done),
       definition_events = std::move(definition_events),
       raw_buffer = std::move(raw_buffer),
       usage_event](absl::StatusOr<std::string> serialized_descriptor) mutable {
        if (!serialized_descriptor.ok()) {
          on_done(serialized_descriptor.status(),
                  /*sends_were_enqueued=*/false);
          SetEventAsError(usage_event, serialized_descriptor.status());
          return;
        }
        PjRtDeviceEventSpan definition_events_span(definition_events);
        ExecuteWhenReady(
            definition_events_span, async_work_runner(),
            [this, on_done = std::move(on_done),
             definition_events = std::move(definition_events),
             raw_buffer = std::move(raw_buffer),
             usage_event = std::move(usage_event),
             serialized_descriptor =
                 *std::move(serialized_descriptor)]() mutable {
              auto status = [&]() -> absl::Status {
                ABSL_RETURN_IF_ERROR(GetErrors(definition_events));

                if (!kv_store_) {
                  return xla::FailedPrecondition(
                      "Cross-host transfers require a key-value store, but "
                      "none was configured");
                }

                auto* se_raw_buffer =
                    raw_buffer->down_cast<PjRtStreamExecutorRawBuffer>();
                auto* local_device = se_raw_buffer->local_device();
                auto* executor = absl::down_cast<se::gpu::GpuExecutor*>(
                    local_device->executor());
                auto* stream = local_device->num_ready_d2d_streams() > 0
                                   ? local_device->GetReadyCopyStream()
                                   : local_device->GetDeviceToDeviceStream();

                auto mem = se_raw_buffer->device_buffer()->mem();
                const size_t size = se_raw_buffer->GetOnDeviceSizeInBytes();
                ABSL_RETURN_IF_ERROR(WaitForAllocation(stream, *raw_buffer));

                StreamExecutorGpuCrossHostRecvDescriptor desc;
                if (!desc.ParseFromString(serialized_descriptor)) {
                  return xla::Internal("Failed to parse serialized descriptor");
                }
                if (desc.rendezvous_key().empty()) {
                  return xla::Internal(
                      "Empty rendezvous key in serialized descriptor");
                }
                if (desc.num_buffers() <= 0) {
                  return xla::Internal(
                      "Invalid num_buffers (%d) in serialized descriptor",
                      desc.num_buffers());
                }

                // Import the receiver's allocations. Note that the returned
                // addresses are the beginning of the allocation range, so we
                // need to add the offset to get the actual address.
                if (!desc.buffer_handle().empty()) {
                  ABSL_ASSIGN_OR_RETURN(
                      std::shared_ptr<se::DeviceAddressBase> dst_base,
                      GetOrImportFabricHandle(executor, desc.buffer_handle()));
                  usage_event.AndThen([dst_base]() {});

                  // Copy the source buffer into the destination buffer.
                  se::DeviceAddressBase dst(
                      static_cast<char*>(dst_base->opaque()) +
                          desc.buffer_offset(),
                      size);
                  ABSL_RETURN_IF_ERROR(stream->Memcpy(&dst, mem, size));
                }

                ABSL_RETURN_IF_ERROR(AllocateAndRecordEvent(
                    usage_event, local_device, stream, "CrossHostSendBuffers"));

                // Signal transfer completion via key-value store after GPU
                // execution completes.
                return stream->DoHostCallback(
                    [batcher = GetRemoteTransferBatcher(),
                     key = desc.rendezvous_key(),
                     num_buffers = desc.num_buffers(), on_done]() mutable {
                      batcher->Signal(std::move(key), num_buffers,
                                      std::move(on_done));
                    });
              }();
              if (!status.ok()) {
                std::move(on_done)(status, /*sends_were_enqueued=*/false);
                VLOG(2) << "CrossHostSendBuffers failed: " << status;
                SetEventAsError(usage_event, status);
              }
            });
      });
  usage_event_promise.Set(PjRtDeviceEventRef(std::move(usage_event)));
}

// Keeps track of the state of an in-flight cross-host recv.
class StreamExecutorGpuRawClient::CrossHostRecvState
    : public std::enable_shared_from_this<CrossHostRecvState> {
 public:
  CrossHostRecvState(std::string transfer_key, int num_buffers,
                     const std::shared_ptr<KeyValueStoreInterface>& kv_store,
                     AsyncWorkRunner* async_work_runner,
                     std::shared_ptr<RemoteTransferBatcher> batcher)
      : transfer_key_(std::move(transfer_key)),
        batcher_(std::move(batcher)),
        cancelled_(num_buffers, false) {
    promises_.reserve(num_buffers);
    futures_.reserve(num_buffers);
    for (int i = 0; i < num_buffers; ++i) {
      std::tie(promises_.emplace_back(), futures_.emplace_back()) =
          tsl::MakePromiseOnce();
    }

    kv_store->AsyncGet(
        absl::StrCat(transfer_key_, "/done"),
        [promises = promises_, kv_store, transfer_key = transfer_key_,
         async_work_runner](const absl::StatusOr<std::string>& result) mutable {
          for (tsl::PromiseOnce<>& promise : promises) {
            promise.Set(result.status());
          }
          if (result.ok()) {
            async_work_runner->Execute([kv_store = std::move(kv_store),
                                        transfer_key =
                                            std::move(transfer_key)]() {
              if (absl::Status s = kv_store->Delete(transfer_key); !s.ok()) {
                LOG(DFATAL) << "Failed to delete rendezvous keys for transfer "
                            << transfer_key << ": " << s;
              }
            });
          }
        });
  }

  const std::vector<Future<>>& futures() const { return futures_; }

  // Cancels the transfer associated with the given serialized descriptor. Per
  // the cross-host send/recv API contract, a given transfer must either
  // complete successfully or cancelled exactly once.
  void NotifyCancellation(absl::string_view serialized_descriptor,
                          absl::Status reason,
                          std::function<void(absl::Status)> on_canceled) {
    StreamExecutorGpuCrossHostRecvDescriptor desc;
    absl::Status status = [&]() -> absl::Status {
      if (reason.ok()) {
        return xla::InvalidArgument("Cancellation reason must be non-OK");
      }
      if (!desc.ParseFromString(serialized_descriptor)) {
        return xla::Internal("Failed to parse serialized descriptor");
      }
      if (desc.buffer_index() < 0 || desc.buffer_index() >= promises_.size()) {
        return xla::Internal("Buffer index out of range: [0, %d, %d)",
                             desc.buffer_index(), promises_.size());
      }
      if (desc.rendezvous_key() != transfer_key_) {
        return xla::Internal(
            "Rendezvous key mismatch in serialized descriptor: got %s, "
            "expected %s",
            desc.rendezvous_key(), transfer_key_);
      }
      absl::MutexLock lock(mu_);
      if (cancelled_[desc.buffer_index()]) {
        return xla::Internal(
            "Received multiple cancellations for the same cross-host recv");
      }
      cancelled_[desc.buffer_index()] = true;
      return absl::OkStatus();
    }();
    if (!status.ok()) {
      on_canceled(std::move(status));
      return;
    }

    // Keep `this` alive in case fulfilling the promise drops the caller's
    // notifier. Fulfill before signaling so `/done` cannot resolve it with OK
    // first; if already set, `AsyncGet` finished and no KV write is needed.
    std::shared_ptr<CrossHostRecvState> self = shared_from_this();
    if (!promises_[desc.buffer_index()].Set(reason)) {
      on_canceled(absl::OkStatus());
      return;
    }
    VLOG(3) << "Received cancellation request for buffer "
            << desc.buffer_index() << " (key: " << desc.rendezvous_key()
            << "): " << reason;

    batcher_->Signal(transfer_key_, promises_.size(),
                     [on_canceled = std::move(on_canceled)](
                         absl::Status s, bool /*sends_were_enqueued*/) {
                       on_canceled(std::move(s));
                     });
  }

 private:
  std::string transfer_key_;
  std::shared_ptr<RemoteTransferBatcher> batcher_;
  std::vector<tsl::PromiseOnce<>> promises_;
  std::vector<Future<>> futures_;

  absl::Mutex mu_;
  std::vector<bool> cancelled_ ABSL_GUARDED_BY(mu_);
};

absl::StatusOr<PjRtDeviceEventRefVector>
StreamExecutorGpuRawClient::CrossHostReceiveBuffersInto(
    absl::Span<const PjRtRawBufferRef> buffers,
    PjRtCrossHostRecvNotifier notifier,
    PjRtDeviceEventSpan transfer_dependency_avs) {
  // Validate arguments.
  if (buffers.empty()) {
    return InvalidArgument(
        "buffers parameter empty in CrossHostReceiveBuffersInto");
  }

  if (!kv_store_) {
    return xla::FailedPrecondition(
        "Cross-host transfers require a key-value store, but none was "
        "configured");
  }

  PJRT_Memory* const memory_space = buffers[0]->c_memory_space();
  if (memory_space->memory_kind_id !=
      StreamExecutorGpuHbmMemorySpace::kKindId) {
    return xla::InvalidArgument(
        "Cross-host transfers are only supported for HBM buffers, but got "
        "buffers on memory space kind_id %d",
        memory_space->memory_kind_id);
  }

  std::vector<PjRtRawBufferRef> raw_buffers;
  raw_buffers.reserve(buffers.size());
  for (const PjRtRawBufferRef& raw_buffer : buffers) {
    if (raw_buffer->c_memory_space() != memory_space) {
      return xla::InvalidArgument(
          "Cross-host transfers require all buffers in a batch to be on the "
          "same device");
    }
    raw_buffers.push_back(raw_buffer);
    // Obtaining the allocation event is deferred to `async_work_runner()`
    // below, so record the allocation event now.
    MaterializeAllocationEvent(*raw_buffer);
  }

  PjRtDeviceEventRefVector transfer_dependencies;
  transfer_dependencies.reserve(transfer_dependency_avs.size());
  for (size_t i = 0; i < transfer_dependency_avs.size(); ++i) {
    transfer_dependencies.push_back(transfer_dependency_avs[i].CopyRef());
  }

  // All buffers are on the same device.
  LocalDeviceState* local_device =
      raw_buffers[0]->down_cast<PjRtStreamExecutorRawBuffer>()->local_device();
  se::Stream* stream = local_device->num_ready_d2d_streams() > 0
                           ? local_device->GetReadyCopyStream()
                           : local_device->GetDeviceToDeviceStream();

  std::vector<BufferSequencingEventRef> buffer_sequencing_events;
  buffer_sequencing_events.reserve(buffers.size());
  for (int i = 0; i < buffers.size(); ++i) {
    buffer_sequencing_events.push_back(
        BufferSequencingEvent::Create(this->async_work_runner()));
  }

  ExecuteWhenReady(
      transfer_dependency_avs, async_work_runner(),
      [this, raw_buffers = std::move(raw_buffers),
       transfer_dependencies = std::move(transfer_dependencies),
       buffer_sequencing_events, notifier = std::move(notifier), local_device,
       stream]() mutable {
        auto fail_recv = [&](const absl::Status& status) {
          VLOG(2) << "CrossHostReceiveBuffersInto failed: " << status;
          for (const auto& buffer_sequencing_event : buffer_sequencing_events) {
            SetEventAsError(buffer_sequencing_event, status);
          }
          notifier(status);
        };

        if (absl::Status status = GetErrors(transfer_dependencies);
            !status.ok()) {
          fail_recv(status);
          return;
        }

        // The cross-host copy is executed on the sender's device-to-device
        // stream once `notifier` delivers the exported fabric handles, so wait
        // on the host for the receiver's compute stream to pass each buffer's
        // allocation event before exporting descriptors and notifying the
        // sender.
        absl::InlinedVector<tsl::RCReference<tsl::AsyncValue>, 4>
            allocation_events;
        for (const PjRtRawBufferRef& raw_buffer : raw_buffers) {
          auto* se_raw_buffer =
              raw_buffer->down_cast<PjRtStreamExecutorRawBuffer>();
          absl::StatusOr<BufferSequencingEventRef> allocation_event =
              se_raw_buffer->device_buffer()->GetDefinitionEvent(
                  async_work_runner(), /*nullptr_if_past=*/true);
          if (!allocation_event.ok()) {
            fail_recv(allocation_event.status());
            return;
          }
          if (*allocation_event && !allocation_event->IsAvailable()) {
            allocation_events.push_back(allocation_event->CopyRCRef());
          }
        }

        auto recv = [this, raw_buffers = std::move(raw_buffers),
                     buffer_sequencing_events =
                         std::move(buffer_sequencing_events),
                     notifier = std::move(notifier), local_device,
                     stream]() mutable {
          const uint64_t transfer_id = tsl::random::New64();
          const std::string transfer_key =
              absl::StrCat("pjrt_gpu_remote_recv_", transfer_id);

          auto results = [&]() -> absl::StatusOr<std::vector<Future<>>> {
            auto* executor = absl::down_cast<se::gpu::GpuExecutor*>(
                local_device->executor());

            StreamExecutorGpuCrossHostRecvDescriptor desc;
            std::vector<PjRtCrossHostRecvDescriptors> serialized_descriptors;
            serialized_descriptors.reserve(raw_buffers.size());

            for (int i = 0; i < raw_buffers.size(); ++i) {
              auto* se_raw_buffer =
                  raw_buffers[i]->down_cast<PjRtStreamExecutorRawBuffer>();

              tsl::AsyncValueRef<RawSEDeviceMemory> mem =
                  se_raw_buffer->device_buffer();

              // Keep mem alive until the Recv has finished executing.
              buffer_sequencing_events[i].AndThen([mem]() {});

              // Export the buffer fabric handle and use it as a descriptor to
              // be sent to the sender.
              desc.Clear();
              desc.set_buffer_index(i);
              if (mem->mem().size() > 0) {
                ABSL_ASSIGN_OR_RETURN(
                    se::DeviceAddressBase range,
                    executor->GetAllocationRange(mem->mem().opaque()));
                const uintptr_t buffer_offset =
                    reinterpret_cast<intptr_t>(mem->mem().opaque()) -
                    reinterpret_cast<intptr_t>(range.opaque());
                // A growing BFC buffer may span physical mappings. This
                // descriptor carries only one fabric handle, so it cannot
                // represent that span.
                if (buffer_offset > range.size() ||
                    mem->mem().size() > range.size() - buffer_offset) {
                  return Unimplemented(
                      "Cross-host fabric transfer of a buffer spanning "
                      "physical "
                      "allocations is not supported.");
                }
                ABSL_ASSIGN_OR_RETURN(
                    *desc.mutable_buffer_handle(),
                    GetOrExportFabricHandle(executor, range.opaque()));
                desc.set_buffer_offset(buffer_offset);
              }
              desc.set_rendezvous_key(transfer_key);
              desc.set_num_buffers(raw_buffers.size());

              serialized_descriptors.push_back(
                  PjRtCrossHostRecvDescriptors{{desc.SerializeAsString()}});
            }

            auto state = std::make_shared<CrossHostRecvState>(
                transfer_key, raw_buffers.size(), kv_store_,
                async_work_runner(), GetRemoteTransferBatcher());

            // Notify the receiver of the descriptors and cancellation callback.
            // The caller is responsible for sending the descriptors to the
            // sender and/or cancelling the transfer if needed.
            VLOG(3) << "Notifying receiver of descriptors for cross-host recv "
                       "of "
                    << serialized_descriptors.size() << " buffers";
            notifier(PjRtCrossHostRecvState{
                /*descriptors=*/std::move(serialized_descriptors),
                /*cancel_notifier=*/
                std::bind_front(&CrossHostRecvState::NotifyCancellation, state),
            });

            return state->futures();
          }();
          if (!results.ok()) {
            VLOG(2) << "CrossHostReceiveBuffersInto failed: "
                    << results.status();
            for (const auto& buffer_sequencing_event :
                 buffer_sequencing_events) {
              SetEventAsError(buffer_sequencing_event, results.status());
            }
            // Descriptor consumers must also see the failure; they may be
            // waiting for this callback before they can start or cancel the
            // remote send.
            notifier(results.status());
            return;
          }

          CHECK_EQ(results->size(), buffer_sequencing_events.size());
          for (int i = 0; i < buffer_sequencing_events.size(); ++i) {
            (*results)[i].OnReady([this, local_device, stream,
                                   event = buffer_sequencing_events[i]](
                                      const absl::Status& status) {
              if (status.ok()) {
                absl::Status s = AllocateAndRecordEvent(
                    event, local_device, stream, "CrossHostReceiveBuffersInto");
                if (!s.ok()) {
                  SetEventAsError(event, s);
                }
              } else {
                SetEventAsError(event, status);
              }
            });
          }
        };

        if (allocation_events.empty()) {
          recv();
        } else {
          async_work_runner()->ExecuteWhenReady(allocation_events,
                                                std::move(recv));
        }
      });

  PjRtDeviceEventRefVector definition_events;
  for (const auto& buffer_sequencing_event : buffer_sequencing_events) {
    definition_events.push_back(PjRtDeviceEventRef(buffer_sequencing_event));
  }
  return definition_events;
}

absl::StatusOr<std::string> StreamExecutorGpuRawClient::GetOrExportFabricHandle(
    se::StreamExecutor* executor, void* ptr) {
  if (!cache_fabric_handles_) {
    return absl::down_cast<se::gpu::GpuExecutor*>(executor)->ExportFabricHandle(
        ptr);
  }

  absl::MutexLock l(mu_);

  auto key = std::make_pair(executor, ptr);
  const auto it = exported_fabric_handles_.find(key);
  if (it != exported_fabric_handles_.end()) {
    return it->second;
  }

  ABSL_ASSIGN_OR_RETURN(
      std::string handle,
      absl::down_cast<se::gpu::GpuExecutor*>(executor)->ExportFabricHandle(
          ptr));
  exported_fabric_handles_[key] = handle;
  return handle;
}

absl::StatusOr<std::shared_ptr<se::DeviceAddressBase>>
StreamExecutorGpuRawClient::GetOrImportFabricHandle(
    se::StreamExecutor* executor, absl::string_view fabric_handle) {
  auto* const gpu_executor = absl::down_cast<se::gpu::GpuExecutor*>(executor);
  auto import_fabric_handle =
      [&]() -> absl::StatusOr<std::shared_ptr<se::DeviceAddressBase>> {
    ABSL_ASSIGN_OR_RETURN(se::DeviceAddressBase address,
                     gpu_executor->ImportFabricHandle(fabric_handle));
    return std::shared_ptr<se::DeviceAddressBase>(
        new se::DeviceAddressBase(address),
        [gpu_executor](se::DeviceAddressBase* address) {
          gpu_executor->Deallocate(address);
          delete address;
        });
  };

  if (!cache_fabric_handles_) {
    return import_fabric_handle();
  }

  absl::MutexLock l(mu_);

  auto key = std::make_pair(executor, std::string(fabric_handle));
  const auto it = imported_fabric_handles_.find(key);
  if (it != imported_fabric_handles_.end()) {
    return it->second;
  }

  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<se::DeviceAddressBase> address,
                   import_fabric_handle());
  return imported_fabric_handles_[key] = std::move(address);
}

namespace {

class GpuExternalDmaAccess : public PjRtRawBufferInterface::ExternalDmaAccess {
 public:
  GpuExternalDmaAccess(tsl::AsyncValueRef<RawSEDeviceMemory> device_buffer,
                       std::shared_ptr<se::gpu::DmaBuf> dma_buf,
                       uint64_t offset, uint64_t size, uint64_t region_id)
      : ExternalDmaAccess(PjRtRawBufferInterface::ExternalDmaInfo{
            /*fd=*/dma_buf->fd(),
            /*offset=*/offset,
            /*size=*/size,
            /*region_id=*/region_id,
        }),
        device_buffer_(std::move(device_buffer)),
        dma_buf_(std::move(dma_buf)) {}

  ~GpuExternalDmaAccess() override = default;

 private:
  // Order matters: `dma_buf_` is destroyed before `device_buffer_` so any
  // uncached fd is closed before releasing the backing device memory.
  tsl::AsyncValueRef<RawSEDeviceMemory> device_buffer_;
  std::shared_ptr<se::gpu::DmaBuf> dma_buf_;
};

absl::StatusOr<GpuDmaBufCache::ExportedDmaBuf> ExportDeviceBufferDmaBuf(
    GpuDmaBufCache& cache, const se::gpu::GpuExecutor& gpu_executor,
    const se::DeviceAddressBase& mem) {
  if (mem.opaque() == nullptr || mem.size() == 0) {
    return absl::InvalidArgumentError(
        "Cannot acquire external DMA access for empty buffer.");
  }
  return cache.GetOrExport(gpu_executor.device_ordinal(), mem,
                           [&gpu_executor](const se::DeviceAddressBase& range) {
                             return gpu_executor.ExportDmaBuf(range);
                           });
}

}  // namespace

tsl::AsyncValueRef<PjRtRawBufferInterface::ExternalDmaAccess>
StreamExecutorGpuRawClient::AcquireExternalDmaAccess(
    LocalDeviceState* local_device, const PJRT_Memory* memory_space,
    tsl::AsyncValueRef<RawSEDeviceMemory> device_buffer) {
  if (IsOnCpu(memory_space)) {
    return tsl::MakeErrorAsyncValueRef(absl::InvalidArgumentError(
        "External DMA is only supported for device memory, not host memory."));
  }
  auto* const gpu_executor =
      dynamic_cast<se::gpu::GpuExecutor*>(local_device->executor());
  if (gpu_executor == nullptr || !gpu_executor->is_dma_buf_supported()) {
    return tsl::MakeErrorAsyncValueRef(absl::UnimplementedError(
        "External DMA is not supported by this GPU device."));
  }

  tsl::AsyncValueRef<GpuExternalDmaAccess> result =
      tsl::MakeUnconstructedAsyncValueRef<GpuExternalDmaAccess>();
  device_buffer.AndThen([cache = dma_buf_cache_, gpu_executor, device_buffer,
                         result,
                         async_work_runner = async_work_runner()]() mutable {
    if (device_buffer.IsError()) {
      result.SetError(device_buffer.GetError());
      return;
    }
    const se::DeviceAddressBase mem = device_buffer->mem();
    absl::StatusOr<GpuDmaBufCache::ExportedDmaBuf> exported =
        ExportDeviceBufferDmaBuf(*cache, *gpu_executor, mem);
    if (!exported.ok()) {
      result.SetError(exported.status());
      return;
    }
    // The allocator can return memory that an earlier computation is still
    // using. An external engine is not ordered against that computation, so
    // the access becomes available only after the memory may be accessed.
    absl::StatusOr<BufferSequencingEventRef> allocation_event =
        device_buffer->GetDefinitionEvent(async_work_runner,
                                          /*nullptr_if_past=*/true);
    if (!allocation_event.ok()) {
      result.SetError(allocation_event.status());
      return;
    }
    BufferSequencingEventRef event = *std::move(allocation_event);
    if (!event) {
      // The sync point has already passed, so the memory may be accessed now.
      result.emplace(std::move(device_buffer), std::move(exported->dma_buf),
                     exported->offset, mem.size(), exported->region_id);
      return;
    }
    event.AndThen([event, result = std::move(result),
                   device_buffer = std::move(device_buffer),
                   dma_buf = std::move(exported->dma_buf),
                   offset = exported->offset, size = mem.size(),
                   region_id = exported->region_id]() mutable {
      if (event.IsError()) {
        result.SetError(event.GetError());
        return;
      }
      result.emplace(std::move(device_buffer), std::move(dma_buf), offset, size,
                     region_id);
    });
  });
  return result;
}

// ==== End cross-host transfer implementations ==== //

void StreamExecutorGpuRawClient::RecordMemoryStats(
    LocalDeviceState* local_device_state) {
#if defined(GOOGLE_CUDA) || defined(TENSORFLOW_USE_ROCM) || \
    defined(TENSORFLOW_USE_SYCL)
  int64_t free_memory, total_memory;
  if (local_device_state != nullptr) {
    se::StreamExecutor* executor = local_device_state->executor();
    int device_ordinal = executor->device_ordinal();
    if (executor->DeviceMemoryUsage(&free_memory, &total_memory)) {
      gpu_metrics::RecordFreeGpuSystemMemory(device_ordinal, free_memory);
    } else {
      LOG(ERROR) << "Failed to query available memory for GPU "
                 << device_ordinal;
    }
  }
#endif  // GOOGLE_CUDA || TENSORFLOW_USE_ROCM || TENSORFLOW_USE_SYCL
}

namespace {

#if defined(GOOGLE_CUDA) && CUDA_VERSION >= 11020

absl::StatusOr<std::shared_ptr<se::GpuCudaMallocAsyncAllocator>>
CreateCudaAsyncAllocator(const LocalDeviceState& device, double memory_fraction,
                         bool reserve_memory, bool create_new_pool,
                         bool sync_mode, bool compute_stats = true) {
  se::StreamExecutor* executor = device.executor();
  int device_ordinal = executor->device_ordinal();

  int64_t free_memory;
  int64_t total_memory;
  if (!executor->DeviceMemoryUsage(&free_memory, &total_memory)) {
    return Unavailable("Failed to query available memory from device %i",
                       device_ordinal);
  }
  // To allow full GPU memory to be visible to the Cuda Async allocator
  // if using unified memory.
  // When unified memory is enabled, allow GPU memory oversubscription by
  // setting memory_fraction > 1.
  size_t allocator_memory = total_memory * memory_fraction;
  if (reserve_memory) {
    LOG(INFO) << "XLA backend allocating " << allocator_memory
              << " bytes on device " << device_ordinal
              << " for CudaAsyncAllocator.";
  } else {
    LOG(INFO) << "XLA backend will use up to " << allocator_memory
              << " bytes on device " << device_ordinal
              << " for CudaAsyncAllocator.";
  }

  auto allocator = std::make_shared<se::GpuCudaMallocAsyncAllocator>(
      /*platform_device_id*/ tsl::PlatformDeviceId(device_ordinal),
      /*create_new_pool*/ create_new_pool,
      /*new_pool_size*/ allocator_memory,
      /*reserve_memory*/ reserve_memory,
      /*reserve_memory_size*/ reserve_memory ? allocator_memory : 0,
      /*sync_mode*/ sync_mode,
      /*compute_stats*/ compute_stats);

  allocator->SetStreamAndPreallocateMemory(
      device.compute_stream()->platform_specific_handle().stream);

  return allocator;
}

#else  // defined(GOOGLE_CUDA) && CUDA_VERSION >= 11020
absl::StatusOr<std::shared_ptr<tsl::Allocator>> CreateCudaAsyncAllocator(
    const LocalDeviceState& device, double memory_fraction, bool reserve_memory,
    bool create_new_pool, bool sync_mode, bool compute_stats = true) {
  return FailedPrecondition("CUDA async allocator requires CUDA >= 11.2");
}

#endif  // defined(GOOGLE_CUDA) && CUDA_VERSION >= 11020

constexpr absl::string_view kFatalGpuErrorKey = "gpu_fatal_error";

LocalDeviceState::DeviceErrorCallback MakeDistributedDeviceErrorCallback(
    int node_id, int device_ordinal,
    const std::shared_ptr<KeyValueStoreInterface>& kv_store,
    const std::shared_ptr<std::atomic<bool>>& already_fired) {
  return [kv_store, already_fired, node_id,
          device_ordinal](const absl::Status& status) {
    if (already_fired->exchange(true)) {
      return;
    }
    LOG(ERROR) << absl::StreamFormat(
        "Aborting local GPU collectives after fatal device error on "
        "node %d device %d: %v",
        node_id, device_ordinal, status);
    if (absl::Status s = gpu::AbortAllCliques(); !s.ok()) {
      LOG(WARNING) << "Failed to abort GPU cliques: " << s;
    }
    absl::Status set_status = kv_store->Set(
        kFatalGpuErrorKey,
        absl::StrFormat("Fatal GPU device error on node %d device %d: %v",
                        node_id, device_ordinal, status));
    if (!set_status.ok()) {
      LOG(WARNING) << "Failed to broadcast GPU error via kv_store: "
                   << set_status;
    }
  };
}

void RegisterDistributedDeviceErrorListener(
    int node_id, const std::shared_ptr<KeyValueStoreInterface>& kv_store,
    const std::shared_ptr<std::atomic<bool>>& already_fired) {
  kv_store->AsyncGet(
      kFatalGpuErrorKey,
      [already_fired, node_id](const absl::StatusOr<std::string>& status) {
        if (!status.ok() || already_fired->exchange(true)) {
          return;
        }
        LOG(ERROR) << "Node " << node_id
                   << " aborting local GPU collectives due to remote error: "
                   << *status;
        if (absl::Status s = gpu::AbortAllCliques(); !s.ok()) {
          LOG(WARNING) << "Failed to abort GPU cliques: " << s;
        }
      });
}

// Resolves the share of device-to-device copy streams reserved for ready
// transfers: XLA_PJRT_GPU_READY_D2D_STREAM_FRACTION if it is set, otherwise
// `option`. Falls back to `option` if the environment variable is invalid.
double ResolveReadyD2dStreamFraction(double option) {
  float fraction = static_cast<float>(option);
  // `ReadFloatFromEnvVar` keeps `option` when the variable is unset.
  absl::Status status = tsl::ReadFloatFromEnvVar(
      "XLA_PJRT_GPU_READY_D2D_STREAM_FRACTION", fraction, &fraction);
  if (!status.ok() || !std::isfinite(fraction)) {
    LOG(ERROR) << "Invalid XLA_PJRT_GPU_READY_D2D_STREAM_FRACTION (" << status
               << "); using ready_d2d_stream_fraction=" << option << ".";
    return option;
  }
  return static_cast<double>(fraction);
}

// Builds a LocalDeviceState for each GPU present. If `compute_stream_priority`
// is set, each device's compute, host-to-device, and device-to-host streams
// are created at that priority.
absl::StatusOr<std::map<int, std::unique_ptr<LocalDeviceState>>>
BuildLocalDeviceStates(
    LocalClient* xla_client, bool schedule_async,
    std::optional<int> max_inflight_computations, int node_id, int num_nodes,
    const std::shared_ptr<KeyValueStoreInterface>& kv_store,
    const std::shared_ptr<std::atomic<bool>>& error_already_fired,
    std::optional<int> compute_stream_priority,
    double ready_d2d_stream_fraction) {
  std::map<int, std::unique_ptr<LocalDeviceState>> addressable_devices;
  // Always pass stream options while keeping transfer stream counts at the GPU
  // client's defaults (4 D2H and 4 D2D streams; StreamOptions' own defaults
  // are 1).
  LocalDeviceState::StreamOptions stream_options{
      .priority = compute_stream_priority,
      .num_device_to_host_streams = 4,
      .num_device_to_device_streams = 4,
      .ready_d2d_stream_fraction = ready_d2d_stream_fraction,
  };
  for (se::StreamExecutor* executor :
       xla_client->backend().stream_executors()) {
    int device_ordinal = executor->device_ordinal();
    LocalDeviceState::DeviceErrorCallback device_error_callback =
        (num_nodes > 1 && kv_store != nullptr)
            ? MakeDistributedDeviceErrorCallback(node_id, device_ordinal,
                                                 kv_store, error_already_fired)
            : nullptr;
    addressable_devices.emplace(
        device_ordinal,
        std::make_unique<LocalDeviceState>(
            executor, xla_client, LocalDeviceState::kComputeSynchronized,
            max_inflight_computations, /*allow_event_reuse=*/true,
            /*use_callback_stream=*/true, /*device_ordinal=*/-1, stream_options,
            schedule_async, std::move(device_error_callback)));
  }
  return std::move(addressable_devices);
}

absl::StatusOr<MemFraction> ResolveBfcMemFraction(
    const GpuAllocatorConfig& config, const DebugOptions& debug_options) {
  MemFraction fraction = config.GetMemoryFraction();
  if (!debug_options.xla_gpu_memory_fraction_policy().empty()) {
    absl::StatusOr<MemFraction> from_flag =
        ParseMemFraction(debug_options.xla_gpu_memory_fraction_policy());
    if (!from_flag.ok()) {
      return InvalidArgument("--xla_gpu_memory_fraction_policy: %s",
                             from_flag.status().message());
    }
    fraction = *from_flag;
  }
  // Automatic registration of the arena's backing allocations requires a
  // fixed, fully registered arena: if BFC grew later, ranks could register
  // inconsistent sets of allocations. The explicit opt-in takes precedence.
  const bool spatial_pool =
      config.preallocate &&
      debug_options.xla_gpu_enable_allocator_spatial_partitioning();
  if (spatial_pool &&
      debug_options.xla_gpu_enable_nccl_user_buffers_in_default_space() &&
      std::holds_alternative<FlexMemFraction>(fraction)) {
    const double start = MemFractionStart(fraction);
    LOG(WARNING) << "Pinning the BFC pool to a fixed " << start
                 << " of device memory (memory fraction "
                 << MemFractionToString(fraction)
                 << " requested) because "
                    "--xla_gpu_enable_nccl_user_buffers_in_default_space "
                    "requires a fixed, fully registered arena.";
    fraction = FixedMemFraction{start};
  }
  return fraction;
}

absl::StatusOr<uint64_t> AddLocalityDomainAllocators(
    const GpuAllocatorConfig& config, LocalDeviceState* device,
    std::vector<se::MultiDeviceAdapter::AllocatorInfo>& allocators) {
  if (config.locality_domain_memory_size <= 0) {
    return 0;
  }
  se::StreamExecutor* executor = device->executor();
  const int domain_count =
      executor->GetDeviceDescription().locality_domain_count();
  if (domain_count <= 1) {
    return FailedPrecondition(
        "locality_domain_memory_size is set, but device %d does not "
        "have multiple locality domains (locality_domain_count=%d)",
        executor->device_ordinal(), domain_count);
  }
  // Domain pools are reserved before the default pool exists so that the
  // driver's placement of default memory cannot starve a domain.
  uint64_t reserved_bytes = 0;
  for (int domain = 0; domain < domain_count; ++domain) {
    ABSL_ASSIGN_OR_RETURN(int64_t memory_space,
                     se::gpu::EncodeLocalityDomainMemorySpace(domain));
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<tsl::BFCAllocator> domain_allocator,
                     CreateLocalityDomainBFCAllocator(
                         executor, domain, config.locality_domain_memory_size,
                         config.sub_allocator_alloc_visitors,
                         config.sub_allocator_free_visitors));
    // The pool is fully preallocated, so its committed bytes are the physical
    // memory taken from the default pool's budget.
    std::optional<tsl::AllocatorStats> domain_stats =
        domain_allocator->GetStats();
    reserved_bytes += domain_stats.has_value()
                          ? domain_stats->pool_bytes.value_or(0)
                          : config.locality_domain_memory_size;
    allocators.push_back(
        {std::move(domain_allocator), device->compute_stream(), memory_space});
  }
  return reserved_bytes;
}

// Constructs a GPU device memory allocator to use, according to the allocator
// configuration the client requested.
absl::StatusOr<std::unique_ptr<se::DeviceAddressAllocator>>
GetStreamExecutorGpuDeviceAllocator(
    se::Platform* platform, const GpuAllocatorConfig& allocator_config,
    const std::map<int, std::unique_ptr<LocalDeviceState>>& addressable_devices,
    bool preallocate_host_memory) {
  MemFraction memory_fraction = allocator_config.GetMemoryFraction();
  std::vector<se::MultiDeviceAdapter::AllocatorInfo> allocators;
  const DebugOptions& debug_options = xla::GetDebugOptionsFromFlags();
  GpuAllocatorConfig::Kind effective_kind = allocator_config.kind;
  if (debug_options.xla_gpu_command_buffer_update_mode() !=
          DebugOptions::ALWAYS_UPDATE &&
      effective_kind != GpuAllocatorConfig::Kind::kVmm) {
    LOG(WARNING) << "xla_gpu_command_buffer_update_mode requires the "
                    "VMM allocator. Overriding allocator kind to kVmm.";
    effective_kind = GpuAllocatorConfig::Kind::kVmm;
  }
  if (effective_kind == GpuAllocatorConfig::Kind::kVmm &&
      !IsVmmAllocatorAllowed()) {
    return absl::FailedPreconditionError(
        "The VMM allocator is in an experimental mode.");
  }

  if (allocator_config.locality_domain_memory_size > 0 &&
      effective_kind != GpuAllocatorConfig::Kind::kDefault &&
      effective_kind != GpuAllocatorConfig::Kind::kBFC) {
    return absl::InvalidArgumentError(
        "locality_domain_memory_size is only supported by the BFC allocator.");
  }

  // Set when a single preallocated BFC allocator serves both default and
  // collective memory via spatial partitioning; suppresses the separate
  // collective allocator below.
  bool shared_collective_pool = false;
  switch (effective_kind) {
    case GpuAllocatorConfig::Kind::kCudaAsync: {
      for (const auto& ordinal_and_device : addressable_devices) {
        ABSL_ASSIGN_OR_RETURN(
            auto async_allocator,
            CreateCudaAsyncAllocator(
                *(ordinal_and_device.second), MemFractionStart(memory_fraction),
                allocator_config.preallocate, false, false, true));
        allocators.push_back(
            {std::move(async_allocator),
             ordinal_and_device.second->compute_stream(),
             /*memory_space=*/(int)xla::gpu::MemorySpaceColor::kDefault});
      }
      break;
    }

    case GpuAllocatorConfig::Kind::kDefault:
    case GpuAllocatorConfig::Kind::kBFC: {
      LOG(INFO) << "Using BFC allocator.";
      // With the spatial-partitioning flag enabled, preallocation lets one BFC
      // allocator over a fixed address range serve both collective (lower end)
      // and default (upper end) memory, so no separate collective allocator is
      // created. Otherwise, use the separate collective allocator below.
      //
      // Collective memory is anchored at the lower end: symmetric NCCL windows
      // need identical offsets across ranks, and the base of a preallocated
      // range is the one address that can never move. Default memory is served
      // from the upper end. On CUDA, growth maps additional backing into the
      // reserved VA range and advances the upper end without changing existing
      // mappings or the collective allocation limit.
      shared_collective_pool =
          allocator_config.preallocate &&
          debug_options.xla_gpu_enable_allocator_spatial_partitioning();
      // The separate collective pool below must use the same resolved policy.
      ABSL_ASSIGN_OR_RETURN(memory_fraction,
                       ResolveBfcMemFraction(allocator_config, debug_options));
      // Without spatial partitioning the BFC allocator only serves the lower
      // end, so default memory must keep the default allocation end.
      const tsl::AllocationEnd default_allocation_end =
          shared_collective_pool ? tsl::AllocationEnd::kUpper
                                 : tsl::AllocationEnd::kLower;
      for (const auto& ordinal_and_device : addressable_devices) {
        ABSL_ASSIGN_OR_RETURN(
            uint64_t locality_domain_reserved_bytes,
            AddLocalityDomainAllocators(
                allocator_config, ordinal_and_device.second.get(), allocators));
        ABSL_ASSIGN_OR_RETURN(
            auto bfc_allocator,
            CreateBFCAllocator(
                ordinal_and_device.second->executor(), memory_fraction,
                allocator_config.preallocate,
                allocator_config.gpu_system_memory_size,
                allocator_config.sub_allocator_alloc_visitors,
                allocator_config.sub_allocator_free_visitors,
                /*enable_spatial_partitioning=*/shared_collective_pool,
                /*name_prefix=*/"GPU",
                /*reserved_bytes=*/locality_domain_reserved_bytes));
        allocators.push_back(
            {bfc_allocator, ordinal_and_device.second->compute_stream(),
             /*memory_space=*/
             static_cast<int>(xla::gpu::MemorySpaceColor::kDefault),
             /*device_ordinal=*/std::nullopt,
             /*platform=*/nullptr,
             /*min_alignment=*/tsl::Allocator::kAllocatorAlignment,
             /*allocation_end=*/default_allocation_end});
        if (shared_collective_pool) {
          uint64_t collective_memory_alignment =
              tsl::Allocator::kAllocatorAlignment;
          absl::StatusOr<uint64_t> granularity =
              ordinal_and_device.second->executor()
                  ->GetCollectiveMemoryGranularity();
          if (granularity.ok()) {
            collective_memory_alignment = *granularity;
          }
          allocators.push_back(
              {std::move(bfc_allocator),
               ordinal_and_device.second->compute_stream(),
               /*memory_space=*/
               static_cast<int>(xla::gpu::MemorySpaceColor::kCollective),
               /*device_ordinal=*/std::nullopt,
               /*platform=*/nullptr,
               /*min_alignment=*/collective_memory_alignment,
               /*allocation_end=*/tsl::AllocationEnd::kLower});
        }
      }
      break;
    }

    case GpuAllocatorConfig::Kind::kPlatform: {
      LOG(INFO) << "Using platform (synchronous passthrough) allocator.";
      if (allocator_config.collective_memory_size != 0) {
        LOG(WARNING)
            << "collective_memory_size is non-zero, but allocator kind is set "
               "to \"platform\". Collective memory will not be preallocated.";
      }
      for (const auto& [ordinal, device] : addressable_devices) {
        auto* executor = device->executor();
        auto* stream = device->compute_stream();

        // Default device memory space (XLA color 0 -> StreamExecutor
        // MemorySpace::kDevice = 0)
        auto default_allocator =
            std::make_shared<se::StreamExecutorMemoryAllocator>(
                executor, static_cast<int64_t>(se::MemorySpace::kDevice));
        allocators.push_back(
            {std::move(default_allocator), stream,
             /*memory_space=*/(int)xla::gpu::MemorySpaceColor::kDefault});

        // Collective memory space (XLA color 1 -> StreamExecutor
        // MemorySpace::kCollective = 2)
        auto collective_allocator =
            std::make_shared<se::StreamExecutorMemoryAllocator>(
                executor, static_cast<int64_t>(se::MemorySpace::kCollective),
                allocator_config.sub_allocator_free_visitors);
        allocators.push_back(
            {std::move(collective_allocator), stream,
             /*memory_space=*/(int)xla::gpu::MemorySpaceColor::kCollective});

        // Temp buffer memory space (XLA color 2 -> StreamExecutor
        // MemorySpace::kDevice = 0)
        auto temp_allocator =
            std::make_shared<se::StreamExecutorMemoryAllocator>(
                executor, static_cast<int64_t>(se::MemorySpace::kDevice));
        allocators.push_back(
            {std::move(temp_allocator), stream,
             /*memory_space=*/(int)xla::gpu::MemorySpaceColor::kTempBuffer});

        // Host memory space (StreamExecutor MemorySpace::kHost = 5)
        ABSL_ASSIGN_OR_RETURN(
            auto host_allocator,
            GetGpuHostAllocator(executor, preallocate_host_memory));
        allocators.push_back(
            {std::move(host_allocator), stream,
             /*memory_space=*/static_cast<int>(se::MemorySpace::kHost)});
      }
      return std::make_unique<se::MultiDeviceAdapter>(platform,
                                                      std::move(allocators));
    }

    case GpuAllocatorConfig::Kind::kVmm: {
      std::vector<std::pair<se::StreamExecutor*, se::Stream*>> executor_streams;
      executor_streams.reserve(addressable_devices.size());
      std::vector<se::MultiDeviceAdapter::AllocatorInfo> host_allocators;
      for (const auto& [ordinal, device] : addressable_devices) {
        executor_streams.push_back(
            {device->executor(), device->compute_stream()});
        // The VMM allocator only creates device memory. Pinned host buffers
        // come from the same host allocator as with BFC.
        ABSL_ASSIGN_OR_RETURN(
            auto host_allocator,
            GetGpuHostAllocator(device->executor(), preallocate_host_memory));
        host_allocators.push_back(
            {std::move(host_allocator), device->compute_stream(),
             /*memory_space=*/static_cast<int>(se::MemorySpace::kHost)});
      }
      return se::DeviceAddressVmmAllocator::Create(
          platform, MemFractionStart(memory_fraction),
          allocator_config.gpu_system_memory_size, executor_streams,
          /*reclaim_exempt_memory_space=*/
          static_cast<int64_t>(gpu::MemorySpaceColor::kCollective),
          std::make_unique<se::MultiDeviceAdapter>(platform,
                                                   std::move(host_allocators)),
          allocator_config.sub_allocator_free_visitors);
    }
  }

  // Add a separate collective allocator unless the default BFC allocator
  // already serves collective memory from its shared, spatially partitioned
  // pool.
  if (!shared_collective_pool) {
    for (const auto& ordinal_and_device : addressable_devices) {
      ABSL_ASSIGN_OR_RETURN(auto collective_bfc_allocator,
                       CreateCollectiveBFCAllocator(
                           ordinal_and_device.second->executor(),
                           /*memory_fraction=*/MemFractionLeft(memory_fraction),
                           allocator_config.collective_memory_size,
                           allocator_config.sub_allocator_free_visitors));
      allocators.push_back(
          {std::move(collective_bfc_allocator),
           ordinal_and_device.second->compute_stream(),
           /*memory_space=*/(int)xla::gpu::MemorySpaceColor::kCollective});
    }
  }

  for (const auto& ordinal_and_device : addressable_devices) {
    ABSL_ASSIGN_OR_RETURN(auto host_allocator,
                     GetGpuHostAllocator(ordinal_and_device.second->executor(),
                                         preallocate_host_memory));
    allocators.push_back(
        {std::move(host_allocator), ordinal_and_device.second->compute_stream(),
         /*memory_space=*/static_cast<int>(se::MemorySpace::kHost)});
  }

#if defined(GOOGLE_CUDA) && CUDA_VERSION >= 11020
  if (debug_options.xla_gpu_temp_buffer_use_separate_color()) {
    // Add memory allocator to allocate memory buffers with persistent temp
    // memory space color.
    for (const auto& ordinal_and_device : addressable_devices) {
      ABSL_ASSIGN_OR_RETURN(auto async_allocator,
                       CreateCudaAsyncAllocator(*(ordinal_and_device.second),
                                                1.0, false, true, true, true));
      allocators.push_back(
          {std::move(async_allocator),
           ordinal_and_device.second->compute_stream(),
           /*memory_space=*/(int)xla::gpu::MemorySpaceColor::kTempBuffer});
    }
  }
#elif TENSORFLOW_USE_ROCM
  if (debug_options.xla_gpu_temp_buffer_use_separate_color()) {
    // Only temp buffers may use this pool; that keeps their address the same
    // across executions. Next to a preallocated default pool, its limit is the
    // device memory the default pool leaves. Without spatial partitioning, the
    // separate collective pool above gets the same limit (unless
    // collective_memory_size preallocates it) and both pools take from that
    // same memory: together they get it once, not once each.
    for (const auto& ordinal_and_device : addressable_devices) {
      ABSL_ASSIGN_OR_RETURN(auto temp_bfc_allocator,
                       CreateTempBufferBFCAllocator(
                           ordinal_and_device.second->executor(),
                           memory_fraction, allocator_config.preallocate,
                           allocator_config.gpu_system_memory_size,
                           allocator_config.sub_allocator_alloc_visitors,
                           allocator_config.sub_allocator_free_visitors));
      allocators.push_back(
          {std::move(temp_bfc_allocator),
           ordinal_and_device.second->compute_stream(),
           /*memory_space=*/
           static_cast<int>(xla::gpu::MemorySpaceColor::kTempBuffer)});
    }
  }
#endif
  return std::make_unique<se::MultiDeviceAdapter>(platform,
                                                  std::move(allocators));
}

// Name the devices and threads that launch work on them. Note: the launcher
// thread is only used if there are multiple devices driven by a single process.
void NameDeviceAndLauncherThread(const LocalTopologyProto& node,
                                 const DeviceProto& device_proto,
                                 WorkerThread* launcher_thread) {
  auto suffix = absl::StrFormat(
      ":#global=%d,local=%d,process=%d,partition=%d#",
      device_proto.global_device_id(), device_proto.local_device_ordinal(),
      node.process_id(), device_proto.partition_index());
  // Name the device.
  tsl::profiler::NameDevice(device_proto.local_device_ordinal(),
                            absl::StrCat("Xla", suffix));
  // Name the thread that launches work on this device. This is deferred
  // until after ExchangeTopologies has been called so the global device
  // id and partition index are known. These are not available when the thread
  // is created.
  launcher_thread->Schedule([name = absl::StrCat("XlaLauncher", suffix)] {
    tsl::profiler::NameCurrentThread(name);
  });
}

}  // namespace

// Creates allocator memory registration and adds the required suballocator
// visitors to `allocator_config`. Allocators that do not use suballocator
// visitors simply ignore them.
std::shared_ptr<gpu::AllocatorMemoryRegistration>
CreateAllocatorMemoryRegistration(GpuAllocatorConfig* allocator_config) {
  const DebugOptions& debug_options = GetDebugOptionsFromFlags();
  // TODO(b/530631424): Enable by default once bug is fixed.
  if (!debug_options.xla_gpu_enable_nccl_user_buffers_in_default_space()) {
    return nullptr;
  }
  // Automatic memory registration is only safe for preallocated BFC arenas.
  // ResolveBfcMemFraction pins a growable shared pool to a fixed fraction when
  // this flag is set, so the registered arena never grows.
  if (!allocator_config->preallocate) {
    return nullptr;
  }

  auto memory_registration =
      std::make_shared<gpu::AllocatorMemoryRegistration>();
  gpu::RegisterOnGpuCliqueCreatedCallback(
      memory_registration->CliqueCreatedCallback());
  allocator_config->sub_allocator_alloc_visitors.push_back(
      memory_registration->alloc_visitor());
  allocator_config->sub_allocator_free_visitors.push_back(
      memory_registration->free_visitor());

  return memory_registration;
}

absl::StatusOr<MemFraction> ResolveBfcMemFraction(
    const GpuAllocatorConfig& allocator_config) {
  return ResolveBfcMemFraction(allocator_config, GetDebugOptionsFromFlags());
}

struct PjRtDevicesAndTopology {
  std::vector<std::unique_ptr<CommonPjRtDevice>> devices;
  std::shared_ptr<StreamExecutorGpuTopologyDescription> topology;
  std::vector<std::unique_ptr<LocalDeviceState>> local_device_states;
  tsl::RCReference<const GpuMultiSliceConfig> multi_slice_config;
};

absl::StatusOr<PjRtDevicesAndTopology> BuildDistributedDevices(
    absl::string_view platform_name,
    std::map<int, std::unique_ptr<LocalDeviceState>> local_device_states,
    int process_id, int num_nodes,
    gpu::GpuExecutableRunOptions* gpu_executable_run_options,
    std::shared_ptr<KeyValueStoreInterface> kv_store, bool enable_mock_nccl,
    std::optional<absl::string_view> mock_gpu_topology = std::nullopt,
    std::optional<int> partition_index = std::nullopt,
    bool verify_topology_fingerprint = true,
    absl::Duration get_local_topology_timeout = absl::Minutes(2),
    absl::Duration get_global_topology_timeout = absl::Minutes(5)) {
  std::vector<std::unique_ptr<CommonPjRtDevice>> devices;
  std::vector<std::unique_ptr<LocalDeviceState>> local_device_states_vec;
  local_device_states_vec.reserve(local_device_states.size());
  LocalTopologyProto local_topology;
  local_topology.set_process_id(process_id);

  // If partition index is defined set it for local topology, otherwise it will
  // by assigned later based on the boot/fabric ids and network nodes.
  if (partition_index.has_value()) {
    local_topology.set_partition_index(*partition_index);
  }

  // Boot id is optional, we leave it empty if we can't get it at run time.
  absl::StatusOr<std::string> boot_id = GetBootIdString();
  if (boot_id.ok()) {
    local_topology.set_boot_id(*boot_id);
  } else {
    LOG(INFO) << "Failed to get boot id: " << boot_id.status();
  }

  // Network nodes also optional, they are needed for global device assignment
  // optimized for network locality.
  absl::StatusOr<std::vector<std::string>> network_nodes = GetNetworkNodes();
  if (network_nodes.ok()) {
    for (auto& network_node : *network_nodes) {
      *local_topology.add_network_nodes() = std::move(network_node);
    }
  } else {
    LOG(INFO) << "Failed to get network nodes: " << network_nodes.status();
  }

  std::optional<gpu::GpuTargetConfig> gpu_target_config;

  for (const auto& [ordinal, device] : local_device_states) {
    // We expect all devices on a host to have the same target config, so we
    // only need to get the target config for the first device.
    if (!gpu_target_config.has_value()) {
      gpu_target_config.emplace(device->executor());
    }
    const se::Platform* platform = device->executor()->GetPlatform();
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<xla::se::DeviceDescription> desc,
        platform->DescriptionForDevice(device->local_hardware_id().value()));
    DeviceProto* device_proto = local_topology.add_devices();
    device_proto->set_local_device_ordinal(ordinal);
    device_proto->set_name(desc->name());
    device_proto->set_vendor(desc->device_vendor());
    auto compute_capability = MakeComputeCapabilityAttributeString(*desc);
    device_proto->set_compute_capability(compute_capability);
    device_proto->set_core_count(desc->core_count());
    device_proto->set_device_memory_bytes_limit(desc->device_memory_size());
    device_proto->set_shared_memory_per_block_optin(
        desc->shared_memory_per_block_optin());
    device_proto->set_numa_node(desc->numa_node());
    const se::DeviceInterconnectInfo& info = desc->device_interconnect_info();
    if (info.is_in_cluster() && !info.clique_id.empty()) {
      device_proto->set_fabric_uuid(
          absl::StrCat(info.cluster_uuid, "/", info.clique_id));
    }
    auto* const gpu_executor =
        dynamic_cast<se::gpu::GpuExecutor*>(device->executor());
    device_proto->set_dma_buf_supported(gpu_executor != nullptr &&
                                        gpu_executor->is_dma_buf_supported());
  }

  if (!gpu_target_config.has_value()) {
    // A PjRtClient without any devices makes no sense, but we need to support
    // it for compatibility with Tensorflow. So we create an empty GPU target
    // config.
    stream_executor::GpuTargetConfigProto gpu_target_config_proto;
    gpu_target_config_proto.set_platform_name(platform_name);
    ABSL_ASSIGN_OR_RETURN(gpu_target_config,
                     gpu::GpuTargetConfig::FromProto(gpu_target_config_proto));
  }

  GlobalTopologyProto global_topology;
  if (enable_mock_nccl) {
    TopologySizes sizes;
    if (mock_gpu_topology.has_value()) {
      ABSL_ASSIGN_OR_RETURN(sizes, TopologySizes::FromString(*mock_gpu_topology));
    } else {
      // If there is no topology spec, we assume that each node is a partition,
      // there is one process (host) on each partition and each host
      // has all the local devices.
      sizes.num_partitions = num_nodes;
      sizes.num_hosts_per_partition = 1;
      sizes.num_devices_per_host = local_topology.devices().size();
    }

    if (sizes.num_devices_per_host != local_topology.devices().size()) {
      return absl::InternalError(
          "The number of devices per host in 'mock_gpu_topology' "
          "must be the same as the number of devices in the local topology");
    }

    if (sizes.num_partitions * sizes.num_hosts_per_partition != num_nodes) {
      return absl::InternalError(
          "The number of hosts in 'mock_gpu_topology' "
          "must be the same as 'num_nodes'");
    }

    std::vector<LocalTopologyProto> local_topologies(num_nodes, local_topology);
    for (int i = 0; i < sizes.num_partitions; ++i) {
      for (int j = 0; j < sizes.num_hosts_per_partition; j++) {
        int process_id = i * sizes.num_hosts_per_partition + j;
        local_topologies[process_id].set_process_id(process_id);
        local_topologies[process_id].set_boot_id(absl::StrCat(i));
        local_topologies[process_id].set_partition_index(i);
      }
    }
    ABSL_ASSIGN_OR_RETURN(global_topology,
                     BuildGlobalTopology(absl::MakeSpan(local_topologies),
                                         /*assign_global_device_ids=*/true));
  } else {
    ABSL_RETURN_IF_ERROR(ExchangeTopologies(
        platform_name, process_id, num_nodes, get_local_topology_timeout,
        get_global_topology_timeout, kv_store.get(), local_topology,
        &global_topology, /*assign_global_device_ids=*/true));
  }

  auto device_interconnect_info_map =
      std::make_shared<se::DeviceInterconnectResource::InfoMap>();
  absl::btree_map<LocalDeviceId, GlobalDeviceId> gpu_device_ids;
  absl::flat_hash_map<GlobalDeviceId, ProcessId> device_to_process;
  absl::flat_hash_map<int32_t, int32_t> num_devices_per_slice;
  int32_t local_slice_id = partition_index.value_or(0);
  int curr_partition_index = -1;
  int curr_process_index = -1;
  int curr_process_index_in_partition = 0;
  for (const LocalTopologyProto& node : global_topology.processes()) {
    for (const DeviceProto& device_proto : node.devices()) {
      // The devices in the global topology are ordered by `partition_index`,
      // this is guaranteed by the `BuildGlobalTopology` function and the
      // `ExchangeTopologies` function.
      if (curr_partition_index != device_proto.partition_index()) {
        curr_partition_index = device_proto.partition_index();
        curr_process_index = node.process_id();
        curr_process_index_in_partition = 0;
      }
      if (curr_process_index != node.process_id()) {
        curr_process_index = node.process_id();
        curr_process_index_in_partition++;
      }

      GlobalDeviceId global_device_id(device_proto.global_device_id());
      device_to_process[global_device_id] = node.process_id();
      ++num_devices_per_slice[device_proto.partition_index()];
      LocalDeviceState* local_device = nullptr;

      // Prepare DeviceInterconnectInfoMap.
      se::DeviceInterconnectInfo device_interconnect_info;
      {
        std::vector<std::string> parts =
            absl::StrSplit(device_proto.fabric_uuid(), '/');
        if (parts.size() == 2) {
          device_interconnect_info.cluster_uuid = parts[0];
          device_interconnect_info.clique_id = parts[1];
        }
      }
      device_interconnect_info_map->insert(
          {global_device_id.value(), std::move(device_interconnect_info)});

      if (node.process_id() == process_id) {
        local_slice_id = device_proto.partition_index();
        auto it = local_device_states.find(device_proto.local_device_ordinal());
        TF_RET_CHECK(it != local_device_states.end())
            << device_proto.local_device_ordinal();
        TF_RET_CHECK(it->second != nullptr);
        local_device = it->second.get();

        // Attach Resource with shared DeviceInterconnectInfoMap to each
        // StreamExecutor.
        local_device->executor()
            ->GetOrCreateResource<se::DeviceInterconnectResource>(
                [device_interconnect_info_map] {
                  return std::make_unique<se::DeviceInterconnectResource>(
                      device_interconnect_info_map);
                });

        gpu_device_ids[LocalDeviceId(device_proto.local_device_ordinal())] =
            global_device_id;
        // Assign some descriptive names for profiling tools.
        NameDeviceAndLauncherThread(node, device_proto,
                                    local_device->execute_thread());

        local_device_states_vec.push_back(std::move(it->second));
      }
      if (local_device != nullptr) {
        CHECK_EQ(local_device->local_device_id().value(),
                 device_proto.local_device_ordinal());
      }
      auto description = std::make_unique<PjRtStreamExecutorDeviceDescription>(
          device_proto.global_device_id(), device_proto.local_device_ordinal(),
          node.process_id(), curr_process_index_in_partition,
          device_proto.partition_index(), device_proto.name());
      StreamExecutorGpuTopologyDescription::SetupDeviceDescription(
          *description, device_proto.vendor(),
          device_proto.compute_capability(), device_proto.core_count(),
          device_proto.device_memory_bytes_limit(),
          device_proto.shared_memory_per_block_optin(),
          device_proto.partition_index(), device_proto.fabric_uuid());
      description->SetPlatformName(platform_name);
      bool is_addressable = local_device != nullptr;
      auto device = std::make_unique<CommonPjRtDevice>(
          std::move(description),
          LocalDeviceId(device_proto.local_device_ordinal()),
          is_addressable ? LocalChipId(device_proto.local_device_ordinal())
                         : LocalChipId(-1),
          is_addressable);
      absl::flat_hash_map<std::string, PjRtDeviceAttribute> attributes =
          device->description().Attributes();
      const int raw_locality_domain_count =
          gpu_target_config->device_description.locality_domain_count();
      const int64_t usable_locality_domain_count =
          (platform_name == CudaName() && raw_locality_domain_count > 1)
              ? std::min(raw_locality_domain_count,
                         static_cast<int>(se::gpu::kMaxLocalityDomains))
              : 0;
      attributes["locality_domain_count"] = usable_locality_domain_count;
      if (device_proto.numa_node() != tsl::port::kNUMANoAffinity) {
        attributes["numa_node"] =
            static_cast<int64_t>(device_proto.numa_node());
      }
      if (device_proto.has_dma_buf_supported()) {
        attributes["dma_buf_supported"] = device_proto.dma_buf_supported();
      }
      device->SetAttributes(std::move(attributes));
      devices.push_back(std::move(device));
    }
  }
  for (const auto& device : local_device_states) {
    TF_RET_CHECK(device.second == nullptr);
  }

  VLOG(3) << absl::StreamFormat(
      "Set GPU device id map for process %d: %s", process_id,
      absl::StrJoin(gpu_device_ids, ",", absl::PairFormatter("->")));
  gpu_executable_run_options->set_gpu_global_device_ids(
      std::move(gpu_device_ids));

  ABSL_ASSIGN_OR_RETURN(GpuTopologyProto gpu_topology_proto,
                   BuildGpuTopology(global_topology, *gpu_target_config,
                                    cpu::TargetMachineOptions()));
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<const GpuTopology> gpu_topology,
                   GpuTopology::FromProto(gpu_topology_proto));
  std::shared_ptr<StreamExecutorGpuTopologyDescription> se_gpu_topology =
      CreateSEGpuTopology(platform_name, std::move(gpu_topology),
                          GetFirstExecutor(local_device_states_vec));
  ABSL_RETURN_IF_ERROR(tsl::ReadBoolFromEnvVar("XLA_PJRT_GPU_VALIDATE_TOPOLOGY",
                                          verify_topology_fingerprint,
                                          &verify_topology_fingerprint));
  if (verify_topology_fingerprint && !enable_mock_nccl && num_nodes > 1) {
    constexpr absl::string_view kTopologyFingerprintKey =
        "topology_fingerprint";
    ABSL_ASSIGN_OR_RETURN(PjRtTopologyDescriptionProto topology_proto,
                     se_gpu_topology->ToProto());
    LOG(INFO) << "GPU topology for process " << process_id << ":\n"
              << topology_proto;
    ABSL_ASSIGN_OR_RETURN(uint64_t topology_fingerprint,
                     se_gpu_topology->Fingerprint());
    const std::string fingerprint_str = absl::StrCat(topology_fingerprint);
    if (process_id == 0) {
      ABSL_RETURN_IF_ERROR(kv_store->Set(kTopologyFingerprintKey, fingerprint_str));
    } else {
      ABSL_ASSIGN_OR_RETURN(
          std::string expected_fingerprint_str,
          kv_store->Get(kTopologyFingerprintKey, get_global_topology_timeout));
      if (fingerprint_str != expected_fingerprint_str) {
        return absl::FailedPreconditionError(absl::StrFormat(
            "Topology fingerprint mismatch between process 0 (%s) and "
            "process %d (%s); different hosts may have different GPU "
            "topologies or driver versions",
            expected_fingerprint_str, process_id, fingerprint_str));
      }
    }
  }

  auto* gpu_collectives = gpu_executable_run_options->collectives();
  if (gpu_collectives == nullptr) {
    gpu_collectives = gpu::GpuCollectives::Resolve(platform_name);
  }

  size_t num_processes = global_topology.processes().size();
  if (gpu_collectives->IsImplemented()) {
    ABSL_ASSIGN_OR_RETURN(
        auto clique_id_callback,
        gpu_collectives->InitializeTopology(
            {ProcessId(process_id), num_processes, local_device_states.size(),
             kv_store, device_to_process}));
    gpu_executable_run_options->set_clique_id_callback(
        std::move(clique_id_callback));
  }

  int32_t num_slices = num_devices_per_slice.size();
  auto multi_slice_config = tsl::MakeRef<GpuMultiSliceConfig>(
      num_slices, local_slice_id, std::move(num_devices_per_slice),
      std::move(device_to_process));

  return PjRtDevicesAndTopology{std::move(devices), std::move(se_gpu_topology),
                                std::move(local_device_states_vec),
                                std::move(multi_slice_config)};
}

const int StreamExecutorGpuHbmMemorySpace::kKindId = []() {
  uint32_t kind_id = tsl::Fingerprint32(StreamExecutorGpuHbmMemorySpace::kKind);
  return static_cast<int>(kind_id);
}();

std::unique_ptr<PjRtClient> MakeStreamExecutorGpuClient(
    std::string platform_name,
    std::vector<std::unique_ptr<CommonPjRtDevice>> devices, int process_index,
    std::unique_ptr<StreamExecutorGpuRawClient> raw_client,
    std::shared_ptr<KeyValueStoreInterface> kv_store,
    std::shared_ptr<xla::StreamExecutorGpuTopologyDescription> topology,
    std::optional<int> num_processes) {
  std::string platform_version =
      GpuPlatformVersionFromDevices(raw_client.get(), devices);
  PjRtPluginAttributes attrs;
  attrs.pjrt_c_api_major_version = 0;
  attrs.pjrt_c_api_minor_version = 0;
  attrs.attributes["serialize_with_sdy"] = true;
  attrs.attributes["supports_cross_host_transfers"] = PjRtValueType(true);
  attrs.attributes["allows_recursion"] = false;
  attrs.attributes["allows_execute_recursion"] = true;
  attrs.attributes["use_stream_based_compaction"] = true;
  attrs.attributes["dump_on_deserialize"] = true;
  const bool should_stage_host_to_device_transfers =
      raw_client->should_stage_host_to_device_transfers() &&
      !raw_client->confidential_computing_enabled();
  attrs.attributes["should_stage_host_to_device_transfers"] =
      should_stage_host_to_device_transfers;
  constexpr int64_t kDefaultChunkedTransferTargetBytes = 2LL << 20;
  attrs.attributes["chunked_transfer_target_bytes"] =
      PjRtValueType(kDefaultChunkedTransferTargetBytes);
  std::optional<LinearizeThrottler::Options> throttler_options;
  if (should_stage_host_to_device_transfers &&
      raw_client->GetHostMemoryAllocator() != nullptr) {
    throttler_options.emplace();
  }
  StreamExecutorGpuRawClient* gpu_raw_client = raw_client.get();
  PjRtPlatformId platform_id = tsl::Fingerprint64(platform_name);
  auto result = std::make_unique<CommonPjRtClient>(CommonPjRtClientArgs{
      .platform_id = platform_id,
      .platform_name = std::move(platform_name),
      .platform_version = std::move(platform_version),
      .process_index = process_index,
      .topology = std::move(topology),
      .raw_client = std::move(raw_client),
      .kv_store = std::move(kv_store),
      .plugin_attributes = std::move(attrs),
      .throttler_options = std::move(throttler_options),
  });
  std::vector<std::unique_ptr<PjRtDevice>> devices_copy;
  devices_copy.reserve(devices.size());
  std::vector<std::unique_ptr<PjRtMemorySpace>> memory_spaces;
  const int basePinnedId = devices.size();
  const int baseUnpinnedId = 2 * devices.size();
  const int baseSwapId = 3 * devices.size();
  const int baseLocalityDomainId = 4 * devices.size();
  auto* allocator_adapter =
      dynamic_cast<se::MultiDeviceAdapter*>(gpu_raw_client->allocator());
  for (auto& device : devices) {
    device->SetClient(result.get());
    if (device->IsAddressable()) {
      // Use the device id to construct a globally unique memory space id. We do
      // not promise that memory space ids and device ids are the same.
      const int id = device->global_device_id().value();
      auto memory_space =
          std::make_unique<StreamExecutorGpuHbmMemorySpace>(id, device.get());
      device->AttachMemorySpace(memory_space.get(), /*is_default=*/true);
      memory_spaces.push_back(std::move(memory_space));
      auto pinned = std::make_unique<PinnedHostMemorySpace>(basePinnedId + id,
                                                            device.get());
      device->AttachMemorySpace(pinned.get());
      memory_spaces.push_back(std::move(pinned));
      auto unpinned = std::make_unique<UnpinnedHostMemorySpace>(
          baseUnpinnedId + id, device.get());
      device->AttachMemorySpace(unpinned.get());
      memory_spaces.push_back(std::move(unpinned));
      auto swap =
          std::make_unique<SwapMemorySpace>(baseSwapId + id, device.get());
      device->AttachMemorySpace(swap.get());
      memory_spaces.push_back(std::move(swap));

      // Locality-domain memory spaces are exposed only for domains that have a
      // dedicated pool in the allocator, so a requested kind never silently
      // falls back to ordinary device memory.
      LocalDeviceState* local_device_state =
          gpu_raw_client->device_state(device->local_device_id());
      if (allocator_adapter != nullptr && local_device_state != nullptr) {
        se::StreamExecutor* executor = local_device_state->executor();
        const int domain_count =
            std::min(executor->GetDeviceDescription().locality_domain_count(),
                     static_cast<int>(se::gpu::kMaxLocalityDomains));
        if (domain_count > 1) {
          CHECK_GE(id, 0);
          for (int domain = 0; domain < domain_count; ++domain) {
            absl::StatusOr<int64_t> encoded_memory_space =
                se::gpu::EncodeLocalityDomainMemorySpace(domain);
            CHECK_OK(encoded_memory_space);
            if (!allocator_adapter->HasAllocator(executor->device_ordinal(),
                                                 *encoded_memory_space)) {
              continue;
            }
            const int64_t memory_space_id64 =
                baseLocalityDomainId +
                static_cast<int64_t>(domain) *
                    static_cast<int64_t>(devices.size()) +
                id;
            CHECK_LE(memory_space_id64, std::numeric_limits<int>::max());
            const int memory_space_id = static_cast<int>(memory_space_id64);
            auto domain_memory =
                StreamExecutorGpuLocalityDomainMemorySpace::Create(
                    memory_space_id, device.get(), domain);
            CHECK_OK(domain_memory);
            for (const std::unique_ptr<PjRtMemorySpace>& existing :
                 memory_spaces) {
              CHECK_NE(existing->id(), memory_space_id)
                  << "Duplicate PjRT memory-space object id";
            }
            for (PjRtMemorySpace* existing : device->memory_spaces()) {
              CHECK_NE(existing->kind_id(), (*domain_memory)->kind_id())
                  << "PjRT memory-space kind-id collision between "
                  << existing->kind() << " and " << (*domain_memory)->kind();
            }
            device->AttachMemorySpace(domain_memory->get());
            memory_spaces.push_back(std::move(*domain_memory));
          }
        }
      }
    }
    devices_copy.push_back(std::move(device));
  }

  // We don't promise anything about the order of memory spaces, but this
  // sorting is done for consistency with the device list that's sorted above.
  absl::c_sort(memory_spaces, [](const std::unique_ptr<PjRtMemorySpace>& a,
                                 const std::unique_ptr<PjRtMemorySpace>& b) {
    return a->id() < b->id();
  });

  result->AttachDevices(std::move(devices_copy), std::move(memory_spaces));
  return result;
}

StreamExecutorGpuHbmMemorySpace::StreamExecutorGpuHbmMemorySpace(
    int id, PjRtDevice* device)
    : PjRtStreamExecutorMemorySpace(id, device, kKind, kKindId) {}

// Returns an execution timeout handler that aborts local collectives if work in
// the given `scope` does not complete within `abort_timeout`.
static gpu::ExecutionTimeoutHandler AbortCollectivesOnTimeout(
    gpu::ExecutionTimeoutHandler::Scope scope, absl::Duration abort_timeout) {
  auto abort = [](absl::string_view action, absl::Duration timeout) {
    if (auto s = gpu::AbortAllCliques(); !s.ok()) {
      LOG(WARNING) << absl::StreamFormat(
          "Failed to abort collectives after %s failed to finish in %v: %v",
          action, timeout, s);
    }
  };
  return {scope, abort_timeout, std::move(abort)};
}

absl::StatusOr<std::unique_ptr<StreamExecutorGpuLocalityDomainMemorySpace>>
StreamExecutorGpuLocalityDomainMemorySpace::Create(int id, PjRtDevice* device,
                                                   int locality_domain_id) {
  ABSL_ASSIGN_OR_RETURN(absl::string_view kind,
                   se::gpu::LocalityDomainMemoryKind(locality_domain_id));
  ABSL_ASSIGN_OR_RETURN(int kind_id,
                   se::gpu::LocalityDomainMemoryKindId(locality_domain_id));
  return absl::WrapUnique(new StreamExecutorGpuLocalityDomainMemorySpace(
      id, device, locality_domain_id, kind, kind_id));
}

StreamExecutorGpuLocalityDomainMemorySpace::
    StreamExecutorGpuLocalityDomainMemorySpace(int id, PjRtDevice* device,
                                               int locality_domain_id,
                                               absl::string_view kind,
                                               int kind_id)
    : PjRtStreamExecutorMemorySpace(id, device, kind, kind_id),
      locality_domain_id_(locality_domain_id) {}

absl::StatusOr<std::unique_ptr<PjRtClient>> GetStreamExecutorGpuClient(
    const GpuClientOptions& options) {
#if TENSORFLOW_USE_ROCM
  auto pjrt_platform_name = xla::RocmName();
#elif TENSORFLOW_USE_SYCL
  auto pjrt_platform_name = xla::OneapiName();
#else   // TENSORFLOW_USE_ROCM
  auto pjrt_platform_name = xla::CudaName();
#endif  // TENSORFLOW_USE_ROCM

  bool use_async_dispatch = false;
  if (options.use_async_dispatch.has_value()) {
    use_async_dispatch = *options.use_async_dispatch;
  } else if (const char* v = std::getenv("PJRT_GPU_ENABLE_ASYNC_DISPATCH")) {
    use_async_dispatch = absl::string_view(v) == "1";
  }

  std::shared_ptr<KeyValueStoreInterface> kv_store = options.kv_store;
  if (options.enable_mock_nccl) {
    kv_store = std::make_shared<InMemoryKeyValueStore>();
  }
  TF_RET_CHECK(options.num_nodes == 1 || kv_store != nullptr);
  if (kv_store == nullptr) {
    kv_store = std::make_shared<InMemoryKeyValueStore>();
  }

  std::unique_ptr<AsyncWorkRunner> async_work_runner;
  if (options.async_work_runner_factory != nullptr &&
      *options.async_work_runner_factory != nullptr) {
    ABSL_ASSIGN_OR_RETURN(async_work_runner, (*options.async_work_runner_factory)());
  }

  auto error_already_fired = std::make_shared<std::atomic<bool>>(false);

  ABSL_ASSIGN_OR_RETURN(
      LocalClient * xla_client,
      GetGpuXlaClient(options.platform_name, options.allowed_devices));
  std::map<int, std::unique_ptr<LocalDeviceState>> local_device_states;
  const double ready_d2d_stream_fraction =
      ResolveReadyD2dStreamFraction(options.ready_d2d_stream_fraction);
  ABSL_ASSIGN_OR_RETURN(
      local_device_states,
      BuildLocalDeviceStates(
          xla_client, use_async_dispatch, options.max_inflight_computations,
          options.node_id, options.num_nodes, kv_store, error_already_fired,
          options.compute_stream_priority, ready_d2d_stream_fraction));
  EnablePeerAccess(xla_client->backend().stream_executors());

  GpuAllocatorConfig allocator_config = options.allocator_config;
  bool preallocate_device_memory = allocator_config.preallocate;
  auto memory_registration =
      CreateAllocatorMemoryRegistration(&allocator_config);
  // Drops symmetric memory cached on communicators when the collective memory
  // it was registered for is returned to the device.
  allocator_config.sub_allocator_free_visitors.push_back(
      [](void* ptr, int device_ordinal, size_t num_bytes) {
        gpu::ReleaseSymmetricMemory(LocalDeviceId(device_ordinal),
                                    se::DeviceAddressBase(ptr, num_bytes));
      });
  auto dma_buf_cache = std::make_shared<GpuDmaBufCache>();
  allocator_config.sub_allocator_alloc_visitors.push_back(
      dma_buf_cache->alloc_visitor());
  allocator_config.sub_allocator_free_visitors.push_back(
      dma_buf_cache->free_visitor());

  bool preallocate_host_memory;
  ABSL_RETURN_IF_ERROR(tsl::ReadBoolFromEnvVar(
      "XLA_PJRT_GPU_HOST_MEMORY_PREALLOCATE", false, &preallocate_host_memory));

  ABSL_ASSIGN_OR_RETURN(auto allocator,
                   GetStreamExecutorGpuDeviceAllocator(
                       xla_client->platform(), std::move(allocator_config),
                       local_device_states, preallocate_host_memory));

  auto gpu_run_options = std::make_unique<gpu::GpuExecutableRunOptions>();
  if (options.enable_mock_nccl) {
    gpu_run_options->set_enable_mock_collectives();
  }

  if (options.abort_collectives_timeout < absl::InfiniteDuration()) {
    gpu_run_options->set_execution_timeout_handlers(
        [abort_timeout = options.abort_collectives_timeout] {
          std::vector<gpu::ExecutionTimeoutHandler> handlers;
          handlers.push_back(AbortCollectivesOnTimeout(
              gpu::ExecutionTimeoutHandler::Scope::kHost, abort_timeout));
          handlers.push_back(AbortCollectivesOnTimeout(
              gpu::ExecutionTimeoutHandler::Scope::kDevice, abort_timeout));
          return handlers;
        });
  }

  static const bool xla_gpu_require_exclusive_lock =
      xla::GetDebugOptionsFromFlags().xla_gpu_require_exclusive_lock();
  if (xla_gpu_require_exclusive_lock) {
    gpu_run_options->set_requires_exclusive_lock_on_gpu();
  }

  // Clear any stale fatal GPU error key left over from a prior incarnation
  // before entering the topology exchange barrier. Because ExchangeTopologies
  // inside BuildDistributedDevices is a full barrier across all nodes, no peer
  // can finish client initialization and Set a fresh error until every node has
  // completed this Delete. Note: AsyncGet in
  // RegisterDistributedDeviceErrorListener is a single-shot subscription, so
  // peers that do not restart alongside a restarting node will not re-arm their
  // subscription after the first fatal error.
  if (options.num_nodes > 1 && kv_store != nullptr) {
    kv_store->Delete(kFatalGpuErrorKey).IgnoreError();
  }

  ABSL_ASSIGN_OR_RETURN(
      PjRtDevicesAndTopology devices_and_topology,
      BuildDistributedDevices(
          pjrt_platform_name, std::move(local_device_states), options.node_id,
          options.num_nodes, gpu_run_options.get(), kv_store,
          options.enable_mock_nccl, options.mock_gpu_topology,
          options.partition_index, options.verify_topology_fingerprint));

  if (options.num_nodes > 1 && kv_store != nullptr) {
    RegisterDistributedDeviceErrorListener(options.node_id, kv_store,
                                           error_already_fired);
  }

  se::StreamExecutor* first_executor =
      GetFirstExecutor(devices_and_topology.local_device_states);

  const bool confidential_computing_enabled =
      devices_and_topology.topology->confidential_computing_enabled();
  if (confidential_computing_enabled) {
    LOG(INFO)
        << "Confidential computing is enabled. All transfers between host and "
           "device will use bounce buffers.";
    if (options.host_memory_allocator_factory != nullptr) {
      return absl::InvalidArgumentError(
          "Custom host memory allocator is not supported when confidential "
          "computing mode is enabled.");
    }
  }

  std::unique_ptr<HostMemoryAllocator> host_memory_allocator;
  if (options.host_memory_allocator_factory != nullptr) {
    if (preallocate_host_memory) {
      // Since `GetStreamExecutorGpuDeviceAllocator()` always creates a host
      // memory allocator, using both default host memory allocator and custom
      // allocator is wasteful if the default allocator is configured to
      // preallocate memory. We ask users to disable preallocation if they
      // want to use a custom host memory allocator instead.
      LOG(WARNING)
          << "Ignoring the custom host memory allocator factory given to PjRt "
             "GPU client creation since preallocation is also enabled; disable "
             "preallocation via XLA_PJRT_GPU_HOST_MEMORY_PREALLOCATE=false if "
             "you want to use a custom host allocator factory";
    } else {
      HostMemoryAllocator::Options allocator_options;
      allocator_options.alignment = tsl::Allocator::kAllocatorAlignment;
      allocator_options.map_fn =
          [first_executor](std::optional<LocalDeviceId> local_device_id,
                           void* data, size_t size) {
            bool success = first_executor->HostMemoryRegister(data, size);
            if (!success) {
              return absl::InternalError(absl::StrFormat(
                  "Failed to register host memory at address: %ps", data));
            }
            return absl::OkStatus();
          };
      allocator_options.unmap_fn =
          [first_executor](std::optional<LocalDeviceId> local_device_id,
                           void* data) {
            bool success = first_executor->HostMemoryUnregister(data);
            if (!success) {
              return absl::InternalError(absl::StrFormat(
                  "Failed to unregister host memory at address: %ps", data));
            }
            return absl::OkStatus();
          };
      ABSL_ASSIGN_OR_RETURN(
          host_memory_allocator,
          options.host_memory_allocator_factory(std::move(allocator_options)));
    }
  }
  if (host_memory_allocator == nullptr) {
    ABSL_ASSIGN_OR_RETURN(
        auto allocator,
        GetGpuHostAllocator(first_executor, preallocate_host_memory));
    host_memory_allocator = std::make_unique<BasicHostMemoryAllocator>(
        std::move(allocator), tsl::Allocator::kAllocatorAlignment);
  }

  auto raw_client = std::make_unique<StreamExecutorGpuRawClient>(
      tsl::Fingerprint64(pjrt_platform_name),
      std::move(devices_and_topology.local_device_states), std::move(allocator),
      xla_client, std::move(host_memory_allocator),
      options.should_stage_host_to_device_transfers,
      confidential_computing_enabled, std::move(async_work_runner),
      first_executor, kv_store, preallocate_device_memory,
      options.abort_collectives_on_failure, std::move(gpu_run_options),
      std::move(memory_registration),
      std::move(devices_and_topology.multi_slice_config),
      std::move(dma_buf_cache));
  VLOG(1) << absl::StreamFormat(
      "Constructed StreamExecutor GPU client: #devices=%d #num_nodes=%d",
      devices_and_topology.devices.size(), options.num_nodes);
  return MakeStreamExecutorGpuClient(
      pjrt_platform_name, std::move(devices_and_topology.devices),
      options.node_id, std::move(raw_client), std::move(kv_store),
      std::move(devices_and_topology.topology), options.num_nodes);
}

absl::StatusOr<std::unique_ptr<PjRtClient>> GetSharedStreamExecutorGpuClient(
    const GpuClientOptions& options, LocalClient* local_client,
    std::map<int, std::unique_ptr<LocalDeviceState>> local_device_states,
    std::unique_ptr<se::DeviceAddressAllocator> allocator,
    std::unique_ptr<HostMemoryAllocator> host_memory_allocator) {
  auto gpu_run_options = std::make_unique<gpu::GpuExecutableRunOptions>();
#if TENSORFLOW_USE_ROCM
  auto platform_name = RocmName();
#elif TENSORFLOW_USE_SYCL
  auto platform_name = SyclName();
#else   // TENSORFLOW_USE_ROCM
  auto platform_name = CudaName();
#endif  // TENSORFLOW_USE_ROCM
  std::shared_ptr<KeyValueStoreInterface> kv_store = options.kv_store;
  if (kv_store == nullptr) {
    kv_store = std::make_shared<InMemoryKeyValueStore>();
  }
  ABSL_ASSIGN_OR_RETURN(
      auto devices_and_topology,
      BuildDistributedDevices(
          platform_name, std::move(local_device_states), options.node_id,
          options.num_nodes, gpu_run_options.get(), kv_store,
          /*enable_mock_nccl=*/false, /*mock_gpu_topology=*/std::nullopt,
          /*partition_index=*/std::nullopt,
          options.verify_topology_fingerprint));

  VLOG(2) << "Distributed devices built with size="
          << devices_and_topology.devices.size();
  int i = 0;
  for (const auto& pjrt_device : devices_and_topology.devices) {
    if (pjrt_device != nullptr) {
      VLOG(2) << "  pjrt_device " << i++ << ":"
              << pjrt_device->description().DebugString();
    } else {
      VLOG(2) << "  pjrt_device " << i++ << ":"
              << "nullptr";
    }
  }
  const bool confidential_computing_enabled =
      devices_and_topology.topology->confidential_computing_enabled();
  if (confidential_computing_enabled) {
    LOG(INFO)
        << "Confidential computing is enabled. All transfers between host and "
           "device will use bounce buffers.";
  }

  se::StreamExecutor* first_executor =
      GetFirstExecutor(devices_and_topology.local_device_states);
  auto raw_client = std::make_unique<StreamExecutorGpuRawClient>(
      tsl::Fingerprint64(platform_name),
      std::move(devices_and_topology.local_device_states), std::move(allocator),
      local_client, std::move(host_memory_allocator),
      /*should_stage_host_to_device_transfers=*/true,
      confidential_computing_enabled,
      /*async_work_runner=*/nullptr, first_executor, kv_store,
      /*cache_fabric_handles=*/false,
      /*abort_collectives_on_failure=*/false, std::move(gpu_run_options),
      /*memory_registration=*/nullptr,
      std::move(devices_and_topology.multi_slice_config));
  VLOG(1) << absl::StreamFormat(
      "Constructed StreamExecutor GPU client: #devices=%d #num_nodes=%d",
      devices_and_topology.devices.size(), options.num_nodes);
  return MakeStreamExecutorGpuClient(
      platform_name, std::move(devices_and_topology.devices),
      /*process_index=*/options.node_id, std::move(raw_client),
      std::move(kv_store),
      /*topology=*/std::move(devices_and_topology.topology),
      /*num_processes=*/options.num_nodes);
}

absl::Status ExchangeEmptyStreamExecutorGpuTopology(
    int process_id, int num_nodes,
    std::shared_ptr<KeyValueStoreInterface> kv_store,
    absl::Duration get_local_topology_timeout,
    absl::Duration get_global_topology_timeout) {
#if TENSORFLOW_USE_ROCM
  auto platform_name = xla::RocmName();
#elif TENSORFLOW_USE_SYCL
  auto platform_name = xla::SyclName();
#else   // TENSORFLOW_USE_ROCM
  auto platform_name = xla::CudaName();
#endif  // TENSORFLOW_USE_ROCM
  LocalTopologyProto local_topology;
  local_topology.set_process_id(process_id);
  GlobalTopologyProto global_topology;
  return ExchangeTopologies(
      platform_name, process_id, num_nodes, get_local_topology_timeout,
      get_global_topology_timeout, kv_store.get(), local_topology,
      &global_topology, /*assign_global_device_ids=*/true);
}

#if defined(GOOGLE_CUDA) || defined(TENSORFLOW_USE_ROCM) || \
    defined(TENSORFLOW_USE_SYCL)

static absl::StatusOr<PjRtStreamExecutorExecutionOutput> RunGpuAsync(
    LocalExecutable& exec, PjRtStreamExecutorRawClient* raw_client,
    LocalDeviceState* local_device_state,
    absl::Span<const PjRtRawBufferRef> flat_arguments,
    absl::Span<const PjRtRawBufferRef> results,
    absl::Span<PjRtDeviceEventPromiseRef> result_definition_event_promises,
    ExecutableRunOptions run_options_inp, bool parameter_is_tupled_arguments) {
  TF_RET_CHECK(result_definition_event_promises.empty() ||
               result_definition_event_promises.size() == results.size());

  // PJRT validates input buffers in ExecutePrepare. Only execution options and
  // stream setup are needed here.
  ABSL_ASSIGN_OR_RETURN(auto options_and_stream,
                   exec.PrepareRunOptions(run_options_inp));
  auto* gpu_exec = absl::down_cast<gpu::GpuExecutable*>(exec.executable());
  const ServiceExecutableRunOptions* run_options = &options_and_stream.first;
  se::DeviceAddressAllocator* const memory_allocator = run_options->allocator();

  se::StreamExecutor* executor = run_options->stream()->parent();

  // Use the `device_ordinal` from the `run_options` if it is provided. This is
  // the ordinal of the logical devices (e.g., virtual GPUs). If it is not
  // provided, the ordinals of the logical and physical devices are the same.
  const int device_ordinal = run_options->device_ordinal() != -1
                                 ? run_options->device_ordinal()
                                 : executor->device_ordinal();

  XLA_SCOPED_LOGGING_TIMER(absl::StrCat(
      "[", device_ordinal, "] GpuExecutable::ExecuteAsyncOnStreamImpl(",
      gpu_exec->name(), ")"));

  // Attribute all device memory allocations to the gpu executable.
  tsl::ScopedAllocationTrace allocation_trace(
      "xla.execute", {{"executable", gpu_exec->name()}});

  // GpuExecutable always bound to a single GpuContext during its execution, so
  // we activate it once to skip expensive context activations later.
  auto activation = executor->Activate();

  // Lock the GPU with a shared lock so that we don't interfere with autotuning
  // that may be running during JIT compilation while allowing multiple XLA
  // computations to use the same GPU simultaneously. We do not add locking for
  // "recursive" invocations, which are done when holding a lock already.
  std::variant<absl::ReaderMutexLock, absl::WriterMutexLock> gpu_lock(
      std::in_place_index_t<0>{}, &gpu::GetGpuMutex(executor));

  // Maybe update to a writer lock to get exclusive access to underlying GPU.
  if (auto* gpu_opts = run_options->run_options().gpu_executable_run_options();
      gpu_opts && gpu_opts->requires_exclusive_lock_on_gpu()) {
    gpu_lock.emplace<1>(&gpu::GetGpuMutex(executor));
  }

  const gpu::GpuExecutable::BufferAllocToDeviceMemoryMap* globals;
  {
    tsl::profiler::TraceMe hlo_module_activity(
        [&] { return std::string("Resolve constant globals"); },
        tsl::profiler::TraceMeLevel::kInfo);

    ABSL_ASSIGN_OR_RETURN(globals,
                     gpu_exec->ResolveConstantGlobals(run_options->stream()));
  }

  absl::Span<const BufferAllocation* const> allocations =
      gpu_exec->GetAllocations();

  auto get_parameter_buffer = [&](const BufferAllocation& allocation)
      -> absl::StatusOr<gpu::GpuExecutableBufferAllocator::ParameterBuffer> {
    int64_t param_no;
    if (parameter_is_tupled_arguments) {
      // TODO(parkers): Change compiler to not even pretend to read the tuple
      // index tables (also GPU shouldn't tuple ever).
      if (allocation.param_shape_index().empty()) {
        return gpu::GpuExecutableBufferAllocator::ParameterBuffer{
            se::DeviceAddressBase(), 0, /*allow_null_buffer=*/true};
      }
      param_no = allocation.param_shape_index()[0];
    } else {
      param_no = allocation.parameter_number();
    }
    return gpu::GpuExecutableBufferAllocator::ParameterBuffer{
        absl::down_cast<const xla::PjRtStreamExecutorRawBuffer*>(
            flat_arguments[param_no]
                ->down_cast<xla::PjRtStreamExecutorRawBuffer>())
            ->device_buffer()
            ->mem(),
        param_no};
  };

  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<gpu::GpuExecutableBufferAllocator::ExecutionScope>
          allocation_scope,
      gpu_exec->buffer_allocator().CreateExecutionScope(
          run_options, memory_allocator, device_ordinal));

  ABSL_ASSIGN_OR_RETURN(
      xla::gpu::BufferAllocations buffer_allocations,
      allocation_scope->GenerateBufferAllocations(
          run_options, get_parameter_buffer, globals, memory_allocator));
  XLA_VLOG_DEVICE(3, device_ordinal)
      << "Buffer allocations: " << buffer_allocations.ToString();

  // Definition callbacks identify allocations. Map them to result leaves so
  // one event can define all results sharing an allocation.
  absl::flat_hash_map<BufferAllocation::Index, absl::InlinedVector<size_t, 1>>
      result_indices_by_allocation;

  const Shape& result_shape = gpu_exec->program_shape().result();
  const bool result_is_tuple = result_shape.IsTuple();

  // Device addresses retained as live outputs when temporary allocations are
  // torn down.
  absl::flat_hash_set<se::DeviceAddressBase> buffers_in_result;
  buffers_in_result.reserve(results.size());

  std::optional<size_t> sync_point =
      RawSEDeviceMemory::GetNextComputeStreamSyncPoint(local_device_state);

  auto set_result = [&](const ShapeIndex& index,
                        const gpu::GpuExecutable::OutputInfo& output_info,
                        int i) -> absl::Status {
    if (!result_definition_event_promises.empty() &&
        result_definition_event_promises[i]) {
      result_indices_by_allocation[output_info.allocation_index].push_back(i);
    }

    const BufferAllocation* allocation =
        allocations[output_info.allocation_index];
    se::DeviceAddressBase result_buffer;

    XLA_VLOG_DEVICE(4, device_ordinal)
        << "Looking at: allocation " << output_info.allocation_index
        << " @ index: " << index.ToString();

    const auto& buf = results[i]
                          .get()
                          ->down_cast<PjRtStreamExecutorRawBuffer>()
                          ->device_buffer();
    if (output_info.alias_config) {
      const auto& input =
          flat_arguments[parameter_is_tupled_arguments
                             ? allocation->param_shape_index()[0]
                             : allocation->parameter_number()]
              ->down_cast<PjRtStreamExecutorRawBuffer>()
              ->device_buffer();
      bool is_donated = input == buf;
      if (output_info.alias_config->must_alias() && !is_donated) {
        return InvalidArgument(
            "An input was configured to be must-alias at "
            "compile time but not donated at runtime: allocation %d",
            output_info.allocation_index);
      }
      if (is_donated) {
        // If the caller passes the ownership of the device memory, reuse it
        // as the output buffer. It is up to the caller whether or not to
        // donate a buffer; the aliasing information describes which buffers
        // may alias, not buffers that must alias.
        buffers_in_result.insert(input->mem());
        return absl::OkStatus();
      } else {
        const Shape& subshape =
            result_is_tuple ? result_shape.tuple_shapes(i) : result_shape;
        if (!subshape.IsTuple()) {
          ABSL_ASSIGN_OR_RETURN(
              result_buffer,
              allocation_scope->AllocateCopyProtectedOutputBuffer(
                  run_options, buffer_allocations, index, *allocation,
                  memory_allocator, [&](absl::Status status) {
                    return ResourceExhausted(
                        "%s\n%s\n", status.message(),
                        gpu_exec->buffer_allocations_debug_summary());
                  }));
          // Refresh the sync point after allocation so the copy-protected
          // buffer cannot inherit an older sync point than its allocator slot.
          sync_point = RawSEDeviceMemory::GetNextComputeStreamSyncPoint(
              local_device_state);
        }
      }
    }

    if (result_buffer.is_null()) {
      // The source instruction should have a non-parameter buffer
      // assigned.
      result_buffer =
          buffer_allocations.GetDeviceAddress(output_info.allocation_index);
    }
    buffers_in_result.insert(result_buffer);

    RawSEDeviceMemory::ConstructDelayed(buf, result_buffer, local_device_state,
                                        memory_allocator, sync_point);
    return absl::OkStatus();
  };

  const TupleTree<std::optional<gpu::GpuExecutable::OutputInfo>>& output_info =
      gpu_exec->output_info();
  if (result_is_tuple) {
    int tuple_count = result_shape.tuple_shapes().size();
    for (int i = 0; i < tuple_count; ++i) {
      auto it = output_info.find({i});
      TF_RET_CHECK(it != output_info.end() && it->second.has_value());
      ABSL_RETURN_IF_ERROR(set_result(it->first, *it->second, i));
    }
  } else {
    auto it = output_info.find({});
    TF_RET_CHECK(it != output_info.end() && it->second.has_value());
    ABSL_RETURN_IF_ERROR(set_result(it->first, *it->second, 0));
  }

  // Record a pre-launch compute-stream boundary. Any sync point captured by a
  // result allocation resolves to this event; result definition is separate.
  if (!result_definition_event_promises.empty() &&
      local_device_state->allocation_model() ==
          LocalDeviceState::kComputeSynchronized) {
    ABSL_ASSIGN_OR_RETURN(BufferSequencingEventRef allocation_event,
                     local_device_state->GetEventForComputeStreamSyncPoint(
                         local_device_state->GetNextComputeStreamSyncPoint(),
                         raw_client->async_work_runner()));
    DCHECK(allocation_event);
  }

  auto definition_callback =
      [&](se::Stream* stream,
          absl::Span<const BufferAllocation::Index> indices) -> absl::Status {
    std::vector<size_t> result_indices;
    for (BufferAllocation::Index index : indices) {
      if (auto it = result_indices_by_allocation.find(index);
          it != result_indices_by_allocation.end()) {
        result_indices.insert(result_indices.end(), it->second.begin(),
                              it->second.end());
      }
    }

    if (result_indices.empty()) {
      return absl::OkStatus();
    }

    XLA_VLOG_DEVICE(3, device_ordinal)
        << "Recording definition event for buffer allocations ["
        << absl::StrJoin(indices, ", ") << "] and results ["
        << absl::StrJoin(result_indices, ", ") << "] on stream " << stream;

    auto event = BufferSequencingEvent::Create(raw_client->async_work_runner());
    event->AddErrorContext("executable_name", std::string(gpu_exec->name()));

    ABSL_RETURN_IF_ERROR(raw_client->AllocateAndRecordEvent(
        event, local_device_state, stream,
        "RunGpuAsync::ResultBufferDefinition"));

    PjRtDeviceEventRef event_ref(event);
    for (size_t result_index : result_indices) {
      if (PjRtDeviceEventPromiseRef promise =
              std::move(result_definition_event_promises[result_index])) {
        promise.Set(event_ref);
      }
    }
    return absl::OkStatus();
  };

  std::optional<gpu::ThunkExecutor::ScopedDefinitionTracker> definition_tracker;
  if (!result_indices_by_allocation.empty()) {
    ABSL_ASSIGN_OR_RETURN(definition_tracker,
                     gpu::InstallDefinitionTracker(gpu_exec->definition_plan(),
                                                   definition_callback));
  }

  absl::Status execute_status = allocation_scope->ExecuteWithBufferAllocations(
      buffer_allocations,
      [&](const gpu::BufferAllocations& execution_buffers,
          std::optional<absl::Span<const BufferAllocation::Index>>
              persistent_alloc_indices) {
        return gpu_exec->ExecuteThunks(execution_buffers, run_options,
                                       persistent_alloc_indices);
      });
  absl::Status teardown_status =
      allocation_scope->TearDown(buffers_in_result, buffer_allocations);

  ABSL_RETURN_IF_ERROR(execute_status);
  ABSL_RETURN_IF_ERROR(teardown_status);

  std::vector<tsl::AsyncValueRef<RawSEDeviceMemory>> to_be_released;

  // When the device uses compute-synchronized allocation, any foreign input
  // buffer must be explicitly kept alive until execution is complete because a
  // foreign buffer has its own `on_delete_callback` and may not follow the
  // compute synchronization model.
  if (local_device_state->allocation_model() ==
      LocalDeviceState::kComputeSynchronized) {
    for (const auto& argument : flat_arguments) {
      const auto& device_buffer =
          absl::down_cast<const xla::PjRtStreamExecutorRawBuffer*>(
              argument->down_cast<xla::PjRtStreamExecutorRawBuffer>())
              ->device_buffer();
      if (dynamic_cast<ForeignRawSEDeviceMemory*>(&device_buffer.get()) !=
          nullptr) {
        to_be_released.push_back(device_buffer);
      }
    }
  }

  return PjRtStreamExecutorExecutionOutput({std::move(to_be_released), {}});
}

static bool register_gpu_run_async = []() {
  xla::RegisterRunAsyncHandler(std::type_index(typeid(xla::gpu::GpuExecutable)),
                               &RunGpuAsync);
  return true;
}();

#endif  // GOOGLE_CUDA || TENSORFLOW_USE_ROCM || TENSORFLOW_USE_SYCL

absl::StatusOr<std::unique_ptr<PjRtRuntimeAbiVersion>>
StreamExecutorGpuRawClient::RuntimeAbiVersion() const {
  ABSL_ASSIGN_OR_RETURN(auto se_runtime_abi_version,
                   client()->platform()->GetRuntimeAbiVersion());
  return std::make_unique<StreamExecutorGpuPjRtRuntimeAbiVersion>(
      platform_id(), std::move(se_runtime_abi_version));
}

}  // namespace xla
