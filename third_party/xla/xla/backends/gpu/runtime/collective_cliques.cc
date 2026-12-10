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

#include "xla/backends/gpu/runtime/collective_cliques.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/time/time.h"
#include "xla/backends/gpu/collectives/gpu_clique.h"
#include "xla/backends/gpu/collectives/gpu_clique_key.h"
#include "xla/backends/gpu/collectives/gpu_cliques.h"
#include "xla/backends/gpu/collectives/gpu_collectives.h"
#include "xla/backends/gpu/collectives/gpu_communicator.h"
#include "xla/backends/gpu/runtime/collective_clique_requests.h"
#include "xla/backends/gpu/runtime/collective_params.h"
#include "xla/backends/gpu/runtime/gpu_executable_run_options.h"
#include "xla/backends/gpu/runtime/multi_gpu_barrier.h"
#include "xla/core/collectives/clique_id.h"
#include "xla/core/collectives/clique_key.h"
#include "xla/core/collectives/collectives.h"
#include "xla/core/collectives/communicator.h"
#include "xla/core/collectives/rank_id.h"
#include "xla/core/collectives/symmetric_memory.h"
#include "xla/runtime/device_id.h"
#include "xla/service/rendezvous.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/memory_allocation.h"
#include "xla/stream_executor/memory_allocator.h"
#include "xla/stream_executor/memory_space.h"
#include "xla/stream_executor/stream.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/util/tied_ref.h"
#include "xla/util.h"
#include "tsl/platform/casts.h"
#include "tsl/profiler/lib/traceme.h"

namespace xla::gpu {

CollectiveCliques::CollectiveCliques(AcquiredCliquesMap cliques_map)
    : cliques_map_(std::move(cliques_map)) {}

absl::StatusOr<GpuCommunicator*> CollectiveCliques::GetComm(
    const GpuCliqueKey& clique_key, RankId rank) const {
  // Check that we locked access to a clique for `clique_key`.
  auto clique = cliques_map_.find(clique_key);
  if (clique == cliques_map_.end()) {
    return NotFound("No clique found for clique key: %s",
                    clique_key.ToString());
  }

  // Check that clique has a communicator for our rank.
  auto communicator = (*clique->second)->comm(rank);
  if (!communicator.has_value()) {
    return Internal("Communicator for rank %v not found in a NCCL clique %s",
                    rank, clique_key.ToString());
  }

  auto* gpu_communicator = dynamic_cast<GpuCommunicator*>(*communicator);
  if (!gpu_communicator) {
    return Internal("Communicator for rank %v is not a GpuCommunicator", rank);
  }

  return gpu_communicator;
}

absl::StatusOr<GpuCommunicator*> CollectiveCliques::GetComm(
    const GpuCliqueKey& clique_key, GlobalDeviceId global_device_id) const {
  std::optional<RankId> rank = clique_key.rank(global_device_id);
  if (!rank.has_value()) {
    return InvalidArgument("Rank not found for device %v", global_device_id);
  }
  return GetComm(clique_key, *rank);
}

absl::StatusOr<bool> CollectiveCliques::SupportsLaunchCompletion(
    GlobalDeviceId global_device_id) const {
  bool found = false;
  for (const auto& [clique_key, clique] : cliques_map_) {
    std::optional<RankId> rank = clique_key.rank(global_device_id);
    if (!rank.has_value()) {
      continue;
    }
    ABSL_ASSIGN_OR_RETURN(GpuCommunicator * comm, GetComm(clique_key, *rank));
    if (!comm->SupportsLaunchCompletion()) {
      return false;
    }
    found = true;
  }
  return found;
}

absl::StatusOr<GpuDeviceCommunicator*> CollectiveCliques::GetDeviceComm(
    const GpuCliqueKey& clique_key, RankId rank,
    const GpuDeviceCommunicator::Requirements& reqs) const {
  // Check that we locked access to a clique for `clique_key`.
  auto clique = cliques_map_.find(clique_key);
  if (clique == cliques_map_.end()) {
    return NotFound("No clique found for clique key: %v", clique_key);
  }

  auto device_comm = (*clique->second)->device_comm(rank, reqs);
  if (!device_comm.has_value()) {
    return Internal(
        "Device communicator for rank %v and requirements %v not found in a "
        "NCCL clique %v",
        rank, reqs, clique_key);
  }

  return *device_comm;
}

absl::StatusOr<GpuDeviceCommunicator*> CollectiveCliques::GetDeviceComm(
    const GpuCliqueKey& clique_key, GlobalDeviceId global_device_id,
    const GpuDeviceCommunicator::Requirements& reqs) const {
  std::optional<RankId> rank = clique_key.rank(global_device_id);
  if (!rank.has_value()) {
    return InvalidArgument("Rank not found for device %v", global_device_id);
  }
  return GetDeviceComm(clique_key, *rank, reqs);
}

absl::StatusOr<bool> CollectiveCliques::peer_access_enabled(
    const GpuCliqueKey& clique_key) const {
  // Check that we locked access to a clique for `clique_key`.
  auto clique = cliques_map_.find(clique_key);
  if (clique == cliques_map_.end()) {
    return NotFound("No clique found for clique key: %v", clique_key);
  }

  return (*clique->second)->peer_access_enabled();
}

absl::StatusOr<CollectiveCliques> AcquireCollectiveCliques(
    const CollectiveParams& params, const CollectiveCliqueRequests& cliques) {
  std::vector<CollectiveCliqueRequests::CliqueRequest> ordered_cliques =
      cliques.OrderedRequestedCliques();
  if (ordered_cliques.empty()) {
    return CollectiveCliques();
  }

  XLA_VLOG_DEVICE(2, params.executor->device_ordinal()) << absl::StreamFormat(
      "[run=%v] Acquire %d collective cliques for global device id %v; "
      "max number of channels for collectives %d; max number of "
      "channels for p2p %d; use_minimal_resource=%v",
      params.run_id, ordered_cliques.size(), params.global_device_id,
      params.collective_max_nchannels, params.p2p_max_nchannels,
      params.collective_use_minimal_resource);

  for (size_t i = 0; i < ordered_cliques.size(); ++i) {
    const CollectiveCliqueRequests::CliqueRequest& r = ordered_cliques[i];
    XLA_VLOG_DEVICE(2, params.executor->device_ordinal()) << absl::StreamFormat(
        "    clique #%d (global device %v): num_local_participants=%d; id=%d; "
        "key=%v; dev_comms=[%s]",
        i, params.global_device_id, r.key.num_local_participants(), r.id, r.key,
        absl::StrJoin(r.dev_comms, ", "));
  }

  tsl::profiler::TraceMe trace([&] {
    return tsl::profiler::TraceMeEncode(
        "AcquireCollectiveCliques", {{"num_cliques", ordered_cliques.size()}});
  });

  AcquiredCliquesMap cliques_map;
  auto start_micros = tsl::Env::Default()->NowMicros();

  for (const CollectiveCliqueRequests::CliqueRequest& r : ordered_cliques) {
    std::optional<RankId> rank = r.key.rank(params.global_device_id);

    if (!rank.has_value()) {
      return Internal("Can't find global device id %v in clique key %v",
                      params.global_device_id, r.key);
    }

    // Default clique id callback that generates a unique clique id for the
    // clique key. This callback supports only local cliques (all ranks belong
    // to the same process), as otherwise clique id should be exchanged across
    // multiple processes via an external storage (i.e. builtin KV store).
    //
    // IMPORTANT: This callback is called once for the clique key by the
    // rendezvous leader elected inside the `AcquireClique` implementation.
    CliqueIdCallback default_clique_id_callback =
        [&](const CliqueKey& key) -> absl::StatusOr<CliqueIds> {
      VLOG(4) << absl::StrFormat("Get local NCCL clique ids: clique=%v", key);
      auto& gpu_key = absl::down_cast<const GpuCliqueKey&>(key);
      if (!gpu_key.is_local()) {
        return Internal(
            "For non-local GPU cliques (cliques that span multiple processes) "
            "clique id callback must be passed via execution params");
      }
      ABSL_ASSIGN_OR_RETURN(CliqueId clique_id,
                       params.collectives->CreateUniqueCliqueId());
      return CliqueIds(clique_id);
    };

    // TODO(ezhulenev): Add a mechanism to assign channel limits explicitly
    // instead of interpreting every non-default communication ID as P2P.
    int64_t max_channels = r.key.communication_id() != CommunicationId(0)
                               ? params.p2p_max_nchannels
                               : params.collective_max_nchannels;

    ABSL_ASSIGN_OR_RETURN(
        std::shared_ptr<LockableGpuClique::Lock> clique,
        AcquireClique(params.collectives, params.executor, params.run_id, r.key,
                      r.device_groups,
                      params.clique_id_callback ? *params.clique_id_callback
                                                : default_clique_id_callback,
                      *rank, cliques_map, max_channels,
                      params.collective_use_minimal_resource,
                      r.use_gxl_requested));

    cliques_map[r.key] = std::move(clique);
  }

  auto end_micros = tsl::Env::Default()->NowMicros();
  XLA_VLOG_DEVICE(2, params.executor->device_ordinal()) << absl::StreamFormat(
      "[global_device=%v] [run=%v] Acquired %d collective cliques in %s; ",
      params.global_device_id, params.run_id, cliques_map.size(),
      absl::FormatDuration(absl::Microseconds(end_micros - start_micros)));

  std::unique_ptr<se::MemoryAllocator> collective_alloc = nullptr;
  if (std::any_of(ordered_cliques.begin(), ordered_cliques.end(),
                  [](const CollectiveCliqueRequests::CliqueRequest& r) {
                    return r.use_cross_device_barrier_requested ||
                           r.use_barrier_semaphores;
                  })) {
    ABSL_ASSIGN_OR_RETURN(collective_alloc, params.executor->CreateMemoryAllocator(
                                           se::MemorySpace::kCollective));
  }

  // After we acquired all GPU cliques, check if they already have required
  // device communicators, and create them if needed. Creating device
  // communicators is a collective operation that must be executed by all ranks,
  // but luckily we already are inside the collective function, so we can safely
  // create missing communicators here.
  for (const CollectiveCliqueRequests::CliqueRequest& r : ordered_cliques) {
    std::optional<RankId> rank = r.key.rank(params.global_device_id);
    std::shared_ptr<LockableGpuClique::Lock> clique = cliques_map.at(r.key);

    GpuDeviceCommunicator* lsa_dev_comm = nullptr;
    for (const GpuDeviceCommunicator::Requirements& reqs : r.dev_comms) {
      // Device communicator already exists in the GPU clique.
      if (auto existing = (*clique)->device_comm(*rank, reqs); existing) {
        if (!GpuDeviceCommunicator::RequestsGin(reqs)) {
          lsa_dev_comm = *existing;
        }
        continue;
      }

      XLA_VLOG_DEVICE(2, params.executor->device_ordinal())
          << absl::StreamFormat("Create device communicator: rank=%v clique=%v",
                                *rank, r.key);

      auto* comm = dynamic_cast<GpuCommunicator*>(*(*clique)->comm(*rank));
      DCHECK(comm) << "Communicator must be in the acquired clique";
      if (GpuDeviceCommunicator::RequestsGin(reqs) && !comm->SupportsGin()) {
        XLA_VLOG_DEVICE(2, params.executor->device_ordinal())
            << absl::StreamFormat(
                   "Skip GIN device communicator: rank=%v clique=%v reqs=%v",
                   *rank, r.key, reqs);
        continue;
      }
      if (GpuDeviceCommunicator::RequestsGin(reqs) && lsa_dev_comm != nullptr) {
        ABSL_ASSIGN_OR_RETURN(size_t num_ranks, comm->NumRanks());
        if (lsa_dev_comm->lsa_size() == static_cast<int64_t>(num_ranks)) {
          XLA_VLOG_DEVICE(2, params.executor->device_ordinal())
              << absl::StreamFormat(
                     "Skip GIN device communicator (single LSA domain, "
                     "lsa_size=%d == num_ranks=%d): rank=%v clique=%v "
                     "reqs=%v",
                     lsa_dev_comm->lsa_size(), num_ranks, *rank, r.key, reqs);
          continue;
        }
      }
      ABSL_ASSIGN_OR_RETURN(std::unique_ptr<GpuDeviceCommunicator> dev_comm,
                       comm->CreateDeviceComm(reqs));
      GpuDeviceCommunicator* dev_comm_ptr = dev_comm.get();
      ABSL_RETURN_IF_ERROR(
          (*clique)->AddDeviceComm(*rank, reqs, std::move(dev_comm)));
      if (!GpuDeviceCommunicator::RequestsGin(reqs)) {
        lsa_dev_comm = dev_comm_ptr;
      }
    }

    if (r.use_cross_device_barrier_requested) {
      auto* comm = dynamic_cast<GpuCommunicator*>(*(*clique)->comm(*rank));
      TF_RET_CHECK(comm) << "Communicator must be in the acquired clique";

      if (!comm->IsCrossDeviceBarrierInitiated()) {
        XLA_VLOG_DEVICE(2, params.executor->device_ordinal())
            << absl::StreamFormat(
                   "Create cross device barrier buffers: rank=%v clique=%v",
                   *rank, r.key);
        TF_RET_CHECK(collective_alloc != nullptr)
            << "Collective alloc must be non-null";
        ABSL_ASSIGN_OR_RETURN(
            std::unique_ptr<se::MemoryAllocation> signal_value,
            collective_alloc->Allocate(GetMultiGpuBarrierSignalValueSize()));
        se::DeviceAddressBase signal_value_addr = signal_value->address();

        ABSL_ASSIGN_OR_RETURN(
            std::unique_ptr<se::MemoryAllocation> signal,
            collective_alloc->Allocate(GetMultiGpuBarrierSignalBufferSize()));
        se::DeviceAddressBase signal_addr = signal->address();

        ABSL_ASSIGN_OR_RETURN(std::unique_ptr<se::Stream> stream,
                         params.executor->CreateStream());
        ABSL_RETURN_IF_ERROR(
            stream->MemZero(&signal_value_addr, signal_value_addr.size()));
        ABSL_RETURN_IF_ERROR(stream->MemZero(&signal_addr, signal_addr.size()));
        ABSL_RETURN_IF_ERROR(stream->BlockHostUntilDone());

        ABSL_ASSIGN_OR_RETURN(std::unique_ptr<SymmetricMemory> symmetric_memory,
                         comm->CreateSymmetricMemory(
                             signal_addr, params.nccl_window_symmetric));

        ABSL_ASSIGN_OR_RETURN(tsl::TiedRef<se::MemoryAllocation> tied_signal_value,
                         (*clique)->Tie(std::move(signal_value)));
        ABSL_ASSIGN_OR_RETURN(tsl::TiedRef<se::MemoryAllocation> tied_signal,
                         (*clique)->Tie(std::move(signal)));
        ABSL_ASSIGN_OR_RETURN(tsl::TiedRef<SymmetricMemory> tied_symmetric_memory,
                         (*clique)->Tie(std::move(symmetric_memory)));

        ABSL_RETURN_IF_ERROR(comm->InitializeCrossDeviceBarrier(
            std::move(tied_signal_value), std::move(tied_signal),
            std::move(tied_symmetric_memory)));
      }
    }
    if (r.use_gxl_requested) {
      auto* comm = dynamic_cast<GpuCommunicator*>(*(*clique)->comm(*rank));
      TF_RET_CHECK(comm) << "Communicator must be in the acquired clique";

      if (comm->gxl_communicator() == nullptr) {
        XLA_VLOG_DEVICE(2, params.executor->device_ordinal())
            << absl::StreamFormat("Attach GXL communicators: rank=%v clique=%v",
                                  *rank, r.key);

        GpuCollectives::Device gpu_device(params.executor);
        Collectives::DeviceRank device_rank = {&gpu_device, *rank};
        auto rendezvous_key =
            std::make_tuple(params.run_id, r.key, "attach_gxl");
        auto rendezvous_name = absl::StrFormat(
            "[%d] [rank=%v] [run_id=%v] Attach GXL to clique: %v",
            params.executor->device_ordinal(), *rank, params.run_id, r.key);

        ABSL_RETURN_IF_ERROR(
            Rendezvous<bool>(
                rendezvous_name, rendezvous_key, device_rank,
                r.key.num_local_participants(),
                [&](auto participants) -> absl::StatusOr<bool> {
                  std::vector<Collectives::DeviceRank> local_ranks;
                  local_ranks.reserve(participants.size());
                  for (const auto* p : participants) {
                    local_ranks.emplace_back(*p);
                  }
                  absl::c_sort(local_ranks,
                               [](const Collectives::DeviceRank& a,
                                  const Collectives::DeviceRank& b) {
                                 return a.rank < b.rank;
                               });

                  std::vector<Communicator*> local_comms;
                  local_comms.reserve(local_ranks.size());
                  for (const auto& lr : local_ranks) {
                    auto comm_opt = (*clique)->comm(lr.rank);
                    TF_RET_CHECK(comm_opt.has_value());
                    local_comms.push_back(*comm_opt);
                  }

                  ABSL_RETURN_IF_ERROR(
                      params.collectives->MaybeAttachGxlCommunicators(
                          r.key, local_ranks, local_comms));
                  return true;
                })
                .status());
      }
    }

    if (r.use_barrier_semaphores) {
      auto* comm = dynamic_cast<GpuCommunicator*>(*(*clique)->comm(*rank));
      TF_RET_CHECK(comm) << "Communicator must be in the acquired clique";

      if (!comm->IsCliqueSemaphoreInitialized()) {
        int64_t total_semaphores =
            CollectiveCliqueRequests::kMaxCollectiveIds *
            CollectiveCliqueRequests::kMaxCliqueSemaphores;
        XLA_VLOG_DEVICE(2, params.executor->device_ordinal())
            << absl::StreamFormat(
                   "Create clique semaphore buffer: rank=%v clique=%v count=%d",
                   *rank, r.key, total_semaphores);
        TF_RET_CHECK(collective_alloc != nullptr)
            << "Collective alloc must be non-null";
        ABSL_ASSIGN_OR_RETURN(
            std::unique_ptr<se::MemoryAllocation> semaphore,
            collective_alloc->Allocate(sizeof(uint32_t) * total_semaphores));
        se::DeviceAddressBase semaphore_addr = semaphore->address();

        ABSL_ASSIGN_OR_RETURN(std::unique_ptr<se::Stream> stream,
                         params.executor->CreateStream());
        ABSL_RETURN_IF_ERROR(
            stream->MemZero(&semaphore_addr, semaphore_addr.size()));
        ABSL_RETURN_IF_ERROR(stream->BlockHostUntilDone());

        ABSL_ASSIGN_OR_RETURN(std::unique_ptr<SymmetricMemory> symmetric_memory,
                         comm->CreateSymmetricMemory(
                             semaphore_addr, params.nccl_window_symmetric));

        ABSL_ASSIGN_OR_RETURN(tsl::TiedRef<se::MemoryAllocation> tied_semaphore,
                         (*clique)->Tie(std::move(semaphore)));
        ABSL_ASSIGN_OR_RETURN(tsl::TiedRef<SymmetricMemory> tied_symmetric_memory,
                         (*clique)->Tie(std::move(symmetric_memory)));

        comm->InitializeCliqueSemaphore(std::move(tied_semaphore),
                                        std::move(tied_symmetric_memory));
      }
    }
  }

  return CollectiveCliques(std::move(cliques_map));
}

}  // namespace xla::gpu
