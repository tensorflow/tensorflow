/* Copyright 2026 The OpenXLA Authors.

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

#include "xla/megascale/c_api_client/megascale_c_api_client.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/base/casts.h"
#include "absl/base/const_init.h"
#include "absl/base/no_destructor.h"
#include "absl/base/thread_annotations.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/backends/cpu/collectives/cpu_collectives.h"
#include "xla/core/collectives/clique_id.h"
#include "xla/core/collectives/clique_key.h"
#include "xla/core/collectives/communicator.h"
#include "xla/core/collectives/rank_id.h"
#include "xla/core/collectives/reduction_kind.h"
#include "xla/future.h"
#include "xla/megascale/addresses.pb.h"
#include "xla/megascale/c_api_client/c_api_megascale_error_aggregator.h"
#include "xla/megascale/c_api_client/megascale_types.h"
#include "xla/megascale/dcn_topology.pb.h"
#include "xla/megascale/megascale_runtime_error_overlay.pb.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_collectives_extension.h"
#include "xla/pjrt/c/pjrt_c_api_helpers.h"
#include "xla/pjrt/c/pjrt_c_api_megascale_extension.h"
#include "xla/pjrt/c/pjrt_c_api_multi_slice_extension.h"
#include "xla/pjrt/c/pjrt_c_api_status_utils.h"
#include "xla/pjrt/c_api_client/pjrt_c_api_client.h"
#include "xla/pjrt/c_api_client/pjrt_c_api_multi_slice_config.h"
#include "xla/pjrt/pjrt_api.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/plugin/plugin_names.h"
#include "xla/service/collective_rendezvous.h"
#include "xla/stream_executor/device_address.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/platform/macros.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/casts.h"

// Return error future if not success and frees the PJRT_Error returned by
// `expr`.
#define RETURN_FUTURE_IF_ERROR(expr, c_api)                              \
  do {                                                                   \
    PJRT_Error* error = (expr);                                          \
    std::unique_ptr<PJRT_Error, pjrt::PJRT_ErrorDeleter> _error(         \
        error, pjrt::MakeErrorDeleter(c_api));                           \
    absl::Status _status = pjrt::PjrtErrorToStatus(_error.get(), c_api); \
    if (!_status.ok()) {                                                 \
      return Future<>(_status);                                          \
    }                                                                    \
  } while (false)

#define ASSIGN_OR_RETURN_FUTURE(lhs, rexpr) \
  ASSIGN_OR_RETURN_FUTURE_IMPL(             \
      TF_STATUS_MACROS_CONCAT_NAME(_status_or_value, __COUNTER__), lhs, rexpr)

#define ASSIGN_OR_RETURN_FUTURE_IMPL(statusor, lhs, rexpr) \
  auto statusor = (rexpr);                                 \
  if (TF_PREDICT_FALSE(!statusor.ok())) {                  \
    return Future<>(statusor.status());                    \
  }                                                        \
  lhs = std::move(statusor).value()

namespace xla {
namespace megascale {
namespace c_api_client {
namespace {

// Exempts cross-plugin C function-pointer calls from CFI checks, since a
// separately built PJRT plugin shared library may lack kCFI type hashes.
template <typename R, typename... Params, typename... Args>
ABSL_ATTRIBUTE_NO_SANITIZE_CFI R NoCfiCall(R (*fn)(Params...), Args&&... args) {
  return fn(std::forward<Args>(args)...);
}

PJRT_Collectives_ReductionKind ConvertToPjRtReductionKind(
    xla::ReductionKind reduction_kind) {
  switch (reduction_kind) {
    case xla::ReductionKind::SUM:
      return PJRT_COLLECTIVES_REDUCTION_SUM;
    case xla::ReductionKind::PRODUCT:
      return PJRT_COLLECTIVES_REDUCTION_PRODUCT;
    case xla::ReductionKind::MIN:
      return PJRT_COLLECTIVES_REDUCTION_MIN;
    case xla::ReductionKind::MAX:
      return PJRT_COLLECTIVES_REDUCTION_MAX;
  }
}

PJRT_Collectives_CollectiveOpKind ConvertToPjRtCollectiveOpKind(
    xla::RendezvousKey::CollectiveOpKind collective_op_kind) {
  switch (collective_op_kind) {
    case xla::RendezvousKey::CollectiveOpKind::kCrossModule:
      return PJRT_COLLECTIVES_COLLECTIVE_OP_KIND_CROSS_MODULE;
    case xla::RendezvousKey::CollectiveOpKind::kCrossReplica:
      return PJRT_COLLECTIVES_COLLECTIVE_OP_KIND_CROSS_REPLICA;
  }
}

void FillCpuExecutor(const xla::cpu::CpuCollectives::Executor& executor,
                     PJRT_Collectives_CpuExecutor* c_executor,
                     absl::InlinedVector<int64_t, 4>* global_device_ids) {
  global_device_ids->clear();
  global_device_ids->reserve(executor.rendezvous_key().global_devices.size());
  for (const auto& device_id : executor.rendezvous_key().global_devices) {
    global_device_ids->push_back(device_id.value());
  }

  c_executor->run_id = executor.rendezvous_key().run_id.ToInt();
  c_executor->global_device_ids = global_device_ids->data();
  c_executor->num_global_device_ids = global_device_ids->size();
  c_executor->num_local_participants =
      executor.rendezvous_key().num_local_participants;
  c_executor->collective_op_kind = ConvertToPjRtCollectiveOpKind(
      executor.rendezvous_key().collective_op_kind);
  c_executor->op_id = executor.rendezvous_key().op_id;
  c_executor->timeout_in_ns = absl::ToInt64Nanoseconds(executor.timeout());
}

class MegascaleCApiCommunicator : public Communicator {
 public:
  MegascaleCApiCommunicator(PJRT_Collectives_Communicator* communicator,
                            const PJRT_Api* c_api,
                            const PJRT_Collectives_Extension* extension)
      : communicator_(communicator), c_api_(c_api), extension_(extension) {}

  ~MegascaleCApiCommunicator() override {
    PJRT_Collectives_Communicator_Destroy_Args args;
    args.struct_size = PJRT_Collectives_Communicator_Destroy_Args_STRUCT_SIZE;
    args.communicator = communicator_;
    std::unique_ptr<PJRT_Error, pjrt::PJRT_ErrorDeleter> error(
        NoCfiCall(extension_->communicator_destroy, &args),
        pjrt::MakeErrorDeleter(c_api_));
    if (error) {
      LOG(ERROR) << "Failed to destroy MegascaleCApiCommunicator: "
                 << pjrt::PjrtErrorToStatus(error.get(), c_api_);
    }
  }

  xla::Future<> AllReduce(stream_executor::DeviceAddressBase send_buffer,
                          stream_executor::DeviceAddressBase recv_buffer,
                          xla::PrimitiveType dtype, size_t count,
                          xla::ReductionKind reduction_kind,
                          const Executor& executor) override {
    absl::InlinedVector<int64_t, 4> global_device_ids;
    PJRT_Collectives_CpuExecutor c_cpu_executor;

    ASSIGN_OR_RETURN_FUTURE(
        const xla::cpu::CpuCollectives::Executor* cpu_executor,
        xla::cpu::CpuCollectives::TryCast(&executor));
    FillCpuExecutor(*cpu_executor, &c_cpu_executor, &global_device_ids);

    PJRT_Collectives_Communicator_AllReduce_Args args;
    args.struct_size = PJRT_Collectives_Communicator_AllReduce_Args_STRUCT_SIZE;
    args.communicator = communicator_;

    args.send_buffer_ptr = send_buffer.opaque();
    args.send_buffer_size = send_buffer.size();

    args.recv_buffer_ptr = recv_buffer.opaque();
    args.recv_buffer_size = recv_buffer.size();

    args.primitive_type = pjrt::ConvertToPjRtBufferType(dtype);
    args.count = count;
    args.reduction_kind = ConvertToPjRtReductionKind(reduction_kind);
    args.cpu_executor = &c_cpu_executor;
    args.event = nullptr;

    RETURN_FUTURE_IF_ERROR(
        NoCfiCall(extension_->communicator_all_reduce, &args), c_api_);

    return pjrt::ConvertCEventToCppFuture(args.event, c_api_);
  }

  xla::Future<> ReduceScatter(stream_executor::DeviceAddressBase send_buffer,
                              stream_executor::DeviceAddressBase recv_buffer,
                              xla::PrimitiveType dtype, size_t count,
                              xla::ReductionKind reduction_kind,
                              const Executor& executor) override {
    absl::InlinedVector<int64_t, 4> global_device_ids;
    PJRT_Collectives_CpuExecutor c_cpu_executor;
    ASSIGN_OR_RETURN_FUTURE(
        const xla::cpu::CpuCollectives::Executor* cpu_executor,
        xla::cpu::CpuCollectives::TryCast(&executor));
    FillCpuExecutor(*cpu_executor, &c_cpu_executor, &global_device_ids);

    PJRT_Collectives_Communicator_ReduceScatter_Args args;
    args.struct_size =
        PJRT_Collectives_Communicator_ReduceScatter_Args_STRUCT_SIZE;
    args.communicator = communicator_;

    args.send_buffer_ptr = send_buffer.opaque();
    args.send_buffer_size = send_buffer.size();

    args.recv_buffer_ptr = recv_buffer.opaque();
    args.recv_buffer_size = recv_buffer.size();

    args.primitive_type = pjrt::ConvertToPjRtBufferType(dtype);
    args.count = count;
    args.reduction_kind = ConvertToPjRtReductionKind(reduction_kind);
    args.cpu_executor = &c_cpu_executor;
    args.event = nullptr;

    RETURN_FUTURE_IF_ERROR(
        NoCfiCall(extension_->communicator_reduce_scatter, &args), c_api_);
    return pjrt::ConvertCEventToCppFuture(args.event, c_api_);
  }

  xla::Future<> AllGather(stream_executor::DeviceAddressBase send_buffer,
                          stream_executor::DeviceAddressBase recv_buffer,
                          xla::PrimitiveType dtype, size_t count,
                          const Executor& executor) override {
    absl::InlinedVector<int64_t, 4> global_device_ids;
    PJRT_Collectives_CpuExecutor c_cpu_executor;
    ASSIGN_OR_RETURN_FUTURE(
        const xla::cpu::CpuCollectives::Executor* cpu_executor,
        xla::cpu::CpuCollectives::TryCast(&executor));
    FillCpuExecutor(*cpu_executor, &c_cpu_executor, &global_device_ids);

    PJRT_Collectives_Communicator_AllGather_Args args;
    args.struct_size = PJRT_Collectives_Communicator_AllGather_Args_STRUCT_SIZE;
    args.communicator = communicator_;

    args.send_buffer_ptr = send_buffer.opaque();
    args.send_buffer_size = send_buffer.size();

    args.recv_buffer_ptr = recv_buffer.opaque();
    args.recv_buffer_size = recv_buffer.size();

    args.primitive_type = pjrt::ConvertToPjRtBufferType(dtype);
    args.count = count;
    args.cpu_executor = &c_cpu_executor;
    args.event = nullptr;

    RETURN_FUTURE_IF_ERROR(
        NoCfiCall(extension_->communicator_all_gather, &args), c_api_);
    return pjrt::ConvertCEventToCppFuture(args.event, c_api_);
  }

  xla::Future<> CollectivePermute(
      stream_executor::DeviceAddressBase send_buffer,
      stream_executor::DeviceAddressBase recv_buffer, xla::PrimitiveType dtype,
      size_t count, std::optional<xla::RankId> source_rank,
      absl::Span<const xla::RankId> target_ranks,
      const Executor& executor) override {
    absl::InlinedVector<int64_t, 4> global_device_ids;
    PJRT_Collectives_CpuExecutor c_cpu_executor;
    ASSIGN_OR_RETURN_FUTURE(
        const xla::cpu::CpuCollectives::Executor* cpu_executor,
        xla::cpu::CpuCollectives::TryCast(&executor));
    FillCpuExecutor(*cpu_executor, &c_cpu_executor, &global_device_ids);

    PJRT_Collectives_Communicator_CollectivePermute_Args args;
    args.struct_size =
        PJRT_Collectives_Communicator_CollectivePermute_Args_STRUCT_SIZE;
    args.communicator = communicator_;

    args.send_buffer_ptr = send_buffer.opaque();
    args.send_buffer_size = send_buffer.size();

    args.recv_buffer_ptr = recv_buffer.opaque();
    args.recv_buffer_size = recv_buffer.size();

    args.primitive_type = pjrt::ConvertToPjRtBufferType(dtype);
    args.count = count;

    if (source_rank.has_value()) {
      args.source_rank = source_rank->value();
      args.has_source_rank = true;
    } else {
      args.source_rank = 0;
      args.has_source_rank = false;
    }

    absl::InlinedVector<int64_t, 4> target_ranks_val;
    target_ranks_val.reserve(target_ranks.size());
    for (const auto& rank : target_ranks) {
      target_ranks_val.push_back(rank.value());
    }
    args.target_ranks = target_ranks_val.data();
    args.num_target_ranks = target_ranks_val.size();
    args.cpu_executor = &c_cpu_executor;
    args.event = nullptr;

    RETURN_FUTURE_IF_ERROR(
        NoCfiCall(extension_->communicator_collective_permute, &args), c_api_);
    return pjrt::ConvertCEventToCppFuture(args.event, c_api_);
  }

  xla::Future<> AllToAll(
      absl::InlinedVector<stream_executor::DeviceAddressBase, 4> send_buffers,
      absl::InlinedVector<stream_executor::DeviceAddressBase, 4> recv_buffers,
      xla::PrimitiveType dtype, size_t count,
      const Executor& executor) override {
    absl::InlinedVector<int64_t, 4> global_device_ids;
    PJRT_Collectives_CpuExecutor c_cpu_executor;
    ASSIGN_OR_RETURN_FUTURE(
        const xla::cpu::CpuCollectives::Executor* cpu_executor,
        xla::cpu::CpuCollectives::TryCast(&executor));
    FillCpuExecutor(*cpu_executor, &c_cpu_executor, &global_device_ids);

    PJRT_Collectives_Communicator_AllToAll_Args args;
    args.struct_size = PJRT_Collectives_Communicator_AllToAll_Args_STRUCT_SIZE;
    args.communicator = communicator_;

    std::vector<void*> send_ptrs;
    std::vector<size_t> send_sizes;
    send_ptrs.reserve(send_buffers.size());
    send_sizes.reserve(send_buffers.size());
    for (const auto& buffer : send_buffers) {
      send_ptrs.push_back(buffer.opaque());
      send_sizes.push_back(buffer.size());
    }
    args.send_buffers_ptrs = send_ptrs.data();
    args.send_buffers_sizes = send_sizes.data();
    args.num_send_buffers = send_buffers.size();

    std::vector<void*> recv_ptrs;
    std::vector<size_t> recv_sizes;
    recv_ptrs.reserve(recv_buffers.size());
    recv_sizes.reserve(recv_buffers.size());
    for (const auto& buffer : recv_buffers) {
      recv_ptrs.push_back(buffer.opaque());
      recv_sizes.push_back(buffer.size());
    }
    args.recv_buffers_ptrs = recv_ptrs.data();
    args.recv_buffers_sizes = recv_sizes.data();
    args.num_recv_buffers = recv_buffers.size();

    args.primitive_type = pjrt::ConvertToPjRtBufferType(dtype);
    args.count = count;
    args.cpu_executor = &c_cpu_executor;
    args.event = nullptr;

    RETURN_FUTURE_IF_ERROR(
        NoCfiCall(extension_->communicator_all_to_all, &args), c_api_);
    return pjrt::ConvertCEventToCppFuture(args.event, c_api_);
  }

  Future<> Broadcast(stream_executor::DeviceAddressBase,
                     stream_executor::DeviceAddressBase, PrimitiveType, size_t,
                     RankId, const Executor&) override {
    return Unimplemented("Broadcast is not implemented");
  }

  Future<> Send(stream_executor::DeviceAddressBase, PrimitiveType, size_t,
                RankId, const Executor&) override {
    return Unimplemented("Send is not implemented");
  }

  Future<> Recv(stream_executor::DeviceAddressBase, PrimitiveType, size_t,
                RankId, const Executor&) override {
    return Unimplemented("Recv is not implemented");
  }

  absl::StatusOr<size_t> NumRanks() const override {
    return Unimplemented("NumRanks is not implemented");
  }

  std::string ToString() const override {
    PJRT_Collectives_Communicator_ToString_Args args;
    args.struct_size = PJRT_Collectives_Communicator_ToString_Args_STRUCT_SIZE;
    args.communicator = communicator_;
    pjrt::LogFatalIfPjrtError(
        NoCfiCall(extension_->communicator_to_string, &args), c_api_);
    std::string result = std::string(args.str, args.str_size);
    NoCfiCall(args.str_holder_deleter, args.str_holder);
    return result;
  }

 private:
  PJRT_Collectives_Communicator* communicator_;
  const PJRT_Api* c_api_;
  const PJRT_Collectives_Extension* extension_;
};

class MegascaleCApiCollectives : public cpu::CpuCollectives {
 public:
  MegascaleCApiCollectives(PJRT_Collectives* collectives, const PJRT_Api* c_api,
                           const PJRT_Collectives_Extension* extension)
      : collectives_(collectives), c_api_(c_api), extension_(extension) {}

  ~MegascaleCApiCollectives() override {
    PJRT_Collectives_Destroy_Args args;
    args.struct_size = PJRT_Collectives_Destroy_Args_STRUCT_SIZE;
    args.collectives = collectives_;
    std::unique_ptr<PJRT_Error, pjrt::PJRT_ErrorDeleter> error(
        NoCfiCall(extension_->collectives_destroy, &args),
        pjrt::MakeErrorDeleter(c_api_));
    if (error) {
      LOG(ERROR) << "Failed to destroy MegascaleCApiCollectives: "
                 << pjrt::PjrtErrorToStatus(error.get(), c_api_);
    }
  }

  absl::StatusOr<std::vector<std::unique_ptr<Communicator>>>
  CreateCommunicators(const xla::CliqueKey& clique_key,
                      const std::optional<CliqueIds>& clique_ids,
                      absl::Span<const DeviceRank> ranks,
                      const Config& config) override {
    PJRT_Collectives_CreateCommunicators_Args args;
    args.struct_size = PJRT_Collectives_CreateCommunicators_Args_STRUCT_SIZE;
    args.collectives = collectives_;

    absl::InlinedVector<int64_t, 4> device_ids;
    device_ids.reserve(clique_key.devices().size());
    for (const auto& device_id : clique_key.devices()) {
      device_ids.push_back(device_id.value());
    }
    args.device_ids = device_ids.data();
    args.num_device_ids = device_ids.size();

    absl::InlinedVector<const char*, 4> c_clique_ids;
    absl::InlinedVector<size_t, 4> c_clique_id_sizes;
    if (clique_ids.has_value()) {
      c_clique_ids.reserve(clique_ids->size());
      for (const auto& clique_id : clique_ids->data()) {
        c_clique_ids.push_back(clique_id.data().data());
        c_clique_id_sizes.push_back(clique_id.size());
      }
      args.clique_ids = c_clique_ids.data();
      args.clique_id_sizes = c_clique_id_sizes.data();
      args.num_clique_ids = c_clique_ids.size();
    } else {
      args.clique_ids = nullptr;
      args.clique_id_sizes = nullptr;
      args.num_clique_ids = 0;
    }

    absl::InlinedVector<int64_t, 4> rank_ids;
    rank_ids.reserve(ranks.size());
    for (const auto& rank : ranks) {
      rank_ids.push_back(rank.rank.value());
    }
    args.rank_ids = rank_ids.data();
    args.num_device_ranks = rank_ids.size();

    RETURN_STATUS_IF_PJRT_ERROR(
        NoCfiCall(extension_->collectives_create_communicators, &args), c_api_);

    std::vector<std::unique_ptr<Communicator>> communicators;
    communicators.reserve(args.num_communicators);
    for (size_t i = 0; i < args.num_communicators; ++i) {
      communicators.push_back(std::make_unique<MegascaleCApiCommunicator>(
          args.communicators[i], c_api_, extension_));
    }
    // Delete the array of pointers, but not the pointers themselves.
    NoCfiCall(args.communicators_holder_deleter, args.communicators_holder);

    return communicators;
  }

 private:
  PJRT_Collectives* collectives_;
  const PJRT_Api* c_api_;
  const PJRT_Collectives_Extension* extension_;
};

absl::StatusOr<PJRT_Megascale_Extension*> GetMegascaleExtension(
    const PJRT_Api* c_api) {
  PJRT_Megascale_Extension* extension =
      pjrt::FindExtension<PJRT_Megascale_Extension>(
          c_api, PJRT_Extension_Type_Megascale);
  if (extension == nullptr) {
    return absl::InternalError("Megascale extension is not available.");
  }
  return extension;
}

absl::StatusOr<PJRT_Collectives_Extension*> GetCollectivesExtension(
    const PJRT_Api* c_api) {
  PJRT_Collectives_Extension* extension =
      pjrt::FindExtension<PJRT_Collectives_Extension>(
          c_api, PJRT_Extension_Type_Collectives);
  if (extension == nullptr) {
    return absl::InternalError("Collectives extension is not available.");
  }
  return extension;
}

absl::StatusOr<PJRT_MultiSlice_Extension*> GetMultiSliceExtension(
    const PJRT_Api* c_api) {
  PJRT_MultiSlice_Extension* extension =
      pjrt::FindExtension<PJRT_MultiSlice_Extension>(
          c_api, PJRT_Extension_Type_MultiSlice);
  if (extension == nullptr) {
    return absl::InternalError("MultiSlice extension is not available.");
  }
  return extension;
}

}  // namespace

absl::StatusOr<xla::MultiSliceConfigRef> CreateAoTMegascaleConfig(
    const xla::PjRtTopologyDescription& topology_description, int num_slices) {
  ABSL_ASSIGN_OR_RETURN(const PJRT_Api* c_api, pjrt::PjrtApi(kTpuPjrtName));
  ABSL_ASSIGN_OR_RETURN(PJRT_Megascale_Extension * extension,
                   GetMegascaleExtension(c_api));
  ABSL_ASSIGN_OR_RETURN(PJRT_MultiSlice_Extension * multi_slice_extension,
                   GetMultiSliceExtension(c_api));

  PJRT_Megascale_CreateAoTConfig_Args args;
  args.struct_size = PJRT_Megascale_CreateAoTConfig_Args_STRUCT_SIZE;
  args.topology =
      absl::down_cast<const PjRtCApiTopologyDescription&>(topology_description)
          .c_topology();
  args.num_slices = num_slices;
  args.multi_slice_config = nullptr;

  RETURN_STATUS_IF_PJRT_ERROR(NoCfiCall(extension->create_aot_config, &args),
                              c_api);

  return tsl::MakeRef<pjrt::PjRtCApiMultiSliceConfig>(
      args.multi_slice_config, c_api, multi_slice_extension);
}

absl::StatusOr<std::shared_ptr<CApiMegascaleErrorAggregator>>
CreateMegascaleErrorAggregator(absl::string_view app_type) {
  ABSL_ASSIGN_OR_RETURN(const PJRT_Api* c_api, pjrt::PjrtApi(kTpuPjrtName));
  ABSL_ASSIGN_OR_RETURN(PJRT_Megascale_Extension * extension,
                   GetMegascaleExtension(c_api));

  PJRT_Megascale_ErrorAggregator_Create_Args args{};
  args.struct_size = PJRT_Megascale_ErrorAggregator_Create_Args_STRUCT_SIZE;
  args.app_type = app_type.data();
  args.app_type_size = app_type.size();
  RETURN_STATUS_IF_PJRT_ERROR(
      NoCfiCall(extension->error_aggregator_create, &args), c_api);
  return std::make_shared<CApiMegascaleErrorAggregator>(args.aggregator,
                                                        extension, c_api);
}

absl::StatusOr<xla::MultiSliceConfigRef> CreateMultiSliceMegascaleConfig(
    const xla::PjRtTopologyDescription& topology_description, int num_slices,
    int32_t local_slice_id, int32_t local_host_id,
    const xla::megascale::runtime::EndpointAddresses& endpoint_addresses,
    const xla::megascale::runtime::DCNTopology& dcn_topology,
    std::shared_ptr<CApiPjRtClientContext> megascale_client_ctx) {
  const PJRT_Api* c_api = megascale_client_ctx->c_api();
  const PJRT_Megascale_Extension* extension = megascale_client_ctx->extension();
  ABSL_ASSIGN_OR_RETURN(PJRT_MultiSlice_Extension * multi_slice_extension,
                   GetMultiSliceExtension(c_api));

  std::string endpoint_addresses_str = endpoint_addresses.SerializeAsString();
  std::string dcn_topology_str = dcn_topology.SerializeAsString();

  PJRT_Megascale_CreateMultiSliceConfig_Args args;
  args.struct_size = PJRT_Megascale_CreateMultiSliceConfig_Args_STRUCT_SIZE;
  args.topology =
      absl::down_cast<const PjRtCApiTopologyDescription&>(topology_description)
          .c_topology();
  args.num_slices = num_slices;
  args.local_slice_id = local_slice_id;
  args.local_host_id = local_host_id;
  args.endpoint_addresses = endpoint_addresses_str.data();
  args.endpoint_addresses_size = endpoint_addresses_str.size();
  args.dcn_topology = dcn_topology_str.data();
  args.dcn_topology_size = dcn_topology_str.size();
  args.client_context = megascale_client_ctx->get();
  args.multi_slice_config = nullptr;

  RETURN_STATUS_IF_PJRT_ERROR(
      NoCfiCall(extension->create_multi_slice_config, &args), c_api);

  CHECK(args.multi_slice_config != nullptr);
  return tsl::MakeRef<pjrt::PjRtCApiMultiSliceConfig>(
      args.multi_slice_config, c_api, multi_slice_extension);
}

absl::StatusOr<std::shared_ptr<CApiPjRtClientContext>>
MegaScaleClientContextFromClient(xla::PjRtClient* client) {
  xla::PjRtCApiClient* c_api_client = absl::down_cast<PjRtCApiClient*>(client);
  const PJRT_Api* c_api = c_api_client->pjrt_c_api();
  const PJRT_Megascale_Extension* extension =
      c_api_client->FindExtension<PJRT_Megascale_Extension>(
          PJRT_Extension_Type_Megascale);
  PJRT_Megascale_CreateClientContextFromPjRtClient_Args args;
  args.struct_size =
      PJRT_Megascale_CreateClientContextFromPjRtClient_Args_STRUCT_SIZE;

  args.client = c_api_client->pjrt_c_client();
  args.client_context = nullptr;

  RETURN_STATUS_IF_PJRT_ERROR(
      NoCfiCall(extension->create_client_context_from_pjrt_client, &args),
      c_api);

  CHECK(args.client_context != nullptr);
  return std::make_shared<CApiPjRtClientContext>(args.client_context, c_api,
                                                 extension);
}

absl::StatusOr<std::shared_ptr<CApiPjRtClientContext>>
CreateDefaultMegaScaleClientContext() {
  ABSL_ASSIGN_OR_RETURN(const PJRT_Api* c_api, pjrt::PjrtApi(kTpuPjrtName));
  ABSL_ASSIGN_OR_RETURN(PJRT_Megascale_Extension * extension,
                   GetMegascaleExtension(c_api));

  PJRT_Megascale_CreateDefaultClientContext_Args args;
  args.struct_size = PJRT_Megascale_CreateDefaultClientContext_Args_STRUCT_SIZE;
  args.client_context = nullptr;

  RETURN_STATUS_IF_PJRT_ERROR(
      NoCfiCall(extension->create_default_client_context, &args), c_api);

  return std::make_shared<CApiPjRtClientContext>(args.client_context, c_api,
                                                 extension);
}

absl::StatusOr<std::unique_ptr<xla::cpu::CpuCollectives>>
CreateMegascaleCollectives(
    const CApiPjRtClientContext& megascale_client_ctx,
    ProcessesInfo&& processes_info,
    std::optional<xla::megascale::runtime::DCNTopology>&& dcn_topology) {
  const PJRT_Api* c_api = megascale_client_ctx.c_api();
  const PJRT_Megascale_Extension* extension = megascale_client_ctx.extension();
  ABSL_ASSIGN_OR_RETURN(PJRT_Collectives_Extension * collectives_extension,
                   GetCollectivesExtension(c_api));

  std::vector<const char*> addresses_ptrs;
  std::vector<size_t> address_sizes;
  for (const auto& addr : processes_info.addresses) {
    addresses_ptrs.push_back(addr.c_str());
    address_sizes.push_back(addr.size());
  }

  PJRT_Megascale_ProcessesInfo c_processes_info;
  c_processes_info.addresses = addresses_ptrs.data();
  c_processes_info.address_sizes = address_sizes.data();
  c_processes_info.num_addresses = addresses_ptrs.size();

  if (processes_info.slice_indexes) {
    c_processes_info.slice_indexes = processes_info.slice_indexes->data();
    c_processes_info.num_slice_indexes = processes_info.slice_indexes->size();
  } else {
    c_processes_info.slice_indexes = nullptr;
    c_processes_info.num_slice_indexes = 0;
  }

  if (processes_info.per_slice_indexes) {
    c_processes_info.per_slice_indexes =
        processes_info.per_slice_indexes->data();
    c_processes_info.num_per_slice_indexes =
        processes_info.per_slice_indexes->size();
  } else {
    c_processes_info.per_slice_indexes = nullptr;
    c_processes_info.num_per_slice_indexes = 0;
  }
  c_processes_info.num_devices_per_process =
      processes_info.num_devices_per_process;

  PJRT_Megascale_CreateMegascaleCollectives_Args args;
  args.struct_size = PJRT_Megascale_CreateMegascaleCollectives_Args_STRUCT_SIZE;
  args.client_context = megascale_client_ctx.get();
  args.processes_info = &c_processes_info;

  std::string dcn_topology_str;
  if (dcn_topology) {
    dcn_topology_str = dcn_topology->SerializeAsString();
    args.dcn_topology = dcn_topology_str.data();
    args.dcn_topology_size = dcn_topology_str.size();
  } else {
    args.dcn_topology = nullptr;
    args.dcn_topology_size = 0;
  }

  RETURN_STATUS_IF_PJRT_ERROR(
      NoCfiCall(extension->create_megascale_collectives, &args), c_api);

  return std::make_unique<MegascaleCApiCollectives>(args.collectives, c_api,
                                                    collectives_extension);
}

typedef absl::AnyInvocable<void(
    const runtime::external::MegaScaleRuntimeError& error)>
    MegaScaleErrorHandler;

static absl::Mutex megascale_error_handlers_mutex(absl::kConstInit);
static absl::NoDestructor<
    absl::flat_hash_map<std::string, std::unique_ptr<MegaScaleErrorHandler>>>
    megascale_error_handlers ABSL_GUARDED_BY(megascale_error_handlers_mutex);

absl::Status RegisterMegascaleErrorHandler(absl::string_view handler_name,
                                           MegaScaleErrorHandler handler) {
  ABSL_ASSIGN_OR_RETURN(const PJRT_Api* c_api, pjrt::PjrtApi(kTpuPjrtName));
  ABSL_ASSIGN_OR_RETURN(PJRT_Megascale_Extension * extension,
                   GetMegascaleExtension(c_api));

  auto heap_handler =
      std::make_unique<MegaScaleErrorHandler>(std::move(handler));

  PJRT_Megascale_RegisterErrorHandler_Args args{};
  args.struct_size = PJRT_Megascale_RegisterErrorHandler_Args_STRUCT_SIZE;
  args.handler_name = handler_name.data();
  args.handler_name_size = handler_name.size();
  args.handler = +[](const char* serialized_error, size_t serialized_error_size,
                     void* user_data) {
    runtime::external::MegaScaleRuntimeError error;
    error.ParseFromString(
        absl::string_view(serialized_error, serialized_error_size));
    MegaScaleErrorHandler* handler =
        reinterpret_cast<MegaScaleErrorHandler*>(user_data);
    (*handler)(error);
  };
  args.user_data = heap_handler.get();
  RETURN_STATUS_IF_PJRT_ERROR(
      NoCfiCall(extension->register_megascale_error_handler, &args), c_api);
  {
    absl::MutexLock lock(megascale_error_handlers_mutex);
    megascale_error_handlers->insert_or_assign(std::string(handler_name),
                                               std::move(heap_handler));
  }
  return absl::OkStatus();
}

absl::Status UnregisterMegascaleErrorHandler(absl::string_view handler_name) {
  ABSL_ASSIGN_OR_RETURN(const PJRT_Api* c_api, pjrt::PjrtApi(kTpuPjrtName));
  ABSL_ASSIGN_OR_RETURN(PJRT_Megascale_Extension * extension,
                   GetMegascaleExtension(c_api));

  PJRT_Megascale_UnregisterErrorHandler_Args args{};
  args.struct_size = PJRT_Megascale_UnregisterErrorHandler_Args_STRUCT_SIZE;
  args.handler_name = handler_name.data();
  args.handler_name_size = handler_name.size();
  RETURN_STATUS_IF_PJRT_ERROR(
      NoCfiCall(extension->unregister_megascale_error_handler, &args), c_api);

  {
    absl::MutexLock lock(megascale_error_handlers_mutex);
    megascale_error_handlers->erase(handler_name);
  }
  return absl::OkStatus();
}

absl::StatusOr<std::vector<runtime::HostNetworkAddress>>
GetInterfaceAddressesHelper(absl::string_view megascale_port_name,
                            int32_t megascale_port,
                            const std::vector<std::string>& interface_prefixes,
                            bool use_all_interfaces,
                            bool limit_to_process_numa_local_interfaces) {
  ABSL_ASSIGN_OR_RETURN(const PJRT_Api* c_api, pjrt::PjrtApi(kTpuPjrtName));
  ABSL_ASSIGN_OR_RETURN(PJRT_Megascale_Extension * extension,
                   GetMegascaleExtension(c_api));

  std::vector<const char*> prefixes_ptrs;
  std::vector<size_t> prefixes_sizes;
  prefixes_ptrs.reserve(interface_prefixes.size());
  prefixes_sizes.reserve(interface_prefixes.size());
  for (const auto& prefix : interface_prefixes) {
    prefixes_ptrs.push_back(prefix.data());
    prefixes_sizes.push_back(prefix.size());
  }

  PJRT_Megascale_GetInterfaceAddressesHelper_Args args{};
  args.struct_size =
      PJRT_Megascale_GetInterfaceAddressesHelper_Args_STRUCT_SIZE;
  args.megascale_port_name = megascale_port_name.data();
  args.megascale_port_name_size = megascale_port_name.size();
  args.megascale_port = megascale_port;
  args.interface_prefixes = prefixes_ptrs.data();
  args.interface_prefixes_sizes = prefixes_sizes.data();
  args.num_interface_prefixes = interface_prefixes.size();
  args.use_all_interfaces = use_all_interfaces;
  args.limit_to_process_numa_local_interfaces =
      limit_to_process_numa_local_interfaces;

  RETURN_STATUS_IF_PJRT_ERROR(
      NoCfiCall(extension->get_interface_addresses_helper, &args), c_api);

  absl::Cleanup cleanup = [&args]() {
    if (args.addresses_deleter != nullptr) {
      NoCfiCall(args.addresses_deleter, args.addresses);
    }
  };

  CHECK_NOTNULL(args.serialized_addresses);
  CHECK_NOTNULL(args.serialized_addresses_sizes);
  std::vector<runtime::HostNetworkAddress> addresses;
  addresses.reserve(args.num_addresses);
  for (size_t i = 0; i < args.num_addresses; ++i) {
    runtime::HostNetworkAddress address;
    CHECK_NOTNULL(args.serialized_addresses[i]);
    if (!address.ParseFromString(
            absl::string_view(args.serialized_addresses[i],
                              args.serialized_addresses_sizes[i]))) {
      return absl::InternalError(
          "Failed to parse HostNetworkAddress proto from serialized address.");
    }
    addresses.push_back(std::move(address));
  }

  return addresses;
}

absl::StatusOr<std::tuple<runtime::external::MegaScaleRuntimeError, bool>>
GetOrCreateRuntimeError(
    runtime::external::MegaScaleRuntimeError::ErrorType error_type,
    absl::Time start_time, const absl::Status& status, int32_t launch_id,
    std::optional<
        runtime::external::MegaScaleRuntimeError::UnrecoverableErrorType>
        unrecoverable_error_type) {
  ABSL_ASSIGN_OR_RETURN(const PJRT_Api* c_api, pjrt::PjrtApi(kTpuPjrtName));
  ABSL_ASSIGN_OR_RETURN(PJRT_Megascale_Extension * extension,
                   GetMegascaleExtension(c_api));

  PJRT_Megascale_GetOrCreateRuntimeError_Args args{};
  args.struct_size = PJRT_Megascale_GetOrCreateRuntimeError_Args_STRUCT_SIZE;
  args.error_type = static_cast<int32_t>(error_type);
  args.start_time_nanos = absl::ToUnixNanos(start_time);
  args.status_code = pjrt::StatusCodeToPjrtErrorCode(status.code());
  args.status_message = status.message().data();
  args.status_message_size = status.message().size();
  args.launch_id = launch_id;
  args.has_unrecoverable_error_type = unrecoverable_error_type.has_value();
  if (unrecoverable_error_type.has_value()) {
    args.unrecoverable_error_type =
        static_cast<int32_t>(*unrecoverable_error_type);
  }

  RETURN_STATUS_IF_PJRT_ERROR(
      NoCfiCall(extension->get_or_create_runtime_error, &args), c_api);

  absl::Cleanup cleanup = [&args]() {
    if (args.error_deleter != nullptr) {
      NoCfiCall(args.error_deleter, args.error);
    }
  };

  CHECK_NOTNULL(args.serialized_error);
  runtime::external::MegaScaleRuntimeError error;
  if (!error.ParseFromString(absl::string_view(args.serialized_error,
                                               args.serialized_error_size))) {
    return absl::InternalError(
        "Failed to parse MegaScaleRuntimeError proto from serialized "
        "error.");
  }

  return std::make_tuple(std::move(error), args.is_new_error);
}

absl::StatusOr<xla::MultiSliceConfigRef> DiscoverSlices(
    std::shared_ptr<CApiPjRtClientContext> megascale_client_ctx) {
  if (megascale_client_ctx == nullptr) {
    return absl::InvalidArgumentError("Megascale client context is null.");
  }
  const PJRT_Api* c_api = megascale_client_ctx->c_api();
  const PJRT_Megascale_Extension* extension = megascale_client_ctx->extension();
  ABSL_ASSIGN_OR_RETURN(PJRT_MultiSlice_Extension * multi_slice_extension,
                   GetMultiSliceExtension(c_api));

  if (extension->base.struct_size <
          PJRT_STRUCT_SIZE(PJRT_Megascale_Extension, discover_slices) ||
      extension->discover_slices == nullptr) {
    return absl::UnimplementedError(
        "PJRT Megascale extension does not implement discover_slices.");
  }

  PJRT_Megascale_DiscoverSlices_Args args{};
  args.struct_size = PJRT_Megascale_DiscoverSlices_Args_STRUCT_SIZE;
  args.client_context = megascale_client_ctx->get();
  args.multi_slice_config = nullptr;

  RETURN_STATUS_IF_PJRT_ERROR(NoCfiCall(extension->discover_slices, &args),
                              c_api);

  if (args.multi_slice_config == nullptr) {
    return absl::InternalError(
        "discover_slices returned null multi_slice_config.");
  }
  return tsl::MakeRef<pjrt::PjRtCApiMultiSliceConfig>(
      args.multi_slice_config, c_api, multi_slice_extension);
}

absl::StatusOr<xla::MultiSliceConfigRef> DiscoverSlicesFromClient(
    xla::PjRtClient* client) {
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CApiPjRtClientContext> client_ctx,
                   MegaScaleClientContextFromClient(client));
  return DiscoverSlices(client_ctx);
}

absl::StatusOr<int64_t> GetIncarnationId(
    const pjrt::PjRtCApiMultiSliceConfig& config) {
  ABSL_ASSIGN_OR_RETURN(const PJRT_Api* c_api, pjrt::PjrtApi(kTpuPjrtName));
  ABSL_ASSIGN_OR_RETURN(PJRT_Megascale_Extension * extension,
                   GetMegascaleExtension(c_api));
  if (extension->base.struct_size <
          PJRT_STRUCT_SIZE(PJRT_Megascale_Extension,
                           multi_slice_config_get_incarnation_id) ||
      extension->multi_slice_config_get_incarnation_id == nullptr) {
    return absl::UnimplementedError(
        "PJRT Megascale extension does not implement "
        "multi_slice_config_get_incarnation_id.");
  }
  PJRT_Megascale_MultiSliceConfig_GetIncarnationId_Args args{};
  args.struct_size =
      PJRT_Megascale_MultiSliceConfig_GetIncarnationId_Args_STRUCT_SIZE;
  args.config = config.get();
  RETURN_STATUS_IF_PJRT_ERROR(
      NoCfiCall(extension->multi_slice_config_get_incarnation_id, &args),
      c_api);
  return args.incarnation_id;
}

absl::StatusOr<int64_t> GetIncarnationId(const xla::MultiSliceConfig& config) {
  const auto* capi_config =
      dynamic_cast<const pjrt::PjRtCApiMultiSliceConfig*>(&config);
  if (capi_config != nullptr) {
    return GetIncarnationId(*capi_config);
  }
  return absl::InvalidArgumentError(
      "MultiSliceConfig is not a PjRtCApiMultiSliceConfig.");
}

absl::StatusOr<int32_t> GetLocalHostId(
    const pjrt::PjRtCApiMultiSliceConfig& config) {
  ABSL_ASSIGN_OR_RETURN(const PJRT_Api* c_api, pjrt::PjrtApi(kTpuPjrtName));
  ABSL_ASSIGN_OR_RETURN(PJRT_Megascale_Extension * extension,
                   GetMegascaleExtension(c_api));
  if (extension->base.struct_size <
          PJRT_STRUCT_SIZE(PJRT_Megascale_Extension,
                           multi_slice_config_get_local_host_id) ||
      extension->multi_slice_config_get_local_host_id == nullptr) {
    return absl::UnimplementedError(
        "PJRT Megascale extension does not implement "
        "multi_slice_config_get_local_host_id.");
  }
  PJRT_Megascale_MultiSliceConfig_GetLocalHostId_Args args{};
  args.struct_size =
      PJRT_Megascale_MultiSliceConfig_GetLocalHostId_Args_STRUCT_SIZE;
  args.config = config.get();
  RETURN_STATUS_IF_PJRT_ERROR(
      NoCfiCall(extension->multi_slice_config_get_local_host_id, &args), c_api);
  return args.host_id;
}

absl::StatusOr<int32_t> GetLocalHostId(const xla::MultiSliceConfig& config) {
  const auto* capi_config =
      dynamic_cast<const pjrt::PjRtCApiMultiSliceConfig*>(&config);
  if (capi_config != nullptr) {
    return GetLocalHostId(*capi_config);
  }
  return absl::InvalidArgumentError(
      "MultiSliceConfig is not a PjRtCApiMultiSliceConfig.");
}

absl::StatusOr<int32_t> GetNumHosts(
    const pjrt::PjRtCApiMultiSliceConfig& config) {
  ABSL_ASSIGN_OR_RETURN(const PJRT_Api* c_api, pjrt::PjrtApi(kTpuPjrtName));
  ABSL_ASSIGN_OR_RETURN(PJRT_Megascale_Extension * extension,
                   GetMegascaleExtension(c_api));
  if (extension->base.struct_size <
          PJRT_STRUCT_SIZE(PJRT_Megascale_Extension,
                           multi_slice_config_get_num_hosts) ||
      extension->multi_slice_config_get_num_hosts == nullptr) {
    return absl::UnimplementedError(
        "PJRT Megascale extension does not implement "
        "multi_slice_config_get_num_hosts.");
  }
  PJRT_Megascale_MultiSliceConfig_GetNumHosts_Args args{};
  args.struct_size =
      PJRT_Megascale_MultiSliceConfig_GetNumHosts_Args_STRUCT_SIZE;
  args.config = config.get();
  RETURN_STATUS_IF_PJRT_ERROR(
      NoCfiCall(extension->multi_slice_config_get_num_hosts, &args), c_api);
  return args.num_hosts;
}

absl::StatusOr<int32_t> GetNumHosts(const xla::MultiSliceConfig& config) {
  const auto* capi_config =
      dynamic_cast<const pjrt::PjRtCApiMultiSliceConfig*>(&config);
  if (capi_config != nullptr) {
    return GetNumHosts(*capi_config);
  }
  return absl::InvalidArgumentError(
      "MultiSliceConfig is not a PjRtCApiMultiSliceConfig.");
}

absl::Status GlobalBarrier(const pjrt::PjRtCApiMultiSliceConfig& config,
                           absl::string_view barrier_id,
                           absl::Duration timeout) {
  ABSL_ASSIGN_OR_RETURN(const PJRT_Api* c_api, pjrt::PjrtApi(kTpuPjrtName));
  ABSL_ASSIGN_OR_RETURN(PJRT_Megascale_Extension * extension,
                   GetMegascaleExtension(c_api));
  if (extension->base.struct_size <
          PJRT_STRUCT_SIZE(PJRT_Megascale_Extension, global_barrier) ||
      extension->global_barrier == nullptr) {
    return absl::UnimplementedError(
        "PJRT Megascale extension does not implement global_barrier.");
  }
  PJRT_Megascale_GlobalBarrier_Args args{};
  args.struct_size = PJRT_Megascale_GlobalBarrier_Args_STRUCT_SIZE;
  args.config = config.get();
  args.barrier_id = barrier_id.data();
  args.barrier_id_size = barrier_id.size();
  args.timeout_in_ms = absl::ToInt64Milliseconds(timeout);
  RETURN_STATUS_IF_PJRT_ERROR(NoCfiCall(extension->global_barrier, &args),
                              c_api);
  return absl::OkStatus();
}

absl::Status GlobalBarrier(const xla::MultiSliceConfig& config,
                           absl::string_view barrier_id,
                           absl::Duration timeout) {
  const auto* capi_config =
      dynamic_cast<const pjrt::PjRtCApiMultiSliceConfig*>(&config);
  if (capi_config != nullptr) {
    return GlobalBarrier(*capi_config, barrier_id, timeout);
  }
  return absl::InvalidArgumentError(
      "MultiSliceConfig is not a PjRtCApiMultiSliceConfig.");
}

}  // namespace c_api_client
}  // namespace megascale
}  // namespace xla
