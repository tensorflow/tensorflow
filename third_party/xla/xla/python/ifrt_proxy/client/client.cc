// Copyright 2023 The OpenXLA Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "xla/python/ifrt_proxy/client/client.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/casts.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "xla/pjrt/host_memory_spaces.h"
#include "xla/pjrt/pjrt_device_description.h"
#include "xla/pjrt/pjrt_layout.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_topology_description.h"
#include "xla/python/ifrt/array.h"
#include "xla/python/ifrt/array_spec.h"
#include "xla/python/ifrt/attribute_map.h"
#include "xla/python/ifrt/basic_device_list.h"
#include "xla/python/ifrt/client.h"
#include "xla/python/ifrt/client_impl_util.h"
#include "xla/python/ifrt/device.h"
#include "xla/python/ifrt/device_list.h"
#include "xla/python/ifrt/dtype.h"
#include "xla/python/ifrt/executable.h"
#include "xla/python/ifrt/layout.h"
#include "xla/python/ifrt/memory.h"
#include "xla/python/ifrt/remap_plan.h"
#include "xla/python/ifrt/rtti.h"
#include "xla/python/ifrt/shape.h"
#include "xla/python/ifrt/sharding.h"
#include "xla/python/ifrt/value.h"
#include "xla/python/ifrt_proxy/client/array.h"
#include "xla/python/ifrt_proxy/client/device.h"
#include "xla/python/ifrt_proxy/client/executable.h"
#include "xla/python/ifrt_proxy/client/memory.h"
#include "xla/python/ifrt_proxy/client/rpc_helper.h"
#include "xla/python/ifrt_proxy/common/ifrt_service.pb.h"
#include "xla/python/ifrt_proxy/common/types.h"
#include "xla/python/ifrt_proxy/common/versions.h"
#include "xla/python/pjrt_ifrt/pjrt_attribute_map_util.h"
#include "xla/python/pjrt_ifrt/pjrt_layout.h"
#include "xla/tsl/concurrency/future.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/status_to_from_proto.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/casts.h"
#include "tsl/profiler/lib/traceme.h"

namespace xla {
namespace ifrt {
namespace proxy {

namespace {

std::string device_summary(Device* device) {
  int64_t slice_index = 0;
  auto slice_index_attr = device->Attributes().Get<int64_t>("slice_index");
  if (slice_index_attr.ok()) {
    slice_index = *slice_index_attr;
  }
  return absl::StrCat(device->Kind(), "s", slice_index);
}

}  // namespace

char Client::ID = 0;

absl::StatusOr<std::unique_ptr<Client>> Client::Create(
    std::shared_ptr<RpcHelper> rpc_helper, InitResponse init_response) {
  tsl::profiler::TraceMe traceme("IfrtProxyEntrypointClientCreate");
  absl::flat_hash_set<int> addressable_device_ids(
      init_response.addressable_device_ids().begin(),
      init_response.addressable_device_ids().end());
  absl::flat_hash_set<int> primary_device_ids(
      init_response.primary_device_ids().begin(),
      init_response.primary_device_ids().end());

  absl::flat_hash_map<int, std::unique_ptr<Memory>> memories;
  for (const auto& m : init_response.memories()) {
    auto memory =
        std::make_unique<Memory>(m.id(), m.memory_space_kind(), m.kind_id(),
                                 m.debug_string(), m.to_string());
    memories.insert({m.id(), std::move(memory)});
  }

  absl::flat_hash_map<int, std::unique_ptr<Device>> devices;
  std::vector<xla::ifrt::Device*> primary_device_ptrs;
  std::vector<xla::ifrt::Device*> addressable_device_ptrs;
  std::vector<xla::ifrt::Device*> all_device_ptrs;

  for (const auto& d : init_response.all_devices()) {
    absl::flat_hash_map<std::string, xla::PjRtDeviceAttribute>
        pjrt_device_attributes;
    ABSL_ASSIGN_OR_RETURN(auto attributes, AttributeMap::FromProto(d.attributes()));
    pjrt_device_attributes = ToPjRtAttributeMap(std::move(attributes));

    DeviceDescription desc(d.id(), init_response.process_index(),
                           d.device_kind(), d.debug_string(), d.to_string(),
                           std::move(pjrt_device_attributes));
    bool is_addressable = addressable_device_ids.contains(d.id());
    bool is_primary = primary_device_ids.contains(d.id());

    auto device = std::make_unique<Device>(
        std::move(desc), d.platform_name(), d.local_device_id(),
        d.local_hardware_id(), is_addressable);
    all_device_ptrs.push_back(device.get());
    if (is_primary) {
      primary_device_ptrs.push_back(device.get());
      if (is_addressable) {
        addressable_device_ptrs.push_back(device.get());
      }
    }

    if (d.has_default_memory_id()) {
      const auto it = memories.find(d.default_memory_id());
      if (it == memories.end()) {
        return absl::NotFoundError(
            absl::StrCat("Memory ", d.default_memory_id(), " not found"));
      }
      device->default_memory_ = it->second.get();
    }
    for (const int memory_id : d.memory_ids()) {
      const auto it = memories.find(memory_id);
      if (it == memories.end()) {
        return absl::NotFoundError(
            absl::StrCat("Memory ", memory_id, " not found"));
      }
      device->memories_.push_back(it->second.get());
    }

    devices.insert({d.id(), std::move(device)});
  }

  for (const auto& m : init_response.memories()) {
    Memory* memory = memories.at(m.id()).get();
    for (const int device_id : m.device_ids()) {
      const auto device = devices.find(device_id);
      if (device == devices.end()) {
        return absl::NotFoundError(
            absl::StrCat("Device ", device_id, " not found"));
      }
      memory->devices_.push_back(device->second.get());
    }
  }

  // Prefix the runtime_type string received from the server with "proxy/" so
  // that the users (of this proxy client, such as JAX) do not erroneously
  // conclude that they are talking with the backend runtime directly.
  std::string runtime_type =
      absl::StrCat("proxy/", init_response.runtime_type());

  AttributeMap client_attributes({});
  if (init_response.has_client_attributes()) {
    ABSL_ASSIGN_OR_RETURN(client_attributes, AttributeMap::FromProto(
                                            init_response.client_attributes()));
  }

  auto client = absl::WrapUnique(new Client(
      std::move(rpc_helper), init_response.session_id(),
      init_response.platform_name(), init_response.platform_version(),
      init_response.platform_id(), init_response.process_index(), runtime_type,
      std::move(devices), std::move(primary_device_ptrs),
      std::move(addressable_device_ptrs), all_device_ptrs, std::move(memories),
      std::move(client_attributes)));
  for (ifrt::Device* device : all_device_ptrs) {
    absl::down_cast<Device*>(device)->client_ = client.get();
  }
  return client;
}

Client::Client(std::shared_ptr<RpcHelper> rpc_helper, uint64_t session_id,
               std::string platform_name, std::string platform_version,
               uint64_t platform_id, uint64_t process_index,
               std::string runtime_type,
               absl::flat_hash_map<int, std::unique_ptr<Device>> devices,
               std::vector<xla::ifrt::Device*> primary_device_ptrs,
               std::vector<xla::ifrt::Device*> addressable_device_ptrs,
               std::vector<xla::ifrt::Device*> all_device_ptrs,
               absl::flat_hash_map<int, std::unique_ptr<Memory>> memories,
               AttributeMap attributes)
    : rpc_helper_(rpc_helper),
      platform_name_(std::move(platform_name)),
      platform_version_(std::move(platform_version)),
      platform_id_(platform_id),
      process_index_(process_index),
      runtime_type_(std::move(runtime_type)),
      attributes_(std::move(attributes)),
      devices_(std::move(devices)),
      primary_device_ptrs_(primary_device_ptrs),
      addressable_device_ptrs_(std::move(addressable_device_ptrs)),
      all_device_ptrs_(all_device_ptrs),
      memories_(std::move(memories)),
      default_compiler_(this, rpc_helper) {
  if (absl::StatusOr<bool> attr =
          attributes_.Get<bool>("supports_reshard_arrays");
      attr.ok()) {
    reshard_arrays_support_.store(*attr ? ReshardArraysSupport::kSupported
                                        : ReshardArraysSupport::kUnsupported,
                                  std::memory_order_relaxed);
  }
}

Client::~Client() {
  LOG(INFO) << "Client::~Client() starting.";
  rpc_helper_->Disconnect();
  LOG(INFO) << "Client::~Client(): rpc_helper_->Disconnect() is done.";
}

absl::StatusOr<xla::ifrt::Device*> Client::LookupDevice(
    DeviceId device_id) const {
  auto it = devices_.find(device_id.value());
  if (it == devices_.end()) {
    return absl::NotFoundError(
        absl::StrCat("Device ", device_id.value(), " not found."));
  }
  return it->second.get();
}

absl::StatusOr<xla::ifrt::ArrayRef> Client::MakeArrayFromHostBuffer(
    const void* data, DType dtype, Shape shape,
    std::optional<absl::Span<const int64_t>> byte_strides, ShardingRef sharding,
    LayoutRef layout, xla::ifrt::Client::HostBufferSemantics semantics,
    std::shared_ptr<const void> host_buffer_hold) {
  return Array::MakeArrayFromHostBuffer(
      this, rpc_helper_, data, dtype, std::move(shape), std::move(byte_strides),
      std::move(sharding), std::move(layout), semantics,
      std::move(host_buffer_hold));
}

absl::StatusOr<std::vector<xla::ifrt::ArrayRef>>
Client::MakeArraysFromHostBufferShards(
    absl::Span<MakeArraysFromHostBufferShardsSpec> specs,
    xla::ifrt::Client::HostBufferSemantics semantics) {
  return Array::MakeArraysFromHostBufferShards(this, rpc_helper_, specs,
                                               semantics);
}

absl::StatusOr<std::vector<xla::ifrt::ArrayRef>> Client::MakeErrorArrays(
    const absl::Status& error,
    absl::Span<const xla::ifrt::ArraySpec> array_specs) {
  return Array::MakeErrorArrays(this, rpc_helper_, error, array_specs);
}

absl::StatusOr<std::vector<tsl::Future<>>> Client::CopyArraysToHostBufferShards(
    absl::Span<CopyArraysToHostBufferShardsSpec> specs,
    ArrayCopySemantics semantics) {
  return xla::ifrt::ClientCopyArraysToHostBufferShards(this, specs, semantics);
}

absl::StatusOr<xla::ifrt::ArrayRef> Client::AssembleArrayFromSingleDeviceArrays(
    DType dtype, Shape shape, ShardingRef sharding,
    absl::Span<xla::ifrt::ArrayRef> arrays,
    ArrayCopySemantics array_copy_semantics,
    SingleDeviceShardSemantics single_device_shard_semantics) {
  return Array::AssembleArrayFromSingleDeviceArrays(
      this, rpc_helper_, dtype, std::move(shape), sharding, arrays,
      array_copy_semantics, single_device_shard_semantics);
}

absl::StatusOr<std::vector<xla::ifrt::ArrayRef>> Client::CopyArrays(
    absl::Span<xla::ifrt::ArrayRef> arrays,
    std::optional<xla::ifrt::DeviceListRef> devices,
    std::optional<MemoryKind> memory_kind, ArrayCopySemantics semantics) {
  tsl::profiler::TraceMe traceme_ifrt_entrypoint([n_arrays = arrays.size()]() {
    return tsl::profiler::TraceMeEncode("IfrtProxyEntrypointCopyArrays",
                                        {{"n_arrays", n_arrays}});
  });
  if (arrays.empty()) {
    return std::vector<xla::ifrt::ArrayRef>();
  }

  for (const auto& array : arrays) {
    if (!isa<xla::ifrt::proxy::Array>(array.get())) {
      return absl::InvalidArgumentError(
          "CopyArrays only supports source arrays "
          "that are instances of xla::ifrt::proxy::Array");
    }
  }

  if (devices.has_value() && !(*devices)->empty()) {
    if (!isa<xla::ifrt::proxy::Device>((*devices)->devices().front())) {
      return absl::InvalidArgumentError(
          "CopyArrays only supports devices that are instances of "
          "xla::ifrt::proxy::Device");
    }
  }

  for (int i = 1; i < arrays.size(); ++i) {
    const auto& sharding = arrays[i]->sharding();
    if ((devices.has_value() &&
         *sharding.devices() != *arrays[0]->sharding().devices()) ||
        sharding.memory_kind() != arrays[0]->sharding().memory_kind()) {
      return absl::InvalidArgumentError(
          "CopyArrays only supports arrays with the same device list and "
          "memory kind when `devices` is specified");
    }
  }

  auto req = std::make_unique<CopyArraysRequest>();
  ABSL_ASSIGN_OR_RETURN(*req->mutable_array_handles(),
                   Array::GetHandles(arrays, semantics));
  if (devices.has_value()) {
    for (auto* const device : (*devices)->devices()) {
      req->add_device_ids(device->Id().value());
    }
  }
  if (memory_kind.has_value() &&
      *memory_kind != arrays[0]->sharding().memory_kind()) {
    // OSS requires explicit string conversion
    // NOLINTNEXTLINE(*-redundant-string-conversions)
    req->set_memory_kind(std::string(memory_kind->value()));
  }
  req->set_copy_semantics(ToArrayCopySemanticsProto(semantics));

  std::vector<xla::ifrt::ArrayRef> new_arrays;
  new_arrays.reserve(arrays.size());
  for (int i = 0; i < arrays.size(); ++i) {
    ABSL_ASSIGN_OR_RETURN(
        auto new_sharding,
        arrays[i]->sharding().WithDeviceAssignment(devices, memory_kind));
    auto* proxy_array = cast<xla::ifrt::proxy::Array>(arrays[i].get());
    CHECK(proxy_array != nullptr);
    std::shared_ptr<const xla::PjRtLayout> layout;
    bool propagate_layout = true;
    if (memory_kind.has_value() &&
        memory_kind->value() == xla::UnpinnedHostMemorySpace::kKind) {
      // "unpinned_host" memory only supports the default layout.
      propagate_layout = false;
    } else if (devices.has_value()) {
      absl::string_view src_platform =
          arrays[i]->sharding().devices()->devices().front()->PlatformName();
      absl::string_view dst_platform =
          (*devices)->devices().front()->PlatformName();
      if (src_platform != dst_platform) {
        // Do not propagate the source layout if the device platforms differ
        // (e.g. CPU -> TPU or TPU -> CPU).
        propagate_layout = false;
      }
    }
    if (propagate_layout) {
      layout = proxy_array->pjrt_layout();
    }
    uint64_t result_handle = rpc_helper_->NextHandle();
    new_arrays.push_back(
        tsl::MakeRef<Array>(this, rpc_helper_, arrays[i]->dtype(),
                            arrays[i]->shape(), std::move(new_sharding),
                            ArrayHandle{result_handle}, std::move(layout)));
    req->add_result_handles(result_handle);
  }

  rpc_helper_->CopyArrays(std::move(req));

  return new_arrays;
}

absl::StatusOr<std::vector<xla::ifrt::ArrayRef>> Client::RemapArrays(
    const RemapPlan& plan, absl::Span<xla::ifrt::ArrayRef> arrays,
    ArrayCopySemantics semantics) {
  return Array::RemapArrays(this, rpc_helper_, plan, arrays, semantics);
}

absl::StatusOr<std::vector<xla::ifrt::ArrayRef>> Client::BitcastArrays(
    absl::Span<xla::ifrt::ArrayRef> arrays,
    absl::Span<const xla::ifrt::ArraySpec> specs,
    ArrayCopySemantics semantics) {
  return Array::BitcastArrays(this, rpc_helper_, arrays, specs, semantics);
}

tsl::Future<std::vector<uint64_t>> Client::HashValues(
    absl::Span<const ValueRef> values, HashMode mode) {
  tsl::profiler::TraceMe traceme_ifrt_entrypoint([n_values = values.size()]() {
    return tsl::profiler::TraceMeEncode("IfrtProxyEntrypointHashValues",
                                        {{"n_values", n_values}});
  });
  if (rpc_helper_->protocol_version() < protocol_version::kClientHashValues) {
    return absl::UnimplementedError(
        absl::StrCat("HashValues requires protocol version ",
                     protocol_version::kClientHashValues,
                     ", but the server has ", rpc_helper_->protocol_version()));
  }
  if (values.empty()) {
    return std::vector<uint64_t>();
  }

  auto req = std::make_unique<HashValuesRequest>();
  req->set_hash_mode(ToHashModeProto(mode));
  for (const ValueRef& value : values) {
    // TODO(b/261991179): Support other Value types.
    auto* proxy_array = dyn_cast<xla::ifrt::proxy::Array>(value.get());
    if (proxy_array == nullptr) {
      return absl::InvalidArgumentError(
          "HashValues only supports values that are instances of "
          "xla::ifrt::proxy::Array");
    }
    ABSL_ASSIGN_OR_RETURN(ArrayHandle handle,
                     proxy_array->GetHandle(ArrayCopySemantics::kAlwaysCopy));
    req->add_value_handles(handle.handle);
  }

  return rpc_helper_->HashValues(std::move(req))
      .Map([](const std::shared_ptr<HashValuesResponse>& response) {
        return std::vector<uint64_t>(response->hashes().begin(),
                                     response->hashes().end());
      });
}

absl::StatusOr<std::vector<xla::ifrt::ArrayRef>> Client::ReshardArrays(
    absl::Span<ArrayRef> arrays, absl::Span<const ArraySpec> specs,
    ArrayCopySemantics semantics) {
  if (arrays.size() != specs.size()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "ReshardArrays requires arrays and specs to have same size, but got ",
        arrays.size(), " vs ", specs.size()));
  }
  for (const auto& spec : specs) {
    ABSL_RETURN_IF_ERROR(rpc_helper_->CheckBytesDTypeVersion(spec.dtype));
  }

  const ReshardArraysSupport support =
      reshard_arrays_support_.load(std::memory_order_relaxed);
  if (support == ReshardArraysSupport::kUnsupported) {
    return absl::UnimplementedError(
        "ReshardArrays is not supported by the IFRT proxy backend.");
  }
  if (arrays.empty()) {
    if (support == ReshardArraysSupport::kSupported) {
      return std::vector<xla::ifrt::ArrayRef>();
    }
    auto req = std::make_unique<ReshardArraysRequest>();
    req->set_copy_semantics(ToArrayCopySemanticsProto(semantics));
    absl::StatusOr<std::shared_ptr<ReshardArraysResponse>> response =
        rpc_helper_->ReshardArrays(std::move(req)).Await();
    if (absl::IsUnimplemented(response.status())) {
      reshard_arrays_support_.store(ReshardArraysSupport::kUnsupported,
                                    std::memory_order_relaxed);
      return response.status();
    }
    ABSL_RETURN_IF_ERROR(response.status());
    reshard_arrays_support_.store(ReshardArraysSupport::kSupported,
                                  std::memory_order_relaxed);
    return std::vector<xla::ifrt::ArrayRef>();
  }

  auto req = std::make_unique<ReshardArraysRequest>();
  ABSL_ASSIGN_OR_RETURN(*req->mutable_array_handles(),
                   Array::GetHandles(arrays, semantics));
  for (const auto& spec : specs) {
    ABSL_RETURN_IF_ERROR(spec.ToProto(*req->add_array_specs(),
                                 rpc_helper_->ifrt_serdes_version()));
  }
  req->set_copy_semantics(ToArrayCopySemanticsProto(semantics));

  std::vector<xla::ifrt::ArrayRef> new_arrays;
  new_arrays.reserve(arrays.size());
  for (int i = 0; i < arrays.size(); ++i) {
    uint64_t result_handle = rpc_helper_->NextHandle();
    new_arrays.push_back(tsl::MakeRef<Array>(
        this, rpc_helper_, arrays[i]->dtype(), arrays[i]->shape(),
        specs[i].sharding, ArrayHandle{result_handle}, specs[i].layout));
    req->add_result_handles(result_handle);
  }

  rpc_helper_->ReshardArrays(std::move(req));

  return new_arrays;
}

tsl::Future<> Client::GetReadyFuture(
    absl::Span<const xla::ifrt::ValueRef> values) {
  tsl::profiler::TraceMe traceme_ifrt_entrypoint([n_values = values.size()]() {
    return tsl::profiler::TraceMeEncode("IfrtProxyEntrypointGetReadyFuture",
                                        {{"n_values", n_values}});
  });
  absl::InlinedVector<tsl::Future<>, 1> futures;

  auto req = std::make_unique<CheckValueReadyRequest>();
  for (const auto& value : values) {
    // TODO(b/261991179): IFRT Proxy currently supports Arrays as the only value
    // type, but this may be extended later to other types such as Tuples.
    if (auto proxy_array = dyn_cast<xla::ifrt::proxy::Array>(value.get())) {
      absl::StatusOr<ArrayHandle> handle =
          proxy_array->GetHandle(ArrayCopySemantics::kAlwaysCopy);
      if (!handle.ok()) {
        futures.push_back(tsl::Future<>(handle.status()));
      } else {
        req->add_value_handles(handle->handle);
      }
    } else {
      futures.push_back(value->GetReadyFuture());
    }
  }

  auto [promise, future] = tsl::MakePromise<>();
  rpc_helper_->CheckValueReady(std::move(req))
      .OnReady([promise = std::move(promise)](
                   absl::StatusOr<std::shared_ptr<CheckValueReadyResponse>>
                       resp) mutable { promise.Set(resp.status()); });
  futures.push_back(std::move(future));

  return JoinFutures(futures);
}

tsl::Future<> Client::DeleteValues(absl::Span<xla::ifrt::ValueRef> values) {
  std::vector<tsl::Future<>> futures;
  for (const auto& value : values) {
    futures.push_back(value->Delete());
  }
  return tsl::JoinFutures(futures);
}

void Client::CancelExecution(
    xla::ifrt::LoadedExecutable::CancellationHandle cancellation_handle,
    absl::Status error) {
  tsl::profiler::TraceMe traceme_ifrt_entrypoint(
      "IfrtProxyEntrypointCancelExecution");
  CHECK(!error.ok());
  if (rpc_helper_->protocol_version() < protocol_version::kCancelExecution) {
    return;
  }
  auto* proxy_handle =
      dynamic_cast<proxy::CancellationHandle*>(cancellation_handle.get());
  if (proxy_handle == nullptr) {
    return;
  }
  auto req = std::make_unique<CancelExecutionRequest>();
  req->set_cancellation_handle(proxy_handle->handle());
  *req->mutable_error() = tsl::StatusToProto(error);
  rpc_helper_->CancelExecution(std::move(req))
      .OnReady([](absl::StatusOr<std::shared_ptr<CancelExecutionResponse>>
                      response) {
        if (!response.ok()) {
          LOG(ERROR) << "Failed to cancel execution: " << response.status();
        }
      });
}

absl::Span<xla::ifrt::Device* const> Client::GetAllDevices() const {
  return all_device_ptrs_;
}

absl::StatusOr<DeviceAssignment> Client::GetDefaultDeviceAssignment(
    int num_replicas, int num_partitions) const {
  tsl::profiler::TraceMe traceme_ifrt_entrypoint(
      "IfrtProxyEntrypointGetDefaultDeviceAssignment");
  auto req = std::make_unique<GetDefaultDeviceAssignmentRequest>();
  req->set_num_replicas(num_replicas);
  req->set_num_partitions(num_partitions);

  auto future = rpc_helper_->GetDefaultDeviceAssignment(std::move(req));
  ABSL_ASSIGN_OR_RETURN(auto response, future.Await());

  ABSL_ASSIGN_OR_RETURN(
      auto assignment_to_return,
      DeviceAssignment::Deserialize(response->device_assignment()));

  return *std::move(assignment_to_return);
}

absl::StatusOr<xla::ifrt::DeviceListRef> Client::MakeDeviceList(
    absl::Span<xla::ifrt::Device* absl_nonnull const> devices) const {
  return xla::ifrt::BasicDeviceList::Create(devices);
}

absl::StatusOr<std::shared_ptr<const xla::PjRtLayout>>
Client::GetDefaultPjRtLayout(xla::ifrt::DType dtype,
                             absl::Span<const int64_t> dims,
                             xla::ifrt::Device* absl_nonnull device,
                             xla::ifrt::MemoryKind memory_kind) const {
  tsl::profiler::TraceMe traceme_ifrt_entrypoint(
      "IfrtProxyEntrypointGetDefaultLayout");
  ABSL_RETURN_IF_ERROR(rpc_helper_->CheckBytesDTypeVersion(dtype));
  auto req = std::make_unique<GetDefaultLayoutRequest>();

  LayoutKey key{/*dtype=*/dtype,
                /*dims=*/std::vector<int64_t>(dims.begin(), dims.end()),
                /*memory_kind=*/memory_kind,
                /*device_summary=*/device_summary(dyn_cast<Device>(device))};

  {
    absl::MutexLock l(mu_);
    if (auto it = layout_cache_.find(key); it != layout_cache_.end()) {
      return it->second;
    }
  }

  dtype.ToProto(*req->mutable_dtype(), rpc_helper_->ifrt_serdes_version());
  req->mutable_dims()->Reserve(dims.size());
  for (int64_t dim : dims) {
    req->add_dims(dim);
  }
  req->set_device_id(device->Id().value());
  // OSS requires explicit string conversion
  if (!memory_kind.is_default()) {
    // NOLINTNEXTLINE(*-redundant-string-conversions)
    req->set_memory_kind(std::string(memory_kind.value()));
  }

  auto future = rpc_helper_->GetDefaultLayout(std::move(req));
  ABSL_ASSIGN_OR_RETURN(auto response, future.Await());

  ABSL_ASSIGN_OR_RETURN(auto layout, xla::PjRtLayout::Deserialize(
                                    response->serialized_pjrt_layout()));
  {
    absl::MutexLock l(mu_);
    layout_cache_.insert({key, layout});
  }
  return layout;
}

absl::StatusOr<xla::ifrt::CustomLayoutRef> Client::GetDefaultLayout(
    xla::ifrt::DType dtype, const xla::ifrt::Shape& shape,
    const xla::ifrt::ShardingRef& sharding) const {
  ABSL_ASSIGN_OR_RETURN(xla::ifrt::Shape shard_shape,
                   sharding->GetShardShape(shape));
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<const xla::PjRtLayout> pjrt_layout,
                   GetDefaultPjRtLayout(dtype, shard_shape.dims(),
                                        sharding->devices()->devices().front(),
                                        sharding->memory_kind()));
  return xla::ifrt::PjRtLayout::Create(std::move(pjrt_layout));
}

}  // namespace proxy
}  // namespace ifrt
}  // namespace xla
