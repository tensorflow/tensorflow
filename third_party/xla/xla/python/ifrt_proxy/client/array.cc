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

#include "xla/python/ifrt_proxy/client/array.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/cleanup/cleanup.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/cord.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "google/protobuf/repeated_field.h"
#include "xla/pjrt/pjrt_layout.h"
#include "xla/python/ifrt/array.h"
#include "xla/python/ifrt/array_spec.h"
#include "xla/python/ifrt/cleanup.h"
#include "xla/python/ifrt/client.h"
#include "xla/python/ifrt/dtype.h"
#include "xla/python/ifrt/layout.h"
#include "xla/python/ifrt/remap_plan.h"
#include "xla/python/ifrt/rtti.h"
#include "xla/python/ifrt/shape.h"
#include "xla/python/ifrt/sharding.h"
#include "xla/python/ifrt/value.h"
#include "xla/python/ifrt_proxy/client/rpc_helper.h"
#include "xla/python/ifrt_proxy/common/array_util.h"
#include "xla/python/ifrt_proxy/common/ifrt_service.pb.h"
#include "xla/python/ifrt_proxy/common/types.h"
#include "xla/python/ifrt_proxy/common/types.pb.h"
#include "xla/python/ifrt_proxy/common/versions.h"
#include "xla/python/pjrt_ifrt/pjrt_layout.h"
#include "xla/status_macros.h"
#include "xla/tsl/concurrency/future.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/status_to_from_proto.h"
#include "xla/tsl/platform/statusor.h"
#include "tsl/profiler/lib/traceme.h"

namespace xla {
namespace ifrt {
namespace proxy {

namespace {

using HostBufferSemantics = ::xla::ifrt::Client::HostBufferSemantics;

// Makes a host buffer on the server.
absl::StatusOr<uint64_t> MakeHostBuffer(
    xla::ifrt::Client* client, std::shared_ptr<RpcHelper> rpc_helper,
    const void* data, DType dtype, Shape shape,
    std::optional<absl::Span<const int64_t>> byte_strides,
    HostBufferSemantics semantics,
    std::shared_ptr<const void> host_buffer_hold) {
  ABSL_RETURN_IF_ERROR(rpc_helper->CheckBytesDTypeVersion(dtype));
  absl::string_view mem_region;
  if (dtype.kind() != DType::kString && dtype.kind() != DType::kBytes) {
    ABSL_ASSIGN_OR_RETURN(auto array_mem_region,
                     ArrayMemRegion::FromZerothElementPointer(
                         /*zeroth_element=*/data, dtype, shape, byte_strides));
    mem_region = array_mem_region.mem_region();
  } else {
    // DType::kString or DType::kBytes
    tsl::profiler::TraceMe traceme("IfrtProxySerializeStringHostBuffer");
    ABSL_ASSIGN_OR_RETURN(
        std::shared_ptr<std::string> owned_data,
        SerializeStringHostBuffer(absl::MakeConstSpan(
            static_cast<const absl::Cord*>(data), shape.num_elements())));
    mem_region = *owned_data;
    semantics = HostBufferSemantics::kImmutableUntilTransferCompletes;
    host_buffer_hold.reset();
    host_buffer_hold = std::move(owned_data);
  }
  tsl::profiler::TraceMe traceme_ifrt_entrypoint(
      [s = mem_region.size(), semantics]() {
        return tsl::profiler::TraceMeEncode(
            "IfrtProxyEntrypointMakeArrayFromHostBuffer",
            {{"size", s}, {"semantics", static_cast<int>(semantics)}});
      });

  const uint64_t host_buffer_handle = rpc_helper->NextHandle();

  // Asynchronously send data.

  if (semantics == HostBufferSemantics::kImmutableOnlyDuringCall) {
    if (mem_region.size() > 0) {
      char* alloc = static_cast<char*>(malloc(mem_region.size()));
      memcpy(alloc, mem_region.data(), mem_region.size());
      mem_region = absl::string_view(alloc, mem_region.size());
      host_buffer_hold.reset();
      host_buffer_hold = MakeSharedCleanup([alloc]() { free(alloc); });
    } else {
      host_buffer_hold.reset();
    }
  }

  // If the async-send results in an error, ignoring it may mean that the
  // control-path hangs forever. Instead, we explicitly ensure the
  // control-path gets disconnected (and so the entire session ends).
  //
  // While there are more fine-grained approaches to handle errors, we do not
  // expect an error except for one that indicates being already disconnected
  // from the server.
  rpc_helper->host_buffer_store()
      ->Store(host_buffer_handle, mem_region)
      .OnReady([on_done = std::move(host_buffer_hold),
                rpc_helper = std::weak_ptr<RpcHelper>(rpc_helper)](
                   absl::Status s) mutable {
        if (!s.ok()) {
          LOG(WARNING) << "Handling error in background data-transfer by "
                       << "disconnecting from server (if not already "
                       << "disconnected), error: " << s;
          if (auto locked = rpc_helper.lock()) {
            locked->Disconnect();
          }
        };
        on_done.reset();
      });
  return host_buffer_handle;
}

}  // namespace

char Array::ID = 0;

absl::StatusOr<xla::ifrt::ArrayRef> Array::MakeArrayFromHostBuffer(
    xla::ifrt::Client* client, std::shared_ptr<RpcHelper> rpc_helper,
    const void* data, DType dtype, Shape shape,
    std::optional<absl::Span<const int64_t>> byte_strides, ShardingRef sharding,
    LayoutRef layout, HostBufferSemantics semantics,
    std::shared_ptr<const void> host_buffer_hold) {
  ABSL_RETURN_IF_ERROR(rpc_helper->CheckBytesDTypeVersion(dtype));
  if ((dtype.kind() == DType::kString || dtype.kind() == DType::kBytes) &&
      layout != nullptr) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "String/bytes arrays do not support custom layouts: layout=%v",
        *layout));
  }
  auto req = std::make_unique<MakeArrayFromHostBufferRequest>();
  dtype.ToProto(*req->mutable_dtype(), rpc_helper->ifrt_serdes_version());
  shape.ToProto(*req->mutable_shape(), rpc_helper->ifrt_serdes_version());
  if (byte_strides.has_value()) {
    *req->mutable_byte_strides() = ToByteStridesProto(*byte_strides);
  }
  ABSL_RETURN_IF_ERROR(sharding->ToProto(*req->mutable_sharding(),
                                    rpc_helper->ifrt_serdes_version()));
  std::shared_ptr<const xla::PjRtLayout> pjrt_layout;
  if (layout != nullptr) {
    if (rpc_helper->protocol_version() <
        protocol_version::kMakeArrayFromHostBufferWithLayout) {
      return absl::InvalidArgumentError(
          "Custom layout is not supported in the current protocol version.");
    }
    ABSL_RETURN_IF_ERROR(layout->ToProto(*req->mutable_layout(),
                                    rpc_helper->ifrt_serdes_version()));
    ABSL_ASSIGN_OR_RETURN(xla::ifrt::Shape shard_shape,
                     sharding->GetShardShape(shape));
    ABSL_ASSIGN_OR_RETURN(pjrt_layout,
                     xla::ifrt::ToPjRtLayout(dtype, shard_shape, layout));
  }

  ABSL_ASSIGN_OR_RETURN(
      const uint64_t host_buffer_handle,
      MakeHostBuffer(client, rpc_helper, data, dtype, shape, byte_strides,
                     semantics, std::move(host_buffer_hold)));
  req->set_host_buffer_handle(host_buffer_handle);
  // Reuse the host_buffer_handle as also the client-generated array_handle.
  req->set_array_handle(host_buffer_handle);

  rpc_helper->MakeArrayFromHostBuffer(std::move(req));

  // At this point, the handle will eventually reach the server so long as the
  // server-client connection is alive, so we have successfully transferred the
  // ownership of the host buffer to the server side (ie, it is the server's
  // responsibility to clean it up as needed).

  return xla::ifrt::ArrayRef(tsl::MakeRef<Array>(
      client, std::move(rpc_helper), dtype, std::move(shape),
      std::move(sharding), ArrayHandle{host_buffer_handle},
      std::move(pjrt_layout)));
}

absl::StatusOr<std::vector<xla::ifrt::ArrayRef>>
Array::MakeArraysFromHostBufferShards(
    xla::ifrt::Client* client, std::shared_ptr<RpcHelper> rpc_helper,
    absl::Span<xla::ifrt::Client::MakeArraysFromHostBufferShardsSpec> specs,
    xla::ifrt::Client::HostBufferSemantics semantics) {
  absl::Cleanup release_host_buffers = [&]() {
    for (xla::ifrt::Client::MakeArraysFromHostBufferShardsSpec& spec : specs) {
      for (auto& [shard_indices, host_buffer] : spec.buffers) {
        host_buffer.hold.reset();
      }
    }
  };
  for (const xla::ifrt::Client::MakeArraysFromHostBufferShardsSpec& spec :
       specs) {
    ABSL_RETURN_IF_ERROR(rpc_helper->CheckBytesDTypeVersion(spec.array_spec.dtype));
    for (const auto& [shard_indices, host_buffer] : spec.buffers) {
      ABSL_RETURN_IF_ERROR(rpc_helper->CheckBytesDTypeVersion(host_buffer.dtype));
    }
  }
  absl::InlinedVector<absl::InlinedVector<uint64_t, 1>, 1>
      host_buffer_handles_for_specs;
  auto cleanup = absl::MakeCleanup([&]() {
    for (const auto& host_buffer_handles : host_buffer_handles_for_specs) {
      for (const uint64_t host_buffer_handle : host_buffer_handles) {
        rpc_helper->host_buffer_store()
            ->Delete(host_buffer_handle)
            .OnReady([](absl::Status status) {
              if (!status.ok()) {
                LOG(WARNING) << "Failed to delete host buffer: " << status;
              }
            });
      }
    }
  });
  host_buffer_handles_for_specs.reserve(specs.size());
  for (xla::ifrt::Client::MakeArraysFromHostBufferShardsSpec& spec : specs) {
    auto& host_buffer_handles = host_buffer_handles_for_specs.emplace_back();
    host_buffer_handles.reserve(spec.buffers.size());
    for (auto& [shard_indices, host_buffer] : spec.buffers) {
      ABSL_ASSIGN_OR_RETURN(
          const uint64_t host_buffer_handle,
          MakeHostBuffer(client, rpc_helper, host_buffer.data,
                         host_buffer.dtype, host_buffer.shape,
                         host_buffer.byte_strides, semantics,
                         /*host_buffer_hold=*/std::move(host_buffer.hold)));
      host_buffer_handles.push_back(host_buffer_handle);
    }
  }

  std::vector<ArrayHandle> arr_handles;
  arr_handles.reserve(specs.size());

  auto req = std::make_unique<MakeArraysFromHostBufferShardsRequest>();
  req->mutable_specs()->Reserve(specs.size());
  req->mutable_array_handles()->Reserve(specs.size());
  for (int spec_idx = 0; spec_idx < specs.size(); ++spec_idx) {
    const xla::ifrt::Client::MakeArraysFromHostBufferShardsSpec& spec =
        specs[spec_idx];
    MakeArraysFromHostBufferShardsRequest::MakeArraysFromHostBufferShardsSpec*
        spec_proto = req->add_specs();
    spec_proto->mutable_host_buffers()->Reserve(spec.buffers.size());
    for (int buffer_idx = 0; buffer_idx < spec.buffers.size(); ++buffer_idx) {
      const auto& [addressable_shard_indices, host_buffer] =
          spec.buffers[buffer_idx];
      MakeArraysFromHostBufferShardsRequest::ShardIndices*
          addressable_shard_indices_proto =
              spec_proto->add_addressable_shard_indices();
      addressable_shard_indices_proto->mutable_indices()->Reserve(
          addressable_shard_indices.size());
      for (const int shard_index : addressable_shard_indices) {
        addressable_shard_indices_proto->add_indices(shard_index);
      }

      MakeArraysFromHostBufferShardsRequest::HostBuffer* host_buffer_proto =
          spec_proto->add_host_buffers();
      host_buffer.dtype.ToProto(*host_buffer_proto->mutable_dtype(),
                                rpc_helper->ifrt_serdes_version());
      host_buffer.shape.ToProto(*host_buffer_proto->mutable_shape(),
                                rpc_helper->ifrt_serdes_version());
      host_buffer_proto->set_host_buffer_handle(
          host_buffer_handles_for_specs[spec_idx][buffer_idx]);
      if (host_buffer.byte_strides.has_value()) {
        *host_buffer_proto->mutable_byte_strides() =
            ToByteStridesProto(*host_buffer.byte_strides);
      }
    }
    ABSL_RETURN_IF_ERROR(spec.array_spec.ToProto(*spec_proto->mutable_array_spec(),
                                            rpc_helper->ifrt_serdes_version()));

    uint64_t arr_handle;
    if (spec.buffers.empty()) {
      arr_handle = rpc_helper->NextHandle();
    } else {
      // Reuse the host_buffer_handle as also the client-generated arr_handle.
      arr_handle = spec_proto->host_buffers(0).host_buffer_handle();
    }

    req->add_array_handles(arr_handle);
    arr_handles.push_back(ArrayHandle{arr_handle});
  }

  rpc_helper->MakeArraysFromHostBufferShards(std::move(req));

  // At this point, the handles will eventually reach the server so long as the
  // server-client connection is alive, so we have successfully transferred the
  // ownership of the host buffers to the server side (ie, it is the server's
  // responsibility to clean them up as needed).
  std::move(cleanup).Cancel();

  std::vector<xla::ifrt::ArrayRef> arrays;
  arrays.reserve(specs.size());
  for (int spec_idx = 0; spec_idx < specs.size(); ++spec_idx) {
    xla::ifrt::Client::MakeArraysFromHostBufferShardsSpec& spec =
        specs[spec_idx];
    arrays.push_back(tsl::MakeRef<Array>(
        client, rpc_helper, spec.array_spec.dtype,
        std::move(spec.array_spec.shape), std::move(spec.array_spec.sharding),
        arr_handles[spec_idx], spec.array_spec.layout));
  }
  return arrays;
}

absl::StatusOr<std::vector<xla::ifrt::ArrayRef>> Array::MakeErrorArrays(
    xla::ifrt::Client* client, std::shared_ptr<RpcHelper> rpc_helper,
    const absl::Status& error, absl::Span<const ArraySpec> array_specs) {
  if (error.ok()) {
    return absl::InvalidArgumentError("Error status must not be OK");
  }
  for (const xla::ifrt::ArraySpec& array_spec : array_specs) {
    ABSL_RETURN_IF_ERROR(rpc_helper->CheckBytesDTypeVersion(array_spec.dtype));
  }
  auto req = std::make_unique<MakeErrorArraysRequest>();
  *req->mutable_error() = tsl::StatusToProto(error);

  std::vector<xla::ifrt::ArrayRef> arrays;
  arrays.reserve(array_specs.size());
  for (int i = 0; i < array_specs.size(); ++i) {
    const xla::ifrt::ArraySpec& array_spec = array_specs[i];
    const uint64_t array_handle = rpc_helper->NextHandle();
    req->add_array_handles(array_handle);
    ABSL_RETURN_IF_ERROR(array_spec.ToProto(*req->add_array_specs(),
                                       rpc_helper->ifrt_serdes_version()));
    arrays.push_back(tsl::MakeRef<Array>(
        client, rpc_helper, array_spec.dtype, array_spec.shape,
        array_spec.sharding, ArrayHandle{array_handle}, array_spec.layout));
  }
  rpc_helper->MakeErrorArrays(std::move(req));
  return arrays;
}

void Array::Destruct(RpcHelper* rpc_helper, ArrayHandle handle) {
  rpc_helper->Batch(RpcHelper::kDestructArray, handle);
}

absl::StatusOr<std::optional<int64_t>> Array::ByteSize() const {
  // TODO(b/261991179): Retrieve this information from the server instead  of
  // locally computing it. The server-side backend may have an optimization that
  // computes the byte size efficiently, and it can be cheaper to bring the
  // calculation result to the client than to compute it on the client.
  return xla::ifrt::Layout::ByteSize(array_spec_.dtype, array_spec_.shape,
                                     array_spec_.sharding, layout_);
}

tsl::Future<> Array::GetReadyFuture() const {
  tsl::profiler::TraceMe traceme_ifrt_entrypoint(
      "IfrtProxyEntrypointArrayGetReadyFuture");
  if (IsDeleted()) {
    return tsl::Future<>(absl::InvalidArgumentError("Already deleted array."));
  }

  absl::MutexLock lock(mu_);

  if (ready_future_.IsValid()) {
    return ready_future_;
  }

  auto req = std::make_unique<CheckValueReadyRequest>();
  req->add_value_handles(handle_.handle);

  auto [promise, future] = tsl::MakePromise<>();
  rpc_helper_->CheckValueReady(std::move(req))
      .OnReady([promise = std::move(promise)](
                   absl::StatusOr<std::shared_ptr<CheckValueReadyResponse>>
                       resp) mutable { promise.Set(resp.status()); });
  ready_future_ = std::move(future);
  return ready_future_;
}

tsl::Future<> Array::Delete() {
  {
    absl::MutexLock lock(mu_);
    deleted_ = DeletionState::kDeleted;
  }
  rpc_helper_->Batch(RpcHelper::kDeleteArray, handle_);
  return tsl::Future<>(absl::OkStatus());
}

bool Array::IsDeleted() const {
  tsl::profiler::TraceMe traceme_ifrt_entrypoint(
      "IfrtProxyEntrypointIsDeleted");
  {
    absl::MutexLock lock(mu_);
    if (deleted_ == DeletionState::kDeleted) {
      return true;
    }
    if (deleted_ == DeletionState::kAlive) {
      return false;
    }
  }
  auto req = std::make_unique<IsArrayDeletedRequest>();
  req->set_array_handle(handle_.handle);

  absl::StatusOr<std::shared_ptr<IsArrayDeletedResponse>> response =
      rpc_helper_->IsArrayDeleted(std::move(req)).Await();
  if (response.ok()) {
    absl::MutexLock lock(mu_);
    if ((*response)->deleted()) {
      deleted_ = DeletionState::kDeleted;
    } else {
      deleted_ = DeletionState::kAlive;
    }
    return (*response)->deleted();
  } else {
    LOG(ERROR) << "Internal error from proxy server during Array::IsDeleted(): "
               << response.status();
    // Return false so that the user likely queries the array with some
    // method that returns an absl::Status, and ends up with the real
    // error being returned to them by that method.
    return false;
  }
}

absl::StatusOr<xla::ifrt::ArrayRef> Array::AssembleArrayFromSingleDeviceArrays(
    xla::ifrt::Client* client, std::shared_ptr<RpcHelper> rpc_helper,
    DType dtype, Shape shape, ShardingRef sharding,
    absl::Span<xla::ifrt::ArrayRef> arrays,
    ArrayCopySemantics array_copy_semantics,
    SingleDeviceShardSemantics single_device_shard_semantics) {
  tsl::profiler::TraceMe traceme_ifrt_entrypoint(
      [n_arrays = arrays.size(), single_device_shard_semantics]() {
        return tsl::profiler::TraceMeEncode(
            "IfrtProxyEntrypointAssembleArrayFromSingleDeviceArrays",
            {{"n_arrays", n_arrays},
             {"sds_semantics",
              static_cast<int>(single_device_shard_semantics)}});
      });
  if (arrays.empty()) {
    return absl::InvalidArgumentError(
        "AssembleArrayFromSingleDeviceArrays() called with empty arrays list");
  }
  ABSL_RETURN_IF_ERROR(rpc_helper->CheckBytesDTypeVersion(dtype));
  auto req = std::make_unique<AssembleArrayFromSingleDeviceArraysRequest>();
  shape.ToProto(*req->mutable_shape(), rpc_helper->ifrt_serdes_version());
  ABSL_RETURN_IF_ERROR(sharding->ToProto(*req->mutable_sharding(),
                                    rpc_helper->ifrt_serdes_version()));
  req->set_copy_semantics(ToArrayCopySemanticsProto(array_copy_semantics));
  req->set_single_device_shard_semantics(
      ToSingleDeviceShardSemanticsProto(single_device_shard_semantics));
  dtype.ToProto(*req->mutable_dtype(), rpc_helper->ifrt_serdes_version());
  for (const xla::ifrt::ArrayRef& rcref : arrays) {
    Array* array = dyn_cast<Array>(rcref.get());
    if (array == nullptr) {
      return absl::InvalidArgumentError(absl::Substitute(
          "Array at $0 supplied to AssembleArrayFromSingleDeviceArrays() is "
          "not a xla::ifrt::proxy::Array.",
          rcref.get()));
    }
    ABSL_ASSIGN_OR_RETURN(ArrayHandle handle,
                     array->GetHandle(array_copy_semantics));
    req->add_single_device_array_handles(handle.handle);
  }

  ArrayHandle result_handle;
  result_handle.handle = rpc_helper->NextHandle();
  req->set_result_handle(result_handle.handle);
  rpc_helper->AssembleArrayFromSingleDeviceArrays(std::move(req));

  // We assume that all shards have the same layout.
  const xla::ifrt::ArrayRef& rcref = arrays[0];
  Array* array = cast<Array>(rcref.get());
  return xla::ifrt::ArrayRef(tsl::MakeRef<Array>(
      client, std::move(rpc_helper), dtype, std::move(shape),
      std::move(sharding), result_handle, array->pjrt_layout()));
}

absl::StatusOr<std::vector<xla::ifrt::ArrayRef>> Array::RemapArrays(
    xla::ifrt::Client* client, std::shared_ptr<RpcHelper> rpc_helper,
    const RemapPlan& plan, absl::Span<xla::ifrt::ArrayRef> arrays,
    ArrayCopySemantics semantics) {
  tsl::profiler::TraceMe traceme_ifrt_entrypoint([n_arrays = arrays.size()]() {
    return tsl::profiler::TraceMeEncode("IfrtProxyEntrypointRemapArrays",
                                        {{"n_arrays", n_arrays}});
  });

  ABSL_RETURN_IF_ERROR(plan.CheckArrayCopySemantics(semantics));
  const int num_inputs = plan.input_specs().size();
  const int num_actual_inputs = arrays.size();
  if (num_inputs != num_actual_inputs) {
    return absl::InvalidArgumentError(
        absl::StrFormat("RemapArrays expects %d input arrays, but got %d",
                        num_inputs, num_actual_inputs));
  }

  for (const xla::ifrt::ArraySpec& spec : plan.input_specs()) {
    ABSL_RETURN_IF_ERROR(rpc_helper->CheckBytesDTypeVersion(spec.dtype));
  }
  for (const xla::ifrt::ArraySpec& spec : plan.output_specs()) {
    ABSL_RETURN_IF_ERROR(rpc_helper->CheckBytesDTypeVersion(spec.dtype));
  }

  auto req = std::make_unique<RemapArraysRequest>();
  TF_RET_CHECK(!arrays.empty());
  ABSL_RETURN_IF_ERROR(
      plan.ToProto(*req->mutable_plan(), rpc_helper->ifrt_serdes_version()));
  req->set_copy_semantics(ToArrayCopySemanticsProto(semantics));
  for (int i = 0; i < num_inputs; ++i) {
    const xla::ifrt::ArrayRef& rcref = arrays[i];
    Array* array = dyn_cast<Array>(rcref.get());
    if (array == nullptr) {
      return absl::InvalidArgumentError(
          absl::Substitute("Array at $0 supplied to RemapArrays() is "
                           "not a xla::ifrt::proxy::Array.",
                           rcref.get()));
    }

    if (plan.input_specs()[i].dtype != arrays[i]->dtype()) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "RemapArrays expects input #%d to have dtype %v, but got %v", i,
          plan.input_specs()[i].dtype, arrays[i]->dtype()));
    }
    if (plan.input_specs()[i].shape != arrays[i]->shape()) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "RemapArrays expects input #%d to have shape %v, but got %v", i,
          plan.input_specs()[i].shape, arrays[i]->shape()));
    }
    // Skip xla::ifrt::Sharding::HasSamePartitioning() check because RemapArrays
    // is currently called with input arrays with implicit sharding
    // reinterpretation. Such patterns should be fixed before enabling stricter
    // checking to avoid false positives.
    if (*plan.input_specs()[i].sharding->devices() !=
            *arrays[i]->sharding().devices() ||
        plan.input_specs()[i].sharding->memory_kind() !=
            arrays[i]->sharding().memory_kind()) {
      return absl::InvalidArgumentError(
          absl::StrFormat("RemapArrays expects input #%d to be on %v with "
                          "%v, but is on %v with %v",
                          i, *plan.input_specs()[i].sharding->devices(),
                          plan.input_specs()[i].sharding->memory_kind(),
                          *arrays[i]->sharding().devices(),
                          arrays[i]->sharding().memory_kind()));
    }
    ABSL_ASSIGN_OR_RETURN(ArrayHandle handle, array->GetHandle(semantics));
    req->add_array_handles(handle.handle);
  }

  std::vector<xla::ifrt::ArrayRef> result;
  result.reserve(plan.output_specs().size());
  for (int i = 0; i < plan.output_specs().size(); ++i) {
    uint64_t h = rpc_helper->NextHandle();
    req->add_result_handles(h);
    result.push_back(xla::ifrt::ArrayRef(tsl::MakeRef<Array>(
        client, rpc_helper, plan.output_specs()[i].dtype,
        plan.output_specs()[i].shape, plan.output_specs()[i].sharding,
        ArrayHandle{h}, plan.output_specs()[i].layout)));
  }
  rpc_helper->RemapArrays(std::move(req));
  return result;
}

absl::StatusOr<std::vector<xla::ifrt::ArrayRef>> Array::BitcastArrays(
    xla::ifrt::Client* client, std::shared_ptr<RpcHelper> rpc_helper,
    absl::Span<xla::ifrt::ArrayRef> arrays,
    absl::Span<const xla::ifrt::ArraySpec> specs,
    ArrayCopySemantics semantics) {
  tsl::profiler::TraceMe traceme_ifrt_entrypoint([n_arrays = arrays.size()]() {
    return tsl::profiler::TraceMeEncode("IfrtProxyEntrypointBitcastArrays",
                                        {{"n_arrays", n_arrays}});
  });

  if (rpc_helper->protocol_version() < protocol_version::kBitcastArrays) {
    return absl::UnimplementedError(
        absl::StrCat("BitcastArrays bitcast requires protocol version ",
                     protocol_version::kBitcastArrays, ", but the server has ",
                     rpc_helper->protocol_version()));
  }
  if (arrays.size() != specs.size()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "BitcastArrays requires arrays and specs to have same size, but got ",
        arrays.size(), " vs ", specs.size()));
  }
  if (semantics == ArrayCopySemantics::kAlwaysCopy) {
    return absl::InvalidArgumentError(
        "BitcastArrays disallows kAlwaysCopy semantics");
  }

  for (const xla::ifrt::ArraySpec& spec : specs) {
    ABSL_RETURN_IF_ERROR(rpc_helper->CheckBytesDTypeVersion(spec.dtype));
  }

  auto req = std::make_unique<BitcastArraysRequest>();
  ABSL_ASSIGN_OR_RETURN(*req->mutable_array_handles(),
                   Array::GetHandles(arrays, semantics));
  for (const auto& spec : specs) {
    ABSL_RETURN_IF_ERROR(spec.ToProto(*req->add_array_specs(),
                                 rpc_helper->ifrt_serdes_version()));
  }
  req->set_copy_semantics(ToArrayCopySemanticsProto(semantics));

  std::vector<xla::ifrt::ArrayRef> new_arrays;
  new_arrays.reserve(arrays.size());
  for (int i = 0; i < arrays.size(); ++i) {
    uint64_t result_handle = rpc_helper->NextHandle();
    new_arrays.push_back(tsl::MakeRef<Array>(
        client, rpc_helper, specs[i].dtype, specs[i].shape, specs[i].sharding,
        ArrayHandle{result_handle}, specs[i].layout));
    req->add_result_handles(result_handle);
  }

  rpc_helper->BitcastArrays(std::move(req));

  if (semantics == ArrayCopySemantics::kDonateInput) {
    for (const auto& array : arrays) {
      array->Delete();
    }
  }
  return new_arrays;
}

absl::StatusOr<::google::protobuf::RepeatedField<uint64_t>> Array::GetHandles(
    absl::Span<xla::ifrt::ArrayRef> arrays, ArrayCopySemantics semantics) {
  ::google::protobuf::RepeatedField<uint64_t> handles;
  handles.Reserve(arrays.size());
  for (const auto& array : arrays) {
    if (auto* proxy_array = dyn_cast<xla::ifrt::proxy::Array>(array.get())) {
      ABSL_ASSIGN_OR_RETURN(ArrayHandle handle, proxy_array->GetHandle(semantics));
      handles.Add(handle.handle);
    } else {
      return absl::InvalidArgumentError(
          "Operation only supports arrays created via IFRT Proxy client");
    }
  }
  return handles;
}

absl::StatusOr<std::vector<xla::ifrt::ArrayRef>>
Array::DisassembleIntoSingleDeviceArrays(
    ArrayCopySemantics array_copy_semantics,
    SingleDeviceShardSemantics single_device_shard_semantics) {
  tsl::profiler::TraceMe traceme_ifrt_entrypoint(
      "IfrtProxyEntrypointDisassembleIntoSingleDeviceArrays");
  auto req = std::make_unique<DisassembleIntoSingleDeviceArraysRequest>();
  ABSL_ASSIGN_OR_RETURN(ArrayHandle handle, GetHandle(array_copy_semantics));
  req->set_array_handle(handle.handle);
  req->set_copy_semantics(ToArrayCopySemanticsProto(array_copy_semantics));
  req->set_single_device_shard_semantics(
      ToSingleDeviceShardSemanticsProto(single_device_shard_semantics));

  ABSL_ASSIGN_OR_RETURN(auto shape_and_shardings,
                   array_spec_.sharding->Disassemble(
                       array_spec_.shape,
                       xla::ifrt::SingleDeviceShardSemantics::kAllShards));

  std::vector<xla::ifrt::ArrayRef> result;
  result.reserve(shape_and_shardings.size());
  for (int i = 0; i < shape_and_shardings.size(); ++i) {
    uint64_t h = rpc_helper_->NextHandle();
    req->add_result_handles(h);
    result.push_back(xla::ifrt::ArrayRef(tsl::MakeRef<Array>(
        client_, rpc_helper_, array_spec_.dtype,
        std::move(shape_and_shardings[i].first),
        std::move(shape_and_shardings[i].second), ArrayHandle{h},
        layout_ == nullptr ? nullptr : layout_->pjrt_layout())));
  }

  rpc_helper_->DisassembleIntoSingleDeviceArrays(std::move(req));

  return result;
}

absl::StatusOr<xla::ifrt::ArrayRef> Array::FullyReplicatedShard(
    ArrayCopySemantics semantics) {
  tsl::profiler::TraceMe traceme_ifrt_entrypoint(
      "IfrtProxyEntrypointFullyReplicatedShard");
  if (array_spec_.dtype.kind() != DType::kToken) {
    absl::StatusOr<Shape> shard_shape =
        array_spec_.sharding->GetShardShape(array_spec_.shape);
    if (shard_shape.ok() && *shard_shape != array_spec_.shape) {
      return absl::InvalidArgumentError(
          absl::StrCat("Array is not fully replicated: ", array_spec_));
    }
  }
  auto req = std::make_unique<FullyReplicatedShardRequest>();
  ABSL_ASSIGN_OR_RETURN(ArrayHandle handle, GetHandle(semantics));
  req->set_array_handle(handle.handle);
  req->set_copy_semantics(ToArrayCopySemanticsProto(semantics));

  ArrayHandle result_handle;
  result_handle.handle = rpc_helper_->NextHandle();
  req->set_result_handle(result_handle.handle);
  rpc_helper_->FullyReplicatedShard(std::move(req));

  // We are making the assumption the Array returned by the server corresponds
  // to the first device. Revisit this when IFRT supports: (1) an inexpensive
  // way to derive a SingleDeviceSharding from a fully replicated Array's
  // sharding and (2) A generalized `Reshard` API that allows the user to
  // request an Array to be made out of a specific single shard.
  std::unique_ptr<xla::ifrt::SingleDeviceSharding> single_device_sharding =
      xla::ifrt::SingleDeviceSharding::Create(
          array_spec_.sharding->devices()->devices().front(),
          array_spec_.sharding->memory_kind());

  return xla::ifrt::ArrayRef(tsl::MakeRef<Array>(
      client_, rpc_helper_, array_spec_.dtype, array_spec_.shape,
      std::move(single_device_sharding), result_handle,
      layout_ == nullptr ? nullptr : layout_->pjrt_layout()));
}

tsl::Future<> Array::CopyToStringHostBuffer(
    void* data, std::optional<absl::Span<const int64_t>> byte_strides,
    ArrayCopySemantics semantics) {
  tsl::profiler::TraceMe traceme_ifrt_entrypoint(
      "IfrtProxyEntrypointCopyToStringHostBuffer");
  auto req = std::make_unique<CopyToHostBufferRequest>();
  absl::StatusOr<ArrayHandle> handle = GetHandle(semantics);
  if (!handle.ok()) {
    return tsl::Future<>(handle.status());
  }
  req->set_array_handle(handle->handle);
  if (byte_strides.has_value()) {
    return tsl::Future<>(absl::InvalidArgumentError(
        "Byte strides are not supported for string arrays."));
  }

  const uint64_t host_buffer_handle = rpc_helper_->NextHandle();
  req->set_host_buffer_handle(host_buffer_handle);
  auto [promise, future] = tsl::MakePromise<>();
  auto on_ready = [promise = std::move(promise),
                   host_buffer_store = rpc_helper_->host_buffer_store(),
                   host_buffer_handle,
                   dst_buffer = static_cast<absl::Cord*>(data),
                   num_elements = array_spec_.shape.num_elements()](
                      absl::StatusOr<std::shared_ptr<CopyToHostBufferResponse>>
                          resp) mutable {
    if (!resp.ok()) {
      promise.Set(resp.status());
      return;
    }
    host_buffer_store->Lookup(host_buffer_handle)
        .OnReady([promise = std::move(promise), dst_buffer, host_buffer_store,
                  host_buffer_handle, num_elements](
                     absl::StatusOr<absl::Cord> array_contents) mutable {
          absl::Cleanup cleanup = [&]() {
            host_buffer_store->Delete(host_buffer_handle)
                .OnReady([buffer_deletion_status =
                              array_contents.status()](absl::Status status) {
                  if (!status.ok()) {
                    LOG(WARNING)
                        << "Failed to delete host buffer: " << status
                        << " (buffer status: " << buffer_deletion_status << ")";
                  }
                });
          };

          if (!array_contents.ok()) {
            promise.Set(array_contents.status());
            return;
          }
          auto deserialization_status =
              DeserializeFromCordIntoPreallocatedStringHostBuffer(
                  *array_contents, num_elements, dst_buffer);
          promise.Set(deserialization_status);
        });
  };
  rpc_helper_->CopyToHostBuffer(std::move(req)).OnReady(std::move(on_ready));
  return std::move(future);
}

tsl::Future<> Array::CopyToHostBuffer(
    void* data, std::optional<absl::Span<const int64_t>> byte_strides,
    ArrayCopySemantics semantics) {
  if (array_spec_.dtype.kind() == DType::kString ||
      array_spec_.dtype.kind() == DType::kBytes) {
    return CopyToStringHostBuffer(data, byte_strides, semantics);
  }
  tsl::profiler::TraceMe traceme("IfrtProxyEntrypointCopyToHostBuffer");

  if (array_spec_.dtype.kind() == DType::kToken) {
    return GetReadyFuture();
  }

  const auto mem_region = ArrayMemRegion::FromZerothElementPointer(
      /*zeroth_element=*/data, array_spec_.dtype, array_spec_.shape,
      byte_strides);
  if (!mem_region.ok()) {
    return tsl::Future<>(mem_region.status());
  }

  auto req = std::make_unique<CopyToHostBufferRequest>();
  absl::StatusOr<ArrayHandle> handle = GetHandle(semantics);
  if (!handle.ok()) {
    return tsl::Future<>(handle.status());
  }
  req->set_array_handle(handle->handle);
  if (byte_strides.has_value()) {
    *req->mutable_byte_strides() = ToByteStridesProto(*byte_strides);
  }
  const uint64_t host_buffer_handle = rpc_helper_->NextHandle();
  req->set_host_buffer_handle(host_buffer_handle);

  auto [promise, future] = tsl::MakePromise<>();
  auto on_ready = [host_buffer_store = rpc_helper_->host_buffer_store(),
                   promise = std::move(promise), host_buffer_handle,
                   mem_region = mem_region->mem_region()](
                      absl::StatusOr<std::shared_ptr<CopyToHostBufferResponse>>
                          resp) mutable {
    if (!resp.ok()) {
      promise.Set(resp.status());
      return;
    }

    auto host_buffer = host_buffer_store->Lookup(host_buffer_handle);
    host_buffer.OnReady(
        [promise = std::move(promise), mem_region, host_buffer_store,
         host_buffer_handle](absl::StatusOr<absl::Cord> data) mutable {
          absl::Cleanup cleanup = [&]() {
            host_buffer_store->Delete(host_buffer_handle)
                .OnReady([buffer_status = data.status()](absl::Status status) {
                  if (!status.ok()) {
                    LOG(WARNING) << "Failed to delete host buffer: " << status
                                 << " (buffer status: " << buffer_status << ")";
                  }
                });
          };

          if (!data.ok()) {
            promise.Set(data.status());
            return;
          }
          if (data->size() != mem_region.size()) {
            auto status = absl::InternalError(
                absl::StrCat("During CopyToHostBuffer, size mismatch in "
                             "response from proxy: ",
                             mem_region.size(), " vs ", data->size()));
            LOG(ERROR) << status;
            promise.Set(status);
            return;
          }
          if (!mem_region.empty()) {
#if defined(PLATFORM_GOOGLE)
            // NOLINTNEXTLINE
            data->CopyToArray(const_cast<char*>(mem_region.data()));

#else
            // NOLINTNEXTLINE
            std::memcpy(const_cast<char*>(mem_region.data()),
                        data->Flatten().data(), data->size());
#endif
          }
          promise.Set();
        });
  };
  rpc_helper_->CopyToHostBuffer(std::move(req)).OnReady(std::move(on_ready));
  return std::move(future);
}

xla::ifrt::Client* Array::client() const { return client_; }

std::string Array::DebugString() const {
  std::string is_deleted;
  {
    absl::MutexLock l(mu_);
    switch (deleted_) {
      case DeletionState::kUnknown:
        is_deleted = "unknown";
        break;
      case DeletionState::kDeleted:
        is_deleted = "true";
        break;
      case DeletionState::kAlive:
        is_deleted = "false";
        break;
    }
  }
  return absl::Substitute("proxy::Array, this=$0, handle=$1, deleted=$2", this,
                          handle_.handle, is_deleted);
}

}  // namespace proxy
}  // namespace ifrt
}  // namespace xla
