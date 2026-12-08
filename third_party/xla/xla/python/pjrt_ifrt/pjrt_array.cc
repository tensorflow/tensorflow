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

#include "xla/python/pjrt_ifrt/pjrt_array.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/types/span.h"
#include "xla/future.h"
#include "xla/layout.h"
#include "xla/literal.h"
#include "xla/pjrt/host_memory_spaces.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_layout.h"
#include "xla/pjrt/utils.h"
#include "xla/python/ifrt/array.h"
#include "xla/python/ifrt/array_spec.h"
#include "xla/python/ifrt/basic_device_list.h"
#include "xla/python/ifrt/device.h"
#include "xla/python/ifrt/device_list.h"
#include "xla/python/ifrt/dtype.h"
#include "xla/python/ifrt/layout.h"
#include "xla/python/ifrt/memory.h"
#include "xla/python/ifrt/rtti.h"
#include "xla/python/ifrt/shape.h"
#include "xla/python/ifrt/sharding.h"
#include "xla/python/ifrt/user_context.h"
#include "xla/python/pjrt_ifrt/pjrt_client.h"
#include "xla/python/pjrt_ifrt/pjrt_device.h"
#include "xla/python/pjrt_ifrt/pjrt_dtype.h"
#include "xla/python/pjrt_ifrt/pjrt_layout.h"
#include "xla/python/pjrt_ifrt/pjrt_memory.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/tsl/concurrency/future.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/platform.h"

namespace xla {
namespace ifrt {

namespace {

static const xla::ifrt::MemoryKind kPinnedHostMemoryKind(
    xla::PinnedHostMemorySpace::kKind);

// Validates the sharding and PjRtBuffers have consistent device and memory
// kind.
absl::Status ValidateArrayCreationInput(
    PjRtCompatibleClient* client, ShardingRef sharding,
    const PjRtArray::PjRtBuffers& pjrt_buffers) {
  absl::Span<Device* const> sharding_devices =
      sharding->devices()->AddressableDeviceList()->devices();
  if (sharding_devices.size() != pjrt_buffers.size()) {
    return InvalidArgument("device and buffer counts mismatch: %d vs. %d",
                           sharding_devices.size(), pjrt_buffers.size());
  }
  if (pjrt_buffers.empty()) {
    return absl::OkStatus();
  }

  const MemoryKind& sharding_memory_kind = sharding->memory_kind();
  for (int i = 0; i < sharding_devices.size(); ++i) {
    PjRtCompatibleDevice* device =
        dyn_cast<PjRtCompatibleDevice>(sharding_devices[i]);
    if (!device) {
      return InvalidArgument("Sharding device %d is not a PjRtDevice", i);
    }
    if (device->client() != client) {
      return InvalidArgument(
          "sharding client mismatches array client: %s vs %s",
          sharding_devices[i]->DebugString(), client->platform_version());
    }
    if (pjrt_buffers[i] == nullptr) {
      return InvalidArgument("PjRtBuffer %d is null", i);
    }
    if (pjrt_buffers[i]->device() != device->pjrt_device()) {
      return InvalidArgument(
          "PjRtBuffer's memory space is addressed by device %s vs sharding is "
          "on device %s",
          pjrt_buffers[i]->device()->DebugString(),
          sharding_devices[i]->DebugString());
    }
    MemoryKind buffer_memory_kind =
        MakeMemoryKindFromPjRtBuffer(pjrt_buffers[i].get());
    if (sharding_memory_kind != buffer_memory_kind) {
      return InvalidArgument(
          "PjRtBuffer's memory kind does not match sharding's memory kind. Got "
          "PjRtBuffer's memory kind: %v vs shardings's memory kind: %v",
          buffer_memory_kind, sharding_memory_kind);
    }
  }
  return absl::OkStatus();
}

// Validates the PjRtBuffers have consistent memory kind and returns the memory
// kind.
absl::StatusOr<MemoryKind> GetMemoryKindFromPjRtBuffers(
    const PjRtArray::PjRtBuffers& pjrt_buffers) {
  if (pjrt_buffers.front() == nullptr) {
    return InvalidArgument("PjRtBuffer 0 is null");
  }
  const auto first_memory_kind =
      MakeMemoryKindFromPjRtBuffer(pjrt_buffers.front().get());
  for (int i = 0; i < pjrt_buffers.size(); ++i) {
    if (pjrt_buffers[i] == nullptr) {
      return InvalidArgument("PjRtBuffer %d is null", i);
    }
    if (auto memory_kind = MakeMemoryKindFromPjRtBuffer(pjrt_buffers[i].get());
        first_memory_kind != memory_kind) {
      return InvalidArgument(
          "Memory kind mismatch between PjRtBuffers. Got one buffer with "
          "memory kind: %v and another with memory_kind: %v",
          first_memory_kind, memory_kind);
    }
  }
  return first_memory_kind;
}

}  // namespace

char PjRtCompatibleArray::ID = 0;
char PjRtArray::ID = 0;

MemoryKind MakeMemoryKindFromPjRtBuffer(PjRtBuffer* pjrt_buffer) {
  PjRtMemorySpace* memory_space = pjrt_buffer->memory_space();
  if (memory_space == nullptr) {
    return MemoryKind();
  }
  return MemoryKind(memory_space->kind());
}

absl::StatusOr<tsl::RCReference<PjRtArray>> PjRtArray::Create(
    PjRtCompatibleClient* client, DType dtype, Shape shape,
    ShardingRef sharding, PjRtBuffers pjrt_buffers,
    std::shared_ptr<const xla::PjRtLayout> layout) {
  ABSL_RETURN_IF_ERROR(ValidateArrayCreationInput(client, sharding, pjrt_buffers));
  return tsl::MakeRef<PjRtArray>(client, dtype, std::move(shape),
                                 std::move(sharding), std::move(pjrt_buffers),
                                 std::move(layout));
}

absl::StatusOr<tsl::RCReference<PjRtArray>> PjRtArray::Create(
    PjRtCompatibleClient* client, DType dtype, Shape shape,
    ShardingRef sharding, PjRtBuffers pjrt_buffers,
    std::shared_ptr<const xla::ifrt::PjRtLayout> layout) {
  ABSL_RETURN_IF_ERROR(ValidateArrayCreationInput(client, sharding, pjrt_buffers));
  return tsl::MakeRef<PjRtArray>(client, dtype, std::move(shape),
                                 std::move(sharding), std::move(pjrt_buffers),
                                 std::move(layout));
}

absl::StatusOr<tsl::RCReference<PjRtArray>> PjRtArray::Create(
    PjRtCompatibleClient* client, DType dtype, DynamicShape dynamic_shape,
    ShardingRef sharding, PjRtBuffers pjrt_buffers,
    std::shared_ptr<const xla::PjRtLayout> layout) {
  ABSL_RETURN_IF_ERROR(ValidateArrayCreationInput(client, sharding, pjrt_buffers));
  return tsl::MakeRef<PjRtArray>(client, dtype, std::move(dynamic_shape),
                                 std::move(sharding), std::move(pjrt_buffers),
                                 std::move(layout));
}

absl::StatusOr<tsl::RCReference<PjRtArray>> PjRtArray::Create(
    PjRtCompatibleClient* client, std::shared_ptr<PjRtBuffer> pjrt_buffer,
    bool has_custom_layout) {
  if (pjrt_buffer == nullptr) {
    return InvalidArgument("PjRtBuffer is null");
  }
  ABSL_ASSIGN_OR_RETURN(auto dtype, ToDType(pjrt_buffer->element_type()));
  Shape shape(pjrt_buffer->dimensions());
  ABSL_ASSIGN_OR_RETURN(auto device,
                   client->LookupPjRtDevice(pjrt_buffer->device()));
  auto sharding = SingleDeviceSharding::Create(
      device, MakeMemoryKindFromPjRtBuffer(pjrt_buffer.get()));
  std::shared_ptr<const xla::PjRtLayout> layout;
  if (has_custom_layout) {
    layout = (dtype.kind() == DType::kToken)
                 ? std::make_shared<xla::PjRtLayout>(xla::Layout())
                 : pjrt_buffer->layout();
  }
  return tsl::MakeRef<PjRtArray>(
      client, dtype, std::move(shape), std::move(sharding),
      PjRtBuffers({std::move(pjrt_buffer)}), std::move(layout));
}

absl::StatusOr<ArrayRef> PjRtArray::FullyReplicatedShard(
    ArrayCopySemantics semantics) {
  if (IsDeleted()) {
    return InvalidArgument("Array has already been deleted or donated.");
  }
  if (array_spec_.dtype.kind() != DType::kToken) {
    absl::StatusOr<Shape> shard_shape =
        array_spec_.sharding->GetShardShape(array_spec_.shape);
    if (shard_shape.ok() && *shard_shape != array_spec_.shape) {
      return InvalidArgument(
          "FullyReplicatedShard: Array is not fully replicated: %v",
          array_spec_);
    }
  }
  if (array_spec_.sharding->devices()->AddressableDeviceList()->empty()) {
    return FailedPrecondition(
        "FullyReplicatedShard: Array has no addressable shards.");
  }
  return PjRtArray::Create(client(), GetPjRtBuffer(semantics, 0),
                           /*has_custom_layout=*/(layout_ != nullptr));
}

std::shared_ptr<PjRtBuffer> PjRtArray::GetPjRtBuffer(
    ArrayCopySemantics semantics, int index) const {
  switch (semantics) {
    case ArrayCopySemantics::kAlwaysCopy:
      // TODO(hyeontaek): kAlwaysCopy should clone the buffer, but the PjRt
      // API does not have efficient buffer cloning on the same device.
      return pjrt_buffers_[index];
    case ArrayCopySemantics::kReuseInput:
      return pjrt_buffers_[index];
    case ArrayCopySemantics::kDonateInput:
      // TODO(hyeontaek): We may try std::move(pjrt_buffers_[i]), but this
      // would be unsafe if there is a subsequent access to the buffer.
      return pjrt_buffers_[index];
  }
}

absl::StatusOr<tsl::RCReference<PjRtArray>> PjRtArray::Create(
    PjRtCompatibleClient* client, Shape shape, PjRtBuffers pjrt_buffers,
    bool has_custom_layout) {
  if (pjrt_buffers.empty()) {
    return InvalidArgument("PjRtBuffers must be non-empty.");
  }
  ABSL_ASSIGN_OR_RETURN(MemoryKind memory_kind,
                   GetMemoryKindFromPjRtBuffers(pjrt_buffers));
  ABSL_ASSIGN_OR_RETURN(auto dtype,
                   xla::ifrt::ToDType(pjrt_buffers.front()->element_type()));

  BasicDeviceList::Devices devices;
  devices.reserve(pjrt_buffers.size());
  std::vector<Shape> shapes;
  shapes.reserve(pjrt_buffers.size());

  for (const auto& pjrt_buffer : pjrt_buffers) {
    ABSL_ASSIGN_OR_RETURN(auto device,
                     client->LookupPjRtDevice(pjrt_buffer->device()));
    devices.push_back(device);
    shapes.push_back(Shape(pjrt_buffer->dimensions()));
  }
  auto sharding = ifrt::ConcreteSharding::Create(
      BasicDeviceList::Create(std::move(devices)), memory_kind,
      /*shape=*/shape,
      /*shard_shapes=*/shapes);
  std::shared_ptr<const xla::PjRtLayout> layout;
  if (has_custom_layout) {
    layout = (dtype.kind() == DType::kToken)
                 ? std::make_shared<xla::PjRtLayout>(xla::Layout())
                 : pjrt_buffers.front()->layout();
  }
  return PjRtArray::Create(client, dtype, std::move(shape), std::move(sharding),
                           std::move(pjrt_buffers), std::move(layout));
}

absl::StatusOr<tsl::RCReference<PjRtArray>> PjRtArray::Create(
    PjRtCompatibleClient* client, DynamicShape dynamic_shape,
    PjRtBuffers pjrt_buffers, bool has_custom_layout) {
  if (pjrt_buffers.empty()) {
    return InvalidArgument("PjRtBuffers must be non-empty.");
  }
  ABSL_ASSIGN_OR_RETURN(auto memory_kind,
                   GetMemoryKindFromPjRtBuffers(pjrt_buffers));
  ABSL_ASSIGN_OR_RETURN(auto dtype,
                   xla::ifrt::ToDType(pjrt_buffers.front()->element_type()));

  BasicDeviceList::Devices devices;
  devices.reserve(pjrt_buffers.size());
  std::vector<DynamicShape> dynamic_shapes;
  dynamic_shapes.reserve(pjrt_buffers.size());

  for (const auto& pjrt_buffer : pjrt_buffers) {
    ABSL_ASSIGN_OR_RETURN(auto device,
                     client->LookupPjRtDevice(pjrt_buffer->device()));
    devices.push_back(device);
    ABSL_ASSIGN_OR_RETURN(
        DynamicShape dynamic_shape,
        // Extracts dynamic shape info from the buffers.
        DynamicShape::Create(
            Shape(pjrt_buffer->dimensions()),
            BoundedDynamicShapeTag(pjrt_buffer->is_dynamic_dimension())));
    dynamic_shapes.push_back(std::move(dynamic_shape));
  }
  auto sharding = ifrt::ConcreteSharding::Create(
      BasicDeviceList::Create(std::move(devices)), memory_kind,
      /*dynamic_shape=*/dynamic_shape,
      /*shard_dynamic_shapes=*/dynamic_shapes);
  std::shared_ptr<const xla::PjRtLayout> layout;
  if (has_custom_layout) {
    layout = (dtype.kind() == DType::kToken)
                 ? std::make_shared<xla::PjRtLayout>(xla::Layout())
                 : pjrt_buffers.front()->layout();
  }
  return PjRtArray::Create(client, dtype, std::move(dynamic_shape),
                           std::move(sharding), std::move(pjrt_buffers),
                           std::move(layout));
}

PjRtArray::PjRtArray(PjRtCompatibleClient* client, DType dtype, Shape shape,
                     ShardingRef sharding, PjRtBuffers pjrt_buffers,
                     std::shared_ptr<const xla::PjRtLayout> layout)
    : client_(client),
      array_spec_(ArraySpec{dtype, shape, sharding, layout}),
      pjrt_buffers_(std::move(pjrt_buffers)),
      layout_(layout != nullptr ? PjRtLayout::Create(layout) : nullptr),
      user_context_(UserContextScope::current()) {}

PjRtArray::PjRtArray(PjRtCompatibleClient* client, DType dtype, Shape shape,
                     ShardingRef sharding, PjRtBuffers pjrt_buffers,
                     std::shared_ptr<const xla::ifrt::PjRtLayout> layout)
    : client_(client),
      array_spec_(
          ArraySpec{dtype, shape, sharding,
                    layout != nullptr ? layout->pjrt_layout() : nullptr}),
      pjrt_buffers_(std::move(pjrt_buffers)),
      layout_(layout),
      user_context_(UserContextScope::current()) {}

PjRtArray::PjRtArray(PjRtCompatibleClient* client, DType dtype,
                     DynamicShape dynamic_shape, ShardingRef sharding,
                     PjRtBuffers pjrt_buffers,
                     std::shared_ptr<const xla::PjRtLayout> layout)
    : client_(client),
      array_spec_(ArraySpec{dtype, Shape({}), sharding, layout}),
      dynamic_shape_(std::move(dynamic_shape)),
      pjrt_buffers_(std::move(pjrt_buffers)),
      layout_(layout != nullptr ? PjRtLayout::Create(std::move(layout))
                                : nullptr),
      user_context_(UserContextScope::current()) {}

absl::StatusOr<std::optional<int64_t>> PjRtArray::ByteSize() const {
  if (dynamic_shape_ != std::nullopt) {
    return std::nullopt;
  }
  return xla::ifrt::Layout::ByteSize(array_spec_.dtype, array_spec_.shape,
                                     array_spec_.sharding, layout_);
}

absl::StatusOr<std::vector<ArrayRef>>
PjRtArray::DisassembleIntoSingleDeviceArrays(
    ArrayCopySemantics semantics,
    SingleDeviceShardSemantics single_device_shard_semantics) {
  if (IsDeleted()) {
    return InvalidArgument("Array has already been deleted or donated.");
  }
  if (single_device_shard_semantics == SingleDeviceShardSemantics::kAllShards &&
      !array_spec_.sharding->devices()->IsFullyAddressable()) {
    return InvalidArgument(
        "All shards are requested but the sharding has non-addressable "
        "devices: %v",
        *array_spec_.sharding->devices());
  }
  std::vector<ArrayRef> result;
  result.reserve(
      array_spec_.sharding->devices()->AddressableDeviceList()->size());
  auto visitor = [&](const auto& this_shape) {
    ABSL_ASSIGN_OR_RETURN(
        auto shape_and_shardings,
        array_spec_.sharding->Disassemble(
            this_shape, SingleDeviceShardSemantics::kAddressableShards));
    for (int i = 0; i < shape_and_shardings.size(); ++i) {
      PjRtBuffers buffers;
      buffers.reserve(1);
      buffers.push_back(GetPjRtBuffer(semantics, i));
      ABSL_ASSIGN_OR_RETURN(
          auto array,
          PjRtArray::Create(
              client_, array_spec_.dtype,
              std::move(shape_and_shardings[i].first),
              std::move(shape_and_shardings[i].second), std::move(buffers),
              layout_ != nullptr ? layout_->pjrt_layout() : nullptr));
      result.push_back(std::move(array));
    }
    return absl::OkStatus();
  };
  if (dynamic_shape_ != std::nullopt) {
    ABSL_RETURN_IF_ERROR(visitor(*dynamic_shape_));
  } else {
    ABSL_RETURN_IF_ERROR(visitor(array_spec_.shape));
  }

  return result;
}

tsl::Future<> PjRtArray::CopyToHostBuffer(
    void* data, std::optional<absl::Span<const int64_t>> byte_strides,
    ArrayCopySemantics semantics) {
  if (IsDeleted()) {
    return tsl::Future<>(
        InvalidArgument("Array has already been deleted or donated."));
  }
  if (array_spec_.sharding->devices()->size() != 1) {
    if (array_spec_.sharding->IsFullyReplicated()) {
      absl::StatusOr<ArrayRef> replicated = FullyReplicatedShard(semantics);
      if (!replicated.ok()) {
        return tsl::Future<>(std::move(replicated).status());
      }
      return (*replicated)->CopyToHostBuffer(data, byte_strides, semantics);
    }
    return tsl::Future<>(
        InvalidArgument("Only single-shard is implemented, but got %d",
                        array_spec_.sharding->devices()->size()));
  }

  auto dtype = ToPrimitiveType(array_spec_.dtype);
  if (!dtype.ok()) {
    return tsl::Future<>(std::move(dtype).status());
  }

  PjRtBuffer* pjrt_buffer = pjrt_buffers_.front().get();
  if (*dtype == xla::TOKEN) {
    return pjrt_buffer->GetReadyFuture();
  }

  absl::Span<const int64_t> dims;
  absl::StatusOr<std::vector<int64_t>> logical_dims;
  if (!pjrt_buffer->has_dynamic_dimensions()) {
    dims = array_spec_.shape.dims();
  } else {
    // TODO(b/182461453): This is a blocking call. If we further implemented
    // populating dynamic shape metadata while fetching the literal, we wouldn't
    // need this static approach.
    // TODO(hyeontaek): Clean up this dynamic shape access once we formalize
    // dynamic shape support in IFRT.
    // TODO(b/314805296): Use the new dynamic shape here.
    logical_dims = pjrt_buffer->logical_dimensions();
    if (!logical_dims.ok()) {
      return tsl::Future<>(std::move(logical_dims).status());
    }
    dims = *logical_dims;
  }

  std::unique_ptr<xla::MutableBorrowingLiteral> literal;
  if (byte_strides.has_value()) {
    auto xla_shape =
        MakeShapeWithTrivialByteStrides(*dtype, dims, *byte_strides);
    if (!xla_shape.ok()) {
      return tsl::Future<>(std::move(xla_shape).status());
    }
    literal = std::make_unique<xla::MutableBorrowingLiteral>(
        static_cast<char*>(data), *xla_shape);
  } else {
    auto xla_shape = ShapeUtil::MakeShapeWithDescendingLayout(*dtype, dims);
    literal = std::make_unique<xla::MutableBorrowingLiteral>(
        static_cast<char*>(data), xla_shape);
  }
  auto* literal_ptr = literal.get();
  auto [promise, future] = tsl::MakePromise<>();
  // TODO(hyeontaek): Handle semantics == kDonateInput.
  pjrt_buffer->ToLiteral(literal_ptr)
      .OnReady([literal = std::move(literal),
                promise = std::move(promise)](absl::Status s) mutable {
        promise.Set(std::move(s));
        literal = nullptr;
      });
  return future;
}

// TODO(yashkatariya): Maybe move this to ifrt::Device?
absl::StatusOr<Memory*> GetMemorySpaceFromMemoryKind(
    ifrt::Device* device, ifrt::MemoryKind memory_kind) {
  Memory* memory = nullptr;
  for (Memory* ms : device->Memories()) {
    if (ms->Kind() == memory_kind) {
      memory = ms;
      break;
    }
  }
  if (memory == nullptr) {
    return InvalidArgument(
        "Invalid memory kind: %v; available memory kinds: %s", memory_kind,
        absl::StrJoin(device->Memories(), ", ",
                      [](std::string* out, Memory* m) {
                        absl::StrAppend(out, m->Kind());
                      }));
  }
  return memory;
}

absl::StatusOr<std::shared_ptr<PjRtBuffer>> PjRtArray::CopySinglePjRtBuffer(
    int index, Device* dst_device, std::optional<MemoryKind> dst_memory_kind,
    ArrayCopySemantics semantics) {
  if (index >= pjrt_buffers_.size() || index < 0) {
    return InvalidArgument(
        "Index %d nust be non-negative and less than the number of buffers "
        "(=%d)",
        index, pjrt_buffers_.size());
  }
  if (pjrt_buffers_[index] == nullptr || pjrt_buffers_[index]->IsDeleted()) {
    return InvalidArgument("Array has already been deleted or donated.");
  }
  ABSL_ASSIGN_OR_RETURN(Device * buffer_device,
                   client_->LookupPjRtDevice(pjrt_buffers_[index]->device()));
  bool devices_equal = buffer_device == dst_device;
  bool dst_has_memory_kind = dst_memory_kind.has_value();
  bool memory_kind_equal =
      dst_has_memory_kind &&
      pjrt_buffers_[index]->memory_space()->kind() == dst_memory_kind->value();

  // No need for data transfer.
  if (devices_equal && (!dst_has_memory_kind || memory_kind_equal)) {
    switch (semantics) {
      case ArrayCopySemantics::kAlwaysCopy: {
        ABSL_ASSIGN_OR_RETURN(Memory * memory, GetMemorySpaceFromMemoryKind(
                                              dst_device, *dst_memory_kind));
        PjRtMemory* pjrt_memory = dyn_cast<PjRtMemory>(memory);
        return pjrt_buffers_[index]->CopyToMemorySpace(
            pjrt_memory->pjrt_memory());
      }
      case ArrayCopySemantics::kReuseInput:
        return pjrt_buffers_[index];
      case ArrayCopySemantics::kDonateInput:
        // TODO(hyeontaek): We may try std::move(src_buffer), but this
        // would be unsafe if there is a subsequent access to the buffer.
        return pjrt_buffers_[index];
    }
  } else {
    PjRtCompatibleDevice* pjrt_device =
        dyn_cast<PjRtCompatibleDevice>(dst_device);
    if (!pjrt_device) {
      return InvalidArgument(
          "The destination device is owned by a non-PjRt-compatible client. "
          "To use this Array on the destination device, the Array must be "
          "first fetched to the host and then sent to the destination "
          "device.");
    }
    if (!pjrt_device->IsAddressable()) {
      return InvalidArgument("Cannot copy array to non-addressable device %s",
                             pjrt_device->DebugString());
    }
    PjRtMemorySpace* pjrt_memory_space = nullptr;
    if (dst_has_memory_kind) {
      ABSL_ASSIGN_OR_RETURN(auto memory, GetMemorySpaceFromMemoryKind(
                                        dst_device, *dst_memory_kind));
      PjRtMemory* pjrt_memory = dyn_cast<PjRtMemory>(memory);
      TF_RET_CHECK(pjrt_memory != nullptr);
      pjrt_memory_space = pjrt_memory->pjrt_memory();
    } else {
      ABSL_ASSIGN_OR_RETURN(pjrt_memory_space,
                       pjrt_device->pjrt_device()->default_memory_space());
    }
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<PjRtBuffer> copied_buffer,
        pjrt_buffers_[index]->CopyToMemorySpace(pjrt_memory_space));
    if (semantics == ArrayCopySemantics::kDonateInput) {
      if (memory_kind_equal) {
        pjrt_buffers_[index]->Delete();
      }
    }
    return copied_buffer;
  }
}

absl::StatusOr<ArrayRef> PjRtArray::Copy(
    std::optional<xla::ifrt::DeviceListRef> devices,
    std::optional<xla::ifrt::MemoryKind> memory_kind,
    ArrayCopySemantics semantics) {
  return CopyImpl(std::move(devices), memory_kind, /*donated_dst=*/nullptr,
                  semantics);
}

absl::StatusOr<ArrayRef> PjRtArray::CopyWithDonatedDst(
    PjRtArray* donated_dst, ArrayCopySemantics semantics) {
  return CopyImpl(donated_dst->sharding().devices(),
                  donated_dst->sharding().memory_kind(), donated_dst,
                  semantics);
}

absl::StatusOr<ArrayRef> PjRtArray::CopyImpl(
    std::optional<xla::ifrt::DeviceListRef> devices,
    std::optional<xla::ifrt::MemoryKind> memory_kind, PjRtArray* donated_dst,
    ArrayCopySemantics semantics) {
  if (IsDeleted()) {
    return InvalidArgument("Array has already been deleted or donated.");
  }
  if (donated_dst != nullptr && donated_dst->IsDeleted()) {
    return FailedPrecondition(
        "Destination array has already been deleted or donated.");
  }
  ABSL_ASSIGN_OR_RETURN(auto new_sharding,
                   sharding().WithDeviceAssignment(devices, memory_kind));
  if (new_sharding->devices()->size() !=
      array_spec_.sharding->devices()->size()) {
    return InvalidArgument(
        "Resharding to a different number of devices: %d; expected %d",
        new_sharding->devices()->size(),
        array_spec_.sharding->devices()->size());
  }
  // TODO(hyeontaek): We should have an equivalence test for sharding that
  // permits device changes and nothing else.
  PjRtBuffers buffers;
  buffers.reserve(pjrt_buffers_.size());
  TF_RET_CHECK(!new_sharding->devices()->empty());
  TF_RET_CHECK(donated_dst == nullptr ||
               pjrt_buffers_.size() == donated_dst->pjrt_buffers_.size());

  const MemoryKind& sharding_memory_kind = new_sharding->memory_kind();
  // `pjrt_buffers_` holds only the shards on addressable devices, in the order
  // of the addressable device list, so the destination devices must be taken
  // from the addressable device list as well.
  const absl::Span<Device* const> new_sharding_devices =
      new_sharding->devices()->AddressableDeviceList()->devices();
  if (new_sharding_devices.size() != pjrt_buffers_.size()) {
    return InvalidArgument(
        "Cannot copy array to a device list with a different number of "
        "addressable devices: %d; expected %d",
        new_sharding_devices.size(), pjrt_buffers_.size());
  }
  PjRtCompatibleClient* new_client = nullptr;
  for (int i = 0; i < pjrt_buffers_.size(); ++i) {
    std::shared_ptr<PjRtBuffer> copied_buffer;
    if (donated_dst != nullptr) {
      ABSL_ASSIGN_OR_RETURN(copied_buffer, pjrt_buffers_[i]->CopyToMemorySpace(
                                          donated_dst->pjrt_buffers_[i].get()));
    } else {
      ABSL_ASSIGN_OR_RETURN(copied_buffer,
                       CopySinglePjRtBuffer(i, new_sharding_devices[i],
                                            sharding_memory_kind, semantics));
    }
    buffers.push_back(std::move(copied_buffer));
    if (new_client == nullptr) {
      PjRtCompatibleDevice* pjrt_device =
          dyn_cast<PjRtCompatibleDevice>(new_sharding_devices[i]);
      if (pjrt_device != nullptr) {
        new_client = dyn_cast<PjRtCompatibleClient>(pjrt_device->client());
      }
    }
  }
  if (donated_dst != nullptr) {
    donated_dst->Delete();
    if (semantics == ArrayCopySemantics::kDonateInput) {
      Delete();
    }
  }
  if (new_client == nullptr) {
    new_client = client_;
  }
  std::shared_ptr<const xla::PjRtLayout> layout =
      layout_ != nullptr ? layout_->pjrt_layout() : nullptr;
  // If a copy has happened across clients or across different memory spaces,
  // the layout of a new buffer may be different from that of the original
  // buffer. Refreshing the custom layout using the new buffer layout makes sure
  // that `PjRtArray` tracks a valid custom layout.
  if (layout != nullptr &&
      (client_ != new_client ||
       array_spec_.sharding->memory_kind() != sharding_memory_kind)) {
    layout = buffers.front()->layout();
  }
  if (dynamic_shape_ != std::nullopt) {
    return PjRtArray::Create(new_client, array_spec_.dtype, *dynamic_shape_,
                             std::move(new_sharding), std::move(buffers),
                             std::move(layout));
  }
  return PjRtArray::Create(new_client, array_spec_.dtype, array_spec_.shape,
                           std::move(new_sharding), std::move(buffers),
                           std::move(layout));
}

tsl::Future<> PjRtArray::GetReadyFuture() const {
  if (IsDeleted()) {
    // Match `PjRtBuffer::GetReadyFuture()`'s error message, which JAX relies on
    // to translate deleted/donated buffer errors in `AwaitBuffersReady()`.
    return tsl::Future<>(InvalidArgument(
        "GetReadyFuture() called on deleted or donated buffer"));
  }
  if (pjrt_buffers_.size() == 1) {
    return pjrt_buffers_.front()->GetReadyFuture();
  }
  std::vector<tsl::Future<>> futures;
  futures.reserve(pjrt_buffers_.size());
  for (auto& buf : pjrt_buffers_) {
    futures.push_back(buf->GetReadyFuture());
  }
  return JoinFutures(absl::MakeSpan(futures));
}

tsl::Future<> PjRtArray::Delete() {
  for (auto& buffer : pjrt_buffers_) {
    if (buffer != nullptr) {
      buffer->Delete();
    }
  }
  is_deleted_ = true;
  // TODO(hyeontaek): Return a correct future.
  return tsl::Future<>(absl::OkStatus());
}

bool PjRtArray::IsDeleted() const {
  if (is_deleted_) {
    return true;
  }
  for (const auto& buffer : pjrt_buffers_) {
    if (buffer == nullptr || buffer->IsDeleted()) {
      return true;
    }
  }
  return false;
}

std::string PjRtArray::DebugString() const {
  std::shared_ptr<const xla::PjRtLayout> layout_ptr = pjrt_layout();
  if (layout_ptr == nullptr) {
    absl::StatusOr<std::shared_ptr<const xla::PjRtLayout>> default_layout =
        [&]() -> absl::StatusOr<std::shared_ptr<const xla::PjRtLayout>> {
      ABSL_ASSIGN_OR_RETURN(xla::ifrt::Shape shard_shape,
                       array_spec_.sharding->GetShardShape(array_spec_.shape));
      return client_->GetDefaultPjRtLayout(
          array_spec_.dtype, shard_shape.dims(),
          array_spec_.sharding->devices()->devices().front(),
          array_spec_.sharding->memory_kind());
    }();
    if (default_layout.ok()) {
      layout_ptr = *std::move(default_layout);
    }
  }
  std::string layout_str =
      layout_ptr != nullptr ? layout_ptr->ToString() : "<unknown>";

  return absl::StrFormat(
      "PjRtArray(dtype=%v; shape=%s; sharding=%v; layout=%s)",
      array_spec_.dtype,
      dynamic_shape_ != std::nullopt ? absl::StrCat(*dynamic_shape_)
                                     : absl::StrCat(array_spec_.shape),
      array_spec_.sharding, layout_str);
}

absl_nullable std::shared_ptr<const xla::PjRtLayout> PjRtArray::pjrt_layout()
    const {
  if constexpr (tsl::kIsDebugBuild) {
    if (!IsDeleted()) {
      for (int i = 1; i < pjrt_buffers_.size(); ++i) {
        std::shared_ptr<const xla::PjRtLayout> layout_i =
            pjrt_buffers_[i]->layout();
        DCHECK(*pjrt_buffers_[0]->layout() == *layout_i)
            << "PjRtArray has mismatched layouts across shards! "
            << "shard 0: " << pjrt_buffers_[0]->layout()->ToString()
            << ", shard " << i << ": " << layout_i->ToString();
      }
    }
  }
  if (layout_ == nullptr) {
    return nullptr;
  }
  return layout_->pjrt_layout();
}

LayoutRef PjRtArray::layout() const { return layout_; }

}  // namespace ifrt
}  // namespace xla
