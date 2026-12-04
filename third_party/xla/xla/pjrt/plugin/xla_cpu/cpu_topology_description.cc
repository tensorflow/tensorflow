/* Copyright 2024 The OpenXLA Authors.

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

#include "xla/pjrt/plugin/xla_cpu/cpu_topology_description.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/pjrt/host_memory_spaces.h"
#include "xla/pjrt/pjrt_common.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_device_description.h"
#include "xla/pjrt/pjrt_device_dimensions.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/pjrt_topology_description_registry.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_device_description.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_topology.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_topology.pb.h"
#include "xla/primitive_util.h"
#include "xla/runtime/device_id.h"
#include "xla/service/computation_placer.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/lib/strings/proto_serialization.h"
#include "xla/util.h"
#include "tsl/platform/fingerprint.h"

namespace xla {

REGISTER_PJRT_TOPOLOGY_DESERIALIZER(
    Cpu, xla::CpuId(), xla::CpuName(),
    [](const xla::PjRtTopologyDescriptionProto& proto) {
      return CpuTopologyDescription::FromProto(proto);
    });

/*static*/ PjRtPlatformId CpuPlatformId() { return xla::CpuId(); }

/*static*/ absl::string_view CpuPlatformName() { return xla::CpuName(); }

/*static*/ absl::string_view CpuPlatformVersion() { return xla::CpuName(); }

CpuTopologyDescription::CpuTopologyDescription(
    PjRtPlatformId platform_id, absl::string_view platform_name,
    absl::string_view platform_version, const CpuTopology& cpu_topology,
    bool enable_swap_memory_space)
    : platform_id_(platform_id),
      platform_name_(platform_name),
      platform_version_(platform_version),
      cpu_topology_(cpu_topology),
      enable_swap_memory_space_(enable_swap_memory_space) {}

absl::StatusOr<Layout> CpuTopologyDescription::GetDefaultLayout(
    PrimitiveType element_type, absl::Span<const int64_t> dims) const {
  if (!primitive_util::IsArrayType(element_type)) {
    return InvalidArgument("Element type %s does not support layout",
                           PrimitiveType_Name(element_type));
  }
  Shape shape = ShapeUtil::MakeShape(element_type, dims);
  Layout layout = LayoutUtil::GetWithDefaultLayout(shape).layout();
  // `GetWithDefaultLayout` returns a padded layout for sub-byte types since the
  // notion of "default" is context dependent and in this case means the default
  // for literals for historical reasons. Because of this, we need to manually
  // populate the `element_size_in_bits` for sub-byte types here.
  if (primitive_util::IsSubByteNonPredType(element_type)) {
    layout.set_element_size_in_bits(primitive_util::BitWidth(element_type));
  }
  return layout;
}

absl::StatusOr<int> CpuTopologyDescription::GetMemorySpaceKindForShape(
    const Shape& shape) const {
  if (shape.has_layout()) {
    if (shape.layout().memory_space() == Layout::kHostMemorySpace) {
      return PinnedHostMemorySpace::kKindId;
    }
    if (shape.layout().memory_space() == Layout::kUnpinnedHostMemorySpace) {
      return UnpinnedHostMemorySpace::kKindId;
    }
  }
  return CpuDeviceMemorySpace::kKindId;
}

absl::StatusOr<absl::string_view> CpuTopologyDescription::KindIdToKind(
    int kind) const {
  if (kind == PinnedHostMemorySpace::kKindId) {
    return PinnedHostMemorySpace::kKind;
  }
  if (kind == UnpinnedHostMemorySpace::kKindId) {
    return UnpinnedHostMemorySpace::kKind;
  }
  if (kind == CpuDeviceMemorySpace::kKindId) {
    return CpuDeviceMemorySpace::kKind;
  }
  if (kind == SwapMemorySpace::kKindId) {
    return SwapMemorySpace::kKind;
  }
  return absl::InvalidArgumentError(
      absl::StrCat("Unknown memory kind ID: ", kind));
}

absl::Span<const int> CpuTopologyDescription::GetMemorySpaceKindIds() const {
  if (enable_swap_memory_space_) {
    static const int kCpuMemorySpaceKindIdsWithSwap[] = {
        CpuDeviceMemorySpace::kKindId, PinnedHostMemorySpace::kKindId,
        UnpinnedHostMemorySpace::kKindId, SwapMemorySpace::kKindId};
    return absl::MakeConstSpan(kCpuMemorySpaceKindIdsWithSwap);
  }
  static const int kCpuMemorySpaceKindIds[] = {
      CpuDeviceMemorySpace::kKindId, PinnedHostMemorySpace::kKindId,
      UnpinnedHostMemorySpace::kKindId};
  return absl::MakeConstSpan(kCpuMemorySpaceKindIds);
}

bool CpuTopologyDescription::IsMemorySpaceOnCpu(
    int memory_space_kind_id) const {
  // Swap buffers are transfer-only and do not expose a contiguous host pointer
  // for `PjRtBuffer::IsOnCpu()` zero-copy / direct host-access paths.
  return memory_space_kind_id != SwapMemorySpace::kKindId;
}

absl::StatusOr<xla::Shape>
CpuTopologyDescription::MakeCanonicalShapeForMemorySpace(
    int memory_space_kind_id, xla::Shape shape,
    const xla::Layout* layout) const {
  return MakeDefaultCpuBufferShape(std::move(shape), layout);
}

absl::StatusOr<uint64_t> CpuTopologyDescription::Fingerprint() const {
  CpuTopologyProto proto = cpu_topology_.ToProto();
  // Exclude `process_index` so homogeneous workers in a multi-process CPU job
  // compute the same topology fingerprint.
  for (CpuTopologyProto::CpuDevice& device : *proto.mutable_cpu_devices()) {
    device.clear_process_index();
  }
  std::string result;
  if (!tsl::SerializeToStringDeterministic(proto, &result)) {
    return absl::InternalError("Failed to serialize cpu_topology");
  }
  return tsl::Fingerprint64(result);
}

absl::StatusOr<std::pair<ProcessId, int>>
CpuTopologyDescription::ProcessIdAndIndexOnProcessForLogicalDeviceOfDefaultType(
    GlobalDeviceId device_id) const {
  if (device_id.value() < 0 ||
      device_id.value() >= cpu_topology_.devices().size()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Invalid device id: ", device_id.value(), ", valid range: [0, ",
        cpu_topology_.devices().size(), ")"));
  }
  const auto& device = cpu_topology_.devices()[device_id.value()];
  return std::make_pair(ProcessId(device.process_id), device.local_device_id);
}

absl::StatusOr<std::pair<PjRtDeviceDimensions, int32_t>>
CpuTopologyDescription::ChipCoordAndCoreIndexForLogicalDeviceOfDefaultType(
    GlobalDeviceId device_id) const {
  return std::make_pair(PjRtDeviceDimensions{0, 0, device_id.value()}, 0);
}

std::vector<std::unique_ptr<const PjRtDeviceDescription>>
CpuTopologyDescription::DeviceDescriptions() const {
  std::vector<std::unique_ptr<const PjRtDeviceDescription>> devices;
  devices.reserve(cpu_topology_.number_of_devices());
  for (const CpuTopology::CpuDevice& device : cpu_topology_.devices()) {
    devices.push_back(std::make_unique<CpuDeviceDescription>(
        device.process_id, device.local_device_id));
  }
  return devices;
}

absl::StatusOr<xla::PjRtTopologyDescriptionProto>
CpuTopologyDescription::ToProto() const {
  PjRtTopologyDescriptionProto proto;
  proto.set_platform_id(platform_id());
  proto.set_platform_name(platform_name());
  proto.set_platform_version(platform_version());
  proto.set_is_subslice_topology(is_subslice_topology());

  CpuTopologyProto cpu_topology_proto = cpu_topology_.ToProto();
  proto.mutable_platform_specific_topology()->PackFrom(cpu_topology_proto);
  return proto;
}

absl::StatusOr<DeviceAssignment>
CpuTopologyDescription::GetDefaultDeviceAssignment(
    int process_index, int num_replicas,
    std::optional<int> num_replicas_per_slice, int num_partitions,
    const MultiSliceConfig* multi_slice_config) const {
  if (num_replicas_per_slice.has_value() || multi_slice_config) {
    return absl::UnimplementedError(
        "Multi-slice GetDefaultDeviceAssignment is not supported.");
  }
  auto device_descriptions = DeviceDescriptions();
  if (num_partitions * num_replicas <= device_descriptions.size()) {
    xla::DeviceAssignment assignment(num_replicas, num_partitions);
    for (int i = 0; i < num_replicas; ++i) {
      for (int j = 0; j < num_partitions; ++j) {
        assignment(i, j) = device_descriptions.at(i * num_partitions + j)->id();
      }
    }
    return assignment;
  }
  ComputationPlacer computation_placer;
  return computation_placer.AssignDevices(num_replicas, num_partitions);
}

absl::StatusOr<std::unique_ptr<CpuTopologyDescription>>
CpuTopologyDescription::FromProto(
    const xla::PjRtTopologyDescriptionProto& proto) {
  if (proto.platform_id() != xla::CpuId() &&
      proto.platform_name() != xla::CpuName()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The platform is not a CPU platform. platform_id: ",
        proto.platform_id(), ", platform_name: ", proto.platform_name()));
  }

  if (!proto.platform_specific_topology().Is<CpuTopologyProto>()) {
    return absl::InvalidArgumentError(
        "The platform_specific_topology is not a CpuTopologyProto.");
  }
  CpuTopologyProto cpu_topology_proto;
  if (!proto.platform_specific_topology().UnpackTo(&cpu_topology_proto)) {
    return absl::InvalidArgumentError(
        "Failed to unpack CpuTopologyProto from platform_specific_topology "
        "Any.");
  }
  ABSL_ASSIGN_OR_RETURN(auto cpu_topology,
                   CpuTopology::FromProto(cpu_topology_proto));
  return std::make_unique<CpuTopologyDescription>(
      proto.platform_id(), proto.platform_name(), proto.platform_version(),
      *cpu_topology);
}

absl::StatusOr<xla::Shape> MakeDefaultCpuBufferShape(
    xla::Shape shape, const xla::Layout* layout) {
  if (shape.IsToken()) {
    if (layout != nullptr) {
      return absl::InvalidArgumentError(
          "Layout is not supported for token shapes.");
    }
    return shape;
  }
  if (!shape.IsArray()) {
    return InvalidArgument(
        "MakeDefaultCpuBufferShape only supports array or token shapes, got %s",
        shape.ToString());
  }
  shape.clear_layout();
  xla::LayoutUtil::SetToDefaultLayout(&shape);
  ABSL_RETURN_IF_ERROR(xla::ShapeUtil::ValidateShape(shape));
  if (layout != nullptr) {
    ABSL_RETURN_IF_ERROR(xla::LayoutUtil::ValidateLayoutForShape(*layout, shape));
    shape.mutable_layout()->mutable_minor_to_major()->assign(
        layout->minor_to_major().begin(), layout->minor_to_major().end());
  }
  auto element_type = shape.element_type();
  if (primitive_util::IsSubByteNonPredType(element_type)) {
    shape.mutable_layout()->set_element_size_in_bits(
        primitive_util::BitWidth(element_type));
  }
  if (layout != nullptr) {
    xla::Layout canonical_input = *layout;
    if (canonical_input.element_size_in_bits() == 0 &&
        primitive_util::IsSubByteNonPredType(element_type)) {
      canonical_input.set_element_size_in_bits(
          primitive_util::BitWidth(element_type));
    }
    if (canonical_input != shape.layout()) {
      return absl::UnimplementedError(absl::StrCat(
          "Unsupported layout used for PjRt CPU buffers: ", layout->ToString(),
          " (original) vs. ", shape.ToString(), " (canonicalized)"));
    }
  }
  return shape;
}

}  // namespace xla
