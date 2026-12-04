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

#ifndef XLA_PJRT_PLUGIN_XLA_CPU_CPU_TOPOLOGY_DESCRIPTION_H_
#define XLA_PJRT_PLUGIN_XLA_CPU_CPU_TOPOLOGY_DESCRIPTION_H_

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/layout.h"
#include "xla/pjrt/pjrt_common.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_device_description.h"
#include "xla/pjrt/pjrt_device_dimensions.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_topology.h"
#include "xla/runtime/device_id.h"
#include "xla/shape.h"

namespace xla {

class Shape;

class CpuTopologyDescription : public PjRtTopologyDescription {
 public:
  CpuTopologyDescription(PjRtPlatformId platform_id,
                         absl::string_view platform_name,
                         absl::string_view platform_version,
                         const CpuTopology& cpu_topology,
                         bool enable_swap_memory_space = false);

  explicit CpuTopologyDescription(const CpuTopology& cpu_topology);

  CpuTopologyDescription(const CpuTopologyDescription&) = default;
  CpuTopologyDescription& operator=(const CpuTopologyDescription&) = default;
  CpuTopologyDescription(CpuTopologyDescription&&) = default;
  CpuTopologyDescription& operator=(CpuTopologyDescription&&) = default;

  bool operator==(const CpuTopologyDescription& other) const {
    return this->platform_id() == other.platform_id() &&
           this->platform_name() == other.platform_name() &&
           this->platform_version() == other.platform_version() &&
           this->cpu_topology() == other.cpu_topology() &&
           this->enable_swap_memory_space() == other.enable_swap_memory_space();
  }

  PjRtPlatformId platform_id() const override { return platform_id_; }

  absl::string_view platform_name() const override { return platform_name_; }

  absl::string_view platform_version() const override {
    return platform_version_;
  }

  std::vector<std::unique_ptr<const PjRtDeviceDescription>> DeviceDescriptions()
      const override;

  const CpuTopology& cpu_topology() const { return cpu_topology_; }
  const CpuTopology* cpu_topology_ptr() const { return &cpu_topology_; }

  bool enable_swap_memory_space() const { return enable_swap_memory_space_; }

  // No subslice is supported.
  bool is_subslice_topology() const override { return false; }

  // TODO(b/319478189): We support multi-host CPU computations and should
  // correctly report process count.
  absl::StatusOr<int> ProcessCount() const override { return 1; }

  absl::StatusOr<int> ChipsPerProcess() const override {
    return cpu_topology_.number_of_devices();
  }

  absl::StatusOr<int> LogicalDeviceCountOfDefaultTypePerChip() const override {
    return 1;
  }

  absl::StatusOr<int> CoreCountOfDefaultTypePerChip() const override {
    return 1;
  }

  absl::StatusOr<uint64_t> Fingerprint() const override;

  absl::StatusOr<std::pair<ProcessId, int>>
  ProcessIdAndIndexOnProcessForLogicalDeviceOfDefaultType(
      GlobalDeviceId device_id) const override;

  absl::StatusOr<std::pair<PjRtDeviceDimensions, int32_t>>
  ChipCoordAndCoreIndexForLogicalDeviceOfDefaultType(
      GlobalDeviceId device_id) const override;

  // Returns vendor specific attributes about the topology.
  const absl::flat_hash_map<std::string, PjRtDeviceAttribute>& Attributes()
      const override {
    return attributes_;
  }

  absl::StatusOr<int> GetMemorySpaceKindForShape(
      const Shape& shape) const override;

  absl::StatusOr<absl::string_view> KindIdToKind(int kind) const;

  absl::Span<const int> GetMemorySpaceKindIds() const override;

  absl::StatusOr<Layout> GetDefaultLayout(
      PrimitiveType element_type,
      absl::Span<const int64_t> dims) const override;

  absl::StatusOr<xla::Shape> MakeCanonicalShapeForMemorySpace(
      int memory_space_kind_id, xla::Shape shape,
      const xla::Layout* layout) const override;

  absl::StatusOr<xla::PjRtTopologyDescriptionProto> ToProto() const override;

  static absl::StatusOr<std::unique_ptr<CpuTopologyDescription>> FromProto(
      const xla::PjRtTopologyDescriptionProto& proto);

  absl::StatusOr<DeviceAssignment> GetDefaultDeviceAssignment(
      int process_index, int num_replicas,
      std::optional<int> num_replicas_per_slice, int num_partitions,
      const MultiSliceConfig* multi_slice_config) const override;

  bool IsMemorySpaceOnCpu(int memory_space_kind_id) const override;

 private:
  const PjRtPlatformId platform_id_;
  const std::string platform_name_;
  const std::string platform_version_;
  const CpuTopology cpu_topology_;
  absl::flat_hash_map<std::string, xla::PjRtDeviceAttribute> attributes_;

  // Whether the "swap" memory space is enabled for this topology.
  bool enable_swap_memory_space_;
};

absl::StatusOr<xla::Shape> MakeDefaultCpuBufferShape(xla::Shape shape,
                                                     const xla::Layout* layout);

PjRtPlatformId CpuPlatformId();
absl::string_view CpuPlatformName();
absl::string_view CpuPlatformVersion();

}  // namespace xla

#endif  // XLA_PJRT_PLUGIN_XLA_CPU_CPU_TOPOLOGY_DESCRIPTION_H_
