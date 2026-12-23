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
#ifndef XLA_PJRT_GPU_SE_GPU_TOPOLOGY_DESCRIPTION_H_
#define XLA_PJRT_GPU_SE_GPU_TOPOLOGY_DESCRIPTION_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/pjrt/pjrt_common.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_device_description.h"
#include "xla/pjrt/pjrt_device_dimensions.h"
#include "xla/pjrt/proto/topology_description.pb.h"
#include "xla/pjrt/se/pjrt_stream_executor_device_description.h"
#include "xla/service/gpu_topology.h"
#include "xla/stream_executor/device_description.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {

class StreamExecutorGpuTopologyDescription : public PjRtTopologyDescription {
 public:
  StreamExecutorGpuTopologyDescription(
      const PjRtPlatformId platform_id, const absl::string_view platform_name,
      const absl::string_view platform_version,
      std::shared_ptr<const GpuTopology> gpu_topology,
      const absl::flat_hash_map<std::string, PjRtDeviceAttribute>& attributes =
          {},
      std::optional<stream_executor::GpuTargetConfigProto> target_config =
          std::nullopt)
      : platform_id_(platform_id),
        platform_name_(platform_name),
        platform_version_(platform_version),
        gpu_topology_(std::move(gpu_topology)),
        attributes_(attributes),
        target_config_(std::move(target_config)) {
    CHECK(gpu_topology_ != nullptr);
  }

  // Legacy overload that derives `platform_version` from `gpu_topology`.
  // Prefer the constructor above, which decouples the software version
  // (e.g. "cuda 12030") from the GPU model stored in `GpuTopology`.
  // TODO(b/576193442): Remove once all callers pass `platform_version`.
  StreamExecutorGpuTopologyDescription(
      const PjRtPlatformId platform_id, const absl::string_view platform_name,
      std::shared_ptr<const GpuTopology> gpu_topology,
      const absl::flat_hash_map<std::string, PjRtDeviceAttribute>& attributes =
          {},
      std::optional<stream_executor::GpuTargetConfigProto> target_config =
          std::nullopt)
      // `gpu_topology` is intentionally copied (not moved) into the delegated
      // call, as argument evaluation order is unspecified.
      : StreamExecutorGpuTopologyDescription(
            platform_id, platform_name,
            gpu_topology != nullptr ? gpu_topology->platform_version() : "",
            gpu_topology, attributes, std::move(target_config)) {}

  bool operator==(const StreamExecutorGpuTopologyDescription& other) const {
    return this->platform_id() == other.platform_id() &&
           this->platform_name() == other.platform_name() &&
           this->platform_version() == other.platform_version() &&
           this->gpu_topology() == other.gpu_topology();
  }

  PjRtPlatformId platform_id() const override { return platform_id_; }

  absl::string_view platform_name() const override { return platform_name_; }

  absl::string_view platform_version() const override {
    return platform_version_;
  }

  static void SetupDeviceDescription(
      PjRtStreamExecutorDeviceDescription& description,
      const std::string& device_vendor, const std::string& compute_capability,
      int core_count, int64_t device_memory_bytes_limit,
      int64_t shared_memory_per_block_optin, int partition_index,
      const std::string& fabric_uuid);

  std::vector<std::unique_ptr<const PjRtDeviceDescription>> DeviceDescriptions()
      const override;

  const GpuTopology& gpu_topology() const { return *gpu_topology_; }
  const GpuTopology* gpu_topology_ptr() const { return gpu_topology_.get(); }

  // No subslice is supported.
  bool is_subslice_topology() const override { return false; }

  absl::StatusOr<int> ProcessCount() const override {
    return gpu_topology_->number_of_hosts();
  }

  absl::StatusOr<int> ChipsPerProcess() const override {
    return gpu_topology_->num_devices_per_host();
  }

  absl::StatusOr<int> CoreCountOfDefaultTypePerChip() const override {
    return 1;
  }

  absl::StatusOr<int> LogicalDeviceCountOfDefaultTypePerChip() const override {
    return 1;
  }

  absl::StatusOr<std::pair<ProcessId, int>>
  ProcessIdAndIndexOnProcessForLogicalDeviceOfDefaultType(
      GlobalDeviceId device_id) const override;

  absl::StatusOr<std::pair<PjRtDeviceDimensions, int32_t>>
  ChipCoordAndCoreIndexForLogicalDeviceOfDefaultType(
      GlobalDeviceId device_id) const override;

  absl::StatusOr<uint64_t> Fingerprint() const override;

  const std::optional<stream_executor::GpuTargetConfigProto>& target_config()
      const {
    return target_config_;
  }

  bool confidential_computing_enabled() const {
    if (target_config_.has_value()) {
      return target_config_->gpu_device_info().confidential_computing_enabled();
    }
    if (gpu_topology_ != nullptr && gpu_topology_->has_gpu_target_config()) {
      return gpu_topology_->gpu_target_config()
          .device_description.confidential_computing_enabled();
    }
    return false;
  }

  // Returns vendor specific attributes about the topology.
  const absl::flat_hash_map<std::string, PjRtDeviceAttribute>& Attributes()
      const override {
    return attributes_;
  }

  absl::StatusOr<Layout> GetDefaultLayout(
      PrimitiveType element_type,
      absl::Span<const int64_t> dims) const override;

  absl::StatusOr<xla::Shape> MakeCanonicalShapeForMemorySpace(
      int memory_space_kind_id, xla::Shape shape,
      const xla::Layout* layout) const override;

  absl::Span<const int> GetMemorySpaceKindIds() const override;

  absl::StatusOr<PjRtDeviceDimensions> ChipBounds() const override;

  absl::StatusOr<xla::PjRtTopologyDescriptionProto> ToProto() const override;

  static absl::StatusOr<std::unique_ptr<StreamExecutorGpuTopologyDescription>>
  FromProto(const xla::PjRtTopologyDescriptionProto& proto);

  absl::StatusOr<DeviceAssignment> GetDefaultDeviceAssignment(
      int process_index, int num_replicas,
      std::optional<int> num_replicas_per_slice, int num_partitions,
      const MultiSliceConfigInterface* multi_slice_config) const override;

  absl::StatusOr<int> GetMemorySpaceKindForShape(
      const xla::Shape& shape) const override;

  bool IsMemorySpaceOnCpu(int memory_space_kind_id) const override;

 private:
  std::unique_ptr<PjRtStreamExecutorDeviceDescription> CreateDeviceDescription(
      int device_id) const;

  const PjRtPlatformId platform_id_;
  const std::string platform_name_;
  // Software version, distinct from the GPU model in GpuTopology.
  const std::string platform_version_;
  std::shared_ptr<const GpuTopology> gpu_topology_;
  absl::flat_hash_map<std::string, xla::PjRtDeviceAttribute> attributes_;
  std::optional<stream_executor::GpuTargetConfigProto> target_config_;
};
}  // namespace xla

#endif  // XLA_PJRT_GPU_SE_GPU_TOPOLOGY_DESCRIPTION_H_
