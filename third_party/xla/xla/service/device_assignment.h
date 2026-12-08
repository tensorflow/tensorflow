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

#ifndef XLA_SERVICE_DEVICE_ASSIGNMENT_H_
#define XLA_SERVICE_DEVICE_ASSIGNMENT_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "absl/base/call_once.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/status/statusor.h"
#include "xla/array2d.h"
#include "xla/runtime/device_id.h"
#include "xla/runtime/logical_device_id.h"
#include "xla/xla_data.pb.h"

namespace xla {

// Class that represents the device assignment for a set of XLA replicated
// computations. Rows are replicas and columns are computations.
// For R replicas and C computations, R * C devices are required
// execute the computation in parallel. The assigned device ids can be accessed
// by assignment(replica, computation).
class DeviceAssignment : public Array2D<int64_t> {
 public:
  DeviceAssignment() = default;
  DeviceAssignment(int replica_count, int computation_count)
      : Array2D<int64_t>(replica_count, computation_count, -1) {
    CHECK_GT(replica_count, 0);
    CHECK_GT(computation_count, 0);
  }

  int replica_count() const { return height(); }
  int computation_count() const { return width(); }

  // Deprecated alias for LogicalDeviceId. Prefer xla::LogicalDeviceId in new
  // code.
  using LogicalID = LogicalDeviceId;

  int64_t DeviceId(int replica, int computation) const {
    return (*this)(replica, computation);
  }
  // Finds the (replica ID, computation ID) pair for the given device.
  absl::StatusOr<LogicalDeviceId> LogicalIdForDevice(
      GlobalDeviceId device_id) const;
  // Finds the replica ID for the given device.
  absl::StatusOr<int> ReplicaIdForDevice(GlobalDeviceId device_id) const;
  // Finds the partition ID for the given device.
  absl::StatusOr<int> PartitionIdForDevice(GlobalDeviceId device_id) const;
  // Returns a map from device ID to logical ID. Querying this map is much more
  // efficient than `LogicalIdForDevice` if queried repeatedly.
  absl::flat_hash_map<GlobalDeviceId, LogicalDeviceId> GetDeviceToLogicalIdMap()
      const;

  // Returns true if the device assignment is iota.
  // Iota means assignment(r, c) == r * computation_count() + c.
  bool IsIota() const;

  // Returns true if all devices in the assignment are equal to `val`.
  bool IsAll(int64_t val) const;

  // Protocol buffer serialization and deserialization.
  void Serialize(DeviceAssignmentProto* proto) const;

  // Return a std::unique_ptr<DeviceAssignment> instead of a DeviceAssignment
  // directly because one of the supported TF platforms (mac) does not compile
  // due to a absl::StatusOr of an incomplete type (DeviceAssignment).
  static absl::StatusOr<std::unique_ptr<DeviceAssignment>> Deserialize(
      const DeviceAssignmentProto& proto);

  std::string ToString() const;

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const DeviceAssignment& assignment) {
    return sink.Append(assignment.ToString());
  }
};

// The executing device's position within the executable's device assignment.
// For example, in the assignment [[9, 4, 8], [3, 6, 7]], device 7 is in
// replica 1, partition 2, out of 2 replicas and 3 partitions.
class DevicePlacement {
 public:
  struct Coordinates {
    int replica_id;
    int partition_id;
    int replica_count;
    int partition_count;
  };

  // The assignment must outlive this placement.
  DevicePlacement(const DeviceAssignment& assignment, GlobalDeviceId device_id,
                  std::optional<LogicalDeviceId> logical_id)
      : assignment_(&assignment),
        device_id_(device_id),
        logical_id_(logical_id) {}

  DevicePlacement(DevicePlacement&& other) noexcept;
  DevicePlacement& operator=(DevicePlacement&& other) noexcept;

  // The cache is thread-safe and is initialized once, on the first call.
  // It stores coordinates or an error. A matching logical ID skips the scan.
  const absl::StatusOr<Coordinates>& GetCoordinates() const;

 private:
  absl::StatusOr<Coordinates> ResolveCoordinates() const;

  const DeviceAssignment* assignment_;
  GlobalDeviceId device_id_;
  std::optional<LogicalDeviceId> logical_id_;
  // Moving preserves a completed lookup. The once_flag itself must be reset.
  mutable std::optional<absl::once_flag> once_{std::in_place};
  mutable std::optional<absl::StatusOr<Coordinates>> coordinates_;
};

}  // namespace xla

#endif  // XLA_SERVICE_DEVICE_ASSIGNMENT_H_
