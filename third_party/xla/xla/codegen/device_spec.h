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

#ifndef XLA_CODEGEN_DEVICE_SPEC_H_
#define XLA_CODEGEN_DEVICE_SPEC_H_

#include <cstdint>
#include <variant>

#include "xla/stream_executor/device_description.h"
#include "xla/tsl/platform/logging.h"

namespace xla {

struct CpuDeviceSpec {
  // Maximum bit width (0, 32, 64, or 128) for which the target CPU lowers a
  // naturally aligned monotonic atomic load and store directly without a
  // cmpxchg loop or runtime helper call.
  int64_t max_atomic_store_bit_width = 0;
  // Maximum bit width (0, 32, 64, or 128) for which the target CPU lowers
  // naturally aligned atomicrmw and cmpxchg inline without runtime helper calls
  // (0 for example on AArch64 when outline atomics are enabled without LSE).
  int64_t max_atomic_rmw_bit_width = 0;
};
using DeviceSpecType =
    std::variant<stream_executor::DeviceDescription, CpuDeviceSpec>;

// Used by codegen passes that can target different targets, namely CPU or GPU.
class DeviceSpec {
 public:
  DeviceSpec() = default;
  explicit DeviceSpec(
      const stream_executor::DeviceDescription& gpu_device_description)
      : type_(gpu_device_description) {}
  explicit DeviceSpec(const CpuDeviceSpec& cpu_device_spec)
      : type_(cpu_device_spec) {}

  const DeviceSpecType& type() const { return type_; }
  DeviceSpecType* mutable_type() { return &type_; }

  const CpuDeviceSpec& cpu() const {
    CHECK(IsCpu());
    return std::get<CpuDeviceSpec>(type_);
  }

  const stream_executor::DeviceDescription& gpu() const {
    CHECK(IsGpu());
    return std::get<stream_executor::DeviceDescription>(type_);
  }

  bool IsCpu() const { return std::holds_alternative<CpuDeviceSpec>(type_); }
  bool IsGpu() const {
    return std::holds_alternative<stream_executor::DeviceDescription>(type_);
  }
  bool IsAmdGpu() const {
    return IsGpu() && gpu().gpu_compute_capability().IsRocm();
  }
  bool IsNvidiaGpu() const {
    return IsGpu() && gpu().gpu_compute_capability().IsCuda();
  }
  bool IsIntelGpu() const {
    return IsGpu() && gpu().gpu_compute_capability().IsOneAPI();
  }

 private:
  DeviceSpecType type_;
};

}  // namespace xla

#endif  // XLA_CODEGEN_DEVICE_SPEC_H_
