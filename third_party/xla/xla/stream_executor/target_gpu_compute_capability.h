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

#ifndef XLA_STREAM_EXECUTOR_TARGET_GPU_COMPUTE_CAPABILITY_H_
#define XLA_STREAM_EXECUTOR_TARGET_GPU_COMPUTE_CAPABILITY_H_

#include <string>
#include <variant>

#include "absl/status/statusor.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/gpu_compute_capability.h"
#include "xla/stream_executor/gpu_compute_capability.pb.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/stream_executor/sycl/oneapi_compute_capability.h"

namespace stream_executor {

// Cross-vendor compilation target compute capability (for example
// TargetCudaComputeCapability with a feature extension such as sm_90a/sm_100f,
// RocmComputeCapability, or OneAPIComputeCapability).
class TargetGpuComputeCapability {
 public:
  TargetGpuComputeCapability() = default;
  explicit TargetGpuComputeCapability(
      const TargetCudaComputeCapability& compute_capability)
      : compute_capability_(compute_capability) {}
  explicit TargetGpuComputeCapability(
      const RocmComputeCapability& compute_capability)
      : compute_capability_(compute_capability) {}
  explicit TargetGpuComputeCapability(
      const OneAPIComputeCapability& compute_capability)
      : compute_capability_(compute_capability) {}

  TargetGpuComputeCapability& operator=(
      const TargetCudaComputeCapability& compute_capability) {
    compute_capability_ = compute_capability;
    return *this;
  }

  TargetGpuComputeCapability& operator=(
      const RocmComputeCapability& compute_capability) {
    compute_capability_ = compute_capability;
    return *this;
  }

  TargetGpuComputeCapability& operator=(
      const OneAPIComputeCapability& compute_capability) {
    compute_capability_ = compute_capability;
    return *this;
  }

  // Temporary migration bridge preserving legacy CUDA feature_extension
  // (b/592571332).
  static absl::StatusOr<TargetGpuComputeCapability> FromLegacy(
      const GpuComputeCapability& cc);

  // Temporary migration bridge to legacy GpuComputeCapability (b/592571332).
  GpuComputeCapability ToLegacy() const;

  // Default compilation target for a live device. For CUDA, delegates to
  // TargetCudaComputeCapability::DefaultForDevice (Hopper and newer use
  // accelerated features ('a'); pre-Hopper architectures default to kNone, and
  // this CHECK-fails if `major < 0` or `minor < 0`). ROCm and oneAPI
  // capabilities are returned unchanged.
  //
  // Example: for legacy CUDA input `10.0f`, `FromLegacy` yields `10.0f`,
  // whereas `DefaultForDevice` yields `10.0a`.
  static TargetGpuComputeCapability DefaultForDevice(
      const DeviceGpuComputeCapability& device_cc);

  bool IsCuda() const {
    return std::holds_alternative<TargetCudaComputeCapability>(
        compute_capability_);
  }

  bool IsRocm() const {
    return std::holds_alternative<RocmComputeCapability>(compute_capability_);
  }

  bool IsOneAPI() const {
    return std::holds_alternative<OneAPIComputeCapability>(compute_capability_);
  }

  const TargetCudaComputeCapability* cuda_compute_capability() const {
    return std::get_if<TargetCudaComputeCapability>(&compute_capability_);
  }

  const RocmComputeCapability* rocm_compute_capability() const {
    return std::get_if<RocmComputeCapability>(&compute_capability_);
  }

  const OneAPIComputeCapability* oneapi_compute_capability() const {
    return std::get_if<OneAPIComputeCapability>(&compute_capability_);
  }

  // Extracts the underlying device compute capability (dropping any CUDA
  // feature extension).
  DeviceGpuComputeCapability device_capability() const;

  std::string ToString() const {
    if (const TargetCudaComputeCapability* ptr = cuda_compute_capability()) {
      return ptr->ToString();
    }
    if (const OneAPIComputeCapability* ptr = oneapi_compute_capability()) {
      return ptr->ToString();
    }
    return rocm_compute_capability()->ToString();
  }

  GpuComputeCapabilityProto ToProto() const;

  static absl::StatusOr<TargetGpuComputeCapability> FromProto(
      const GpuComputeCapabilityProto& proto);

  friend bool operator==(const TargetGpuComputeCapability&,
                         const TargetGpuComputeCapability&) = default;

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const TargetGpuComputeCapability& cc) {
    sink.Append(cc.ToString());
  }

 private:
  std::variant<TargetCudaComputeCapability, RocmComputeCapability,
               OneAPIComputeCapability>
      compute_capability_;
};

}  // namespace stream_executor

#endif  // XLA_STREAM_EXECUTOR_TARGET_GPU_COMPUTE_CAPABILITY_H_
