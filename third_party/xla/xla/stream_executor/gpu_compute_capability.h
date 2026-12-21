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

#ifndef XLA_STREAM_EXECUTOR_GPU_COMPUTE_CAPABILITY_H_
#define XLA_STREAM_EXECUTOR_GPU_COMPUTE_CAPABILITY_H_

#include <string>
#include <variant>

#include "absl/status/statusor.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/gpu_compute_capability.pb.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/stream_executor/sycl/oneapi_compute_capability.h"

namespace stream_executor {

class GpuComputeCapability {
 public:
  GpuComputeCapability() = default;
  GpuComputeCapability(const CudaComputeCapability& compute_capability)
      : compute_capability_(compute_capability) {}
  explicit GpuComputeCapability(const RocmComputeCapability& compute_capability)
      : compute_capability_(compute_capability) {}
  explicit GpuComputeCapability(
      const OneAPIComputeCapability& compute_capability)
      : compute_capability_(compute_capability) {}

  GpuComputeCapability& operator=(
      const CudaComputeCapability& compute_capability) {
    compute_capability_ = compute_capability;
    return *this;
  }

  GpuComputeCapability& operator=(
      const RocmComputeCapability& compute_capability) {
    compute_capability_ = compute_capability;
    return *this;
  }

  GpuComputeCapability& operator=(
      const OneAPIComputeCapability& compute_capability) {
    compute_capability_ = compute_capability;
    return *this;
  }

  bool IsCuda() const {
    return std::holds_alternative<CudaComputeCapability>(compute_capability_);
  }

  bool IsRocm() const {
    return std::holds_alternative<RocmComputeCapability>(compute_capability_);
  }

  bool IsOneAPI() const {
    return std::holds_alternative<OneAPIComputeCapability>(compute_capability_);
  }

  const CudaComputeCapability* cuda_compute_capability() const {
    return std::get_if<CudaComputeCapability>(&compute_capability_);
  }

  const RocmComputeCapability* rocm_compute_capability() const {
    return std::get_if<RocmComputeCapability>(&compute_capability_);
  }

  const OneAPIComputeCapability* oneapi_compute_capability() const {
    return std::get_if<OneAPIComputeCapability>(&compute_capability_);
  }

  // Returns true if kernels can be launched with cluster dimensions.
  bool SupportsClusterLaunch() const {
    if (auto ptr = cuda_compute_capability()) {
      return ptr->IsAtLeastHopper();
    }
    if (auto ptr = rocm_compute_capability()) {
      return ptr->has_cluster_support();
    }
    return false;
  }

  std::string ToString() const {
    if (auto ptr = cuda_compute_capability()) {
      return ptr->ToString();
    }
    if (auto ptr = oneapi_compute_capability()) {
      return ptr->ToString();
    }
    return rocm_compute_capability()->ToString();
  }

  GpuComputeCapabilityProto ToProto() const;

  static absl::StatusOr<GpuComputeCapability> FromProto(
      const GpuComputeCapabilityProto& proto);

  friend bool operator==(const GpuComputeCapability&,
                         const GpuComputeCapability&) = default;

 private:
  std::variant<CudaComputeCapability, RocmComputeCapability,
               OneAPIComputeCapability>
      compute_capability_;
};

// Temporary alias while compilation target callers migrate to
// TargetGpuComputeCapability (b/592571332). Once targets migrate,
// GpuComputeCapability will be renamed to DeviceGpuComputeCapability (with a
// reverse `using GpuComputeCapability` alias during device caller cleanup).
using DeviceGpuComputeCapability = GpuComputeCapability;

}  // namespace stream_executor

#endif  // XLA_STREAM_EXECUTOR_GPU_COMPUTE_CAPABILITY_H_
