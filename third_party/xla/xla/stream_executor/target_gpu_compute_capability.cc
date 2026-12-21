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

#include "xla/stream_executor/target_gpu_compute_capability.h"

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/gpu_compute_capability.h"
#include "xla/stream_executor/gpu_compute_capability.pb.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/stream_executor/sycl/oneapi_compute_capability.h"

namespace stream_executor {

absl::StatusOr<TargetGpuComputeCapability>
TargetGpuComputeCapability::FromLegacy(const GpuComputeCapability& cc) {
  if (const CudaComputeCapability* ptr = cc.cuda_compute_capability()) {
    ABSL_ASSIGN_OR_RETURN(TargetCudaComputeCapability target_cuda,
                     TargetCudaComputeCapability::FromLegacy(*ptr));
    return TargetGpuComputeCapability(target_cuda);
  }
  if (const OneAPIComputeCapability* ptr = cc.oneapi_compute_capability()) {
    return TargetGpuComputeCapability(*ptr);
  }
  return TargetGpuComputeCapability(*cc.rocm_compute_capability());
}

GpuComputeCapability TargetGpuComputeCapability::ToLegacy() const {
  if (const TargetCudaComputeCapability* ptr = cuda_compute_capability()) {
    return GpuComputeCapability(ptr->ToLegacy());
  }
  if (const OneAPIComputeCapability* ptr = oneapi_compute_capability()) {
    return GpuComputeCapability(*ptr);
  }
  return GpuComputeCapability(*rocm_compute_capability());
}

TargetGpuComputeCapability TargetGpuComputeCapability::DefaultForDevice(
    const DeviceGpuComputeCapability& device_cc) {
  if (const DeviceCudaComputeCapability* ptr =
          device_cc.cuda_compute_capability()) {
    return TargetGpuComputeCapability(
        TargetCudaComputeCapability::DefaultForDevice(*ptr));
  }
  if (const OneAPIComputeCapability* ptr =
          device_cc.oneapi_compute_capability()) {
    return TargetGpuComputeCapability(*ptr);
  }
  return TargetGpuComputeCapability(*device_cc.rocm_compute_capability());
}

DeviceGpuComputeCapability TargetGpuComputeCapability::device_capability()
    const {
  if (const TargetCudaComputeCapability* ptr = cuda_compute_capability()) {
    return DeviceGpuComputeCapability(ptr->device_capability());
  }
  if (const OneAPIComputeCapability* ptr = oneapi_compute_capability()) {
    return DeviceGpuComputeCapability(*ptr);
  }
  return DeviceGpuComputeCapability(*rocm_compute_capability());
}

GpuComputeCapabilityProto TargetGpuComputeCapability::ToProto() const {
  GpuComputeCapabilityProto proto;
  if (IsCuda()) {
    *proto.mutable_cuda_compute_capability() =
        cuda_compute_capability()->ToProto();
  } else if (IsOneAPI()) {
    *proto.mutable_oneapi_compute_capability() =
        oneapi_compute_capability()->ToProto();
  } else {
    *proto.mutable_rocm_compute_capability() =
        rocm_compute_capability()->ToProto();
  }
  return proto;
}

absl::StatusOr<TargetGpuComputeCapability>
TargetGpuComputeCapability::FromProto(const GpuComputeCapabilityProto& proto) {
  if (proto.has_cuda_compute_capability()) {
    ABSL_ASSIGN_OR_RETURN(TargetCudaComputeCapability cuda_compute_capability,
                     TargetCudaComputeCapability::FromProto(
                         proto.cuda_compute_capability()));
    return TargetGpuComputeCapability(cuda_compute_capability);
  }

  if (proto.has_rocm_compute_capability()) {
    return TargetGpuComputeCapability(
        RocmComputeCapability::FromProto(proto.rocm_compute_capability()));
  }

  if (proto.has_oneapi_compute_capability()) {
    return TargetGpuComputeCapability(
        OneAPIComputeCapability::FromProto(proto.oneapi_compute_capability()));
  }

  return absl::InvalidArgumentError(
      "The serialized TargetGpuComputeCapability has no compute capability "
      "set.");
}

}  // namespace stream_executor
