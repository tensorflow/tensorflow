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

#include "xla/stream_executor/gpu_compute_capability.h"

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/gpu_compute_capability.pb.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/stream_executor/sycl/oneapi_compute_capability.h"

namespace stream_executor {

GpuComputeCapabilityProto GpuComputeCapability::ToProto() const {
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

absl::StatusOr<GpuComputeCapability> GpuComputeCapability::FromProto(
    const GpuComputeCapabilityProto& proto) {
  if (proto.has_cuda_compute_capability()) {
    ABSL_ASSIGN_OR_RETURN(
        CudaComputeCapability cuda_compute_capability,
        CudaComputeCapability::FromProto(proto.cuda_compute_capability()));
    return GpuComputeCapability(cuda_compute_capability);
  }

  if (proto.has_rocm_compute_capability()) {
    return GpuComputeCapability(
        RocmComputeCapability::FromProto(proto.rocm_compute_capability()));
  }

  if (proto.has_oneapi_compute_capability()) {
    return GpuComputeCapability(
        OneAPIComputeCapability::FromProto(proto.oneapi_compute_capability()));
  }

  return absl::InvalidArgumentError(
      "The serialized GpuComputeCapability has no compute capability set.");
}

}  // namespace stream_executor
