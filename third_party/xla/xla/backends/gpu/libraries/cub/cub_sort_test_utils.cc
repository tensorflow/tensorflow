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

#include "xla/backends/gpu/libraries/cub/cub_sort_test_utils.h"

#include <optional>

#include "xla/backends/gpu/libraries/cub/cub_sort_policy.h"
#include "xla/stream_executor/cuda/compiled_cuda_architectures.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"

namespace xla::gpu {

bool IsCubSortTargetCompiled(const stream_executor::CudaComputeCapability& cc) {
  if (stream_executor::cuda::HasCompiledCubinFor(cc)) {
    return true;
  }
  std::optional<stream_executor::CudaComputeCapability> ptx_cc =
      stream_executor::cuda::BestCompiledPtxFor(cc);
  return ptx_cc.has_value() && CanonicalCubSortPolicySmVersion(ptx_cc->major) ==
                                   CanonicalCubSortPolicySmVersion(cc.major);
}

}  // namespace xla::gpu
