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

#ifndef XLA_STREAM_EXECUTOR_CUDA_COMPILED_CUDA_ARCHITECTURES_H_
#define XLA_STREAM_EXECUTOR_CUDA_COMPILED_CUDA_ARCHITECTURES_H_

#include <optional>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"

namespace stream_executor::cuda {

// A single CUDA architecture configured in the build (derived from
// `cuda_gpu_architectures()`).
struct CompiledCudaArchitecture {
  CudaComputeCapability compute_capability;
  // True when the build also embeds PTX for driver JIT (for example,
  // `compute_90` in OSS builds); false for CUBIN-only entries (`sm_90a`).
  bool includes_ptx = false;

  friend bool operator==(const CompiledCudaArchitecture&,
                         const CompiledCudaArchitecture&) = default;
};

// Returns the CUDA architectures that this binary was configured to compile
// CUDA device code for (empty on non-CUDA builds).
absl::Span<const CompiledCudaArchitecture> CompiledCudaArchitectures();

// Parses a single `cuda_gpu_architectures()` entry such as `"sm_80"`,
// `"sm_100a"`, `"sm_100f"`, or `"compute_120"`.
absl::StatusOr<CompiledCudaArchitecture> ParseCompiledCudaArchitecture(
    absl::string_view arch);

// Returns true if a CUBIN compiled for any architecture in `compiled_archs`
// (or this binary's `CompiledCudaArchitectures()`) can execute on `target_cc`
// without PTX JIT.
bool HasCompiledCubinFor(
    const CudaComputeCapability& target_cc,
    absl::Span<const CompiledCudaArchitecture> compiled_archs);
bool HasCompiledCubinFor(const CudaComputeCapability& target_cc);

// Returns the highest PTX compute capability in `compiled_archs` (or this
// binary's `CompiledCudaArchitectures()`) that can be JIT-compiled for
// `target_cc`, or nullopt if none matches.
std::optional<CudaComputeCapability> BestCompiledPtxFor(
    const CudaComputeCapability& target_cc,
    absl::Span<const CompiledCudaArchitecture> compiled_archs);
std::optional<CudaComputeCapability> BestCompiledPtxFor(
    const CudaComputeCapability& target_cc);

}  // namespace stream_executor::cuda

#endif  // XLA_STREAM_EXECUTOR_CUDA_COMPILED_CUDA_ARCHITECTURES_H_
