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

#ifndef XLA_BACKENDS_GPU_TARGET_LOWERING_NVPTX_COMPILATION_TARGET_H_
#define XLA_BACKENDS_GPU_TARGET_LOWERING_NVPTX_COMPILATION_TARGET_H_

#include <optional>
#include <string>

#include "absl/status/statusor.h"
#include "llvm/TargetParser/Triple.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/semantic_version.h"

namespace xla::gpu::nvptx {

// Registers LLVM's NVPTX target info and MC layer. Thread-safe; only the first
// call has an effect.
void InitializeNvptxTargetInfoAndMc();

// Returns the maximum PTX ISA version advertised by LLVM's NVPTX target,
// encoded as major * 10 + minor. Calls InitializeNvptxTargetInfoAndMc.
absl::StatusOr<int> GetMaxPtxVersionSupportedByLlvm(
    const llvm::Triple& target_triple);

// Returns the minimum of LLVM's and the compilation provider's PTX limits.
// Without a provider limit, uses LLVM's maximum supported PTX version.
absl::StatusOr<stream_executor::SemanticVersion> GetPtxVersionForCompilation(
    const llvm::Triple& target_triple, std::optional<int> max_ptx_isa_version);

// Resolves the compute capability that XLA actually compiles for given the
// compute capability of the target device. If the device's compute capability
// is not directly supported by the bundled LLVM/ptxas, this returns the most
// advanced supported compute capability that the device can run, potentially
// with the family ("f") feature extension enabled.
stream_executor::CudaComputeCapability ResolveSupportedComputeCapability(
    stream_executor::CudaComputeCapability compute_capability,
    std::optional<stream_executor::SemanticVersion> ptx_version = std::nullopt);

// Gets the GPU name as it's known to LLVM for a given compute
// capability.  If we see an unrecognized compute capability, we
// return the highest one that is known and below the selected device.
std::string GetSmName(
    stream_executor::CudaComputeCapability compute_capability,
    std::optional<stream_executor::SemanticVersion> ptx_version = std::nullopt);

}  // namespace xla::gpu::nvptx

#endif  // XLA_BACKENDS_GPU_TARGET_LOWERING_NVPTX_COMPILATION_TARGET_H_
