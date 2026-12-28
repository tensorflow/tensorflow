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

#ifndef XLA_BACKENDS_GPU_HLO_UTILS_RAGGED_DOT_UTILS_H_
#define XLA_BACKENDS_GPU_HLO_UTILS_RAGGED_DOT_UTILS_H_

#include "absl/status/status.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {

// Returns true if the given ragged-dot is supported by gpuBLASLt
// GroupedMatMul.  Only hipBLASLt implements grouped GEMM, and the supported
// element types depend on the target: F16 and BF16 on gfx942, F16 only on
// gfx950.
bool IsGpublasLtSupportedGroupedMatMul(
    const se::GpuComputeCapability& gpu_compute_capability,
    const HloInstruction& instr);

// Returns true if the ragged-dot instruction can be lowered by the Triton
// XTile backend.  Criteria:
//   - Ampere or later on NVIDIA targets.
//   - Exactly one LHS ragged dimension.
//   - Exactly one contracting dimension on each of the LHS and the RHS.
//   - Element types supported by the xtile emitter: F16, BF16, F32 and F64
//     everywhere; the OCP FP8 types (F8E5M2, F8E4M3FN) on Hopper or later and
//     on ROCm targets with OCP FP8 support; the nanoo FP8 types (F8E4M3FNUZ,
//     F8E5M2FNUZ) on ROCm targets with nanoo FP8 support only.  Complex types
//     (C64, C128) are not supported.
bool IsTritonSupportedRaggedDot(
    const se::GpuComputeCapability& gpu_compute_capability,
    const HloInstruction& instr);

// Returns true if `dnums` describes the weight-gradient (wgrad) flavor of
// ragged-dot, i.e. the LHS ragged dimension is also one of the contracting
// dimensions (kRaggedContracting mode), as opposed to a batch or
// non-contracting dimension. Wgrad ragged-dots lower to cuDNN's
// moe_grouped_matmul_bwd rather than the forward moe_grouped_matmul path.
bool IsRaggedDotWgrad(const RaggedDotDimensionNumbers& dnums);

inline const se::dnn::VersionInfo kMinCudnnVersionForRaggedDotFusion(9, 22);

// The ragged-dot wgrad path for kRaggedContracting lowers to cuDNN
// moe_grouped_matmul_bwd, which requires cuDNN 9.24 or newer, cuBLASLt 13.5 or
// newer from CUDA Toolkit 13.3, and compute capability SM90 through SM119.
inline const se::dnn::VersionInfo kMinCudnnVersionForRaggedDotWgradFusion(9,
                                                                          24);
inline constexpr se::SemanticVersion
    kMinCudaToolkitVersionForRaggedDotWgradFusion{13, 3, 0};

bool SupportsCudnnRaggedDotWgrad(
    const se::GpuComputeCapability& gpu_compute_capability,
    se::dnn::VersionInfo cudnn_version, se::SemanticVersion toolkit_version);

// Returns true if the ragged-dot can be lowered through the cuDNN fusion path,
// i.e. if RaggedDotFusionRewriter will rewrite it.
bool IsCudnnSupportedRaggedDot(
    const se::GpuComputeCapability& gpu_compute_capability,
    se::dnn::VersionInfo cudnn_version, se::SemanticVersion toolkit_version,
    const HloInstruction& ragged_dot);

// Records on `ragged_dot` which backend owns it.  The annotation is copied by
// CloneWithNewOperands, so it survives layout assignment and the passes between
// the selector and the rewriters.  It describes the instruction as it was when
// the selector ran: a pass that retypes a ragged-dot afterwards (e.g.
// FloatNormalization) leaves a decision the readers still trust, which then
// surfaces as a rewrite failure rather than as a silent fallthrough.
absl::Status SetRaggedDotBackend(HloInstruction* ragged_dot,
                                 RaggedDotBackend backend);

// Returns the backend recorded by SetRaggedDotBackend, or
// RAGGED_DOT_BACKEND_UNSPECIFIED if there is none.
RaggedDotBackend GetRaggedDotBackend(const HloInstruction& ragged_dot);

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_HLO_UTILS_RAGGED_DOT_UTILS_H_
