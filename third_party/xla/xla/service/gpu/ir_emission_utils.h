/* Copyright 2017 The OpenXLA Authors.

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

#ifndef XLA_SERVICE_GPU_IR_EMISSION_UTILS_H_
#define XLA_SERVICE_GPU_IR_EMISSION_UTILS_H_

#include <cstdint>
#include <optional>
#include <string>

#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Type.h"
#include "llvm/IR/Value.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/service/buffer_assignment.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/protobuf.h"

namespace xla {
namespace gpu {

// <HLO computation fingerprint, serialized compiled object>.
using BinaryMap = absl::flat_hash_map<std::string, std::string>;

// Returns true if the given dot is supported by cuBLAS. If `is_normalized` is
// false, checks whether the dot will be supported after DotDimensionNormalizer
// and GpuLayoutAssignment run.
absl::StatusOr<bool> IsCublasSupportedMatMul(
    const HloInstruction& dot, bool allow_matrix_vector_multiplication,
    bool is_normalized = true);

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

// A backend that can lower a ragged-dot.
enum class RaggedDotBackend {
  // Rewritten by RaggedDotFusionRewriter, later in the fusion pipeline.
  kCuDnn,
  // Rewritten by GemmRewriter into a gpuBLASLt grouped-matmul custom call.
  kGpuBlasLt,
  // Rewritten by GemmRewriter into a Triton XTile fusion.
  kTriton,
};

// Returns the backends that can lower `ragged_dot`, most preferred first; an
// empty result means RaggedDotRewriter expands it into a regular dot.  kCuDnn
// is only statically eligible here: callers probe cuDNN for an execution plan
// and drop the leading kCuDnn when there is none.  RaggedDotRewriter and
// GemmRewriter must agree on the head of the list, so both call this.
absl::InlinedVector<RaggedDotBackend, 3> SelectRaggedDotBackends(
    const HloInstruction& ragged_dot,
    const se::GpuComputeCapability& gpu_compute_capability,
    se::dnn::VersionInfo cudnn_version, se::SemanticVersion toolkit_version,
    const DebugOptions& debug_options);

constexpr int64_t WarpSize(const se::DeviceDescription& gpu_device_info) {
  return gpu_device_info.threads_per_warp();
}

inline bool IsPdlEnabled(const DebugOptions& debug_options,
                         const se::GpuComputeCapability& gpu_cc) {
  return debug_options.xla_gpu_enable_pdl() && gpu_cc.IsCuda() &&
         gpu_cc.cuda_compute_capability()->IsAtLeastHopper();
}

inline constexpr absl::string_view kTopKCustomCallTarget = "__gpu$TopK";

// The number of shared memory banks.
inline constexpr int64_t kNumShmemBanks = 32;

// The bitwidth of a shared memory bank.
inline constexpr int64_t kBankBitwidth = 32;

// The name of the custom fusion config for dynamic slice fusion V2.
inline constexpr absl::string_view kDynamicSliceFusionConfigName =
    "dynamic_slice_fusion";

// Returns the name of the custom fusion config if the given instruction is a
// custom fusion and has a custom fusion name, otherwise returns std::nullopt.
// The custom fusion name is basically the value of
// instr.backend_config().fusion_backend_config().custom_fusion_config().name().
// If any of this does not exist in the chain, then we return std::nullopt.
std::optional<std::string> GetCustomFusionConfigName(
    const HloInstruction* instr);

// Returns true if `hlo` will be implemented as a call to a TopK routine.
bool IsCustomCallToTopK(const HloInstruction& hlo);

// Returns true if no thunks are emitted for `hlo`, i.e. it does no work on any
// device stream when the executable runs: its semantics are encoded by buffer
// assignment, by the schedule, or by data that is set up when the executable
// is loaded. This is stricter than the latency hiding scheduler's notion of a
// no-op, which also covers instructions whose work is negligible (e.g.
// partition-id, a memset of 4 bytes).
bool EmitsNoThunks(const HloInstruction& hlo);

// Returns a deterministic encoded string representation of the proto message.
absl::StatusOr<std::string> GetProtoFingerprint(
    const tsl::protobuf::MessageLite&);

// Returns concatenated fingerprint of an HLO instruction without its backend
// config and its backend config's deterministic fingerprint.
template <typename ConfigType>
absl::StatusOr<std::string> FingerprintWithBackendConfig(
    const HloInstruction& hlo) {
  ABSL_ASSIGN_OR_RETURN(const auto config, hlo.backend_config<ConfigType>());
  ABSL_ASSIGN_OR_RETURN(const std::string fingerprint, GetProtoFingerprint(config));
  return absl::StrCat(hlo.ToString(HloPrintOptions::Fingerprint()),
                      ", backend_config_fingerprint=", fingerprint);
}

}  // namespace gpu
}  // namespace xla

#endif  // XLA_SERVICE_GPU_IR_EMISSION_UTILS_H_
