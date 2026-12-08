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

// If a dimensions is smaller than this, untiled transposition may be more
// efficient.
inline constexpr int64_t kMinDimensionToTransposeTiled = 16;
// But if both swap dimensions are larger than 'kMinDimensionToTransposeTiled2',
// and the product of the dimensions to be swapped is larger than
// 'kMinTotalDimensionsToTransposeTiled', tiled transposition may be more
// efficient.
inline constexpr int64_t kMinDimensionToTransposeTiled2 = 8;
inline constexpr int64_t kMinTotalDimensionsToTransposeTiled = 64 * 128;
// As the amount of shared memory is limited, we need to make sure that we don't
// detect 102 transposes that would require too much bytes for the most minor
// dimension.
inline constexpr int64_t kMaxBitsInMostMinorDimension = 8 * 8;

// Returns true if the given dot is supported by cuBLAS. If `is_normalized` is
// false, checks whether the dot will be supported after DotDimensionNormalizer
// and GpuLayoutAssignment run.
absl::StatusOr<bool> IsCublasSupportedMatMul(
    const HloInstruction& dot, bool allow_matrix_vector_multiplication,
    bool is_normalized = true);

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

// Returns true for the ragged-dot fusions that GemmRewriter emits for the
// Triton XTile backend: a kCustom fusion carrying the generic Triton fusion
// kind whose computation contains a kRaggedDot.  Such fusions have a fixed
// structure that the emitter relies on, so passes that treat generic Triton
// fusions as malleable must skip them.
bool IsRaggedDotTritonFusion(const HloInstruction& instr);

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

inline bool IsPdlLaunchInsertionEnabled(
    const DebugOptions& debug_options, const se::GpuComputeCapability& gpu_cc) {
  return IsPdlEnabled(debug_options, gpu_cc) &&
         debug_options.xla_gpu_enable_pdl_launch();
}
// Fusions that implemented with pre-compiled device kernels have
// FusionBackendConfig.kind requel to this string.
inline constexpr absl::string_view kCustomFusionKind = "__custom_fusion";

// Generic fusions that use Triton have FusionBackendConfig.kind equal to this
// string. This fusion kind will eventually subsume all usages of
// kTritonGemmFusionKind.
inline constexpr absl::string_view kTritonFusionKind = "__triton";

// Used for fusions that codegen a collective.
inline constexpr absl::string_view kTritonCollectiveFusionKind =
    "__triton_collective";

// Fusions that use Triton have FusionBackendConfig.kind equal to this string.
inline constexpr absl::string_view kTritonGemmFusionKind = "__triton_gemm";

// Generic fusions that use Triton have FusionBackendConfig.kind equal to this
// string. Used for fusions that implement a dot expressed as nested fusions.
inline constexpr absl::string_view kTritonNestedGemmFusionKind =
    "__triton_nested_gemm_fusion";

// Fusions that use cuDNN have FusionBackendConfig.kind equal to this string.
inline constexpr absl::string_view kCuDnnFusionKind = "__cudnn$fusion";

// Fusions codegen'd through the TensorIR/CudaTile pipeline have
// FusionBackendConfig.kind equal to this string.
inline constexpr absl::string_view kTensorIrFusionKind = "__tensorir";

// Horizontal fusions that are emitted as a single thread-block-specialized
// kernel have FusionBackendConfig.kind equal to this string.
inline constexpr absl::string_view kThreadBlockSpecializedFusionKind =
    "__thread_block_specialized";

// Multi-phase wrapper fusions emitted as a single thread-block-cluster kernel
// have FusionBackendConfig.kind equal to this string.
inline constexpr absl::string_view kPhasedBlockClusterFusionKind =
    "__phased_block_cluster";

inline constexpr absl::string_view kUncompilableFusion =
    "__uncompilable_fusion";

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

// Returns true if `hlo` will be implmented as a call to a custom PTX kernel
// implementation.
bool IsCustomCallToPtxKernel(const HloInstruction& hlo);

// Returns true if `hlo` will be implemented as a call to a Mosaic GPU kernel
// with collective metadata.
bool IsMosaicWithCollectiveMetadata(const HloInstruction& hlo);

// Returns true if `instr` is a slice (or dynamic slice) instruction and
// operates on a contiguous slice of the input buffer.
bool IsContiguousSlice(const HloInstruction& instr);

// Returns true if no thunks are emitted for `hlo`, i.e. it does no work on any
// device stream when the executable runs: its semantics are encoded by buffer
// assignment, by the schedule, or by data that is set up when the executable
// is loaded. This is stricter than the latency hiding scheduler's notion of a
// no-op, which also covers instructions whose work is negligible (e.g.
// partition-id, a memset of 4 bytes).
bool EmitsNoThunks(const HloInstruction& hlo);

absl::StatusOr<BufferAllocation::Slice> GetAllocationSlice(
    const BufferAssignment& buffer_assignment, const HloInstruction* instr,
    const ShapeIndex& index);

// Returns the first hero instruction reachable from `instr` as root. Hero
// instruction can be in a different computation if the parent HloFusionAdaptor
// is a producer-consumer fusion.
HloInstructionAdaptor FindNonTrivialHero(const HloInstructionAdaptor& instr);

// Same as above, but fusion is the parent computation of the hlo instruction.
const HloInstruction& FindNonTrivialHero(const HloInstruction& instr);

// Returns the bitwidth of the given primitive type. Unfortunately,
// primitive_util::BitWidth(PRED) return 1 instead of 8.
int GetBitwidth(PrimitiveType type);

struct NormalizedTranspose {
  // Dimension sizes of normalized output shape in physical major-to-minor
  // order. Input dimensions can be obtained with
  // `Permute(dimensions, InversePermutation(permutation))`.
  absl::InlinedVector<int64_t, 3> dimensions;
  // Permutation for the transpose on physical layouts.
  absl::InlinedVector<int64_t, 3> permutation;
};

// Simplifies a transpose into its lowest-rank equivalent physical transpose
// (in major-to-minor layout order) by dropping size-1 dimensions and merging
// adjacent dimensions that remain contiguous and in the same relative order
// across the transpose.
//
// Parameters:
//   - input_shape, output_shape: Shapes of the transpose operand and result,
//     related by `output_shape[i] == input_shape[dimensions[i]]`. Both must
//     have layouts, or this returns a FailedPreconditionError.
//   - dimensions: The unnormalized transpose permutation, mapping each output
//     dimension to its corresponding input dimension.
//
// Example with descending layouts:
//   input_shape  = [10, 1, 11, 32]
//   output_shape = [32, 1, 10, 11]
//   dimensions   = {3, 1, 0, 2}
//
//   Dropping size-1 dims gives [10, 11, 32] -> [32, 10, 11] with {2, 0, 1}.
//   Merging the contiguous {0, 1} dims (10 * 11 = 110) returns
//   `dimensions` = {32, 110} and `permutation` = {1, 0}.
//
// If no non-degenerate dimensions are reordered, all dimensions collapse into
// a single element with `permutation` = {0}.
absl::StatusOr<NormalizedTranspose> GetNormalizedLogicalTransposeShape(
    const Shape& input_shape, const Shape& output_shape,
    absl::Span<int64_t const> dimensions);

/// Description of how to emit a given transposition.
struct TransposeDescription {
  // Transpose instruction.
  const HloInstruction* instr;

  // Normalized transpose dimensions.
  absl::InlinedVector<int64_t, 3> dimensions;

  // Permutations of normalized transpose dimensions.
  // Normalized means that permutation[i] + 1 != permutation[i + 1].
  absl::InlinedVector<int64_t, 3> permutation;

  // Required amount of shared memory in bytes.
  int64_t shmem_usage = 0;

  TransposeDescription(const HloInstruction* instr,
                       absl::InlinedVector<int64_t, 3> dimensions,
                       absl::InlinedVector<int64_t, 3> permutation,
                       int64_t shmem_usage)
      : instr(instr),
        dimensions(dimensions),
        permutation(permutation),
        shmem_usage(shmem_usage) {}

  // Transpose instruction input shape.
  const Shape& input_shape() const { return instr->operand(0)->shape(); }

  // Returns true, if both descriptions have the same dimensions and
  // permutation, even if they're produced by different instructions.
  bool IsEquivalent(const TransposeDescription& other) const {
    return dimensions == other.dimensions && permutation == other.permutation &&
           GetBitwidth(instr->shape().element_type()) ==
               GetBitwidth(other.instr->shape().element_type());
  }
};

std::optional<TransposeDescription> GetDescriptionForTiledTransposeEmitter(
    const HloInstruction& hero);

// Canonical transpose permutes the input shape
// <D_0 x ... x D_n x T2 x D_{n+1} x ... x D_m x A x T1 x B> into
// <D'_0 x ... x D'_n' x T1 x D'_{n'+1} x ... x D'_m x A x T2 x B>.
// Note that the `D` dimensions are batch dimensions. They can also be
// permuted, but they are tiled by 1.
//
// Examples:
// 1. <8x32> -> <32x8> will be canonicalized to <8x1x32x1> -> <32x1x8x1>.
// 2. <8x2x32> -> <32x2x8> will be canonicalized to <8x2x32x1> -> <32x2x8x1>.
// 3. <8x2x32x7x6> -> <6x32x2x7x8> becomes <8x2x32x7x6x1> -> <6x32x2x7x8x1>.

// TODO(b/370690811): Unify this with TransposeDescription.
struct PackedTransposeDescription {
  explicit PackedTransposeDescription(const TransposeDescription& description);

  PrimitiveType elem_type() const {
    return original_input_shape().element_type();
  }

  const Shape& original_input_shape() const {
    return transpose->operand(0)->shape();
  }
  const Shape& original_output_shape() const { return transpose->shape(); }

  int64_t rank() const { return original_input_shape().dimensions().size(); }
  int64_t canonical_rank() const { return canonical_input_shape.size(); }

  int64_t dim_A() const { return canonical_input_shape[dim_A_id()]; }
  int64_t dim_A_id() const { return canonical_rank() - 3; }

  int64_t dim_B() const { return canonical_input_shape.back(); }
  int64_t dim_B_id() const { return canonical_rank() - 1; }

  int64_t dim_T1() const { return canonical_input_shape[dim_T1_input_id()]; }
  int64_t dim_T1_input_id() const { return canonical_rank() - 2; }
  int64_t dim_T1_output_id() const {
    return canonical_inv_permutation[canonical_rank() - 2];
  }

  int64_t dim_T2() const { return canonical_input_shape[dim_T2_input_id()]; }
  int64_t dim_T2_input_id() const {
    return canonical_permutation[canonical_rank() - 2];
  }
  int64_t dim_T2_output_id() const { return canonical_rank() - 2; }

  std::string ToString() const;

  const HloTransposeInstruction* transpose;

  llvm::SmallVector<int64_t, 3> permutation;
  llvm::SmallVector<int64_t, 3> inv_permutation;

  llvm::SmallVector<int64_t, 3> canonical_output_shape;
  llvm::SmallVector<int64_t, 3> canonical_permutation;
  llvm::SmallVector<int64_t, 3> canonical_inv_permutation;
  llvm::SmallVector<int64_t, 3> canonical_input_shape;
};

// Returns true if the given transpose can be emitted using the packed emitter.
bool CanEmitPackedTranspose(const TransposeDescription& desc);

// Returns the default tile sizes for the packed transpose emitter.
absl::StatusOr<absl::InlinedVector<int64_t, 3>> GetPackedTransposeTileSizes(
    const PackedTransposeDescription& spec);

// Verify the given module, and crash if it failed.
void VerifyModule(const llvm::Module& module);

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
