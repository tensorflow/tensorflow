/* Copyright 2023 The OpenXLA Authors.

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

#ifndef XLA_BACKENDS_GPU_HLO_ANALYSIS_HLO_FUSION_ANALYSIS_H_
#define XLA_BACKENDS_GPU_HLO_ANALYSIS_HLO_FUSION_ANALYSIS_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/SmallVector.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/codegen/hlo_fusion_spec.h"
#include "xla/codegen/ir_emission_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/service/decision.h"
#include "xla/shape.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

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

// Returns true if the instruction's fusion backend config kind matches the
// given one.
bool IsGpuFusionKind(const HloInstruction& hlo, absl::string_view kind);

// Returns true if `kind` is one of the Triton fusion backend config kinds.
bool IsTritonFusionKind(absl::string_view kind);

// Returns true if `hlo` is a custom fusion with any Triton fusion backend
// config kind.
bool IsAnyTritonFusion(const HloInstruction& hlo);

// Returns true for the ragged-dot fusions that GemmRewriter emits for the
// Triton XTile backend: a kCustom fusion carrying the generic Triton fusion
// kind whose computation contains a kRaggedDot.  Such fusions have a fixed
// structure that the emitter relies on, so passes that treat generic Triton
// fusions as malleable must skip them.
bool IsRaggedDotTritonFusion(const HloInstruction& instr);

// Whether the concatenate emitter should emit a fusion with the given roots
// and heroes. With several roots, all heroes have to be concatenates with the
// same operand shapes and all roots have to share one shape.
Decision UseConcatenateFusion(absl::Span<const HloInstructionAdaptor> roots,
                              absl::Span<const HloInstructionAdaptor> heroes);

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

// Returns the default tile sizes for the packed transpose emitter.
absl::StatusOr<absl::InlinedVector<int64_t, 3>> GetPackedTransposeTileSizes(
    const PackedTransposeDescription& spec);

// Returns the name of the custom fusion config if the given instruction is a
// custom fusion and has a custom fusion name, otherwise returns std::nullopt.
// The custom fusion name is basically the value of
// instr.backend_config().fusion_backend_config().custom_fusion_config().name().
// If any of this does not exist in the chain, then we return std::nullopt.
std::optional<std::string> GetCustomFusionConfigName(
    const HloInstruction* instr);

class HloFusionAnalysis {
 public:
  // The type of emitted fusion.
  enum class EmitterFusionKind {
    kLoop,
    kCustomFusion,
    kTriton,
    kReduction,
    kTranspose,
    kConcatenate,
    kScatter,
    kCuDnn,
    kSort,
    kTensorIr,
    kThreadBlockSpecialized,
  };

  // Precomputed information about inputs (arguments) and outputs (roots) of the
  // fusion.
  struct InputOutputInfo {
    int smallest_input_dtype_bits;
    int smallest_output_dtype_bits;
  };

  static HloFusionAnalysis Create(FusionBackendConfig backend_config,
                                  std::unique_ptr<HloFusionAdaptor> fusion,
                                  const se::DeviceDescription* device_info);

  // Creates a HloFusionAnalysis that analyzes just instruction as a standalone
  // fusion.
  static HloFusionAnalysis Create(const HloInstruction& instruction,
                                  const se::DeviceDescription& device_info);

  // Creates a HloFusionAnalysis that analyzes a hypothetical fusion of producer
  // into consumer.
  static HloFusionAnalysis Create(const HloInstruction& producer,
                                  const HloInstruction& consumer,
                                  const se::DeviceDescription& device_info);

  const HloFusionAdaptor& fusion() const { return fusion_spec_.fusion(); }
  const HloFusionSpec& fusion_spec() const { return fusion_spec_; }

  absl::Span<const HloInstructionAdaptor> fusion_roots() const {
    return fusion_spec_.fusion_roots();
  }
  HloInstructionAdaptor fusion_root(int64_t i) const {
    return fusion_spec_.fusion_root(i);
  }
  int64_t fusion_root_count() const { return fusion_spec_.fusion_root_count(); }

  absl::Span<const HloInstructionAdaptor> fusion_heroes() const {
    return fusion_spec_.fusion_heroes();
  }
  HloInstructionAdaptor fusion_hero(int64_t i) const {
    return fusion_spec_.fusion_hero(i);
  }

  EmitterFusionKind emitter_fusion_kind() const { return emitter_fusion_kind_; }

  // Returns the hero reduction of the computation.
  const HloInstruction* FindHeroReduction() const;

  const se::DeviceDescription& device_info() const { return *device_info_; }

  const FusionBackendConfig& fusion_backend_config() const {
    return fusion_backend_config_;
  }

  // Returns the shape of the first result.
  const Shape& first_result_shape() const;

  // Returns the tiled transpose description. Requires that emitter_fusion_kind_
  // is kTranspose.
  const TransposeDescription& tiled_transpose() const {
    CHECK(tiled_transpose_.has_value());
    return *tiled_transpose_;
  }

  const InputOutputInfo& input_output_info() const {
    return input_output_info_;
  }

 private:
  HloFusionAnalysis(FusionBackendConfig fusion_backend_config,
                    HloFusionSpec fusion_spec,
                    EmitterFusionKind emitter_fusion_kind,
                    const se::DeviceDescription* device_info,
                    std::optional<TransposeDescription> tiled_transpose,
                    InputOutputInfo input_output_info);

  bool HasConsistentTransposeHeros() const;

  FusionBackendConfig fusion_backend_config_;

  HloFusionSpec fusion_spec_;
  EmitterFusionKind emitter_fusion_kind_;

  const se::DeviceDescription* device_info_;
  std::optional<TransposeDescription> tiled_transpose_;
  InputOutputInfo input_output_info_;
};

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_ANALYSIS_HLO_FUSION_ANALYSIS_H_
