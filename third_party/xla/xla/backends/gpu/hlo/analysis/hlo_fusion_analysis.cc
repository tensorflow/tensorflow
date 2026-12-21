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

#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "absl/types/span.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/reduction_utils.h"
#include "xla/backends/gpu/runtime/gpu_constants.h"
#include "xla/codegen/hlo_fusion_spec.h"
#include "xla/codegen/hlo_fusion_utils.h"
#include "xla/codegen/ir_emission_utils.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/permutation_util.h"
#include "xla/primitive_util.h"
#include "xla/service/decision.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

// If a dimensions is smaller than this, untiled transposition may be more
// efficient.
constexpr int64_t kMinDimensionToTransposeTiled = 16;
// But if both swap dimensions are larger than 'kMinDimensionToTransposeTiled2',
// and the product of the dimensions to be swapped is larger than
// 'kMinTotalDimensionsToTransposeTiled', tiled transposition may be more
// efficient.
constexpr int64_t kMinDimensionToTransposeTiled2 = 8;
constexpr int64_t kMinTotalDimensionsToTransposeTiled = 64 * 128;
// As the amount of shared memory is limited, we need to make sure that we don't
// detect 102 transposes that would require too much bytes for the most minor
// dimension.
constexpr int64_t kMaxBitsInMostMinorDimension = 8 * 8;

// Returns true if the given transpose can be emitted using the packed emitter.
bool CanEmitPackedTranspose(const TransposeDescription& desc) {
  // TransposeDescription is normalized by construction.
  PackedTransposeDescription spec(desc);
  return GetPackedTransposeTileSizes(spec).ok();
}

// Returns a description of a transpose hero, that is compatible with all roots.
//
// A root is compatible with the transpose hero if:
//   * Either the root has a traspose hero with the same normalized dimensions
//   * Or the root output shape is equal to the the transpose input shape
std::optional<TransposeDescription> FindConsistentTransposeHero(
    const absl::InlinedVector<HloInstructionAdaptor, 2>& hlo_roots,
    const absl::InlinedVector<HloInstructionAdaptor, 2>& heroes) {
  std::optional<TransposeDescription> tiled_transpose_hero;
  std::vector<const HloInstruction*> non_transpose_roots;

  for (auto [root, hero] : llvm::zip(hlo_roots, heroes)) {
    if (auto tr = GetDescriptionForTiledTransposeEmitter(hero.instruction())) {
      if (!tiled_transpose_hero) {
        // First transpose hero found.
        tiled_transpose_hero = tr;
      } else if (!tiled_transpose_hero->IsEquivalent(*tr)) {
        // Transpose heroes have different shape.
        return std::nullopt;
      }
    } else {
      non_transpose_roots.push_back(&root.instruction());
    }
  }

  if (!tiled_transpose_hero) {
    return std::nullopt;
  }

  for (auto* root : non_transpose_roots) {
    // Roots that don't have a transpose hero, should have a shape compatible
    // with the transpose input.
    if (!ShapeUtil::IsReshapeOrTransposeBitcast(
            root->shape(), tiled_transpose_hero->input_shape(),
            /*ignore_element_type=*/true)) {
      return std::nullopt;
    }
  }

  return tiled_transpose_hero;
}

}  // namespace

Decision UseConcatenateFusion(absl::Span<const HloInstructionAdaptor> roots,
                              absl::Span<const HloInstructionAdaptor> heroes) {
  if (heroes.empty()) {
    return Decision::Forbid("no heroes");
  }
  if (roots.size() != heroes.size()) {
    return Decision::Forbid("mismatched roots and heroes");
  }
  const HloInstruction& first_hero = heroes.front().instruction();
  if (first_hero.opcode() != HloOpcode::kConcatenate) {
    return Decision::Forbid("hero is not a concatenate");
  }
  // Limit the number of operands because the concat emitter produces code
  // for each operand, hurting occupancy. With several roots the code also
  // grows with each root, so limit roots times operands instead.
  constexpr int64_t kMaxOperands = 4;
  constexpr int64_t kMaxRootsTimesOperands = 6;
  if (roots.size() == 1) {
    if (first_hero.operand_count() > kMaxOperands) {
      return Decision::Forbid("too many operands");
    }
  } else if (static_cast<int64_t>(roots.size()) * first_hero.operand_count() >
             kMaxRootsTimesOperands) {
    return Decision::Forbid("too many roots times operands");
  }
  // Every root is written at the same output index from the same per-operand
  // loop, so shapes are compared exactly: equal element counts do not imply
  // equal indexing.
  for (auto [root, hero] : llvm::zip(roots, heroes)) {
    if (!ShapeUtil::EqualIgnoringElementType(root.shape(),
                                             roots.front().shape())) {
      return Decision::Forbid("different root shapes");
    }
    const HloInstruction& concat = hero.instruction();
    if (&concat == &first_hero) {
      continue;
    }
    if (concat.opcode() != HloOpcode::kConcatenate) {
      return Decision::Forbid("hero is not a concatenate");
    }
    if (concat.concatenate_dimension() != first_hero.concatenate_dimension()) {
      return Decision::Forbid("different concatenate dimensions");
    }
    if (concat.operand_count() != first_hero.operand_count()) {
      return Decision::Forbid("different operand counts");
    }
    if (!ShapeUtil::EqualIgnoringElementType(concat.shape(),
                                             first_hero.shape())) {
      return Decision::Forbid("different hero shapes");
    }
    for (int64_t i = 0; i < concat.operand_count(); ++i) {
      if (!ShapeUtil::EqualIgnoringElementType(
              concat.operand(i)->shape(), first_hero.operand(i)->shape())) {
        return Decision::Forbid("different splits");
      }
    }
  }
  // Heroes are injected into the shared epilogue as scalars at the current
  // output index, so a non-elementwise op (e.g. reverse) reading a hero would
  // silently read the wrong element. Same check as FindHero.
  for (const HloInstructionAdaptor& hero : heroes) {
    if (HloBfsAnyOf(hero.GetUsers(), hero.parent(), IsNonTrivialHeroUser,
                    /*visit_operands=*/false)) {
      return Decision::Forbid("hero reachable through a non-elementwise op");
    }
  }
  // The loop emitter is faster when warp divergence and occupancy are both low.
  // TODO(csigg): exclude this case.
  return Decision::Allow();
}

namespace {

HloFusionAnalysis::EmitterFusionKind GetEmitterFusionKind(
    const FusionBackendConfig& fusion_backend_config,
    absl::Span<const HloInstructionAdaptor> fusion_roots,
    absl::Span<const HloInstructionAdaptor> fusion_heroes,
    const std::optional<TransposeDescription>& tiled_transpose,
    const se::DeviceDescription& device_info) {
  if (fusion_backend_config.kind() == kCustomFusionKind) {
    return HloFusionAnalysis::EmitterFusionKind::kCustomFusion;
  }

  if (IsTritonFusionKind(fusion_backend_config.kind())) {
    return HloFusionAnalysis::EmitterFusionKind::kTriton;
  }

  if (fusion_backend_config.kind() == kCuDnnFusionKind) {
    return HloFusionAnalysis::EmitterFusionKind::kCuDnn;
  }

  if (fusion_backend_config.kind() == kTensorIrFusionKind) {
    return HloFusionAnalysis::EmitterFusionKind::kTensorIr;
  }

  if (fusion_backend_config.kind() == kThreadBlockSpecializedFusionKind ||
      fusion_backend_config.kind() == kPhasedBlockClusterFusionKind) {
    return HloFusionAnalysis::EmitterFusionKind::kThreadBlockSpecialized;
  }

  std::optional<HloInstructionAdaptor> first_reduce_hero;
  for (auto [root, hero] : llvm::zip(fusion_roots, fusion_heroes)) {
    if (IsRealReductionHero(root.instruction(), hero.instruction(),
                            device_info)) {
      first_reduce_hero = hero;
      break;
    }
  }
  if (first_reduce_hero.has_value()) {
    bool valid_shapes = true;
    Shape hero_operand_shape = first_reduce_hero->GetOperand(0).shape();
    for (auto [root, hero] : llvm::zip(fusion_roots, fusion_heroes)) {
      if (root == *first_reduce_hero) {
        continue;
      }
      if (!IsRealReductionHero(root.instruction(), hero.instruction(),
                               device_info)) {
        // Needs to have a compatible shape to the reduce operand (compatible
        // meaning same number of elements).
        if (ShapeUtil::ElementsIn(root.shape()) !=
            ShapeUtil::ElementsIn(hero_operand_shape)) {
          valid_shapes = false;
          break;
        }
      } else if (!AreReductionsMultiOutputFusionCompatible(
                     &hero.instruction(), &first_reduce_hero->instruction())) {
        valid_shapes = false;
        break;
      }
    }
    if (valid_shapes) {
      return HloFusionAnalysis::EmitterFusionKind::kReduction;
    }
  }

  // We expect that the last dimension is swapped with a different dimension.
  if (tiled_transpose.has_value()) {
    return HloFusionAnalysis::EmitterFusionKind::kTranspose;
  }

  // The concatenate emitter also supports some multi output fusions, so this
  // check has to come before the early return for those.
  if (UseConcatenateFusion(fusion_roots, fusion_heroes)) {
    return HloFusionAnalysis::EmitterFusionKind::kConcatenate;
  }

  if (fusion_roots.size() > 1) {
    return HloFusionAnalysis::EmitterFusionKind::kLoop;
  }

  if (fusion_roots[0].opcode() == HloOpcode::kScatter) {
    return HloFusionAnalysis::EmitterFusionKind::kScatter;
  }

  if (fusion_roots[0].opcode() == HloOpcode::kSort) {
    return HloFusionAnalysis::EmitterFusionKind::kSort;
  }

  return HloFusionAnalysis::EmitterFusionKind::kLoop;
}

const Shape& GetShape(const HloInstructionAdaptor& adaptor) {
  return adaptor.shape();
}

const Shape& GetShape(const HloInstruction* instruction) {
  return instruction->shape();
}

template <typename Container>
int SmallestBitWidth(const Container& args) {
  int bits = std::numeric_limits<int>::max();
  for (const auto& operand : args) {
    const Shape& shape = GetShape(operand);
    if (!shape.IsArray()) continue;
    bits = std::min(bits, shape.element_type() == PRED
                              ? 8
                              : primitive_util::BitWidth(shape.element_type()));
  }
  return bits;
}

std::optional<HloInstructionAdaptor> FindCollectiveHero(
    const HloFusionAdaptor& fusion) {
  for (HloInstructionAdaptor instr : fusion.MakeInstructionPostOrder()) {
    if (HloPredicateIsOp<HloOpcode::kAllGather, HloOpcode::kAllReduce,
                         HloOpcode::kAllToAll, HloOpcode::kReduceScatter>(
            &instr.instruction())) {
      return instr;
    }
  }
  return std::nullopt;
}

}  // namespace

bool IsGpuFusionKind(const HloInstruction& hlo, absl::string_view kind) {
  auto gpu_config = hlo.backend_config<GpuBackendConfig>();
  if (!gpu_config.ok()) {
    return false;
  }
  return gpu_config->fusion_backend_config().kind() == kind;
}

bool IsTritonFusionKind(absl::string_view kind) {
  return kind == kTritonFusionKind || kind == kTritonGemmFusionKind ||
         kind == kTritonNestedGemmFusionKind ||
         kind == kTritonCollectiveFusionKind;
}

bool IsAnyTritonFusion(const HloInstruction& hlo) {
  if (!hlo.IsCustomFusion()) {
    return false;
  }
  auto gpu_config = hlo.backend_config<GpuBackendConfig>();
  return gpu_config.ok() &&
         IsTritonFusionKind(gpu_config->fusion_backend_config().kind());
}

HloFusionAnalysis::HloFusionAnalysis(
    FusionBackendConfig fusion_backend_config, HloFusionSpec fusion_spec,
    EmitterFusionKind emitter_fusion_kind,
    const se::DeviceDescription* device_info,
    std::optional<TransposeDescription> tiled_transpose,
    HloFusionAnalysis::InputOutputInfo input_output_info)
    : fusion_backend_config_(std::move(fusion_backend_config)),
      fusion_spec_(std::move(fusion_spec)),
      emitter_fusion_kind_(emitter_fusion_kind),
      device_info_(device_info),
      tiled_transpose_(tiled_transpose),
      input_output_info_(std::move(input_output_info)) {}

// static
HloFusionAnalysis HloFusionAnalysis::Create(
    FusionBackendConfig backend_config,
    std::unique_ptr<HloFusionAdaptor> fusion,
    const se::DeviceDescription* device_info) {
  absl::InlinedVector<HloInstructionAdaptor, 2> roots = fusion->GetRoots();
  absl::InlinedVector<HloInstructionAdaptor, 2> heroes;

  if (backend_config.kind() == kTritonCollectiveFusionKind) {
    if (std::optional<HloInstructionAdaptor> collective_hero =
            FindCollectiveHero(*fusion);
        collective_hero.has_value()) {
      heroes.push_back(collective_hero.value());
    }
  } else {
    for (auto root : roots) {
      heroes.push_back(FindNonTrivialHero(root));
    }
  }

  InputOutputInfo input_output_info{
      /*smallest_input_dtype_bits=*/SmallestBitWidth(fusion->GetParameters()),
      /*smallest_output_dtype_bits=*/SmallestBitWidth(roots),
  };

  std::optional<TransposeDescription> tiled_transpose_hero =
      FindConsistentTransposeHero(roots, heroes);

  EmitterFusionKind emitter_fusion_kind = GetEmitterFusionKind(
      backend_config, roots, heroes, tiled_transpose_hero, *device_info);

  // The loop emitter always uses the roots as heroes. Even if we found some
  // non-trivial heroes in the fusion, some logic in GetEmitterFusionKind might
  // still decide to use the loop emitter and in that case we need to reset the
  // heroes to the roots.
  if (emitter_fusion_kind == EmitterFusionKind::kLoop) {
    heroes = roots;
    tiled_transpose_hero = std::nullopt;
  }

  HloFusionSpec fusion_spec(std::move(fusion), std::move(roots),
                            std::move(heroes));

  return HloFusionAnalysis(std::move(backend_config), std::move(fusion_spec),
                           emitter_fusion_kind, device_info,
                           tiled_transpose_hero, std::move(input_output_info));
}

// static
HloFusionAnalysis HloFusionAnalysis::Create(
    const HloInstruction& instruction,
    const se::DeviceDescription& device_info) {
  absl::StatusOr<GpuBackendConfig> gpu_backend_config =
      instruction.backend_config<GpuBackendConfig>();

  FusionBackendConfig fusion_backend_config =
      gpu_backend_config.ok() ? gpu_backend_config->fusion_backend_config()
                              : FusionBackendConfig::default_instance();
  return Create(std::move(fusion_backend_config),
                HloFusionAdaptor::ForInstruction(&instruction), &device_info);
}

// static
HloFusionAnalysis HloFusionAnalysis::Create(
    const HloInstruction& producer, const HloInstruction& consumer,
    const se::DeviceDescription& device_info) {
  absl::StatusOr<GpuBackendConfig> gpu_backend_config;

  if (consumer.has_backend_config()) {
    gpu_backend_config = consumer.backend_config<GpuBackendConfig>();
  }

  if (!gpu_backend_config.ok() && producer.has_backend_config()) {
    gpu_backend_config = producer.backend_config<GpuBackendConfig>();
  }

  FusionBackendConfig fusion_backend_config =
      gpu_backend_config.ok() ? gpu_backend_config->fusion_backend_config()
                              : FusionBackendConfig::default_instance();

  return HloFusionAnalysis::Create(
      std::move(fusion_backend_config),
      HloFusionAdaptor::ForProducerConsumer(&producer, &consumer),
      &device_info);
}

const Shape& HloFusionAnalysis::first_result_shape() const {
  const Shape* shape = &fusion_root(0).shape();
  while (shape->IsTuple()) {
    shape = &shape->tuple_shapes(0);
  }
  return *shape;
}

const HloInstruction* HloFusionAnalysis::FindHeroReduction() const {
  if (emitter_fusion_kind_ != EmitterFusionKind::kReduction) {
    return nullptr;
  }
  const auto& roots = fusion_roots();
  CHECK(!roots.empty());
  // We always use the first reduce root that triggers unnested reduction
  // emitter as the hero reduction, since all the reductions are required to
  // have the same shape and layout as verified by
  // `IsFusedReductionOutputConsistent()`.
  for (auto [root, hero] : llvm::zip(roots, fusion_heroes())) {
    if (IsRealReductionHero(root.instruction(), hero.instruction(),
                            *device_info_)) {
      return &hero.instruction();
    }
  }
  LOG(FATAL) << "Did not find a hero reduction";
}

bool IsRaggedDotTritonFusion(const HloInstruction& instr) {
  if (instr.opcode() != HloOpcode::kFusion ||
      instr.fusion_kind() != HloInstruction::FusionKind::kCustom) {
    return false;
  }
  absl::StatusOr<GpuBackendConfig> gpu_config =
      instr.backend_config<GpuBackendConfig>();
  if (!gpu_config.ok() ||
      gpu_config->fusion_backend_config().kind() != kTritonFusionKind) {
    return false;
  }
  return absl::c_any_of(instr.fused_instructions_computation()->instructions(),
                        HloPredicateIsOp<HloOpcode::kRaggedDot>);
}

int GetBitwidth(PrimitiveType type) {
  if (type == PRED) {
    return 8;
  }
  return primitive_util::BitWidth(type);
}

absl::StatusOr<NormalizedTranspose> GetNormalizedLogicalTransposeShape(
    const Shape& input_shape, const Shape& output_shape,
    absl::Span<int64_t const> dimensions) {
  if (!input_shape.has_layout() || !output_shape.has_layout()) {
    return FailedPrecondition(
        "Transpose normalization requires input and output shapes to have "
        "layouts.");
  }

  // Map non-degenerate input dims to physical major-to-minor indices.
  const int64_t rank = dimensions.size();
  absl::InlinedVector<int64_t, 4> in_phys(rank, -1);
  int64_t num_in_dims = 0;
  for (int64_t i = rank - 1; i >= 0; --i) {
    int64_t dim = input_shape.layout().minor_to_major(i);
    if (input_shape.dimensions(dim) != 1) {
      in_phys[dim] = num_in_dims++;
    }
  }

  // Build dimensions and permutation between physical input and output layouts,
  // merging dimensions that are consecutive in both physical layouts.
  // The permutation will have gaps for merged dimensions; we fix them up below.
  NormalizedTranspose ret;
  int64_t mergeable_in_dim = -1;
  for (int64_t i = rank - 1; i >= 0; --i) {
    int64_t dim = output_shape.layout().minor_to_major(i);
    int64_t size = output_shape.dimensions(dim);
    if (size == 1) {
      continue;
    }
    int64_t in_dim = in_phys[dimensions[dim]];
    if (in_dim == mergeable_in_dim) {
      ret.dimensions.back() *= size;
    } else {
      ret.dimensions.push_back(size);
      ret.permutation.push_back(in_dim);
    }
    mergeable_in_dim = in_dim + 1;
  }

  // This can only happen when all dimensions are == 1 or the shape is scalar.
  if (ret.dimensions.empty()) {
    ret.dimensions = {1};
    ret.permutation = {0};
    return ret;
  }

  // Close the gaps in `ret.permutation` into 0..N-1; merged dimensions will
  // equal -1 in `in_to_out`.
  absl::InlinedVector<int64_t, 4> in_to_out(num_in_dims, -1);
  for (int64_t j = 0; j < ret.permutation.size(); ++j) {
    in_to_out[ret.permutation[j]] = j;
  }
  int64_t next = 0;
  for (int64_t j : in_to_out) {
    if (j >= 0) {
      ret.permutation[j] = next++;
    }
  }
  return ret;
}

std::optional<TransposeDescription> GetDescriptionForTiledTransposeEmitter(
    const HloInstruction& hero) {
  if (hero.opcode() != HloOpcode::kTranspose) {
    return std::nullopt;
  }

  absl::StatusOr<NormalizedTranspose> normalized =
      GetNormalizedLogicalTransposeShape(hero.operand(0)->shape(), hero.shape(),
                                         hero.dimensions());
  if (!normalized.ok()) {
    return std::nullopt;
  }
  const auto& [normalized_dims, normalized_permutation] = *normalized;
  auto normalized_operand_dims =
      Permute(normalized_dims, InversePermutation(normalized_permutation));
  // A real transpose needs at least 2 transpose dimensions.
  if (normalized_permutation.size() < 2) {
    return std::nullopt;
  }
  auto bit_width = GetBitwidth(hero.shape().element_type());
  int64_t operand_most_minor_dim = normalized_operand_dims.back();

  TransposeDescription desc{&hero, normalized_dims, normalized_permutation,
                            /*shmem_usage=*/0};
  if (CanEmitPackedTranspose(desc)) {
    int64_t vector_size =
        kBankBitwidth / GetBitwidth(hero.shape().element_type());
    desc.shmem_usage =
        kNumShmemBanks * (kBankBitwidth / 8) * kNumShmemBanks * vector_size;
    return desc;
  }
  // Minor dimension is preserved.
  if (normalized_permutation.back() == normalized_dims.size() - 1) {
    operand_most_minor_dim =
        normalized_operand_dims[normalized_dims.size() - 2];
    if (bit_width * normalized_dims.back() <= kMaxBitsInMostMinorDimension &&
        bit_width * normalized_dims.back() *
                std::min(operand_most_minor_dim,
                         normalized_dims[normalized_dims.size() - 2]) >=
            8 * kMinDimensionToTransposeTiled) {
      // Tile size for transposition.
      int64_t shmem_usage_bytes =
          CeilOfRatio(kNumShmemBanks * (kNumShmemBanks + 1LL) * bit_width *
                          normalized_dims.back(),
                      8LL);
      return TransposeDescription{&hero, normalized_dims,
                                  normalized_permutation, shmem_usage_bytes};
    }
  } else if ((operand_most_minor_dim >= kMinDimensionToTransposeTiled &&
              normalized_dims.back() >= kMinDimensionToTransposeTiled) ||
             (operand_most_minor_dim >= kMinDimensionToTransposeTiled2 &&
              normalized_dims.back() >= kMinDimensionToTransposeTiled2 &&
              operand_most_minor_dim * normalized_dims.back() >=
                  kMinTotalDimensionsToTransposeTiled)) {
    // TODO(b/415741994): TransposeEmitter is regressing for S4 when the last
    // dimension is being transposed. The issue seems to be related to bank
    // conflicts but a proper investigation is needed.
    if (bit_width == 4) {
      return std::nullopt;
    }
    int64_t shmem_usage_bytes =
        CeilOfRatio(kNumShmemBanks * (kNumShmemBanks + 1LL) * bit_width, 8LL);
    return TransposeDescription{&hero, normalized_dims, normalized_permutation,
                                shmem_usage_bytes};
  }
  return std::nullopt;
}

PackedTransposeDescription::PackedTransposeDescription(
    const TransposeDescription& description)
    : transpose(Cast<HloTransposeInstruction>(description.instr)) {
  permutation = llvm::to_vector<3>(description.permutation);
  inv_permutation = llvm::to_vector<3>(InversePermutation(permutation));
  canonical_output_shape = llvm::to_vector<3>(description.dimensions);
  canonical_permutation = llvm::to_vector<3>(description.permutation);

  // If the last dimension is transposed, add a size-1 B dimension.
  if (canonical_permutation.back() != canonical_output_shape.size() - 1) {
    canonical_permutation.push_back(canonical_output_shape.size());
    canonical_output_shape.push_back(1);
  }
  // Insert size-1 A dimension if necessary.
  auto rank = canonical_output_shape.size();
  // We know that the second to last dimension needs to be transposed, as
  // otherwise the TransposeDescription would not be normalized. Thus, the index
  // of the last transposed dimension is always rank - 2.
  if (canonical_permutation[rank - 3] != rank - 3) {
    canonical_output_shape.insert(canonical_output_shape.begin() + rank - 2, 1);
    for (auto& p : canonical_permutation) {
      if (p > rank - 3) p++;
    }
    canonical_permutation.insert(canonical_permutation.begin() + rank - 2,
                                 rank - 2);
  }
  canonical_inv_permutation =
      llvm::to_vector<3>(InversePermutation(canonical_permutation));
  canonical_input_shape = llvm::to_vector<3>(
      Permute(canonical_output_shape, canonical_inv_permutation));
}

std::string PackedTransposeDescription::ToString() const {
  return absl::Substitute(R"(
transpose: $0
canonical_input_shape: $1
canonical_output_shape: $2
canonical_permutation: $3
canonical_inv_permutation: $4
[T2, A, T1, B] = [$5, $6, $7, $8]
)",
                          transpose->ToString(),
                          absl::StrJoin(canonical_input_shape, ","),
                          absl::StrJoin(canonical_output_shape, ","),
                          absl::StrJoin(canonical_permutation, ","),
                          absl::StrJoin(canonical_inv_permutation, ","),
                          dim_T2(), dim_A(), dim_T1(), dim_B());
}

absl::StatusOr<absl::InlinedVector<int64_t, 3>> GetPackedTransposeTileSizes(
    const PackedTransposeDescription& spec) {
  // Check the side outputs, etc.
  int64_t bits_per_element = GetBitwidth(spec.elem_type());
  if (bits_per_element >= kBankBitwidth) {
    return absl::InvalidArgumentError("Element type is too large");
  }
  absl::InlinedVector<int64_t, 3> tile_sizes(spec.canonical_rank(), 1);
  int64_t vector_size = kBankBitwidth / bits_per_element;

  // The shmem size is `shmem_dim x shmem_dim`.
  int64_t shmem_dim = kNumShmemBanks * vector_size;
  int64_t tile_size_T1 = std::min(spec.dim_T1(), shmem_dim);
  int64_t tile_size_A = std::min(spec.dim_A(), shmem_dim / tile_size_T1);
  int64_t tile_size_T2 = std::min(spec.dim_T2(), shmem_dim);
  int64_t populated_shmem_rows = tile_size_T2;
  int64_t populated_shmem_cols = tile_size_A * tile_size_T1;

  // Do not use the packed transpose if there are not enough populated rows or
  // columns in shmem.
  const int64_t kNumMinPopulatedRowsOrColumns = 10 * vector_size;
  if (populated_shmem_cols < kNumMinPopulatedRowsOrColumns ||
      populated_shmem_rows < kNumMinPopulatedRowsOrColumns) {
    return absl::InvalidArgumentError("Not enough rows or columns in shmem");
  }

  // These divisibility constrains are too strict, we can do better.
  if (spec.dim_B() != 1 || populated_shmem_rows % vector_size != 0 ||
      populated_shmem_cols % vector_size != 0 ||
      spec.dim_T2() % tile_size_T2 % vector_size != 0) {
    return absl::InvalidArgumentError("The shape is not supported");
  }
  tile_sizes[spec.dim_T1_output_id()] = tile_size_T1;
  tile_sizes[spec.dim_T2_output_id()] = tile_size_T2;
  tile_sizes[spec.dim_A_id()] = tile_size_A;
  return tile_sizes;
}

HloInstructionAdaptor FindNonTrivialHero(const HloInstructionAdaptor& instr) {
  HloInstructionAdaptor hero = instr;

  // Go up the chain of trivial element-wise(+bitcast, -copy) operations. Note
  // that no memoization is needed due to number of operands constraints: we
  // never have to revisit same nodes.
  while (IsIntermediate(&hero.instruction(), /*allowed_operand_count=*/1) &&
         hero.parent().ContainsInstruction(hero.GetOperand(0))) {
    hero = hero.GetOperand(0);
  }

  // Try a bit harder to find a transpose or concat hero. The shared memory
  // transpose and concat emitters also work if there are elementwise ops with
  // more than 1 operand on the path between root and the root op. Search for
  // both in a single traversal, keeping transpose precedence over concatenate.
  std::optional<HloInstructionAdaptor> transpose_hero;
  std::optional<HloInstructionAdaptor> concat_hero;
  bool multiple_transposes = false;
  bool multiple_concats = false;
  auto record_candidate = [](std::optional<HloInstructionAdaptor>& slot,
                             bool& multiple, HloInstructionAdaptor node) {
    if (slot.has_value()) {
      multiple = true;
      slot = std::nullopt;
    } else if (!multiple) {
      slot = node;
    }
  };
  HloBfsConsumersFirstTraversal(
      {hero}, hero.parent(), [&](HloInstructionAdaptor node) {
        const HloInstruction& hlo = node.instruction();
        if (GetDescriptionForTiledTransposeEmitter(hlo).has_value()) {
          record_candidate(transpose_hero, multiple_transposes, node);
          return (multiple_transposes && multiple_concats)
                     ? TraversalResult::kInterrupt
                     : TraversalResult::kSkip;
        }
        if (hlo.opcode() == HloOpcode::kConcatenate) {
          record_candidate(concat_hero, multiple_concats, node);
          return (multiple_transposes && multiple_concats)
                     ? TraversalResult::kInterrupt
                     : TraversalResult::kSkip;
        }
        if (!IsIntermediate(&hlo, /*allowed_operand_count=*/3)) {
          return TraversalResult::kSkip;
        }
        return TraversalResult::kAdvance;
      });
  auto is_valid_hero = [](const std::optional<HloInstructionAdaptor>& cand) {
    return cand.has_value() &&
           !HloBfsAnyOf(cand->GetUsers(), cand->parent(), IsNonTrivialHeroUser,
                        /*visit_operands=*/false);
  };
  if (is_valid_hero(transpose_hero)) {
    return *transpose_hero;
  }
  if (is_valid_hero(concat_hero)) {
    return *concat_hero;
  }
  if (hero.opcode() != HloOpcode::kReduce) {
    return instr;
  }
  return hero;
}

const HloInstruction& FindNonTrivialHero(const HloInstruction& instr) {
  CHECK_NE(instr.opcode(), HloOpcode::kFusion);
  auto fusion_adaptor = HloFusionAdaptor::ForComputation(instr.parent());
  HloInstructionAdaptor instr_adaptor(instr, fusion_adaptor.get());
  return FindNonTrivialHero(instr_adaptor).instruction();
}

std::optional<std::string> GetCustomFusionConfigName(
    const HloInstruction* instr) {
  if (instr->opcode() != HloOpcode::kFusion ||
      instr->fusion_kind() != HloInstruction::FusionKind::kCustom) {
    return std::nullopt;
  }
  absl::StatusOr<GpuBackendConfig> backend_config =
      instr->backend_config<GpuBackendConfig>();
  if (!backend_config.ok() || !backend_config->has_fusion_backend_config()) {
    return std::nullopt;
  }
  const FusionBackendConfig& fusion_backend_config =
      backend_config->fusion_backend_config();
  if (!fusion_backend_config.has_custom_fusion_config()) {
    return std::nullopt;
  }
  return fusion_backend_config.custom_fusion_config().name();
}

}  // namespace gpu
}  // namespace xla
