/* Copyright 2025 The OpenXLA Authors.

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

#include "xla/backends/cpu/codegen/tiled/tiled_fusion_emitter.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "xla/backends/cpu/codegen/kernel_api_ir_builder.h"
#include "xla/backends/cpu/codegen/tiled/tiled_fusion_support.h"
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/codegen/emitters/kernel_api_builder.h"
#include "xla/codegen/emitters/symbolic_expr_context_mlir.h"
#include "xla/codegen/kernel_definition.h"
#include "xla/codegen/kernel_spec.h"
#include "xla/codegen/mlir_kernel_source.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/codegen/xtile/codegen/fusion_emitter.h"
#include "xla/codegen/xtile/tiling_from_block_parameters.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/indexing/symbolic_map.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/tiling/tile.h"
#include "xla/hlo/analysis/tiling/tiled_hlo.h"
#include "xla/hlo/analysis/tiling/tiling_space.h"
#include "xla/hlo/analysis/tiling/tiling_util.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/primitive_util.h"
#include "xla/runtime/work_dimensions.h"
#include "xla/service/buffer_assignment.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla::cpu {
namespace {

using llvm::SmallVector;
using ::xla::xtile::BlockLevelParameters;

constexpr int64_t kCacheLineSize = 64;

// Super simple cost model that calculates the total number of cache line hits
// for the tiled computation. This doesn't take into account cache re-use
// between tiles or computation overheads, but it is a quick and easy heuristic
// that seems to give ok results.
// TODO(willfroom): Implement a cost model similar to
// GpuPerformanceModelWithIndexingAnalysis.
int64_t EvaluateSymbolicCost(
    const TiledHloComputation& symbolic_computation,
    llvm::ArrayRef<int64_t> candidate_tile_sizes,
    const absl::flat_hash_set<const HloInstruction*>& operands) {
  const TilingSpace& space = symbolic_computation.tiling_space();
  int64_t num_dims = space.num_dimensions();

  // Dimensions (tile IDs) default to 0; symbols hold the expanded tile sizes.
  llvm::SmallVector<int64_t, 4> expanded_tile_sizes =
      space.ExpandTileSizes(candidate_tile_sizes);
  std::vector<int64_t> dim_values(num_dims, 0);

  int64_t per_tile_cost = 0;

  auto cost_inst = [&](const TiledHloInstruction& inst) {
    const Shape& shape = inst.hlo()->shape();
    if (ShapeUtil::IsEffectiveScalar(shape)) {
      per_tile_cost += 1;
      return;
    }

    const OpTile& tile = inst.tile();
    // A size-one dimension does not affect the memory stride of the next
    // dimension in layout order. Estimate contiguous accesses along the first
    // non-unit dimension so column vectors get the same cost as flat vectors.
    auto minor_to_major = LayoutUtil::MinorToMajor(shape.layout());
    auto contiguous = absl::c_find_if(minor_to_major, [&](int64_t dim) {
      return shape.dimensions(dim) != 1;
    });
    // Effective scalars have already returned above.
    int64_t minor_dim_idx = *contiguous;

    // Estimate cost based on cache line hits (touched cache lines).
    // We calculate the number of cache lines needed for the minor dimension,
    // taking into account its stride, and multiply by the sizes of the
    // non-minor dimensions (rounded up to power of 2 for padding).
    int64_t tile_minor_size = 1;
    int64_t tile_minor_stride = 1;
    int64_t non_minor_size = 1;
    int64_t tile_rank = tile.dim_tiles().size();

    for (int i = 0; i < tile_rank; ++i) {
      int64_t size = EvaluateSymbolicExpr(tile.dim_tiles()[i].size, dim_values,
                                          expanded_tile_sizes);
      int64_t stride = EvaluateSymbolicExpr(tile.dim_tiles()[i].stride,
                                            dim_values, expanded_tile_sizes);
      int64_t padded_size = llvm::PowerOf2Ceil(size);

      if (i == minor_dim_idx) {
        tile_minor_size = padded_size;
        tile_minor_stride = stride;
      } else {
        non_minor_size *= padded_size;
      }
    }

    // If the tile has fewer dimensions than the shape (e.g. due to reduction
    // or dimension collapsing), the minor dimension might not be present in
    // the tile. In that case, we default to 1 (tile_minor_size and
    // tile_minor_stride remain 1).

    int64_t element_bytes =
        ShapeUtil::ByteSizeOfPrimitiveType(shape.element_type());

    // Calculate cache lines touched by the minor dimension.
    // If stride is 0 (broadcast), we touch 1 cache line.
    // If stride is large, we touch at most `tile_minor_size` cache lines.
    int64_t minor_cache_lines = CeilOfRatio(
        tile_minor_size * tile_minor_stride * element_bytes, kCacheLineSize);
    minor_cache_lines = std::max(int64_t{1}, minor_cache_lines);
    minor_cache_lines = std::min(tile_minor_size, minor_cache_lines);

    per_tile_cost += non_minor_size * minor_cache_lines;
  };

  for (const auto* root : symbolic_computation.roots()) {
    cost_inst(*root);
  }
  for (const auto* inst : symbolic_computation.instructions()) {
    // The tiling computation doesn't explicitly contain the parameter
    // instructions so we instead just check which instructions are operands to
    // the fusion.
    if (operands.contains(inst->hlo())) {
      cost_inst(*inst);
    }
  }
  int64_t num_output_tiles = 1;
  for (auto [index, dim] : llvm::enumerate(space.dimensions())) {
    if (dim.type == TilingSpace::DimensionSemantics::kParallel) {
      int64_t val = expanded_tile_sizes[index];
      num_output_tiles *= CeilOfRatio(dim.dimension_size, val);
    }
  }
  return per_tile_cost * num_output_tiles;
}

absl::StatusOr<KernelDefinition<MlirKernelSource>> CreateTiledKernelDefinition(
    mlir::MLIRContext& context, const HloFusionInstruction& fusion,
    const BufferAssignment* buffer_assignment, absl::string_view name,
    int64_t num_work_groups, mlir::OwningOpRef<mlir::ModuleOp> module) {
  VLOG(8) << "num_work_groups: " << num_work_groups;
  module->setName(absl::StrCat("__compute_module", "_", name));

  module->getOperation()->setAttr(
      xla::CpuMemoryRegionNameAttr::name,
      mlir::StringAttr::get(
          &context, BuildModuleMemoryRegionName("tiled_emitter", &fusion)));

  WorkDimensions work_dimensions;
  work_dimensions.num_work_groups.x = num_work_groups;
  ABSL_ASSIGN_OR_RETURN(KernelSpec kernel_spec,
                   emitters::GetKernelSpec(name, fusion, buffer_assignment,
                                           work_dimensions));
  return KernelDefinition<MlirKernelSource>(
      std::move(kernel_spec), MlirKernelSource(std::move(module)));
}

int64_t GetVectorWidthBits(const DebugOptions& debug_options) {
  TargetMachineOptions target_machine_options(debug_options);
  bool has_avx512 = absl::c_any_of(
      target_machine_options.enabled_features(), [](absl::string_view feature) {
        return absl::StrContains(feature, "avx512");
      });
  int64_t prefer_vector_width = debug_options.xla_cpu_prefer_vector_width();
  if (prefer_vector_width <= 0) {
    prefer_vector_width = 256;
  }
  return std::min<int64_t>(prefer_vector_width, has_avx512 ? 512 : 256);
}

const HloInstruction* FindSingleTiledDot(const HloFusionInstruction& fusion) {
  const HloInstruction* dot = nullptr;
  for (const HloInstruction* inst : fusion.fused_instructions()) {
    if (inst->opcode() == HloOpcode::kDot) {
      if (dot != nullptr || !IsSupportedTiledDot(*inst)) {
        return nullptr;
      }
      dot = inst;
    }
  }
  return dot;
}

int64_t ComputeFreeDimSize(const Shape& shape,
                           absl::Span<const int64_t> batch_dims,
                           absl::Span<const int64_t> contracting_dims) {
  int64_t free_size = 1;
  for (int64_t dim : GetNonContractingDims(shape.dimensions().size(),
                                           contracting_dims, batch_dims)) {
    free_size *= shape.dimensions(dim);
  }
  return free_size;
}

// Ports the GEMV and GEMM tile-size heuristics from `DotOpEmitter`:
//  - GEMV: `tile_b = 1`, swapping `(8, V_acc)` vs `(V_acc, 8)` by matrix minor
//    layout.
//  - GEMM: `tile_b = 1`, `[8, V_acc]` output tiles reducing over `tile_k = 8`
//    (rounding `DotOpEmitter`'s `(11, 9, 1 vector)` down to powers of two).
SmallVector<int64_t, 4> GetDotTileSizes(const HloFusionInstruction& fusion,
                                        const HloInstruction& dot,
                                        const TilingSpace& tiling_space,
                                        int64_t vector_width_bits) {
  const Shape& lhs_shape = dot.operand(0)->shape();
  const Shape& rhs_shape = dot.operand(1)->shape();
  const DotDimensionNumbers& dnums = dot.dot_dimension_numbers();
  int64_t num_batch = dnums.lhs_batch_dimensions_size();

  int64_t lhs_free_size =
      ComputeFreeDimSize(lhs_shape, dnums.lhs_batch_dimensions(),
                         dnums.lhs_contracting_dimensions());
  int64_t rhs_free_size =
      ComputeFreeDimSize(rhs_shape, dnums.rhs_batch_dimensions(),
                         dnums.rhs_contracting_dimensions());

  const HloInstruction* root = fusion.fused_expression_root();
  const bool root_matches_dot =
      root == &dot || (root->IsElementwise() &&
                       root->shape().dimensions() == dot.shape().dimensions());
  PrimitiveType dtype = dot.shape().element_type();
  int64_t bit_width = primitive_util::BitWidth(dtype);
  // Size tiles by the accumulator bit width (`BF16`/`F16` accumulate in `F32`)
  // so accumulator rows fit in a single SIMD register and K-minor GEMVs stay
  // within `HoistGemvReductionPass`'s 8-register cap. Cap at 16 so
  // `8x16`/`16x8` transposes stay on `LowerVector2DTransposeOp`.
  int64_t acc_bit_width = primitive_util::IsFloatingPointType(dtype)
                              ? std::max<int64_t>(bit_width, 32)
                              : bit_width;
  int64_t vector_width_elems =
      std::clamp<int64_t>(vector_width_bits / acc_bit_width, 1, 16);

  int64_t tile_m;
  int64_t tile_n;
  int64_t tile_k;
  if (lhs_free_size == 1 || rhs_free_size == 1) {
    bool is_lhs_vector = lhs_free_size == 1 && rhs_free_size > 1;
    const Shape& matrix_shape = is_lhs_vector ? rhs_shape : lhs_shape;
    int64_t matrix_contracting_dim = is_lhs_vector
                                         ? dnums.rhs_contracting_dimensions(0)
                                         : dnums.lhs_contracting_dimensions(0);
    bool is_k_minor =
        LayoutUtil::Minor(matrix_shape.layout(), 0) == matrix_contracting_dim;
    constexpr int64_t kGemvTilingFactor = 8;
    int64_t tile_free = is_k_minor ? kGemvTilingFactor : vector_width_elems;
    tile_m = tile_free;
    tile_n = tile_free;
    tile_k = is_k_minor ? vector_width_elems : kGemvTilingFactor;
  } else {
    constexpr int64_t kGemmTileM = 8;
    constexpr int64_t kGemmTileK = 8;
    tile_m = kGemmTileM;
    tile_n = vector_width_elems;
    tile_k = kGemmTileK;
  }

  SmallVector<int64_t, 4> tile_sizes;
  tile_sizes.reserve(tiling_space.num_dimensions());
  for (const auto& dim : tiling_space.dimensions()) {
    int64_t dim_pow2 =
        std::max<int64_t>(1, llvm::PowerOf2Ceil(dim.dimension_size));
    if (dim.type == TilingSpace::DimensionSemantics::kSequential) {
      tile_sizes.push_back(std::min<int64_t>(tile_k, dim_pow2));
    } else if (dim.dimension_size == 1 ||
               (root_matches_dot && dim.dim_position < num_batch)) {
      tile_sizes.push_back(1);
    } else if (root_matches_dot && dim.dim_position == num_batch) {
      tile_sizes.push_back(std::min<int64_t>(tile_m, dim_pow2));
    } else {
      tile_sizes.push_back(std::min<int64_t>(tile_n, dim_pow2));
    }
  }
  return tile_sizes;
}

absl::StatusOr<TiledHloComputation> GetTiledHloComputation(
    mlir::MLIRContext& context, const HloFusionInstruction& fusion,
    std::optional<BlockLevelParameters> block_level_parameters) {
  ABSL_RETURN_IF_ERROR(VerifyTensorRanks(fusion));

  std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
      HloFusionAdaptor::ForInstruction(&fusion);
  const DebugOptions& debug_options =
      fusion.GetModule()->config().debug_options();
  if (block_level_parameters.has_value()) {
    ABSL_ASSIGN_OR_RETURN(
        TiledHloComputation tiled_computation,
        xtile::TileFusionFromBlockParameters(
            *fusion_adaptor, *block_level_parameters,
            debug_options
                .xla_gpu_experimental_enable_same_shape_multi_output_fusion(),
            &context));
    tiled_computation.Simplify();
    tiled_computation.SortInstructionsPostOrder();
    return tiled_computation;
  }

  RegisterSymbolicExprStorage(&context);
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, GetSymbolicExprContext(&context)));
  using ValidTilings = std::vector<SmallVector<int64_t, 4>>;
  ValidTilings candidates;

  int64_t vector_width = GetVectorWidthBits(debug_options);

  const HloInstruction* tiled_dot = FindSingleTiledDot(fusion);
  const bool bypass_tile_filter = tiled_dot != nullptr;
  if (tiled_dot != nullptr) {
    // Intentionally try only the dot-specific register tile sizes (falling back
    // to the loop emitter if fused ops reject them) rather than enumerating
    // generic `GetCandidateTilings()` candidates whose cost model is
    // dot-unaware.
    candidates.push_back(
        GetDotTileSizes(fusion, *tiled_dot, *tiling_space, vector_width));
  } else {
    ABSL_ASSIGN_OR_RETURN(candidates, tiling_space->GetCandidateTilings());
  }

  // 1. Construct the Symbolic Graph EXACTLY ONCE on the stack/heap.
  std::unique_ptr<TilingSpace> base_tiling_space = tiling_space->Clone();
  ABSL_ASSIGN_OR_RETURN(
      TiledHloComputation symbolic_computation,
      TiledHloComputation::Tile(*fusion_adaptor, std::move(tiling_space)));

  absl::flat_hash_set<const HloInstruction*> operands(fusion.operands().begin(),
                                                      fusion.operands().end());

  // 2. Evaluate all candidates by substituting concrete tile sizes into the
  // symbolic tiles of roots and operands.
  int64_t max_vector_tile_size = vector_width / 32;

  struct Candidate {
    SmallVector<int64_t, 4> padded_tile_sizes;
    int64_t cost;
  };
  std::vector<Candidate> evaluated_candidates;
  evaluated_candidates.reserve(candidates.size());
  for (const auto& tile_sizes : candidates) {
    auto padded_tile_sizes = GetPaddedTileSizes(tile_sizes);
    // Skip large tiles, because we tile to the vector level.
    if (!bypass_tile_filter &&
        (Product(padded_tile_sizes) > 512 ||
         llvm::any_of(padded_tile_sizes, [max_vector_tile_size](int64_t size) {
           return size > max_vector_tile_size;
         }))) {
      continue;
    }
    int64_t cost =
        EvaluateSymbolicCost(symbolic_computation, padded_tile_sizes, operands);
    VLOG(2) << "Candidate: {" << absl::StrJoin(tile_sizes, ", ")
            << "} (padded: {" << absl::StrJoin(padded_tile_sizes, ", ")
            << "}) cost: " << cost;
    evaluated_candidates.push_back({std::move(padded_tile_sizes), cost});
  }
  std::sort(evaluated_candidates.begin(), evaluated_candidates.end(),
            [](const Candidate& a, const Candidate& b) {
              if (a.cost != b.cost) {
                return a.cost < b.cost;
              }
              return a.padded_tile_sizes < b.padded_tile_sizes;
            });

  // 3. Try to tile candidates in order of increasing cost.
  for (int i = 0; i < evaluated_candidates.size(); ++i) {
    const auto& candidate = evaluated_candidates[i];
    VLOG(2) << "Trying candidate " << i << ": {"
            << absl::StrJoin(candidate.padded_tile_sizes, ", ")
            << "} cost: " << candidate.cost;
    std::unique_ptr<TilingSpace> winning_tiling_space =
        base_tiling_space->Clone();
    if (const absl::Status status =
            winning_tiling_space->AssignTileSizes(candidate.padded_tile_sizes);
        !status.ok()) {
      VLOG(2) << "  AssignTileSizes failed: " << status;
      continue;
    }
    auto tiled_computation = TiledHloComputation::Tile(
        *fusion_adaptor, std::move(winning_tiling_space));
    if (tiled_computation.ok()) {
      tiled_computation->Simplify();
      tiled_computation->SortInstructionsPostOrder();
      VLOG(2) << "  Tiling succeeded! Winner picked.";
      return std::move(*tiled_computation);
    }
    VLOG(2) << "  Tiling failed: " << tiled_computation.status();
  }

  return absl::NotFoundError(absl::StrCat(
      "No valid tiled search candidates found for: ", fusion.name()));
}

absl::StatusOr<KernelDefinition<MlirKernelSource>> EmitTiledFusionKernelImpl(
    mlir::MLIRContext& context, const HloFusionInstruction& fusion,
    const BufferAssignment* buffer_assignment, absl::string_view name,
    int64_t num_work_groups, const TiledHloComputation& tiled_computation) {
  const TilingSpace& tiling_space = tiled_computation.tiling_space();
  int64_t num_parallel_tiles = 1;
  for (const auto& dim : tiling_space.dimensions()) {
    if (dim.type == TilingSpace::DimensionSemantics::kParallel) {
      CHECK(dim.tile_size.has_value());
      num_parallel_tiles *= CeilOfRatio(dim.dimension_size, *dim.tile_size);
    }
  }
  num_work_groups = std::max<int64_t>(num_work_groups, 1);
  int64_t num_tiles_per_pid =
      std::max<int64_t>(1, CeilOfRatio(num_parallel_tiles, num_work_groups));
  int64_t num_used_work_groups =
      std::max<int64_t>(1, CeilOfRatio(num_parallel_tiles, num_tiles_per_pid));
  VLOG(2) << "num_parallel_tiles: " << num_parallel_tiles;
  VLOG(2) << "num_work_groups: " << num_work_groups;
  VLOG(2) << "num_used_work_groups: " << num_used_work_groups;
  ABSL_ASSIGN_OR_RETURN(
      mlir::OwningOpRef<mlir::ModuleOp> module,
      xtile::EmitXTileModule(name, fusion, tiled_computation, context,
                             /*collective_spec=*/{},
                             /*gpu_cc=*/std::nullopt,
                             /*num_tiles_per_pid=*/num_tiles_per_pid,
                             /*is_cpu=*/true, /*num_pids=*/nullptr));
  return CreateTiledKernelDefinition(context, fusion, buffer_assignment, name,
                                     num_used_work_groups, std::move(module));
}

}  // namespace

TiledEmissionResult EmitTiledFusionKernel(
    mlir::MLIRContext& context, const HloFusionInstruction& fusion,
    const BufferAssignment* buffer_assignment, absl::string_view name,
    int64_t num_work_groups,
    std::optional<BlockLevelParameters> block_level_parameters) {
  VLOG(2) << "EmitTiledFusionKernel called for fusion: " << fusion.name();
  // If the block level params are set, we assume that the caller has already
  // verified that the fusion is supported by the tiled emitter.
  if (!block_level_parameters.has_value()) {
    absl::Status supported_status = CheckTiledFusionSupported(fusion);
    VLOG(2) << "  CheckTiledFusionSupported: " << supported_status;
    if (!supported_status.ok()) {
      return {absl::UnimplementedError(
                  "Fusion is not supported by the tiled CPU emitter."),
              /*tiling_succeeded=*/false};
    }
  }
  absl::StatusOr<TiledHloComputation> tiled_computation =
      GetTiledHloComputation(context, fusion, block_level_parameters);
  if (!tiled_computation.ok()) {
    return {tiled_computation.status(), /*tiling_succeeded=*/false};
  }
  return {EmitTiledFusionKernelImpl(context, fusion, buffer_assignment, name,
                                    num_work_groups, *tiled_computation),
          /*tiling_succeeded=*/true};
}

}  // namespace xla::cpu
