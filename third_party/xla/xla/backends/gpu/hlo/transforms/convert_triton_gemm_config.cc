/* Copyright 2024 The OpenXLA Authors.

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

#include "xla/backends/gpu/hlo/transforms/convert_triton_gemm_config.h"

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/codegen/triton/support.h"
#include "xla/backends/gpu/codegen/triton/triton_gemm_config.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/triton_emitter_constraints.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/codegen/emitters/symbolic_expr_context_mlir.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/tiling/tiled_hlo.h"
#include "xla/hlo/analysis/tiling/tiling_space.h"
#include "xla/hlo/ir/dfs_hlo_visitor_with_default.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/service/call_graph.h"
#include "xla/service/decision.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/matmul_indexing_utils.h"
#include "xla/shape.h"
#include "xla/stream_executor/device_description.h"
#include "xla/util.h"
#include "xla/xla.pb.h"

namespace xla::gpu {
namespace {

using ::mlir::MLIRContext;
using ::xla::xtile::BlockLevelParameters;

// Extracts the TritonGemmConfig from the given fusion's backend config.
absl::StatusOr<TritonGemmConfig> GetTritonGemmConfig(
    const HloFusionInstruction& fusion) {
  ABSL_ASSIGN_OR_RETURN(auto gpu_config, fusion.backend_config<GpuBackendConfig>());
  const FusionBackendConfig& backend_config =
      gpu_config.fusion_backend_config();
  if (!backend_config.has_triton_gemm_config()) {
    return absl::NotFoundError(
        "The fusion's backend config doesn't have a triton_gemm_config.");
  }
  return TritonGemmConfig::FromProto(backend_config.triton_gemm_config());
}

absl::Status IsDot(const HloInstruction& dot) {
  if (HloPredicateIsNotOp<HloOpcode::kDot, HloOpcode::kScaledDot>(&dot)) {
    return absl::InternalError(
        absl::StrCat("Expected a dot instruction but got ", dot.ToString()));
  }
  return absl::OkStatus();
}

bool IsScaledDotWithTritonEnabled(const HloModuleConfig& module_config) {
  const DebugOptions& debug_options = module_config.debug_options();
  return debug_options.xla_gpu_experimental_scaled_dot_with_triton();
}

class ConvertTritonGemmConfigVisitor : public DfsHloRewriteVisitor {
 public:
  explicit ConvertTritonGemmConfigVisitor(
      MLIRContext* mlir_context,
      const se::DeviceDescription& device_description)
      : mlir_context_(mlir_context), device_description_(device_description) {}

 private:
  absl::Status HandleFusion(HloInstruction* instruction) override {
    HloFusionInstruction* fusion = Cast<HloFusionInstruction>(instruction);
    // Check if we target this fusion.
    absl::StatusOr<TritonGemmConfig> config = GetTritonGemmConfig(*fusion);
    if (absl::IsNotFound(config.status())) {
      VLOG(2) << "Skipping fusion as it does not have a TritonGemmConfig";
      return absl::OkStatus();
    }
    ABSL_RETURN_IF_ERROR(config.status());
    return RewriteFusion(fusion, *config);
  }

  absl::Status RewriteFusion(HloFusionInstruction* fusion,
                             const TritonGemmConfig& config) {
    HloComputation* computation = fusion->called_computation();

    std::vector<HloOpcode> dot_opcodes = {HloOpcode::kDot};
    bool scaled_dot_enabled =
        IsScaledDotWithTritonEnabled(fusion->GetModule()->config());
    if (scaled_dot_enabled) {
      dot_opcodes.push_back(HloOpcode::kScaledDot);
    }
    HloInstruction* dot =
        hlo_query::GetFirstInstructionWithOpcode(*computation, dot_opcodes);
    if (dot == nullptr) {
      VLOG(2) << "Skipping fusion as it has no dot instruction";
      return absl::OkStatus();
    }

    // Annotate the dot with the contraction tile size.
    ABSL_ASSIGN_OR_RETURN(xla::xtile::Tile tile_sizes,
                     dot->backend_config<xla::xtile::Tile>());
    tile_sizes.add_sizes(config.block_k);
    ABSL_RETURN_IF_ERROR(dot->set_backend_config(tile_sizes));

    // Annotate the fusion itself with the block-level parameters.
    ABSL_ASSIGN_OR_RETURN(GpuBackendConfig gpu_config,
                     fusion->backend_config<GpuBackendConfig>());
    FusionBackendConfig& backend_config =
        *gpu_config.mutable_fusion_backend_config();
    backend_config.clear_triton_gemm_config();
    backend_config.set_kind(kTritonNestedGemmFusionKind);

    ABSL_ASSIGN_OR_RETURN(BlockLevelParameters block_level_parameters,
                     FindBlockLevelParameters(dot, config, mlir_context_,
                                              device_description_));

    *backend_config.mutable_block_level_fusion_config() =
        block_level_parameters.ToBlockLevelFusionConfig();
    ABSL_RETURN_IF_ERROR(fusion->set_backend_config(gpu_config));

    MarkAsChanged();
    if (CodegenDecision can_codegen_computation = IsTritonSupportedComputation(
            *fusion->called_computation(),
            device_description_.gpu_compute_capability());
        !scaled_dot_enabled && !can_codegen_computation) {
      return absl::InternalError(absl::StrCat(
          "Computation of fusion ", fusion->ToString(),
          " is not supported by Triton: ", can_codegen_computation.Explain()));
    }
    return absl::OkStatus();
  }

  MLIRContext* mlir_context_;
  const se::DeviceDescription& device_description_;
};

}  // namespace

absl::StatusOr<bool> ConvertTritonGemmConfig::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  auto call_graph = CallGraph::Build(module, execution_threads);
  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    ConvertTritonGemmConfigVisitor visitor(mlir_context_, device_description_);
    ABSL_RETURN_IF_ERROR(computation->Accept(&visitor));
    changed |= visitor.changed();
  }
  return changed;
}

// Finds the block-level parameters using the experimental TilingSpace
// propagation framework.
absl::StatusOr<BlockLevelParameters> FindBlockLevelParameters(
    const HloFusionAdaptor& fusion_adaptor, const HloInstruction* dot,
    const TritonGemmConfig& config, SymbolicExprContext* symbolic_expr_context,
    const se::DeviceDescription& device_description) {
  // M and N block sizes are defined at the fusion root output. However, because
  // the output shape may be transposed, elementwise fused, or broadcasted, M
  // and N can correspond to arbitrary dimensions at the root. This function
  // loops through all placements of `block_m` and `block_n` among the output
  // dimensions, and maps these candidate outputs along with `block_k` to the
  // fusion's tiling space. It verifies that all constraints are satisfied and
  // that backward-propagating the root tile results in the expected tile sizes
  // [1, ..., 1, block_m, block_n] at the core `dot` instruction. `block_m`
  // (`block_n`) is omitted if the LHS (RHS) has no non-contracting dimension.
  // TODO(b/515334583): when supported, we can propagate tile from the dot
  // directly, avoiding the need to play with the output tiles.
  using DimensionSemantics = TilingSpace::DimensionSemantics;
  using DimensionInfo = TilingSpace::DimensionInfo;

  // An operand without non-contracting dimensions (vector-matrix product) has
  // no M (or N) tile.
  ABSL_ASSIGN_OR_RETURN(auto operands_dims, DotOperandDims::FromDot(dot));
  llvm::SmallVector<int64_t, 2> mn_tile_sizes;
  if (operands_dims[0].Rank(DotOperandDims::kNonContracting) > 0) {
    mn_tile_sizes.push_back(config.block_m);
  }
  if (operands_dims[1].Rank(DotOperandDims::kNonContracting) > 0) {
    mn_tile_sizes.push_back(config.block_n);
  }
  auto with_leading_ones = [&](int64_t rank) {
    llvm::SmallVector<int64_t> tile_sizes(rank - mn_tile_sizes.size(), 1);
    tile_sizes.append(mn_tile_sizes);
    return tile_sizes;
  };

  llvm::SmallVector<int64_t> expected_dot_tile_sizes =
      with_leading_ones(dot->shape().dimensions().size());
  if (fusion_adaptor.GetRoots().size() != 1) {
    return absl::InternalError(
        absl::StrCat("Expected fusion to have a single root, got ",
                     fusion_adaptor.GetRoots().size()));
  }
  int64_t root_rank = fusion_adaptor.GetRoots()[0].shape().dimensions().size();
  if (root_rank < mn_tile_sizes.size()) {
    return absl::InternalError(
        absl::StrCat("Expected computation root shape to have rank >= ",
                     mn_tile_sizes.size(), ", got ", root_rank));
  }
  llvm::SmallVector<int64_t> parallel_tile_sizes = with_leading_ones(root_rank);
  absl::c_sort(parallel_tile_sizes);

  do {
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<TilingSpace> ts,
        TilingSpace::Create(fusion_adaptor, symbolic_expr_context));
    llvm::SmallVector<int64_t> tile_sizes;
    tile_sizes.reserve(ts->num_dimensions());
    for (const DimensionInfo& dim : ts->dimensions()) {
      if (dim.type == DimensionSemantics::kParallel) {
        if (dim.dim_position >= parallel_tile_sizes.size()) {
          return absl::InternalError(
              "Parallel dimension position out of bounds");
        }
        tile_sizes.push_back(parallel_tile_sizes[dim.dim_position]);
      } else if (dim.type == DimensionSemantics::kSequential) {
        tile_sizes.push_back(dim.hlo == dot ? config.block_k : 1);
      }
    }
    absl::Status assign_status = ts->AssignTileSizes(tile_sizes);
    if (!assign_status.ok()) {
      VLOG(8) << "Skipping output tile sizes "
              << absl::StrJoin(parallel_tile_sizes, ",")
              << " as tiling assignment failed: " << assign_status.message();
      continue;
    }
    absl::StatusOr<TiledHloComputation> tiled_computation =
        TiledHloComputation::Tile(fusion_adaptor, std::move(ts));
    if (!tiled_computation.ok()) {
      VLOG(8) << "Failed to tile the computation with output tile sizes "
              << absl::StrJoin(parallel_tile_sizes, ",")
              << " with error: " << tiled_computation.status().message();
      continue;
    }

    Decision verification_status =
        VerifyTritonConstraints(*tiled_computation, device_description);
    if (!verification_status) {
      VLOG(8) << "Candidate tiling violates Triton constraints: "
              << verification_status.Explain();
      continue;
    }
    // Finds the corresponding tiled instruction for its original HLO
    // instruction.
    absl::Span<const TiledHloInstruction* const> instructions =
        tiled_computation->instructions();
    auto tiled_dot = absl::c_find_if(
        instructions, [&](const auto* tiled) { return tiled->hlo() == dot; });
    // That should never happen.
    CHECK(tiled_dot != instructions.end())
        << "Dot tiled instruction not found in tiled computation";
    absl::StatusOr<llvm::SmallVector<int64_t>> static_tile_sizes =
        (*tiled_dot)->tile().GetStaticTileSizes();
    if (!static_tile_sizes.ok()) {
      VLOG(8) << "Failed to get static tile sizes for dot instruction "
              << dot->ToString()
              << " with error: " << static_tile_sizes.status().message();
      continue;
    }

    if (*static_tile_sizes != expected_dot_tile_sizes) {
      VLOG(8) << "Skipping output tile sizes "
              << absl::StrJoin(parallel_tile_sizes, ",")
              << " as they don't produce expected dot tile sizes "
              << absl::StrJoin(expected_dot_tile_sizes, ",");
      continue;
    }

    BlockLevelParameters params;
    params.output_tile_sizes = {std::vector<int64_t>(
        parallel_tile_sizes.begin(), parallel_tile_sizes.end())};
    params.num_warps = config.num_warps;
    params.num_ctas = config.num_ctas;
    params.num_stages = config.num_stages;
    params.is_tma_allowed = config.is_tma_allowed;
    params.is_warp_specialization_allowed =
        config.is_warp_specialization_allowed;
    params.waves_per_eu = config.waves_per_eu;
    params.mfma_size = config.mfma_size;
    params.kpack = config.kpack;
    return params;
  } while (absl::c_next_permutation(parallel_tile_sizes));

  return absl::InternalError(
      "Couldn't find output tile sizes that satisfy TilingSpace constraints");
}

absl::StatusOr<BlockLevelParameters> FindBlockLevelParameters(
    const HloFusionAdaptor& fusion_adaptor, const HloInstruction* dot,
    const TritonGemmConfig& config, MLIRContext* mlir_context,
    const se::DeviceDescription& device_description) {
  RegisterSymbolicExprStorage(mlir_context);
  return FindBlockLevelParameters(fusion_adaptor, dot, config,
                                  GetSymbolicExprContext(mlir_context),
                                  device_description);
}

absl::StatusOr<BlockLevelParameters> FindBlockLevelParameters(
    const HloInstruction* dot, const TritonGemmConfig& config,
    MLIRContext* mlir_context,
    const se::DeviceDescription& device_description) {
  ABSL_RETURN_IF_ERROR(IsDot(*dot));
  // This logic only works for a very narrow subset of fusions: dot is the only
  // instruction that have a contracting dimension and all tile sizes except
  // m, n, and k are 1.
  const HloComputation* computation = dot->parent();
  return FindBlockLevelParameters(
      *HloFusionAdaptor::ForComputation(computation), dot, config, mlir_context,
      device_description);
}

}  // namespace xla::gpu
