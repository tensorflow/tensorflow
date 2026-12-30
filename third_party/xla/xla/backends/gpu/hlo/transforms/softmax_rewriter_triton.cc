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

#include "xla/backends/gpu/hlo/transforms/softmax_rewriter_triton.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "xla/backends/gpu/codegen/triton/support.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/alias_info.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/fusion_analysis_cache.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_hlo_cost_analysis.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_indexing_performance_model.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model_base.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/backends/gpu/hlo/transforms/fusion/fusion_pipeline.h"
#include "xla/backends/gpu/hlo/transforms/fusion/fusion_wrapper.h"
#include "xla/backends/gpu/hlo/transforms/reduction_dimension_grouper.h"
#include "xla/backends/gpu/hlo/transforms/reduction_splitter.h"
#include "xla/backends/gpu/hlo/transforms/tree_reduction_rewriter.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/tiling/tiled_hlo.h"
#include "xla/hlo/analysis/tiling/tiling_space.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/pass/hlo_pass_fix.h"
#include "xla/hlo/pass/hlo_pass_pipeline.h"
#include "xla/hlo/transforms/instruction_fusion.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/layout_util.h"
#include "xla/service/decision.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tools/hlo_decomposer.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

using hlo_query::IsBroadcastOfParameter;
using hlo_query::IsBroadcastOfScalarConstant;

inline bool HasOneUse(const HloInstruction* instr) {
  return instr->user_count() == 1;
}

// A scalar constant is a splat without a broadcast. It appears where the other
// operand is a scalar too.
bool IsSplat(const HloInstruction& instr) {
  return hlo_query::IsScalarConstant(&instr) ||
         IsBroadcastOfScalarConstant(instr) || IsBroadcastOfParameter(instr);
}

// Chooses which operand to use for fusion processing. Taking in a unary or
// binary instruction, returns the first non-splat operand. If none is
// present, returns any operand.
HloInstruction* ChooseOperandForFusionProcessing(HloInstruction* instr) {
  CHECK_GT(instr->operand_count(), 0);
  CHECK_LE(instr->operand_count(), 2);

  if (instr->operand_count() > 1 && IsSplat(*instr->operand(0))) {
    return instr->mutable_operand(1);
  }
  return instr->mutable_operand(0);
}

bool IsTriviallyFusible(HloInstruction* instr,
                        const se::GpuComputeCapability& gpu_version,
                        int num_allowed_users = 1) {
  // Checks whether an op is trivially fusible. An op is said to be trivially
  // fusible if it does not increase the amount of memory read/written by the
  // resulting fusion, is compatible with any chosen tiling, and can be
  // codegen'd using Triton. The op is allowed to have up to num_allowed_users
  // users.
  if (instr->user_count() > num_allowed_users) {
    return false;
  }

  if (HloPredicateIsOp<HloOpcode::kBitcast>(instr)) {
    return true;
  }

  if (instr->IsElementwise() && instr->operand_count() == 1) {
    return static_cast<bool>(
        IsTritonSupportedInstructionForFusion(*instr, gpu_version));
  }

  // Elementwise binary ops are trivially fusible if the operands are the same,
  // or if exactly one of the operands is a splat constant.
  if (instr->IsElementwiseBinary()) {
    const HloInstruction* operand_0 = instr->operand(0);
    const HloInstruction* operand_1 = instr->operand(1);

    // Elementwise binary ops should be fused if both operands are the same and
    // if the operand is triton supported.
    if (operand_0 == operand_1) {
      return static_cast<bool>(
          IsTritonSupportedInstructionForFusion(*instr, gpu_version));
    }

    // For simplicity we only fuse elementwise binary ops with splat operands
    // if they contain one non-splat operand.
    if (IsSplat(*operand_0) ^ IsSplat(*operand_1)) {
      return static_cast<bool>(
          IsTritonSupportedInstructionForFusion(*instr, gpu_version));
    }
  }

  return false;
}

// Returns true if a trivially connected producer of 'consumer' with opcode
// 'opcode' exists. If such an instruction is found, the value of 'producer' is
// set to it. The definition of "trivial" operations is as given in
// 'IsTriviallyFusible'.
bool TrivialEdge(HloInstruction** producer, HloInstruction* consumer,
                 HloOpcode opcode,
                 const se::GpuComputeCapability& gpu_version) {
  while (consumer->opcode() != opcode) {
    if (IsTriviallyFusible(consumer, gpu_version)) {
      consumer = ChooseOperandForFusionProcessing(consumer);
    } else {
      return false;
    }
  }

  *producer = consumer;
  return true;
}

// Returns the broadcast that an operand of `root` is trivially connected to,
// and the other operand of `root`. Operand 1 is tried first, so that a root
// with a broadcast on both sides keeps matching the one it matched before
// operand 0 was considered.
std::optional<std::pair<HloInstruction*, HloInstruction*>>
MatchBroadcastOperand(HloInstruction* root,
                      const se::GpuComputeCapability& gpu_version) {
  for (int i : {1, 0}) {
    HloInstruction* broadcast;
    if (TrivialEdge(&broadcast, root->mutable_operand(i), HloOpcode::kBroadcast,
                    gpu_version)) {
      return std::make_pair(broadcast, root->mutable_operand(1 - i));
    }
  }
  return std::nullopt;
}

bool IsTriviallyConnectedProducerOf(
    HloInstruction* producer, HloInstruction* consumer,
    const se::GpuComputeCapability& gpu_version) {
  if (producer == consumer) {
    return true;
  }

  HloInstruction* found_producer = consumer;
  while (
      TrivialEdge(&found_producer, consumer, producer->opcode(), gpu_version)) {
    if (found_producer == producer) {
      return true;
    }

    if (!IsTriviallyFusible(found_producer, gpu_version)) {
      return false;
    }

    consumer = found_producer->mutable_operand(0);
  }

  return false;
}

// Creates a fusion corresponding to the input diamond. The resulting
// fusion instruction is added to the module, but is not yet inserted into the
// graph as a replacement of the original instructions.
//
// TODO(b/347956491): this awkward abstraction is needed to work around
// limitations of HloFusionAdaptor, which underpins the implementation of
// TilingSpace. We need to come up with a better solution.
absl::StatusOr<HloFusionInstruction*> MakeFusionForDiamond(
    const DiamondDescriptor& diamond) {
  auto [root, producer] = diamond;

  std::string suggested_name = "triton_softmax";
  HloComputation::Builder builder(absl::StrCat(suggested_name, "_computation"));
  // Original instruction -> fused one.
  absl::flat_hash_map<const HloInstruction*, HloInstruction*>
      old_to_new_mapping;

  int param = 0;
  old_to_new_mapping[producer] =
      builder.AddInstruction(HloInstruction::CreateParameter(
          param, producer->shape(), absl::StrCat("parameter_", param)));
  param++;

  std::vector<HloInstruction*> parameters = {producer};

  std::function<void(HloInstruction*)> create_computation =
      [&](HloInstruction* instr) -> void {
    if (old_to_new_mapping.contains(instr)) {
      return;
    }
    std::vector<HloInstruction*> new_operands;
    for (HloInstruction* operand : instr->mutable_operands()) {
      create_computation(operand);
      new_operands.push_back(old_to_new_mapping[operand]);
    }
    if (HloPredicateIsOp<HloOpcode::kParameter>(instr)) {
      old_to_new_mapping[instr] =
          builder.AddInstruction(HloInstruction::CreateParameter(
              param, instr->shape(), absl::StrCat("parameter_", param)));
      parameters.push_back(instr);
      param++;
    } else {
      old_to_new_mapping[instr] = builder.AddInstruction(
          instr->CloneWithNewOperands(instr->shape(), new_operands));
    }
  };
  create_computation(root);

  HloComputation* computation =
      root->GetModule()->AddComputationAndUnifyNamesAndIds(builder.Build(),
                                                           /*is_entry=*/false);

  HloInstruction* normalization_fusion =
      root->parent()->AddInstruction(HloInstruction::CreateFusion(
          root->shape(), HloInstruction::FusionKind::kCustom, parameters,
          computation));

  normalization_fusion->GetModule()->SetAndUniquifyInstrName(
      normalization_fusion, "triton_softmax");
  ABSL_ASSIGN_OR_RETURN(auto gpu_config,
                   normalization_fusion->backend_config<GpuBackendConfig>());
  FusionBackendConfig& backend_config =
      *gpu_config.mutable_fusion_backend_config();
  backend_config.set_kind(kTritonFusionKind);
  ABSL_RETURN_IF_ERROR(normalization_fusion->set_backend_config(gpu_config));
  return xla::Cast<HloFusionInstruction>(normalization_fusion);
}

// Runs an HLO pipeline to convert the `module` to the stage as it would look
// like in the main XLA:GPU compilation pipeline if the normalization diamond
// were not fused by SoftmaxRewriterTriton.
//
// Before the FusionPipeline, this function runs passes that are relevant to the
// instructions in the normalization diamond and are placed between
// SoftmaxRewriterTriton and PriorityFusion in the main compilation pipeline:
// passes that rewrite and split reductions.
absl::Status RunFusionPipeline(
    HloModule* module, const se::DeviceDescription& device_info,
    const HloCostAnalysis::ShapeSizeFunction& shape_size,
    const GpuAliasInfo* alias_info,
    SymbolicExprContextPool* absl_nonnull symbolic_expr_context_pool) {
  HloPassPipeline reduction_pipeline("reduction_pipeline");
  // Passes that run after SoftmaxRewriterTriton and before PriorityFusion and
  // transform reductions.
  reduction_pipeline.AddPass<ReductionDimensionGrouper>();
  reduction_pipeline.AddPass<HloPassFix<ReductionSplitter>>(
      device_info,
      /*ignore_small_reduce_dims=*/false);
  reduction_pipeline.AddPass<HloPassFix<TreeReductionRewriter>>(device_info);

  ABSL_RETURN_IF_ERROR(reduction_pipeline.Run(module).status());

  HloPassPipeline fusion_pipeline = FusionPipeline(
      module->config().debug_options(), shape_size, alias_info,
      /*thread_pool=*/nullptr, device_info, symbolic_expr_context_pool);
  // The main pipeline wraps the ops that are left unfused before scheduling.
  // Do the same here, so that every kernel is a fusion.
  fusion_pipeline.AddPass<FusionWrapper>(device_info);
  return fusion_pipeline.Run(module).status();
}

// Returns a run time estimate for instructions in the `fusion` if they were
// fused without SoftmaxRewriterTriton.
//
// This can help us understand how effective `ReductionSplitter` and
// `PriorityFusion` are for this fusion.
//
// In the bigger module, the instructions in the normalization diamond will be
// fused with other instructions around it, so it's not an exact estimate, but
// should be a good enough approximation.
absl::StatusOr<absl::Duration>
EstimateOptimizedHloRunTimeWithoutSoftMaxRewriterTriton(
    const HloFusionInstruction* fusion,
    const se::DeviceDescription& device_info,
    const HloCostAnalysis::ShapeSizeFunction& shape_size,
    const GpuAliasInfo* alias_info,
    SymbolicExprContextPool* absl_nonnull symbolic_expr_context_pool) {
  auto new_module = ExtractComputationIntoNewModule(
      *fusion->fused_instructions_computation());

  // After this call, the `new_module` will have instruction fused without
  // SoftmaxRewriterTriton.
  ABSL_RETURN_IF_ERROR(RunFusionPipeline(new_module.get(), device_info, shape_size,
                                    alias_info, symbolic_expr_context_pool));

  VLOG(3) << "priority fusion module: " << new_module->ToString();

  HloComputation* entry_computation = new_module->entry_computation();
  GpuHloCostAnalysis::Options cost_analysis_options{
      shape_size,
      /*per_second_rates=*/{},
      /*min_latencies_seconds=*/{},
      /*count_multiple_input_accesses=*/true};
  GpuHloCostAnalysis cost_analysis(cost_analysis_options, device_info);
  ABSL_RETURN_IF_ERROR(entry_computation->Accept(&cost_analysis));

  absl::Duration total_run_time = absl::ZeroDuration();

  GpuPerformanceModelOwning gpu_performance_model(device_info);
  for (const HloInstruction* instr : entry_computation->instructions()) {
    total_run_time += gpu_performance_model.Get()
                          .EstimateRunTimeForInstruction(instr, &cost_analysis)
                          .exec_time;
    // RunFusionPipeline has wrapped every op that becomes a kernel in a fusion.
    if (HloPredicateIsOp<HloOpcode::kFusion>(instr)) {
      total_run_time += GpuPerformanceModelBase::kKernelLaunchOverhead;
    }
  }

  return total_run_time;
}

// Returns an empty `FusionDecision` if the normalization diamond should be
// fused together. In that case, also chooses and tests the best block level
// parameters. Otherwise, returns a `FusionDecision` with an explanation why the
// normalization diamond should not be fused.
//
// If `use_cost_model_to_evaluate_fusions` is set to `true`, the function will
// also use the Cost Model to estimate the run time of the fused and unfused
// versions of the normalization diamond. If the fused version is slower,
// returns a `FusionDecision` to indicate that the function should not happen.
absl::StatusOr<FusionDecision>
DecideIfShouldFuseAndMaybeSetBlockLevelParameters(
    HloFusionInstruction* normalization_fusion,
    GpuPerformanceModelWithIndexingAnalysis& indexing_performance_model,
    const se::DeviceDescription& device_info,
    const HloCostAnalysis::ShapeSizeFunction& shape_size,
    const GpuAliasInfo* alias_info, bool use_cost_model_to_evaluate_fusions,
    SymbolicExprContextPool* absl_nonnull symbolic_expr_context_pool,
    tsl::thread::ThreadPool* thread_pool = nullptr) {
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(normalization_fusion);

  ABSL_ASSIGN_OR_RETURN(TiledRunTimeDataOrError tiled_runtime_data_or,
                   indexing_performance_model
                       .TryFindBestTilingForFusionAsync(
                           *fusion_adaptor,
                           thread_pool ? thread_pool->AsExecutor() : nullptr)
                       .Await());

  if (const auto* fusion_decision =
          std::get_if<FusionDecision>(&tiled_runtime_data_or)) {
    return FusionDecision::Forbid(
        absl::StrCat("Failed to find a tiling: ", fusion_decision->Explain()));
  }

  TiledRunTimeData tiled_runtime_data =
      std::get<TiledRunTimeData>(std::move(tiled_runtime_data_or));

  if (use_cost_model_to_evaluate_fusions) {
    ABSL_ASSIGN_OR_RETURN(absl::Duration run_time_without_softmax_rewriter,
                     EstimateOptimizedHloRunTimeWithoutSoftMaxRewriterTriton(
                         normalization_fusion, device_info, shape_size,
                         alias_info, symbolic_expr_context_pool));

    const absl::Duration run_time_with_softmax_rewriter =
        tiled_runtime_data.runtime_data.exec_time +
        GpuPerformanceModelBase::kKernelLaunchOverhead;

    VLOG(2) << "run time estimate if normalization diamond fused together: "
            << run_time_with_softmax_rewriter;
    VLOG(2)
        << "run time estimate if normalization diamond is not fused together: "
        << run_time_without_softmax_rewriter;

    if (run_time_without_softmax_rewriter < run_time_with_softmax_rewriter) {
      return FusionDecision::Forbid(
          "Run time estimate for without applying the custom normalization "
          "rewrite is faster.");
    }
  }

  ABSL_ASSIGN_OR_RETURN(auto backend_config,
                   normalization_fusion->backend_config<GpuBackendConfig>());
  *backend_config.mutable_fusion_backend_config()
       ->mutable_block_level_fusion_config() =
      tiled_runtime_data.block_level_parameters.ToBlockLevelFusionConfig();
  ABSL_RETURN_IF_ERROR(normalization_fusion->set_backend_config(backend_config));
  VLOG(2) << "Fusing with backend config: " << backend_config.DebugString();

  return FusionDecision::Allow();
}

absl::StatusOr<bool> MaybeFuseDiamondImpl(
    const DiamondDescriptor& diamond,
    GpuPerformanceModelWithIndexingAnalysis& indexing_performance_model,
    const se::DeviceDescription& device_info,
    const HloCostAnalysis::ShapeSizeFunction& shape_size,
    const GpuAliasInfo* alias_info, bool use_cost_model_to_evaluate_fusions,
    SymbolicExprContextPool* absl_nonnull symbolic_expr_context_pool,
    tsl::thread::ThreadPool* thread_pool = nullptr) {
  ABSL_ASSIGN_OR_RETURN(HloFusionInstruction * normalization_fusion,
                   MakeFusionForDiamond(diamond));
  HloInstruction* root = diamond.root;

  VLOG(2) << "MaybeFuseDiamondImpl: " << normalization_fusion->ToString();

  ABSL_ASSIGN_OR_RETURN(
      FusionDecision fusion_decision,
      DecideIfShouldFuseAndMaybeSetBlockLevelParameters(
          normalization_fusion, indexing_performance_model, device_info,
          shape_size, alias_info, use_cost_model_to_evaluate_fusions,
          symbolic_expr_context_pool, thread_pool));

  if (fusion_decision.IsForbidden()) {
    VLOG(2) << "Not fusing: " << fusion_decision.Explain();
    normalization_fusion->DetachFromOperandsAndUsers();
    ABSL_RETURN_IF_ERROR(normalization_fusion->parent()->RemoveInstruction(
        normalization_fusion));
    return false;
  }

  if (root->IsRoot()) {
    root->parent()->set_root_instruction(normalization_fusion);
    ABSL_RETURN_IF_ERROR(root->parent()->RemoveInstructionAndUnusedOperands(root));
  } else {
    ABSL_RETURN_IF_ERROR(
        root->parent()->ReplaceInstruction(root, normalization_fusion));
  }
  return true;
}

// Returns `true` if the diamond passed as a parameter can be tiled correctly.
absl::StatusOr<bool> CanTileDiamond(const DiamondDescriptor& diamond) {
  ABSL_ASSIGN_OR_RETURN(HloFusionInstruction * normalization_fusion,
                   MakeFusionForDiamond(diamond));
  SymbolicExprContext symbolic_expr_context;
  std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
      HloFusionAdaptor::ForInstruction(normalization_fusion);
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context));
  absl::StatusOr<TiledHloComputation> tiled_computation_or =
      TiledHloComputation::Tile(*fusion_adaptor, std::move(tiling_space));
  // We don't have concrete tile sizes here and don't validate Triton
  // constraints here.
  if (!tiled_computation_or.ok()) {
    VLOG(2) << absl::StrCat("TiledHloComputation::Tile failed: ",
                            tiled_computation_or.status());
  }
  bool can_tile = tiled_computation_or.ok();

  ABSL_RETURN_IF_ERROR(diamond.root->GetModule()->RemoveEmbeddedComputation(
      normalization_fusion->called_computation()));
  ABSL_RETURN_IF_ERROR(
      diamond.root->parent()->RemoveInstruction(normalization_fusion));

  return can_tile;
}

// Whether `broadcast` expands the result of `reduce` along exactly the
// dimension that `reduce` reduces.
bool BroadcastsAlongReducedDimension(const HloInstruction& broadcast,
                                     const HloInstruction& reduce) {
  const Shape& reduce_operand_shape = reduce.operand(0)->shape();
  const int64_t reduced_dimension = reduce.dimensions(0);
  if (ShapeUtil::EqualIgnoringElementType(broadcast.shape(),
                                          reduce_operand_shape)) {
    return !absl::c_linear_search(broadcast.dimensions(), reduced_dimension);
  }
  CHECK(broadcast.shape().has_layout());
  CHECK(reduce_operand_shape.has_layout());

  // Bitcasts on the way changed the shape, e.g. the reduce operand is
  // [8,16,32] and the broadcast is [1,8,16,32]. The reduced dimension then has
  // another index in the broadcast, or is split into several dimensions.
  // Bitcasts do not move data, so it is found by the number of elements before
  // it and by its size in physical layout. In the example, 8 elements come
  // before the dimension of size 16 in both shapes.
  //
  // The loop finds the dimensions that the broadcast expands. They have to be
  // adjacent, and the number of elements before them and their total size have
  // to match the reduced dimension. Dimensions of size 1 hold no data and are
  // skipped.
  int64_t elements_before_reduced = 1;
  for (int64_t i = 0; i < reduce_operand_shape.dimensions().size(); ++i) {
    const int64_t logical_dim =
        LayoutUtil::Major(reduce_operand_shape.layout(), i);
    if (logical_dim == reduced_dimension) {
      break;
    }
    elements_before_reduced *= reduce_operand_shape.dimensions(logical_dim);
  }
  const int64_t reduced_size =
      reduce_operand_shape.dimensions(reduced_dimension);

  int64_t elements_before_expanded = 1;
  int64_t expanded_size = 1;
  bool is_after_expanded = false;
  for (int64_t i = 0; i < broadcast.shape().dimensions().size(); ++i) {
    const int64_t logical_dim =
        LayoutUtil::Major(broadcast.shape().layout(), i);
    const int64_t size = broadcast.shape().dimensions(logical_dim);
    if (size == 1) {
      continue;
    }
    if (!absl::c_linear_search(broadcast.dimensions(), logical_dim)) {
      if (is_after_expanded) {
        return false;
      }
      expanded_size *= size;
    } else if (expanded_size == 1) {
      elements_before_expanded *= size;
    } else {
      is_after_expanded = true;
    }
  }
  return elements_before_expanded == elements_before_reduced &&
         expanded_size == reduced_size;
}

FusionDecision ShouldFuseReduction(const HloInstruction& reduce,
                                   const se::GpuComputeCapability& cc) {
  if (CodegenDecision is_supported = IsTritonSupportedInstruction(reduce, cc);
      !is_supported) {
    return FusionDecision::Forbid(is_supported.Explain());
  }

  if (reduce.dimensions().size() != 1) {
    return FusionDecision::Forbid(
        "The reductions in the diamond must reduce 1 dimension.");
  }

  // Ensure that the reduction's identity is either a constant or a supported
  // convert of a constant.
  const HloInstruction* identity = reduce.operand(1);
  bool should_fuse_identity =
      HloPredicateIsOp<HloOpcode::kConstant>(identity) ||
      (HloPredicateIsOp<HloOpcode::kConvert>(identity) &&
       identity->operand(0)->opcode() == HloOpcode::kConstant &&
       IsTritonSupportedInstruction(*identity, cc));
  if (!should_fuse_identity) {
    return FusionDecision::Forbid(
        "Reduction identity is not a constant or a supported convert of a "
        "constant.");
  }

  return FusionDecision::Allow();
}

DiamondMatchingDecision MatchesTritonCompatibleClosedReductionDiamondImpl(
    HloInstruction* instr, const se::GpuComputeCapability& cc) {
  if (!instr->IsElementwiseBinary()) {
    return FusionDecision::Forbid("Root is not elementwise binary.");
  }

  if (!IsTritonSupportedInstructionForFusion(*instr, cc)) {
    return FusionDecision::Forbid(
        "Root is not supported for Triton instruction.");
  }

  HloInstruction* producer;
  HloInstruction* reduce;

  // The fusion clones the root, so the operand order is kept.
  const auto broadcast_and_producer_operand = MatchBroadcastOperand(instr, cc);
  if (!broadcast_and_producer_operand.has_value()) {
    return FusionDecision::Forbid(
        "Could not find a trivial connection from root to a broadcast.");
  }
  const auto [broadcast, producer_operand] = *broadcast_and_producer_operand;

  if (!TrivialEdge(&reduce, broadcast->mutable_operand(0), HloOpcode::kReduce,
                   cc)) {
    return FusionDecision::Forbid(
        "Could not find a trivial connection from matched broadcast to a "
        "reduction.");
  }

  if (FusionDecision should_fuse_reduction = ShouldFuseReduction(*reduce, cc);
      !should_fuse_reduction) {
    VLOG(2) << should_fuse_reduction.Explain();
    return should_fuse_reduction;
  }

  // Ensure that the reduction's identity is either a constant or a supported
  // convert of a constant.
  const HloInstruction* identity = reduce->operand(1);
  bool should_fuse_identity =
      HloPredicateIsOp<HloOpcode::kConstant>(identity) ||
      (HloPredicateIsOp<HloOpcode::kConvert>(identity) &&
       identity->operand(0)->opcode() == HloOpcode::kConstant &&
       IsTritonSupportedInstruction(*identity, cc));
  if (!should_fuse_identity) {
    return FusionDecision::Forbid(
        "Reduction identity is not a constant or a supported convert of a "
        "constant.");
  }

  if (!HasOneUse(broadcast) || !HasOneUse(reduce)) {
    return FusionDecision::Forbid("More than one use of broadcast or reduce.");
  }

  producer = reduce->mutable_operand(0);

  if (!BroadcastsAlongReducedDimension(*broadcast, *reduce)) {
    return FusionDecision::Forbid(
        "Broadcast is not along the reduction dimension.");
  }

  while (IsTriviallyFusible(producer, cc)) {
    producer = ChooseOperandForFusionProcessing(producer);
  }

  if (!IsTriviallyConnectedProducerOf(producer, producer_operand, cc)) {
    return FusionDecision::Forbid("Producer is not trivially connected.");
  }

  if (producer != producer_operand && producer_operand->user_count() != 1) {
    return FusionDecision::Forbid("Unsupported root-producer connection.");
  }

  VLOG(2) << "Matched Softmax diamond with: ";
  VLOG(2) << "root: " << instr->ToString();
  VLOG(2) << "producer: " << producer->ToString();
  VLOG(2) << "broadcast: " << broadcast->ToString();
  VLOG(2) << "reduce: " << reduce->ToString();

  return producer;
}

}  // anonymous namespace

DiamondMatchingDecision
SoftmaxRewriterTriton::MatchesTritonCompatibleClosedReductionDiamond(
    HloInstruction* instr) const {
  return MatchesTritonCompatibleClosedReductionDiamondImpl(
      instr, device_info_.gpu_compute_capability());
}

absl::StatusOr<std::vector<DiamondDescriptor>>
SoftmaxRewriterTriton::FindAllFusibleNormalizationDiamonds(
    HloModule& module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) const {
  const se::GpuComputeCapability& cc = device_info_.gpu_compute_capability();
  std::vector<DiamondDescriptor> matched_diamonds;

  for (HloComputation* comp :
       module.MakeNonfusionComputations(execution_threads)) {
    if (!comp->caller_instructions(HloOpcode::kCustomCall).empty()) {
      continue;
    }
    for (HloInstruction* instr : comp->MakeInstructionPostOrder()) {
      auto producer =
          MatchesTritonCompatibleClosedReductionDiamondImpl(instr, cc);
      if (std::holds_alternative<HloInstruction*>(producer)) {
        DiamondDescriptor diamond{
            /*root=*/instr, /*producer=*/std::get<HloInstruction*>(producer)};
        // We filter out the diamonds that cannot be tiled correctly.
        ABSL_ASSIGN_OR_RETURN(bool can_tile_diamond, CanTileDiamond(diamond));
        if (can_tile_diamond) {
          matched_diamonds.push_back(diamond);
        } else {
          VLOG(2) << "Cannot tile the diamond pattern described by "
                  << "instructions " << instr->ToString() << " and "
                  << std::get<HloInstruction*>(producer)->ToString() << ".";
          continue;
        }
      } else {
        VLOG(2) << "Cannot match the diamond pattern for instruction "
                << instr->ToString()
                << ". Reason: " << std::get<FusionDecision>(producer).Explain();
      }
    }
  }

  return matched_diamonds;
}

absl::StatusOr<bool> SoftmaxRewriterTriton::MaybeFuseNormalizationDiamond(
    const DiamondDescriptor& diamond) {
  SymbolicExprContextPool symbolic_expr_context_pool =
      CreateSymbolicExprContextPool();
  return MaybeFuseNormalizationDiamond(diamond, &symbolic_expr_context_pool);
}

absl::StatusOr<bool> SoftmaxRewriterTriton::MaybeFuseNormalizationDiamond(
    const DiamondDescriptor& diamond,
    SymbolicExprContextPool* absl_nonnull symbolic_expr_context_pool) {
  HloFusionAnalysisCache fusion_analysis_cache(device_info_);
  GpuPerformanceModelWithIndexingAnalysis indexing_performance_model(
      &device_info_, &fusion_analysis_cache, shape_size_,
      diamond.root->GetModule()
          ->config()
          .debug_options()
          .xla_gpu_experimental_enable_same_shape_multi_output_fusion(),
      symbolic_expr_context_pool);

  return MaybeFuseDiamondImpl(diamond, indexing_performance_model, device_info_,
                              shape_size_, alias_info_,
                              use_cost_model_to_evaluate_fusions_,
                              symbolic_expr_context_pool, thread_pool_);
}

absl::StatusOr<bool> SoftmaxRewriterTriton::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  ABSL_RETURN_IF_ERROR(EnsureTritonSupportsComputeCapability(
      device_info_.gpu_compute_capability()));

  ABSL_ASSIGN_OR_RETURN(
      std::vector<DiamondDescriptor> diamonds,
      FindAllFusibleNormalizationDiamonds(*module, execution_threads));

  SymbolicExprContextPool symbolic_expr_context_pool =
      CreateSymbolicExprContextPool();
  bool changed = false;
  // The diamonds must be emitted in reverse order, to make sure that producer
  // instructions are emitted correctly when the root of diamond n is exactly
  // the producer of diamond n+1.
  for (auto diamond = diamonds.rbegin(); diamond != diamonds.rend();
       ++diamond) {
    auto fused_statusor =
        MaybeFuseNormalizationDiamond(*diamond, &symbolic_expr_context_pool);
    if (!fused_statusor.ok()) {
      VLOG(2) << "MaybeFuseNormalizationDiamond failed: "
              << fused_statusor.status();
      return fused_statusor.status();
    }
    changed |= fused_statusor.value();
  }
  return changed;
}

}  // namespace gpu
}  // namespace xla
