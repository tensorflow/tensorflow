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
#include "xla/backends/gpu/codegen/thread_block_specialized.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/numeric/bits.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ExecutionEngine/Orc/ThreadSafeModule.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/IR/ArithAttributes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/GPU/IR/GPUDialectDecl.h"
#include "mlir/Dialect/LLVMIR/LLVMAttrs.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialectDecl.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "xla/backends/gpu/codegen/emitters/concatenate.h"
#include "xla/backends/gpu/codegen/emitters/loop.h"
#include "xla/backends/gpu/codegen/emitters/mlir_kernel_emitter.h"
#include "xla/backends/gpu/codegen/emitters/reduction.h"
#include "xla/backends/gpu/codegen/emitters/scatter.h"
#include "xla/backends/gpu/codegen/emitters/transforms/passes.h"
#include "xla/backends/gpu/codegen/emitters/transpose.h"
#include "xla/backends/gpu/codegen/gpu_kernel_spec.h"
#include "xla/backends/gpu/codegen/kernel_compiler.h"
#include "xla/backends/gpu/codegen/kernels/custom_kernel.h"
#include "xla/backends/gpu/codegen/kernels/ptx_custom_kernel.h"
#include "xla/backends/gpu/codegen/nested_kernel_utils.h"
#include "xla/backends/gpu/codegen/pdl_utils.h"
#include "xla/backends/gpu/codegen/triton/fusion.h"
#include "xla/backends/gpu/codegen/triton/triton_kernel_source.h"
#include "xla/backends/gpu/codegen/triton/xtile_compiler.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/core/launch_dimensions.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/backends/gpu/runtime/custom_kernel_thunk.h"
#include "xla/backends/gpu/runtime/gpu_constants.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/thunk_emitter/kernel_reuse_cache.h"
#include "xla/backends/gpu/thunk_emitter/thunk_emitter_context.h"
#include "xla/codegen/emitters/computation_fingerprint.h"
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/codegen/emitters/kernel_api_builder.h"
#include "xla/codegen/emitters/kernel_arguments.h"
#include "xla/codegen/emitters/symbolic_expr_context_mlir.h"
#include "xla/codegen/llvm_kernel_source.h"
#include "xla/codegen/mlir_kernel_source.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/codegen/xtile/tiling_from_block_parameters.h"
#include "xla/future.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/indexing_map.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_map.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/llvm_ir/llvm_util.h"
#include "xla/shape_tree.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/tsl/framework/mlir/status_scoped_diagnostic_handler.h"
#include "xla/util.h"
#include "tsl/platform/platform.h"

namespace xla::gpu {
namespace {

using NestedKernelSpec = ThreadBlockSpecializedFusion::NestedKernelSpec;
using LeafDecls =
    absl::flat_hash_map<const HloFusionInstruction*, mlir::LLVM::LLVMFuncOp>;

std::vector<const NestedKernelSpec*> CollectLeafSpecs(
    const NestedKernelSpec& spec) {
  std::vector<const NestedKernelSpec*> leaf_specs;
  auto collect = [&](auto& self, const NestedKernelSpec& node) -> void {
    if (node.kind == NestedKernelSpec::Kind::kLeaf) {
      leaf_specs.push_back(&node);
      return;
    }
    for (const NestedKernelSpec& child : node.children) {
      self(self, child);
    }
  };
  collect(collect, spec);
  return leaf_specs;
}

void EmitNode(mlir::ImplicitLocOpBuilder& b, const NestedKernelSpec& spec,
              mlir::Value rel_bid, mlir::Value tid,
              absl::Span<const mlir::Value> arg_ptrs,
              const LeafDecls& leaf_decls);

// Emits `if (value < bound)` and moves the insertion point of `b` into its
// `then` region. `value` is an `index` with a known range, so
// `SimplifyArithPass` removes the guard if it always holds.
void EmitUpperBoundGuard(mlir::ImplicitLocOpBuilder& b, mlir::Value value,
                         int64_t bound) {
  mlir::Value bound_val = mlir::arith::ConstantIndexOp::create(b, bound);
  mlir::Value in_bounds = mlir::arith::CmpIOp::create(
      b, mlir::arith::CmpIPredicate::ult, value, bound_val);
  auto if_op = mlir::scf::IfOp::create(b, in_bounds, /*withElseRegion=*/false);
  b.setInsertionPointToStart(&if_op.getThenRegion().front());
}

void EmitLeaf(mlir::ImplicitLocOpBuilder& b, const NestedKernelSpec& spec,
              mlir::Value rel_bid, mlir::Value tid,
              absl::Span<const mlir::Value> arg_ptrs,
              const LeafDecls& leaf_decls) {
  EmitUpperBoundGuard(b, rel_bid, spec.launch_dims.num_blocks());
  EmitUpperBoundGuard(b, tid, spec.launch_dims.num_threads_per_block());

  llvm::SmallVector<mlir::Value> call_args;
  call_args.reserve(spec.input_arg_indices.size() +
                    spec.output_arg_indices.size() + 1);
  for (int64_t arg_idx : spec.input_arg_indices) {
    call_args.push_back(arg_ptrs[arg_idx]);
  }
  for (int64_t arg_idx : spec.output_arg_indices) {
    call_args.push_back(arg_ptrs[arg_idx]);
  }
  call_args.push_back(
      mlir::arith::IndexCastUIOp::create(b, b.getI32Type(), rel_bid));
  mlir::LLVM::CallOp::create(b, leaf_decls.at(spec.fusion), call_args);
}

void EmitHorizontal(mlir::ImplicitLocOpBuilder& b, const NestedKernelSpec& spec,
                    mlir::Value rel_bid, mlir::Value tid,
                    absl::Span<const mlir::Value> arg_ptrs,
                    const LeafDecls& leaf_decls) {
  int64_t cluster_x =
      spec.launch_dims.cluster_dims().has_value()
          ? static_cast<int64_t>(spec.launch_dims.cluster_dims()->x)
          : 1;
  int64_t block_offset = 0;
  for (size_t idx = 0; idx < spec.children.size(); ++idx) {
    const NestedKernelSpec& child = spec.children[idx];
    int64_t child_blocks = child.launch_dims.num_blocks();
    int64_t allocated_blocks = child.launch_dims.cluster_dims().has_value()
                                   ? RoundUpTo<int64_t>(child_blocks, cluster_x)
                                   : child_blocks;
    int64_t upper_bound = block_offset + allocated_blocks;
    mlir::Value bound_val =
        mlir::arith::ConstantIndexOp::create(b, upper_bound);
    mlir::Value in_range = mlir::arith::CmpIOp::create(
        b, mlir::arith::CmpIPredicate::ult, rel_bid, bound_val);

    bool has_else = (idx + 1 < spec.children.size());
    auto if_op =
        mlir::scf::IfOp::create(b, in_range, /*withElseRegion=*/has_else);
    b.setInsertionPointToStart(&if_op.getThenRegion().front());

    // On this path `rel_bid` is in `[block_offset, upper_bound)`.
    // `SimplifyArithPass` does not derive ranges from the enclosing `scf.if`,
    // so state the range of the child's block id explicitly. `xla.range` also
    // keeps the op from being folded to `rel_bid` if `block_offset` is 0.
    SymbolicExprContext* ctx = GetSymbolicExprContext(b.getContext());
    IndexingMap child_bid_map(
        SymbolicMap::Get(ctx, /*num_dimensions=*/1, /*num_symbols=*/0,
                         {CreateDimExpr(0, ctx) - block_offset}),
        {IndexingMap::Variable{block_offset, upper_bound - 1}},
        /*range_vars=*/{}, /*rt_vars=*/{});
    mlir::Value child_rel_bid =
        ApplyIndexingOp::create(b, /*dims=*/{rel_bid}, /*symbols=*/{},
                                child_bid_map,
                                Interval{0, allocated_blocks - 1})
            .getResult(0);
    block_offset = upper_bound;

    EmitNode(b, child, child_rel_bid, tid, arg_ptrs, leaf_decls);

    if (has_else) {
      b.setInsertionPointToStart(&if_op.getElseRegion().front());
    }
  }
}

void EmitPhased(mlir::ImplicitLocOpBuilder& b, const NestedKernelSpec& spec,
                mlir::Value rel_bid, mlir::Value tid,
                absl::Span<const mlir::Value> arg_ptrs,
                const LeafDecls& leaf_decls) {
  mlir::OpBuilder::InsertPoint caller_ip = b.saveInsertionPoint();
  auto is_single_block = [](const NestedKernelSpec& child) {
    return child.launch_dims.num_blocks() == 1 &&
           !child.launch_dims.cluster_dims().has_value();
  };
  // Contiguous single-block phases execute exclusively on relative block 0
  // (`rel_bid < 1`) and share a single block-range guard so block barriers
  // synchronize them without flushing L1 via a cluster barrier.
  mlir::Value c0 = mlir::arith::ConstantIndexOp::create(b, 0);
  std::optional<mlir::scf::IfOp> single_block_if;
  for (size_t idx = 0; idx < spec.children.size(); ++idx) {
    const NestedKernelSpec& child = spec.children[idx];
    const bool child_single_block = is_single_block(child);
    if (child_single_block) {
      // While block 0 executes single-block phases, all other blocks in the
      // cluster skip ahead avoiding any synchronization between phases.
      // `SimplifyArithPass` removes this guard when `rel_bid` is statically 0.
      if (!single_block_if.has_value()) {
        b.restoreInsertionPoint(caller_ip);
        mlir::Value c1 = mlir::arith::ConstantIndexOp::create(b, 1);
        mlir::Value in_block0 = mlir::arith::CmpIOp::create(
            b, mlir::arith::CmpIPredicate::ult, rel_bid, c1);
        single_block_if =
            mlir::scf::IfOp::create(b, in_block0, /*withElseRegion=*/false);
      }
      b.setInsertionPoint(single_block_if->thenYield());
      EmitNode(b, child, c0, tid, arg_ptrs, leaf_decls);
    } else {
      single_block_if.reset();
      b.restoreInsertionPoint(caller_ip);
      EmitNode(b, child, rel_bid, tid, arg_ptrs, leaf_decls);
    }
    if (idx + 1 < spec.children.size()) {
      if (child_single_block && is_single_block(spec.children[idx + 1])) {
        // Both phases run exclusively on relative block 0. Emit a block barrier
        // outside any child `tid` guard so every active thread of block 0
        // participates.
        // Sub-kernels may use a block barrier inside them (e.g. row reductions
        // or transposes) and only require a subset of threads. These threads
        // will reach the barrier inside the sub-kernel first, while the threads
        // outside the `tid` guard will reach the inter-phase barrier emitted
        // here. To avoid collisions, emit a named barrier with barrier ID 1.
        // This is safe as long as sub-kernels use default barrier ID 0 only.
        // TODO(tjoerg): Revisit when adding support for Triton-generated
        // sub-kernels.
        mlir::Value barrier_id = mlir::arith::ConstantIntOp::create(b, 1, 32);
        mlir::NVVM::BarrierOp::create(b, /*barrierId=*/barrier_id,
                                      /*numberOfThreads=*/mlir::Value{});
      } else {
        // Emit a cluster barrier at `caller_ip` level outside all child block
        // and thread `if` guards so every thread of every block in the cluster
        // participates and phase `idx` writes become visible across the
        // cluster.
        single_block_if.reset();
        b.restoreInsertionPoint(caller_ip);
        mlir::NVVM::ClusterArriveOp::create(b, b.getUnitAttr());
        mlir::NVVM::ClusterWaitOp::create(b, b.getUnitAttr());
      }
    }
  }
}

void EmitNode(mlir::ImplicitLocOpBuilder& b, const NestedKernelSpec& spec,
              mlir::Value rel_bid, mlir::Value tid,
              absl::Span<const mlir::Value> arg_ptrs,
              const LeafDecls& leaf_decls) {
  mlir::OpBuilder::InsertionGuard guard(b);

  switch (spec.kind) {
    case NestedKernelSpec::Kind::kLeaf:
      EmitLeaf(b, spec, rel_bid, tid, arg_ptrs, leaf_decls);
      break;
    case NestedKernelSpec::Kind::kHorizontal:
      EmitHorizontal(b, spec, rel_bid, tid, arg_ptrs, leaf_decls);
      break;
    case NestedKernelSpec::Kind::kPhased:
      EmitPhased(b, spec, rel_bid, tid, arg_ptrs, leaf_decls);
      break;
  }
}

void FinalizePhasedSpec(NestedKernelSpec& spec) {
  uint64_t max_blocks = 0;
  uint64_t max_threads = 0;
  bool child_uses_cluster = false;
  for (const NestedKernelSpec& child : spec.children) {
    CHECK_LE(child.launch_dims.num_blocks(),
             ThreadBlockSpecializedFusion::kMaxBlocksPerCluster);
    max_blocks = std::max(max_blocks, child.launch_dims.num_blocks());
    max_threads =
        std::max(max_threads, child.launch_dims.num_threads_per_block());
    child_uses_cluster |= child.launch_dims.cluster_dims().has_value();
  }
  // Cluster barriers only synchronize blocks within one cluster, so allocate
  // a portable cluster of power-of-2 size in {2, 4, 8} when multiple blocks
  // are needed, or a single block without a cluster when `max_blocks <= 1`.
  uint64_t cluster_blocks = absl::bit_ceil(std::min<uint64_t>(
      max_blocks, ThreadBlockSpecializedFusion::kMaxBlocksPerCluster));
  std::optional<se::ClusterDim> cluster_dims;
  if (cluster_blocks > 1 || child_uses_cluster) {
    cluster_dims = se::ClusterDim(cluster_blocks, 1, 1);
  }
  spec.launch_dims =
      LaunchDimensions(se::BlockDim(cluster_blocks, 1, 1),
                       se::ThreadDim(max_threads, 1, 1), cluster_dims);
}

void FinalizeHorizontalSpec(NestedKernelSpec& spec) {
  // Place clustered children first so each starts on a cluster boundary and
  // occupies a multiple of `cluster_x` CTAs, while non-clustered children pack
  // contiguously afterward without per-child padding.
  absl::c_stable_partition(spec.children, [](const NestedKernelSpec& child) {
    return child.launch_dims.cluster_dims().has_value();
  });

  uint64_t max_threads = 0;
  std::optional<uint64_t> cluster_x;
  for (const NestedKernelSpec& child : spec.children) {
    max_threads =
        std::max(max_threads, child.launch_dims.num_threads_per_block());
    if (child.launch_dims.cluster_dims().has_value()) {
      cluster_x =
          std::max(cluster_x.value_or(1), child.launch_dims.cluster_dims()->x);
    }
  }

  uint64_t total_blocks = 0;
  for (const NestedKernelSpec& child : spec.children) {
    if (child.launch_dims.cluster_dims().has_value()) {
      total_blocks +=
          RoundUpTo<uint64_t>(child.launch_dims.num_blocks(), *cluster_x);
    } else {
      total_blocks += child.launch_dims.num_blocks();
    }
  }
  total_blocks = RoundUpTo<uint64_t>(total_blocks, cluster_x.value_or(1));
  std::optional<se::ClusterDim> cluster_dims;
  if (cluster_x.has_value()) {
    cluster_dims = se::ClusterDim(*cluster_x, 1, 1);
  }
  spec.launch_dims =
      LaunchDimensions(se::BlockDim(total_blocks, 1, 1),
                       se::ThreadDim(max_threads, 1, 1), cluster_dims);
}

void FinalizeCompositeSpec(NestedKernelSpec& spec) {
  switch (spec.kind) {
    case NestedKernelSpec::Kind::kPhased:
      FinalizePhasedSpec(spec);
      return;
    case NestedKernelSpec::Kind::kHorizontal:
      FinalizeHorizontalSpec(spec);
      return;
    case NestedKernelSpec::Kind::kLeaf:
      LOG(FATAL) << "Unexpected leaf spec in FinalizeCompositeSpec.";
  }
}

// Returns the maximum `num_threads_per_block()` among non-`kLoop` leaves in
// `spec`, or `std::nullopt` if every leaf is a `LoopFusion`.
std::optional<uint64_t> FindMaxNonLoopThreads(const NestedKernelSpec& spec) {
  if (spec.kind == NestedKernelSpec::Kind::kLeaf) {
    return spec.is_loop ? std::nullopt
                        : std::optional<uint64_t>(
                              spec.launch_dims.num_threads_per_block());
  }
  std::optional<uint64_t> max_threads;
  for (const NestedKernelSpec& child : spec.children) {
    if (std::optional<uint64_t> child_max = FindMaxNonLoopThreads(child);
        child_max.has_value()) {
      max_threads = std::max(max_threads.value_or(0), *child_max);
    }
  }
  return max_threads;
}

// Re-sizes leaf `LoopFusion` sub-kernels to use up to `target_max_threads`
// threads per block and recomputes enclosing launch dimensions. Returns false
// if any `kPhased` node would exceed its existing block budget.
bool TryRefineLoopSpecsForMaxThreads(NestedKernelSpec& spec,
                                     uint64_t target_max_threads,
                                     const se::DeviceDescription& device_info) {
  switch (spec.kind) {
    case NestedKernelSpec::Kind::kLeaf: {
      if (spec.fusion == nullptr || !spec.is_loop ||
          spec.launch_dims.num_threads_per_block() == target_max_threads) {
        return true;
      }
      HloFusionAnalysis nested_analysis =
          HloFusionAnalysis::Create(*spec.fusion, device_info);
      int64_t max_threads = static_cast<int64_t>(target_max_threads);
      LaunchDimensions new_dims =
          LoopFusion(nested_analysis, max_threads).launch_dimensions();
      if (new_dims != spec.launch_dims) {
        spec.max_threads_per_block = max_threads;
        spec.launch_dims = new_dims;
      }
      return true;
    }
    case NestedKernelSpec::Kind::kPhased:
    case NestedKernelSpec::Kind::kHorizontal: {
      for (NestedKernelSpec& child : spec.children) {
        if (!TryRefineLoopSpecsForMaxThreads(child, target_max_threads,
                                             device_info)) {
          return false;
        }
      }
      if (spec.kind == NestedKernelSpec::Kind::kPhased &&
          absl::c_any_of(spec.children, [&](const NestedKernelSpec& child) {
            return child.launch_dims.num_blocks() >
                   spec.launch_dims.num_blocks();
          })) {
        return false;
      }
      FinalizeCompositeSpec(spec);
      return true;
    }
  }
}

NestedKernelSpec BuildNestedKernelSpecImpl(
    const HloFusionAnalysis& analysis, std::vector<int64_t> input_arg_indices,
    std::vector<int64_t> output_arg_indices) {
  NestedKernelSpec spec;
  spec.input_arg_indices = std::move(input_arg_indices);
  spec.output_arg_indices = std::move(output_arg_indices);

  if (analysis.emitter_fusion_kind() ==
      HloFusionAnalysis::EmitterFusionKind::kTriton) {
    absl::StatusOr<std::optional<TritonFusion::LaunchConfig>> launch_config =
        TritonFusion::GetLaunchConfig(&analysis);
    CHECK_OK(launch_config)
        << "Failed to get launch config for nested Triton fusion: "
        << analysis.fusion().ToString();
    CHECK(launch_config->has_value())
        << "Failed to get launch config for nested Triton fusion: "
        << analysis.fusion().ToString();
    spec.launch_dims = (*launch_config)->launch_dimensions;
    spec.kind = NestedKernelSpec::Kind::kLeaf;
    return spec;
  }

  if (std::unique_ptr<MlirKernelEmitter> emitter =
          ThreadBlockSpecializedFusion::CreateNativeNestedEmitter(analysis)) {
    spec.kind = NestedKernelSpec::Kind::kLeaf;
    spec.is_loop = analysis.emitter_fusion_kind() ==
                   HloFusionAnalysis::EmitterFusionKind::kLoop;
    spec.launch_dims = emitter->launch_dimensions();
    return spec;
  }

  absl::string_view fusion_kind = analysis.fusion_backend_config().kind();
  if (fusion_kind == kThreadBlockSpecializedFusionKind) {
    spec.kind = NestedKernelSpec::Kind::kHorizontal;
  } else if (fusion_kind == kPhasedBlockClusterFusionKind) {
    spec.kind = NestedKernelSpec::Kind::kPhased;
  } else {
    LOG(FATAL) << "Unsupported nested fusion kind: " << fusion_kind;
  }

  std::vector<const HloFusionInstruction*> child_fusions;
  absl::flat_hash_map<const HloInstruction*, ShapeTree<int64_t>>
      fusion_to_child_output_arg_indices;

  for (int64_t root_idx = 0; root_idx < analysis.fusion_root_count();
       ++root_idx) {
    const HloInstruction* root_inst =
        &analysis.fusion_root(root_idx).instruction();
    CHECK(!root_inst->shape().IsTuple())
        << "Nested fusion tuple output must be unpacked via get-tuple-element: "
        << root_inst->ToString();
    auto [inst, shape_index] = root_inst->LatestNonGteAncestorAndIndex();
    const auto* child_fusion = Cast<HloFusionInstruction>(inst);
    auto [it, inserted] = fusion_to_child_output_arg_indices.try_emplace(
        child_fusion, &child_fusion->shape(), -1);
    if (inserted) {
      child_fusions.push_back(child_fusion);
    }
    int64_t& arg_idx = *it->second.mutable_element(shape_index);
    CHECK_EQ(arg_idx, -1) << "Duplicate root referencing output " << shape_index
                          << " of " << child_fusion->ToString();
    arg_idx = spec.output_arg_indices[root_idx];
  }

  if (spec.kind == NestedKernelSpec::Kind::kPhased) {
    absl::flat_hash_map<const HloInstruction*, int64_t> post_order_indices;
    int64_t idx = 0;
    for (const HloInstructionAdaptor& instr :
         analysis.fusion().MakeInstructionPostOrder()) {
      post_order_indices[&instr.instruction()] = idx++;
    }
    absl::c_sort(child_fusions, [&](const HloFusionInstruction* a,
                                    const HloFusionInstruction* b) {
      return post_order_indices.at(a) < post_order_indices.at(b);
    });
  }

  spec.children.reserve(child_fusions.size());
  for (const HloFusionInstruction* child_fusion : child_fusions) {
    std::vector<int64_t> child_input_arg_indices;
    child_input_arg_indices.reserve(child_fusion->operand_count());
    for (const HloInstruction* operand : child_fusion->operands()) {
      if (operand->opcode() == HloOpcode::kParameter) {
        child_input_arg_indices.push_back(
            spec.input_arg_indices[operand->parameter_number()]);
        continue;
      }
      const HloInstruction* unwrapped = operand;
      while (unwrapped->opcode() == HloOpcode::kBitcast) {
        unwrapped = unwrapped->operand(0);
      }

      CHECK(spec.kind == NestedKernelSpec::Kind::kPhased);
      auto [prod_inst, prod_shape_index] =
          unwrapped->LatestNonGteAncestorAndIndex();
      CHECK(absl::c_any_of(spec.children, [&](const NestedKernelSpec& c) {
        return c.fusion == prod_inst;
      }));
      int64_t prod_arg_idx =
          fusion_to_child_output_arg_indices.at(prod_inst).element(
              prod_shape_index);
      CHECK_GE(prod_arg_idx, 0)
          << "Expected leaf output of " << prod_inst->ToString() << " at "
          << prod_shape_index;
      child_input_arg_indices.push_back(prod_arg_idx);
    }

    const ShapeTree<int64_t>& output_tree =
        fusion_to_child_output_arg_indices.at(child_fusion);
    std::vector<int64_t> child_output_arg_indices;
    child_output_arg_indices.reserve(output_tree.leaf_count());
    for (const auto& [shape_index, out_arg_idx] : output_tree.leaves()) {
      CHECK_GE(out_arg_idx, 0)
          << "Multi-output nested fusion has unreferenced output "
          << shape_index << " in " << child_fusion->ToString();
      child_output_arg_indices.push_back(out_arg_idx);
    }
    HloFusionAnalysis child_analysis =
        HloFusionAnalysis::Create(*child_fusion, analysis.device_info());
    NestedKernelSpec child = BuildNestedKernelSpecImpl(
        child_analysis, std::move(child_input_arg_indices),
        std::move(child_output_arg_indices));
    child.fusion = child_fusion;
    spec.children.push_back(std::move(child));
  }

  FinalizeCompositeSpec(spec);
  return spec;
}

NestedKernelSpec BuildNestedKernelSpec(const HloFusionAnalysis& analysis) {
  int64_t num_inputs = analysis.fusion().GetParameters().size();
  int64_t num_outputs = analysis.fusion_root_count();
  std::vector<int64_t> input_arg_indices(num_inputs);
  absl::c_iota(input_arg_indices, 0);
  std::vector<int64_t> output_arg_indices(num_outputs);
  absl::c_iota(output_arg_indices, num_inputs);

  NestedKernelSpec spec = BuildNestedKernelSpecImpl(
      analysis, std::move(input_arg_indices), std::move(output_arg_indices));
  // Run a second pass over the spec to align nested `LoopFusion` sub-kernels
  // with fixed-width siblings: scaling up so they utilize wider blocks instead
  // of masking extra threads off, or scaling down (rounded up to a warp
  // multiple, while preserving `kPhased` block budgets) so narrower
  // fixed-width siblings are not padded with idle threads.
  const uint64_t outer_max_threads = spec.launch_dims.num_threads_per_block();
  const uint64_t warp_size =
      static_cast<uint64_t>(analysis.device_info().threads_per_warp());
  if (std::optional<uint64_t> max_non_loop = FindMaxNonLoopThreads(spec);
      max_non_loop.has_value()) {
    uint64_t target_max_threads =
        std::max(RoundUpTo<uint64_t>(*max_non_loop, warp_size), warp_size);
    if (target_max_threads < outer_max_threads) {
      NestedKernelSpec candidate = spec;
      if (TryRefineLoopSpecsForMaxThreads(candidate, target_max_threads,
                                          analysis.device_info())) {
        return candidate;
      }
      // `outer_max_threads` cannot exceed the default loop width here, so
      // scaling up is a no-op.
      return spec;
    }
  }
  CHECK(TryRefineLoopSpecsForMaxThreads(spec, outer_max_threads,
                                        analysis.device_info()));
  return spec;
}

std::string GetSpecCacheDiscriminator(const NestedKernelSpec& root) {
  std::string out = "ThreadBlockSpecializedFusion:";
  auto append = [&](auto& self, const NestedKernelSpec& node) -> void {
    switch (node.kind) {
      case NestedKernelSpec::Kind::kLeaf:
        out.append("L[");
        for (size_t i = 0; i < node.output_arg_indices.size(); ++i) {
          if (i > 0) {
            out.push_back(',');
          }
          absl::StrAppend(&out, node.output_arg_indices[i]);
        }
        out.push_back(']');
        return;
      case NestedKernelSpec::Kind::kHorizontal:
        out.append("H(");
        break;
      case NestedKernelSpec::Kind::kPhased:
        out.append("P(");
        break;
    }
    for (size_t i = 0; i < node.children.size(); ++i) {
      if (i > 0) {
        out.push_back(',');
      }
      self(self, node.children[i]);
    }
    out.push_back(')');
  };
  append(append, root);
  return out;
}

// Copies `llvm.align` from the outer fusion's `KernelArguments` onto the
// nested MLIR entry function before `CompileMlirToLlvmDialect`. Nested native
// emitters run with `buffer_assignment = nullptr`, which omits `llvm.align`;
// without it, `LowerTensorsPass` stamps scalar element alignment onto
// vectorized loads/stores (e.g. `align 4` on `load <2 x float>`), causing the
// backend to scalarize them.
absl::Status PropagateOuterBufferAlignments(
    mlir::ModuleOp nested_module, absl::string_view nested_fn_name,
    const NestedKernelSpec& leaf_spec,
    const emitters::KernelArguments& outer_args) {
  auto entry_func =
      nested_module.lookupSymbol<mlir::func::FuncOp>(nested_fn_name);
  TF_RET_CHECK(entry_func != nullptr)
      << "Nested kernel entry function " << nested_fn_name << " not found.";
  const size_t num_inputs = leaf_spec.input_arg_indices.size();
  const size_t num_outputs = leaf_spec.output_arg_indices.size();
  TF_RET_CHECK(entry_func.getNumArguments() == num_inputs + num_outputs)
      << "Expected " << (num_inputs + num_outputs) << " arguments on "
      << nested_fn_name << ", got " << entry_func.getNumArguments();

  mlir::OpBuilder builder(nested_module.getContext());
  auto set_alignment = [&](size_t nested_arg_idx,
                           int64_t outer_arg_idx) -> absl::Status {
    TF_RET_CHECK(outer_arg_idx >= 0 &&
                 static_cast<size_t>(outer_arg_idx) < outer_args.args().size());
    const emitters::KernelArgument& outer_arg =
        outer_args.args()[outer_arg_idx];
    if (outer_arg.alignment() > 0) {
      entry_func.setArgAttr(nested_arg_idx,
                            mlir::LLVM::LLVMDialect::getAlignAttrName(),
                            builder.getIndexAttr(outer_arg.alignment()));
    }
    return absl::OkStatus();
  };

  for (size_t i = 0; i < num_inputs; ++i) {
    ABSL_RETURN_IF_ERROR(set_alignment(i, leaf_spec.input_arg_indices[i]));
  }
  for (size_t i = 0; i < num_outputs; ++i) {
    ABSL_RETURN_IF_ERROR(
        set_alignment(num_inputs + i, leaf_spec.output_arg_indices[i]));
  }
  return absl::OkStatus();
}

}  // namespace

/*static*/
std::unique_ptr<MlirKernelEmitter>
ThreadBlockSpecializedFusion::CreateNativeNestedEmitter(
    const HloFusionAnalysis& nested_analysis,
    std::optional<int64_t> max_threads_per_block) {
  switch (nested_analysis.emitter_fusion_kind()) {
    case HloFusionAnalysis::EmitterFusionKind::kLoop:
      return std::make_unique<LoopFusion>(nested_analysis,
                                          max_threads_per_block);
    case HloFusionAnalysis::EmitterFusionKind::kReduction:
      return CreateReductionFusion(nested_analysis);
    case HloFusionAnalysis::EmitterFusionKind::kTranspose:
      return CreateTransposeFusion(nested_analysis);
    case HloFusionAnalysis::EmitterFusionKind::kConcatenate:
      return std::make_unique<ConcatenateFusion>(nested_analysis);
    default:
      return nullptr;
  }
}

ThreadBlockSpecializedFusion::ThreadBlockSpecializedFusion(
    const HloFusionAnalysis& analysis)
    : device_info_(analysis.device_info()),
      root_spec_(BuildNestedKernelSpec(analysis)) {}

absl::Status ThreadBlockSpecializedFusion::EmitLauncherBody(
    mlir::ModuleOp launcher_module, mlir::func::FuncOp entry_function,
    const HloFusionInstruction& fusion,
    absl::Span<const NestedKernelSpec* const> leaf_specs,
    absl::Span<const mlir::OwningOpRef<mlir::ModuleOp>> nested_modules) const {
  mlir::MLIRContext* ctx = launcher_module.getContext();
  mlir::ImplicitLocOpBuilder b(entry_function.getLoc(), ctx);
  auto ptr_ty = mlir::LLVM::LLVMPointerType::get(ctx);

  // Declare external llvm.func symbols for each lowered leaf kernel.
  LeafDecls leaf_decls;
  leaf_decls.reserve(leaf_specs.size());
  b.setInsertionPointToStart(launcher_module.getBody());
  for (size_t idx = 0; idx < leaf_specs.size(); ++idx) {
    std::string nested_fn_name =
        GetNestedKernelFunctionName(entry_function.getName(), idx);
    auto nested_func =
        (*nested_modules[idx])
            .lookupSymbol<mlir::LLVM::LLVMFuncOp>(nested_fn_name);
    TF_RET_CHECK(nested_func != nullptr)
        << "Nested kernel function " << nested_fn_name << " not found.";
    auto decl = mlir::LLVM::LLVMFuncOp::create(b, nested_fn_name,
                                               nested_func.getFunctionType(),
                                               mlir::LLVM::Linkage::External);
    leaf_decls.emplace(leaf_specs[idx]->fusion, decl);
  }

  mlir::Block* entry_block = entry_function.addEntryBlock();
  b.setInsertionPointToStart(entry_block);

  if (IsPdlEnabled(fusion.GetModule()->config().debug_options(),
                   device_info_.gpu_compute_capability())) {
    mlir::NVVM::GriddepcontrolOp::create(b,
                                         mlir::NVVM::GridDepActionKind::wait);
  }

  // Add unrealized casts to LLVM pointers to be used when calling leaf kernels
  // as llvm functions.
  llvm::SmallVector<mlir::Value> arg_ptrs;
  arg_ptrs.reserve(entry_function.getNumArguments());
  for (mlir::Value arg : entry_function.getArguments()) {
    arg_ptrs.push_back(
        mlir::UnrealizedConversionCastOp::create(b, ptr_ty, arg).getResult(0));
  }

  // Emit block and thread IDs. The `xla.range` annotations let
  // `SimplifyArithPass` remove the bound guards that always hold.
  int64_t num_blocks = launch_dimensions().num_blocks();
  int64_t num_threads = launch_dimensions().num_threads_per_block();
  auto bid = mlir::gpu::BlockIdOp::create(b, mlir::gpu::Dimension::x);
  bid->setAttr("xla.range", b.getIndexArrayAttr({0, num_blocks - 1}));
  auto tid = mlir::gpu::ThreadIdOp::create(b, mlir::gpu::Dimension::x);
  tid->setAttr("xla.range", b.getIndexArrayAttr({0, num_threads - 1}));

  EmitNode(b, root_spec_, bid, tid, arg_ptrs, leaf_decls);

  b.setInsertionPointToEnd(entry_block);
  mlir::func::ReturnOp::create(
      b, entry_function.getArguments().drop_front(fusion.operand_count()));
  return absl::OkStatus();
}

absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>>
ThreadBlockSpecializedFusion::CreateAndLowerMLIRModule(
    mlir::MLIRContext& mlir_context, const HloFusionInstruction& fusion,
    absl::string_view entry_function_name,
    const BufferAssignment* buffer_assignment) const {
  mlir_context.appendDialectRegistry(MlirKernelEmitter::GetDialectRegistry());
  mlir_context.loadAllAvailableDialects();

  bool should_verify = (fusion.GetModule()
                            ->config()
                            .debug_options()
                            .xla_gpu_llvm_verification_level() >= 1);
  if constexpr (tsl::kIsDebugBuild) {
    should_verify = true;
  }

  std::vector<const NestedKernelSpec*> leaf_specs =
      CollectLeafSpecs(root_spec_);

  const bool use_pdl =
      IsPdlEnabled(fusion.GetModule()->config().debug_options(),
                   device_info_.gpu_compute_capability());
  // Under PDL, CUDA can launch this kernel before a predecessor's global stores
  // finish draining even without explicit `launch_dependents`, so non-read-only
  // operands cannot use non-coherent (`ld.global.nc`) loads.
  const emitters::KernelArguments::Options arg_options{
      .require_readonly_for_invariance = use_pdl};
  std::optional<emitters::KernelArguments> outer_args;
  if (buffer_assignment != nullptr) {
    ABSL_ASSIGN_OR_RETURN(outer_args,
                     emitters::KernelArguments::Create(
                         *buffer_assignment, GetDefaultBufferAlignment(),
                         &fusion, arg_options));
  }

  int64_t max_shmem_bytes = 0;
  int64_t warp_size = device_info_.threads_per_warp();
  std::vector<mlir::OwningOpRef<mlir::ModuleOp>> nested_modules;
  nested_modules.reserve(leaf_specs.size());

  for (size_t i = 0; i < leaf_specs.size(); ++i) {
    const NestedKernelSpec& leaf_spec = *leaf_specs[i];
    std::string nested_fn_name =
        GetNestedKernelFunctionName(entry_function_name, i);

    HloFusionAnalysis nested_analysis =
        HloFusionAnalysis::Create(*leaf_spec.fusion, device_info_);
    mlir::OwningOpRef<mlir::ModuleOp> nested_module;

    if (nested_analysis.emitter_fusion_kind() ==
        HloFusionAnalysis::EmitterFusionKind::kTriton) {
      TF_RET_CHECK(nested_analysis.fusion_backend_config()
                       .has_block_level_fusion_config());
      ABSL_ASSIGN_OR_RETURN(xtile::BlockLevelParameters block_level_parameters,
                       xtile::ParseAndVerifyBlockLevelParameters(
                           *leaf_spec.fusion->fused_instructions_computation(),
                           nested_analysis.fusion_backend_config()
                               .block_level_fusion_config()));

      ABSL_ASSIGN_OR_RETURN(
          TritonKernelSource triton_source,
          CreateTritonModule(nested_fn_name, *leaf_spec.fusion, device_info_,
                             block_level_parameters, mlir_context));
      ABSL_ASSIGN_OR_RETURN(
          triton_source,
          LowerTritonToLlvmDialect(nested_fn_name, *fusion.GetModule(),
                                   device_info_, block_level_parameters,
                                   std::move(triton_source), mlir_context,
                                   /*is_xla_fusion=*/true));
      nested_module = std::move(triton_source).TakeModule();
    } else {
      std::unique_ptr<MlirKernelEmitter> nested_emitter =
          CreateNativeNestedEmitter(nested_analysis,
                                    leaf_spec.max_threads_per_block);
      TF_RET_CHECK(nested_emitter != nullptr);
      ABSL_ASSIGN_OR_RETURN(
          MlirKernelSource nested_source,
          nested_emitter->Emit(&mlir_context, *leaf_spec.fusion, nested_fn_name,
                               /*buffer_assignment=*/nullptr));
      if (outer_args.has_value()) {
        ABSL_RETURN_IF_ERROR(PropagateOuterBufferAlignments(
            nested_source.module(), nested_fn_name, leaf_spec, *outer_args));
      }
      ABSL_ASSIGN_OR_RETURN(nested_source,
                       CompileMlirToLlvmDialect(
                           device_info_, *fusion.GetModule(), nested_fn_name,
                           nested_emitter->unroll_factor(), mlir_context,
                           std::move(nested_source)));

      nested_module = std::move(nested_source).TakeModule();
    }

    VirtualizeSubKernelPassOptions virtualize_options;
    virtualize_options.entry_function_name_ = nested_fn_name;
    virtualize_options.expected_num_tensor_args_ =
        leaf_spec.input_arg_indices.size() +
        leaf_spec.output_arg_indices.size();
    virtualize_options.max_threads_ =
        launch_dimensions().num_threads_per_block();
    virtualize_options.warp_size_ = warp_size;
    const se::BlockDim& block_counts = leaf_spec.launch_dims.block_counts();
    virtualize_options.block_dim_x_ = block_counts.x;
    virtualize_options.block_dim_y_ = block_counts.y;
    virtualize_options.block_dim_z_ = block_counts.z;
    const se::ThreadDim& thread_counts =
        leaf_spec.launch_dims.thread_counts_per_block();
    virtualize_options.thread_dim_x_ = thread_counts.x;
    virtualize_options.thread_dim_y_ = thread_counts.y;
    virtualize_options.thread_dim_z_ = thread_counts.z;

    mlir::PassManager virtualize_pm(&mlir_context);
    virtualize_pm.enableVerifier(should_verify);
    virtualize_pm.addPass(createVirtualizeSubKernelPass(virtualize_options));
    tsl::StatusScopedDiagnosticHandler diagnostic_handler(
        nested_module->getContext());
    ABSL_RETURN_IF_ERROR(
        diagnostic_handler.consumeStatus(virtualize_pm.run(*nested_module)));

    if (auto shmem_attr =
            nested_module->getOperation()->getAttrOfType<mlir::IntegerAttr>(
                "xla.shared_memory_bytes")) {
      max_shmem_bytes = std::max(max_shmem_bytes, shmem_attr.getInt());
    }

    nested_modules.push_back(std::move(nested_module));
  }

  mlir::OpBuilder builder(&mlir_context);
  auto loc = mlir::NameLoc::get(builder.getStringAttr(fusion.name()));
  mlir::OwningOpRef<mlir::ModuleOp> launcher_module =
      llvm_ir::CreateMlirModuleOp(loc);

  ABSL_ASSIGN_OR_RETURN(
      mlir::func::FuncOp entry_func,
      emitters::EmitKernelApi(*launcher_module, fusion, buffer_assignment,
                              GetDefaultBufferAlignment(), entry_function_name,
                              arg_options));
  // Intermediate output buffers written before a block or cluster barrier and
  // read in a later phase appear in both `output_arg_indices` (from the root)
  // and a leaf's `input_arg_indices`. Mark them `xla.aliased` so
  // `MergePointersToSameSlicePass` omits `llvm.noalias` on those parameters
  // (and any aliased parameters sharing the same `xla.slice_index`), preventing
  // LLVM `BasicAA` from reordering cross-phase accesses across the barrier
  // after inlining.
  for (const NestedKernelSpec* leaf : leaf_specs) {
    for (int64_t arg_idx : leaf->input_arg_indices) {
      if (arg_idx >= fusion.operand_count()) {
        entry_func.setArgAttr(arg_idx, emitters::kXlaAliasedAttr,
                              builder.getUnitAttr());
      }
    }
  }
  SetBackendKind(&mlir_context, entry_func, BackendKind::kGpu);
  emitters::SetIndexDataLayout(*launcher_module, fusion);
  ABSL_RETURN_IF_ERROR(EmitLauncherBody(*launcher_module, entry_func, fusion,
                                   leaf_specs, nested_modules));
  ABSL_RETURN_IF_ERROR(LowerLauncherModuleToLlvmDialect(
      *launcher_module, device_info_, should_verify));

  if (std::optional<se::ClusterDim> cluster_dim =
          launch_dimensions().cluster_dims()) {
    auto launcher_entry = launcher_module->lookupSymbol<mlir::LLVM::LLVMFuncOp>(
        entry_function_name);
    TF_RET_CHECK(launcher_entry != nullptr);
    launcher_entry->setAttr(
        mlir::NVVM::NVVMDialect::getClusterDimAttrName(),
        builder.getDenseI32ArrayAttr({static_cast<int32_t>(cluster_dim->x),
                                      static_cast<int32_t>(cluster_dim->y),
                                      static_cast<int32_t>(cluster_dim->z)}));
  }

  for (size_t i = 0; i < leaf_specs.size(); ++i) {
    ABSL_RETURN_IF_ERROR(SpliceNestedKernelModuleIntoLauncher(
        *launcher_module, *nested_modules[i],
        GetNestedKernelFunctionName(entry_function_name, i)));
  }

  (*launcher_module)
      ->setAttr("xla.shared_memory_bytes",
                builder.getI64IntegerAttr(max_shmem_bytes));

  return launcher_module;
}

absl::StatusOr<ThreadBlockSpecializedFusion::LlvmKernelSourceWrapper>
ThreadBlockSpecializedFusion::CreateLLVMModule(
    const se::DeviceDescription& device, const HloFusionInstruction& fusion,
    absl::string_view entry_function_name,
    const BufferAssignment* buffer_assignment,
    mlir::MLIRContext& mlir_context) const {
  ABSL_ASSIGN_OR_RETURN(
      mlir::OwningOpRef<mlir::ModuleOp> module,
      CreateAndLowerMLIRModule(mlir_context, fusion, entry_function_name,
                               buffer_assignment));
  int64_t max_shmem_bytes =
      (*module)
          ->getAttrOfType<mlir::IntegerAttr>("xla.shared_memory_bytes")
          .getInt();

  auto llvm_context = std::make_unique<llvm::LLVMContext>();
  std::unique_ptr<llvm::Module> llvm_module =
      mlir::translateModuleToLLVMIR(*module, *llvm_context);
  TF_RET_CHECK(llvm_module != nullptr)
      << "Failed to translate thread-block-specialized fusion MLIR module to "
         "LLVM IR.";

  return LlvmKernelSourceWrapper{
      LlvmKernelSource(std::move(llvm_context), std::move(llvm_module)),
      max_shmem_bytes};
}

AsyncThunkSequence ThreadBlockSpecializedFusion::Emit(
    ThunkEmitterContext& thunk_emitter_context,
    const HloFusionInstruction& fusion) const {
  VLOG(4) << "ThreadBlockSpecializedFusion: "
          << fusion.fused_instructions_computation()->ToString();
  if (launch_dimensions().cluster_dims().has_value()) {
    const auto* cuda_cc = thunk_emitter_context.gpu_compute_capability()
                              .cuda_compute_capability();
    if (cuda_cc == nullptr || !cuda_cc->IsAtLeastHopper()) {
      return absl::UnimplementedError(absl::StrCat(
          "PhasedBlockClusterFusion requires CUDA Hopper (SM90+), got: ",
          thunk_emitter_context.gpu_compute_capability().ToString()));
    }
  }

  const bool use_pdl =
      IsPdlEnabled(fusion.GetModule()->config().debug_options(),
                   thunk_emitter_context.gpu_compute_capability());
  // Under PDL, CUDA can launch this kernel before a predecessor's global stores
  // finish draining even without explicit `launch_dependents`, so non-read-only
  // operands cannot use non-coherent (`ld.global.nc`) loads.
  const emitters::KernelArguments::Options arg_options{
      .require_readonly_for_invariance = use_pdl};
  ABSL_ASSIGN_OR_RETURN(emitters::KernelArguments args,
                   emitters::KernelArguments::Create(
                       thunk_emitter_context.buffer_assignment(),
                       GetDefaultBufferAlignment(), &fusion, arg_options));

  std::string discriminator = GetSpecCacheDiscriminator(root_spec_);
  std::string fingerprint = emitters::GetComputationFingerprint(
      fusion.fused_instructions_computation(), args.args(), discriminator);
  auto [future_entry, cached] =
      thunk_emitter_context.kernel_cache().GetWithStatus(
          fingerprint, args, [&]() -> xla::Future<KernelReuseCache::Entry> {
            std::string kernel_name =
                thunk_emitter_context.GetSanitizedUniqueName(
                    std::string(fusion.name()));
            BorrowedMlirContext borrowed_context =
                thunk_emitter_context.BorrowMlirContext();
            ABSL_ASSIGN_OR_RETURN(
                LlvmKernelSourceWrapper llvm_source_wrapper,
                CreateLLVMModule(thunk_emitter_context.gpu_device_info(),
                                 fusion, kernel_name,
                                 &thunk_emitter_context.buffer_assignment(),
                                 **borrowed_context));

            llvm::orc::ThreadSafeModule safe_module =
                std::move(llvm_source_wrapper.source).thread_safe_module();
            LaunchDimensions launch_dims = launch_dimensions();
            ABSL_RETURN_IF_ERROR(AnnotateMlirKernelLlvmModule(
                thunk_emitter_context.gpu_device_info(), launch_dims,
                kernel_name, thunk_emitter_context.data_layout(),
                thunk_emitter_context.target_triple(),
                safe_module.getModuleUnlocked()));

            GpuKernelSpec spec{std::move(kernel_name), std::move(launch_dims),
                               args, std::nullopt, use_pdl};
            return thunk_emitter_context.kernel_compiler()
                ->CompileToTargetBinary(
                    LlvmKernelSource(std::move(safe_module)), fingerprint, spec)
                .Map([spec = std::move(spec),
                      max_shmem_bytes = llvm_source_wrapper.max_shmem_bytes](
                         const std::vector<uint8_t>& cubin) mutable {
                  KernelReuseCache::Entry entry{
                      std::string{spec.name()}, spec.launch_dimensions(),
                      max_shmem_bytes,
                      std::make_shared<const std::vector<uint8_t>>(cubin)};
                  entry.use_pdl = spec.use_pdl();
                  return entry;
                });
          });

  Thunk::ThunkInfo thunk_info = Thunk::ThunkInfo::WithProfileAnnotation(
      &fusion, thunk_emitter_context.GetNextThunkId());
  bool kernel_cached = cached;
  return future_entry.Map(
      [&fusion, thunk_info = std::move(thunk_info), kernel_cached,
       devices_in_process =
           thunk_emitter_context.gpu_topology().num_devices_per_process()](
          const KernelReuseCache::Kernel& entry) mutable
          -> absl::StatusOr<ThunkSequence> {
        if (kernel_cached) {
          VLOG(3) << "Reuse: " << fusion.name() << " -> " << entry.spec.name();
        }
        ABSL_ASSIGN_OR_RETURN(
            CustomKernel custom_kernel,
            kernel::CreateSharedCubinCustomKernel(entry.spec, entry.binary));

        return ThunkSequence::Of<CustomKernelThunk>(
            thunk_info, std::move(custom_kernel), entry.spec.kernel_arguments(),
            devices_in_process, entry.spec.use_pdl());
      });
}

}  // namespace xla::gpu
